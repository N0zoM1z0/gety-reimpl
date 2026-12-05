//! 2-D convolution (`Conv`, also 1-D via a unit height) and `ConvTranspose`.
//!
//! - Grouped convolutions with more than one input channel per group run
//!   as one GEMM per group, `W[Cout_g, Cin_g·kh·kw] · X'`, without im2col:
//!   the padded input is split into stride phases so every row of `X'` is
//!   a contiguous window that the microkernel reads through an offset
//!   table. Work is split into column blocks across threads; weights are
//!   packed at load; bias and the fused element-wise program run in the
//!   epilogue.
//! - Depthwise convolutions (one input channel per group) are computed
//!   directly, one output row at a time, with the column range of every
//!   kernel tap precomputed (strided ones on column phases) so the inner
//!   loop is a contiguous multiply-add.
//! - `ConvTranspose` computes `Wᵀ · X` with the GEMM and scatters the
//!   columns back (col2im).

use std::sync::Arc;

use super::Ctx;
use crate::error::{Error, Result, shape_err};
use crate::kernels::math::{EOp, apply_ops};
use crate::kernels::sgemm::{AOp, BOp, Bias, Epilogue, MatRef, NR, PackedA, gemm_offset_rows, sgemm};
#[cfg(target_arch = "x86_64")]
use crate::kernels::{Isa, isa};
use crate::par::{Par, SyncPtr};
use crate::tensor::Val;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AutoPad {
    NotSet,
    SameUpper,
    SameLower,
    Valid,
}

impl AutoPad {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "" | "NOTSET" => Self::NotSet,
            "SAME_UPPER" => Self::SameUpper,
            "SAME_LOWER" => Self::SameLower,
            "VALID" => Self::Valid,
            o => return Err(Error::Unsupported(format!("auto_pad {o}"))),
        })
    }
}

/// Spatial parameters of a 2-D window operator (conv or pool).
#[derive(Clone, Debug)]
pub(crate) struct Window {
    pub kernel: [usize; 2],
    pub strides: [usize; 2],
    pub dilations: [usize; 2],
    /// `[top, left, bottom, right]`.
    pub pads: [usize; 4],
    pub auto_pad: AutoPad,
}

impl Window {
    /// Builds from ONNX attribute lists of length 1 (1-D) or 2.
    pub fn new(kernel: &[i64], strides: Option<&[i64]>, dilations: Option<&[i64]>, pads: Option<&[i64]>, auto_pad: AutoPad) -> Result<Self> {
        let two = |v: &[i64], name: &str| -> Result<[usize; 2]> {
            match v {
                [a] => Ok([1, usize::try_from(*a).map_err(|_| shape_err!("negative {name}"))?]),
                [a, b] => Ok([
                    usize::try_from(*a).map_err(|_| shape_err!("negative {name}"))?,
                    usize::try_from(*b).map_err(|_| shape_err!("negative {name}"))?,
                ]),
                _ => Err(Error::Unsupported(format!("{}-D {name}", v.len()))),
            }
        };
        let kernel = two(kernel, "kernel_shape")?;
        let strides = strides.map_or(Ok([1, 1]), |s| two(s, "strides"))?;
        let dilations = dilations.map_or(Ok([1, 1]), |s| two(s, "dilations"))?;
        let pads = match pads {
            None => [0; 4],
            Some([b, e]) => [0, *b as usize, 0, *e as usize],
            Some([t, l, b, r]) => [*t as usize, *l as usize, *b as usize, *r as usize],
            Some(p) => return Err(Error::Unsupported(format!("pads {p:?}"))),
        };
        if strides.contains(&0) || dilations.contains(&0) {
            return Err(shape_err!("zero stride or dilation"));
        }
        Ok(Self { kernel, strides, dilations, pads, auto_pad })
    }

    /// Output size and effective pads for an input of `[h, w]`.
    pub fn output(&self, h: usize, w: usize, ceil_mode: bool) -> Result<([usize; 2], [usize; 4])> {
        let inp = [h, w];
        let mut pads = self.pads;
        let mut out = [0usize; 2];
        for d in 0..2 {
            let ek = (self.kernel[d] - 1) * self.dilations[d] + 1;
            let s = self.strides[d];
            match self.auto_pad {
                AutoPad::SameUpper | AutoPad::SameLower => {
                    let o = inp[d].div_ceil(s);
                    let total = ((o.saturating_sub(1)) * s + ek).saturating_sub(inp[d]);
                    let (b, e) = if self.auto_pad == AutoPad::SameUpper {
                        (total / 2, total - total / 2)
                    } else {
                        (total - total / 2, total / 2)
                    };
                    pads[d] = b;
                    pads[d + 2] = e;
                    out[d] = o;
                    continue;
                }
                AutoPad::Valid => {
                    pads[d] = 0;
                    pads[d + 2] = 0;
                }
                AutoPad::NotSet => {}
            }
            let span = inp[d] + pads[d] + pads[d + 2];
            if span < ek {
                return Err(shape_err!("window {ek} larger than padded input {span}"));
            }
            let mut o = if ceil_mode { (span - ek).div_ceil(s) + 1 } else { (span - ek) / s + 1 };
            // The last window must start inside the input or the leading pad.
            if ceil_mode && (o - 1) * s >= inp[d] + pads[d] {
                o -= 1;
            }
            out[d] = o;
        }
        Ok((out, pads))
    }
}

/// Packed constant weights of a convolution.
pub(crate) enum ConvWeights {
    /// One packed `[Cout_g, Cin_g·kh·kw]` matrix per group.
    Gemm(Vec<PackedA>),
    /// Raw `[C·mult, kh·kw]` taps for depthwise convolutions.
    Depthwise(Vec<f32>),
}

pub(crate) struct ConvOp {
    pub win: Window,
    pub group: usize,
    /// `[Cout, Cin_g, kh, kw]` once known.
    pub w_shape: Option<[usize; 4]>,
    pub weights: Option<Arc<ConvWeights>>,
    pub bias: Option<Vec<f32>>,
    /// Fused element-wise epilogue.
    pub post: Vec<EOp>,
}

fn as_nchw(x: &Val) -> Result<[usize; 4]> {
    match x.shape[..] {
        [n, c, h, w] => Ok([n, c, h, w]),
        [n, c, l] => Ok([n, c, 1, l]),
        _ => Err(Error::Unsupported(format!("convolution input of shape {:?}", x.shape))),
    }
}

fn weight_shape(w: &Val) -> Result<[usize; 4]> {
    match w.shape[..] {
        [o, i, h, ww] => Ok([o, i, h, ww]),
        [o, i, l] => Ok([o, i, 1, l]),
        _ => Err(Error::Unsupported(format!("convolution weight of shape {:?}", w.shape))),
    }
}

impl ConvOp {
    fn is_depthwise(&self, w_shape: [usize; 4]) -> bool {
        w_shape[1] == 1 && self.group > 1
    }

    /// Packs constant weights (called by the planner).
    pub fn pack(&mut self, w: &Val, par: &Par<'_>) -> Result<()> {
        let ws = weight_shape(w)?;
        self.w_shape = Some(ws);
        self.weights = Some(Arc::new(self.pack_weights(w.f32()?, ws, par)?));
        Ok(())
    }

    fn pack_weights(&self, wd: &[f32], ws: [usize; 4], par: &Par<'_>) -> Result<ConvWeights> {
        let [cout, cin_g, kh, kw] = ws;
        if self.group == 0 || cout % self.group != 0 {
            return Err(shape_err!("Conv: {cout} output channels for group {}", self.group));
        }
        if [kh, kw] != self.win.kernel {
            return Err(shape_err!("Conv: kernel_shape does not match the weights"));
        }
        if self.is_depthwise(ws) {
            return Ok(ConvWeights::Depthwise(wd.to_vec()));
        }
        let cout_g = cout / self.group;
        let kk = cin_g * kh * kw;
        Ok(ConvWeights::Gemm(
            (0..self.group)
                .map(|g| PackedA::new(MatRef::row_major(&wd[g * cout_g * kk..(g + 1) * cout_g * kk], kk), cout_g, kk, par))
                .collect(),
        ))
    }

    pub fn run(&self, ctx: &mut Ctx<'_, '_>, x: &Val, w: Option<&Val>, b: Option<&Val>) -> Result<Val> {
        let xd = x.f32()?;
        let [n, cin, h, wd] = as_nchw(x)?;
        let own;
        let (ws, weights) = match (&self.weights, w) {
            (Some(p), _) => (self.w_shape.expect("packed with shape"), p.as_ref()),
            (None, Some(w)) => {
                let ws = weight_shape(w)?;
                own = self.pack_weights(w.f32()?, ws, ctx.par)?;
                (ws, &own)
            }
            (None, None) => return Err(shape_err!("Conv without weights")),
        };
        let [cout, cin_g, kh, kw] = ws;
        if cin_g * self.group != cin {
            return Err(shape_err!("Conv: input has {cin} channels, weights expect {} x {}", cin_g, self.group));
        }
        let bias_rt;
        let bias: Option<&[f32]> = match (&self.bias, b) {
            (Some(b), _) => Some(b),
            (None, Some(b)) => {
                bias_rt = b.f32()?.to_vec();
                Some(&bias_rt)
            }
            _ => None,
        };
        if bias.is_some_and(|b| b.len() != cout) {
            return Err(shape_err!("Conv: bias size"));
        }
        let ([oh, ow], pads) = self.win.output(h, wd, false)?;
        let out_shape = if x.rank() == 3 { vec![n, cout, ow] } else { vec![n, cout, oh, ow] };
        let mut out = ctx.pool.alloc::<f32>(&out_shape);
        let od = out.data();
        let cout_g = cout / self.group;
        let (ohw, ihw) = (oh * ow, h * wd);
        match weights {
            ConvWeights::Depthwise(taps) => {
                let mult = cout_g;
                let op = SyncPtr::new(od);
                let geo = Geo { h, w: wd, oh, ow, kh, kw, win: &self.win, pads };
                let body = |r: std::ops::Range<usize>| {
                    for t in r {
                        let (ni, co) = (t / cout, t % cout);
                        let ci = co / mult;
                        let src = &xd[(ni * cin + ci) * ihw..][..ihw];
                        // SAFETY: each (n, c) plane is written by one task.
                        let dst = unsafe { op.slice((ni * cout + co) * ohw, ohw) };
                        depthwise_plane(src, &taps[co * kh * kw..(co + 1) * kh * kw], bias.map_or(0.0, |b| b[co]), &geo, dst);
                        apply_ops(dst, &self.post);
                    }
                };
                if ctx.par.threads() > 1 && n * cout * ohw * kh * kw >= (1 << 16) {
                    ctx.par.for_ranges(n * cout, 1, &body);
                } else {
                    body(0..n * cout);
                }
            }
            ConvWeights::Gemm(packed) => {
                self.run_direct(ctx, xd, [n, cin, h, wd], ws, [oh, ow], pads, packed, bias, od);
            }
        }
        Ok(out.into_val())
    }

    /// Convolution as a GEMM without im2col. The input is zero-padded once
    /// and every channel is split into `sh x sw` stride phases; row
    /// `(c, i, j)` of the GEMM's B operand is then a contiguous window of
    /// one phase plane, read in place through an offset table. Outputs are
    /// computed on the phase-width pixel grid (`q = oy·Wq + ox`) and the
    /// wrap-around columns `ox >= Wo` are discarded. 1x1 stride-1 kernels
    /// read the input planes directly.
    #[allow(clippy::too_many_arguments)]
    fn run_direct(
        &self,
        ctx: &mut Ctx<'_, '_>,
        xd: &[f32],
        [n, cin, h, w]: [usize; 4],
        [cout, cin_g, kh, kw]: [usize; 4],
        [oh, ow]: [usize; 2],
        pads: [usize; 4],
        packed: &[PackedA],
        bias: Option<&[f32]>,
        od: &mut [f32],
    ) {
        let [dh, dw] = self.win.dilations;
        let [sh, sw] = self.win.strides;
        let kk = cin_g * kh * kw;
        let cout_g = cout / self.group;
        let groups = n * self.group;
        let ihw = h * w;
        let ohw = oh * ow;
        let pointwise = kh == 1 && kw == 1 && pads == [0; 4] && sh == 1 && sw == 1;
        let (hp, wp) = (h + pads[0] + pads[2], w + pads[1] + pads[3]);
        // Every channel of the padded input is split into sh x sw stride
        // phases of hq x wq pixels, so each kernel tap reads a contiguous
        // window of one phase plane.
        let (hq, wq) = if pointwise { (h, w) } else { (hp.div_ceil(sh), wp.div_ceil(sw)) };
        let plane = hq * wq;
        let cplane = sh * sw * plane;
        let q_total = if pointwise { ohw } else { oh * wq };
        let offs: Vec<usize> = (0..cin_g)
            .flat_map(|c| {
                (0..kh).flat_map(move |i| {
                    (0..kw).map(move |j| {
                        let (ri, cj) = (i * dh, j * dw);
                        c * cplane + ((ri % sh) * sw + cj % sw) * plane + (ri / sh) * wq + cj / sw
                    })
                })
            })
            .collect();
        // Padded, phase-split copies, one slot per (image, group).
        let slack = (kw - 1) * dw / sw + NR;
        let slot = cin_g * cplane + slack;
        let mut padded = if pointwise { None } else { Some(ctx.pool.alloc::<f32>(&[groups * slot])) };
        if let Some(pbuf) = padded.as_mut() {
            let pp = SyncPtr::new(pbuf.data());
            ctx.par.for_ranges(groups * cin_g + 1, 4, &|r| {
                for t in r {
                    if t == groups * cin_g {
                        for ng in 0..groups {
                            // SAFETY: slack ranges are disjoint from planes.
                            unsafe { pp.slice(ng * slot + cin_g * cplane, slack) }.fill(0.0);
                        }
                        continue;
                    }
                    let (ng, c) = (t / cin_g, t % cin_g);
                    let (ni, g) = (ng / self.group, ng % self.group);
                    let src = &xd[(ni * cin + g * cin_g + c) * ihw..][..ihw];
                    // SAFETY: each (image, group, channel) block is written once.
                    let dst = unsafe { pp.slice(ng * slot + c * cplane, cplane) };
                    for pr in 0..sh {
                        for pc in 0..sw {
                            let ph = &mut dst[(pr * sw + pc) * plane..(pr * sw + pc + 1) * plane];
                            for rr in 0..hq {
                                let row = &mut ph[rr * wq..(rr + 1) * wq];
                                let r = rr * sh + pr;
                                if r < pads[0] || r >= pads[0] + h {
                                    row.fill(0.0);
                                    continue;
                                }
                                let srow = &src[(r - pads[0]) * w..(r - pads[0] + 1) * w];
                                if sw == 1 {
                                    row[..pads[1]].fill(0.0);
                                    row[pads[1]..pads[1] + w].copy_from_slice(srow);
                                    row[pads[1] + w..].fill(0.0);
                                } else if sw == 2 && pads[1] % 2 == pc {
                                    // Input columns pc - pads[1] (even), ... map to
                                    // consecutive phase slots.
                                    let first = (pads[1] - pc) / 2;
                                    row[..first].fill(0.0);
                                    let n_in = w.div_ceil(2);
                                    for (d, pair) in row[first..first + n_in].iter_mut().zip(srow.chunks(2)) {
                                        *d = pair[0];
                                    }
                                    row[first + n_in..].fill(0.0);
                                } else {
                                    for (q, v) in row.iter_mut().enumerate() {
                                        let col = q * sw + pc;
                                        *v = if col >= pads[1] && col < pads[1] + w { srow[col - pads[1]] } else { 0.0 };
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
        let pbase: Option<&[f32]> = padded.as_ref().map(|p| p.view());
        // Column blocks over the (padded-width) pixel grid.
        let mut nb = 512usize;
        while nb > 2 * NR && groups * q_total.div_ceil(nb) < ctx.par.threads() * 4 {
            nb /= 2;
        }
        let nblk = q_total.div_ceil(nb).max(1);
        let op = SyncPtr::new(od);
        ctx.par.run(groups * nblk, &|t| {
            let (ng, blk) = (t / nblk, t % nblk);
            let (ni, g) = (ng / self.group, ng % self.group);
            let q0 = blk * nb;
            let nc = nb.min(q_total.saturating_sub(q0));
            if nc == 0 {
                return;
            }
            let bias_g = bias.map(|b| &b[g * cout_g..(g + 1) * cout_g]);
            let out_base = (ni * cout + g * cout_g) * ohw;
            match pbase {
                None => {
                    let base = &xd[(ni * cin + g * cin_g) * ihw..];
                    let epi = Epilogue { bias: bias_g.map_or(Bias::None, Bias::Row), post: &self.post };
                    // SAFETY: rows c·HW + q for q < q_total lie in the
                    // input planes of (ni, g); the task owns output columns
                    // q0..q0+nc of its group.
                    unsafe { gemm_offset_rows(cout_g, nc, kk, &packed[g], base.as_ptr().add(q0), &offs, op.get().add(out_base + q0), ohw, &epi) };
                }
                Some(pb) => {
                    PANELS.with_borrow_mut(|tmp| {
                        if tmp.len() < cout_g * nc {
                            tmp.resize(cout_g * nc, 0.0);
                        }
                        // SAFETY: reads stay inside the padded slot plus
                        // its slack; `tmp` holds cout_g x nc values.
                        unsafe { gemm_offset_rows(cout_g, nc, kk, &packed[g], pb.as_ptr().add(ng * slot + q0), &offs, tmp.as_mut_ptr(), nc, &Epilogue::NONE) };
                        for co in 0..cout_g {
                            let b = bias_g.map_or(0.0, |b| b[co]);
                            let src = &tmp[co * nc..(co + 1) * nc];
                            let mut q = q0;
                            while q < q0 + nc {
                                let (oy, ox) = (q / wq, q % wq);
                                let run = (wq - ox).min(q0 + nc - q);
                                if ox < ow {
                                    let len = run.min(ow - ox);
                                    // SAFETY: output row oy, columns ox..ox+len
                                    // of channel co belong to this task.
                                    let dst = unsafe { op.slice(out_base + co * ohw + oy * ow + ox, len) };
                                    for (d, &v) in dst.iter_mut().zip(&src[q - q0..q - q0 + len]) {
                                        *d = v + b;
                                    }
                                    apply_ops(dst, &self.post);
                                }
                                q += run;
                            }
                        }
                    });
                }
            }
        });
        if let Some(p) = padded {
            ctx.pool.give_out(p);
        }
    }
}

/// Geometry shared by im2col and the depthwise kernel.
struct Geo<'a> {
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    win: &'a Window,
    pads: [usize; 4],
}

impl Geo<'_> {
    /// Input row for output row `y` and kernel row `i`, if inside.
    #[inline]
    fn in_row(&self, y: usize, i: usize) -> Option<usize> {
        let r = (y * self.win.strides[0] + i * self.win.dilations[0]) as isize - self.pads[0] as isize;
        (r >= 0 && (r as usize) < self.h).then_some(r as usize)
    }
}

thread_local! {
    /// Per-thread scratch of the convolution kernels (GEMM output blocks,
    /// depthwise column phases).
    static PANELS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Direct depthwise convolution of one plane. Strided convolutions first
/// split the plane's columns into stride phases so every kernel tap reads
/// a contiguous run of one phase row.
fn depthwise_plane(src: &[f32], taps: &[f32], bias: f32, g: &Geo<'_>, dst: &mut [f32]) {
    PANELS.with_borrow_mut(|scratch| {
        #[cfg(target_arch = "x86_64")]
        if isa() >= Isa::Avx2 {
            // SAFETY: AVX2 and FMA were detected at runtime.
            unsafe { depthwise_plane_avx2(src, taps, bias, g, dst, scratch) };
            return;
        }
        depthwise_plane_impl(src, taps, bias, g, dst, scratch);
    });
}

/// The portable body compiled with AVX2 enabled (same arithmetic, wider
/// vectors).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn depthwise_plane_avx2(src: &[f32], taps: &[f32], bias: f32, g: &Geo<'_>, dst: &mut [f32], scratch: &mut Vec<f32>) {
    depthwise_plane_impl(src, taps, bias, g, dst, scratch);
}

/// Writes the stride phases of one input row: phase `p` (columns
/// `p, p + sw, ...`, zero padded to `wqs`) goes to `out[at(p)..]`.
#[inline(always)]
fn split_phases(row: &[f32], sw: usize, at: impl Fn(usize) -> usize, wqs: usize, out: &mut [f32]) {
    if sw == 2 {
        let (e, o) = (at(0), at(1));
        let pairs = row.len() / 2;
        for (t, pair) in row.chunks_exact(2).enumerate() {
            out[e + t] = pair[0];
            out[o + t] = pair[1];
        }
        out[e + pairs..e + wqs].fill(0.0);
        out[o + pairs..o + wqs].fill(0.0);
        if row.len() % 2 == 1 {
            out[e + pairs] = row[row.len() - 1];
        }
        return;
    }
    for p in 0..sw {
        let dst = &mut out[at(p)..at(p) + wqs];
        for (t, v) in dst.iter_mut().enumerate() {
            let c = t * sw + p;
            *v = if c < row.len() { row[c] } else { 0.0 };
        }
    }
}

#[inline(always)]
fn depthwise_plane_impl(src: &[f32], taps: &[f32], bias: f32, g: &Geo<'_>, dst: &mut [f32], scratch: &mut Vec<f32>) {
    let (sw, dw) = (g.win.strides[1], g.win.dilations[1]);
    let pl = g.pads[1] as isize;
    let wqs = g.w.div_ceil(sw);
    let phases: &[f32] = if sw == 1 {
        src
    } else {
        if scratch.len() < sw * g.h * wqs {
            scratch.resize(sw * g.h * wqs, 0.0);
        }
        for r in 0..g.h {
            split_phases(&src[r * g.w..(r + 1) * g.w], sw, |p| (p * g.h + r) * wqs, wqs, scratch);
        }
        &scratch[..sw * g.h * wqs]
    };
    // Per kernel column: (phase, offset in the phase row, output range).
    let cols: Vec<(usize, isize, usize, usize)> = (0..g.kw)
        .map(|j| {
            let c = (j * dw) as isize - pl;
            let p = c.rem_euclid(sw as isize);
            let base = (c - p) / sw as isize;
            let len = ((g.w as isize - p).max(0) as usize).div_ceil(sw) as isize;
            let lo = ((-base).max(0) as usize).min(g.ow);
            let hi = ((len - base).max(0) as usize).min(g.ow).max(lo);
            (p as usize, base, lo, hi)
        })
        .collect();
    for y in 0..g.oh {
        let d = &mut dst[y * g.ow..(y + 1) * g.ow];
        d.fill(bias);
        for i in 0..g.kh {
            let Some(ir) = g.in_row(y, i) else { continue };
            for (j, &(p, base, lo, hi)) in cols.iter().enumerate() {
                // A column that only ever reads padding (tiny feature maps
                // with wide pads) contributes nothing; its offset may even
                // lie before the row.
                if hi <= lo {
                    continue;
                }
                let wv = taps[i * g.kw + j];
                let prow = &phases[(p * g.h + ir) * wqs..(p * g.h + ir + 1) * wqs];
                let s0 = (lo as isize + base) as usize;
                for (o, &v) in d[lo..hi].iter_mut().zip(&prow[s0..s0 + (hi - lo)]) {
                    *o += wv * v;
                }
            }
        }
    }
}

/// `ConvTranspose` (2-D, or 1-D via a unit height).
pub(crate) struct ConvTransposeOp {
    pub win: Window,
    pub group: usize,
    pub output_padding: [usize; 2],
    pub output_shape: Option<Vec<usize>>,
    /// `[Cin, Cout_g, kh, kw]` once known.
    pub w_shape: Option<[usize; 4]>,
    /// Per group: packed `Wᵀ` (`[Cout_g·kh·kw, Cin_g]`).
    pub weights: Option<Arc<Vec<PackedA>>>,
    pub bias: Option<Vec<f32>>,
    /// Fused element-wise epilogue.
    pub post: Vec<EOp>,
}

impl ConvTransposeOp {
    fn pack_weights(&self, wd: &[f32], ws: [usize; 4], par: &Par<'_>) -> Result<Vec<PackedA>> {
        let [cin, cout_g, kh, kw] = ws;
        if self.group == 0 || cin % self.group != 0 {
            return Err(shape_err!("ConvTranspose: bad group"));
        }
        let cin_g = cin / self.group;
        let rows = cout_g * kh * kw;
        Ok((0..self.group)
            .map(|g| {
                let m = MatRef { data: &wd[g * cin_g * rows..(g + 1) * cin_g * rows], rs: 1, cs: rows };
                PackedA::new(m, rows, cin_g, par)
            })
            .collect())
    }

    pub fn pack(&mut self, w: &Val, par: &Par<'_>) -> Result<()> {
        let ws = weight_shape(w)?;
        self.w_shape = Some(ws);
        self.weights = Some(Arc::new(self.pack_weights(w.f32()?, ws, par)?));
        Ok(())
    }

    pub fn run(&self, ctx: &mut Ctx<'_, '_>, x: &Val, w: Option<&Val>, b: Option<&Val>) -> Result<Val> {
        let xd = x.f32()?;
        let [n, cin, h, wd] = as_nchw(x)?;
        let own;
        let (ws, packed) = match (&self.weights, w) {
            (Some(p), _) => (self.w_shape.expect("packed with shape"), p.as_slice()),
            (None, Some(w)) => {
                let ws = weight_shape(w)?;
                own = self.pack_weights(w.f32()?, ws, ctx.par)?;
                (ws, own.as_slice())
            }
            (None, None) => return Err(shape_err!("ConvTranspose without weights")),
        };
        let [wcin, cout_g, kh, kw] = ws;
        if wcin != cin {
            return Err(shape_err!("ConvTranspose: input has {cin} channels, weights {wcin}"));
        }
        let cout = cout_g * self.group;
        let cin_g = cin / self.group;
        let (s, d) = (self.win.strides, self.win.dilations);
        let mut pads = self.win.pads;
        let full = |i: usize, dim: usize| s[i] * (dim - 1) + self.output_padding[i] + (self.win.kernel[i] - 1) * d[i] + 1;
        let (oh, ow) = match &self.output_shape {
            Some(os) => {
                let target = [os[os.len() - 2.min(os.len())], os[os.len() - 1]];
                let target = if os.len() == 1 { [1, os[0]] } else { target };
                for i in 0..2 {
                    let total = full(i, [h, wd][i]).saturating_sub(target[i]);
                    let (b, e) = if self.win.auto_pad == AutoPad::SameUpper { (total / 2, total - total / 2) } else { (total - total / 2, total / 2) };
                    pads[i] = b;
                    pads[i + 2] = e;
                }
                (target[0], target[1])
            }
            None => {
                if matches!(self.win.auto_pad, AutoPad::SameUpper | AutoPad::SameLower) {
                    for i in 0..2 {
                        let target = [h, wd][i] * s[i];
                        let total = full(i, [h, wd][i]).saturating_sub(target);
                        let (b, e) = if self.win.auto_pad == AutoPad::SameUpper { (total / 2, total - total / 2) } else { (total - total / 2, total / 2) };
                        pads[i] = b;
                        pads[i + 2] = e;
                    }
                }
                let oh = full(0, h).checked_sub(pads[0] + pads[2]).ok_or_else(|| shape_err!("ConvTranspose: pads too large"))?;
                let ow = full(1, wd).checked_sub(pads[1] + pads[3]).ok_or_else(|| shape_err!("ConvTranspose: pads too large"))?;
                (oh, ow)
            }
        };
        let bias_rt;
        let bias: Option<&[f32]> = match (&self.bias, b) {
            (Some(b), _) => Some(b),
            (None, Some(b)) => {
                bias_rt = b.f32()?.to_vec();
                Some(&bias_rt)
            }
            _ => None,
        };
        let out_shape = if x.rank() == 3 { vec![n, cout, ow] } else { vec![n, cout, oh, ow] };
        let mut out = ctx.pool.alloc::<f32>(&out_shape);
        let od = out.data();
        let (ihw, ohw) = (h * wd, oh * ow);
        let rows = cout_g * kh * kw;
        let mut colbuf = ctx.pool.alloc::<f32>(&[rows * ihw]);
        for ni in 0..n {
            for (g, pa) in packed.iter().enumerate() {
                let src = &xd[(ni * cin + g * cin_g) * ihw..][..cin_g * ihw];
                sgemm(ctx.par, rows, ihw, cin_g, AOp::Packed(pa), BOp::Mat(MatRef::row_major(src, ihw)), colbuf.data(), ihw, false, &Epilogue::NONE);
                let col = colbuf.view();
                let dst = &mut od[(ni * cout + g * cout_g) * ohw..][..cout_g * ohw];
                let dp = SyncPtr::new(dst);
                let body = |r: std::ops::Range<usize>| {
                    for co in r {
                        // SAFETY: each output channel plane is written by one task.
                        let plane = unsafe { dp.slice(co * ohw, ohw) };
                        plane.fill(bias.map_or(0.0, |b| b[g * cout_g + co]));
                        for i in 0..kh {
                            for j in 0..kw {
                                let crow = &col[((co * kh + i) * kw + j) * ihw..][..ihw];
                                for y in 0..h {
                                    let oy = (y * s[0] + i * d[0]) as isize - pads[0] as isize;
                                    if oy < 0 || oy as usize >= oh {
                                        continue;
                                    }
                                    let orow = &mut plane[oy as usize * ow..(oy as usize + 1) * ow];
                                    let src = &crow[y * wd..(y + 1) * wd];
                                    // Input columns whose output column is inside the row.
                                    let off = (j * d[1]) as isize - pads[1] as isize;
                                    let sx = s[1] as isize;
                                    let lo = if off >= 0 { 0 } else { ((-off + sx - 1) / sx) as usize };
                                    let hi = (((ow as isize - off + sx - 1) / sx).max(0) as usize).min(wd);
                                    if lo < hi {
                                        let base = (lo as isize * sx + off) as usize;
                                        for (q, &v) in src[lo..hi].iter().enumerate() {
                                            orow[base + q * s[1]] += v;
                                        }
                                    }
                                }
                            }
                        }
                        apply_ops(plane, &self.post);
                    }
                };
                if ctx.par.threads() > 1 && cout_g * ohw >= (1 << 15) {
                    ctx.par.for_ranges(cout_g, 1, &body);
                } else {
                    body(0..cout_g);
                }
            }
        }
        ctx.pool.give_out(colbuf);
        Ok(out.into_val())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_ctx;

    /// Direct reference convolution.
    #[allow(clippy::too_many_arguments)]
    fn conv_ref(x: &[f32], xs: [usize; 4], w: &[f32], ws: [usize; 4], b: &[f32], group: usize, win: &Window, out: [usize; 2], pads: [usize; 4]) -> Vec<f32> {
        let [n, cin, h, wd] = xs;
        let [cout, cin_g, kh, kw] = ws;
        let cout_g = cout / group;
        let mut y = vec![0f32; n * cout * out[0] * out[1]];
        for ni in 0..n {
            for co in 0..cout {
                let g = co / cout_g;
                for oy in 0..out[0] {
                    for ox in 0..out[1] {
                        let mut s = b[co];
                        for ci in 0..cin_g {
                            for i in 0..kh {
                                for j in 0..kw {
                                    let iy = (oy * win.strides[0] + i * win.dilations[0]) as isize - pads[0] as isize;
                                    let ix = (ox * win.strides[1] + j * win.dilations[1]) as isize - pads[1] as isize;
                                    if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < wd {
                                        let c = g * cin_g + ci;
                                        s += x[((ni * cin + c) * h + iy as usize) * wd + ix as usize] * w[((co * cin_g + ci) * kh + i) * kw + j];
                                    }
                                }
                            }
                        }
                        y[((ni * cout + co) * out[0] + oy) * out[1] + ox] = s;
                    }
                }
            }
        }
        y
    }

    fn vals(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * 0.618 + seed).sin() * 1.5).collect()
    }

    type ConvCase = ([usize; 4], [usize; 4], usize, [i64; 2], [i64; 2], [i64; 4], AutoPad);

    #[test]
    fn conv_matches_reference() {
        let cases: Vec<ConvCase> = vec![
            ([1, 3, 7, 9], [4, 3, 3, 3], 1, [1, 1], [1, 1], [1, 1, 1, 1], AutoPad::NotSet),
            ([2, 4, 8, 8], [6, 2, 3, 3], 2, [2, 2], [1, 1], [1, 1, 1, 1], AutoPad::NotSet),
            ([1, 8, 9, 10], [8, 1, 5, 5], 8, [1, 1], [1, 1], [2, 2, 2, 2], AutoPad::NotSet),
            ([1, 6, 9, 10], [6, 1, 3, 3], 6, [2, 2], [1, 1], [1, 1, 1, 1], AutoPad::NotSet),
            ([1, 4, 6, 6], [8, 1, 3, 3], 4, [1, 2], [2, 1], [0, 1, 2, 0], AutoPad::NotSet),
            ([1, 5, 6, 7], [3, 5, 1, 1], 1, [1, 1], [1, 1], [0, 0, 0, 0], AutoPad::NotSet),
            ([1, 3, 6, 7], [2, 3, 1, 3], 1, [2, 1], [1, 1], [0, 1, 0, 1], AutoPad::NotSet),
            ([1, 2, 7, 7], [3, 2, 3, 3], 1, [2, 2], [1, 1], [0, 0, 0, 0], AutoPad::SameUpper),
            // Depthwise on maps narrower than the padding (seen on 32-pixel
            // wide OCR inputs deep in the detector).
            ([1, 4, 2, 1], [4, 1, 5, 5], 4, [1, 1], [1, 1], [2, 2, 2, 2], AutoPad::NotSet),
            ([1, 4, 3, 2], [4, 1, 5, 5], 4, [2, 2], [1, 1], [2, 2, 2, 2], AutoPad::NotSet),
            ([1, 3, 1, 1], [3, 1, 3, 3], 3, [2, 2], [1, 1], [1, 1, 1, 1], AutoPad::NotSet),
        ];
        for threads in [1, 3] {
            crate::par::with_pool(threads, |par| {
                let mut pool = crate::tensor::Pool::default();
                let mut ctx = Ctx { pool: &mut pool, par };
                for (xs, ws, group, strides, dil, pads, ap) in &cases {
                    let win = Window::new(&[ws[2] as i64, ws[3] as i64], Some(strides), Some(dil), Some(pads), *ap).unwrap();
                    let x = vals(xs.iter().product(), 0.1);
                    let w = vals(ws.iter().product(), 0.7);
                    let b = vals(ws[0], 2.0);
                    let (out, epads) = win.output(xs[2], xs[3], false).unwrap();
                    let want = conv_ref(&x, *xs, &w, *ws, &b, *group, &win, out, epads);
                    let wv = Val::from_slice(&ws[..], &w);
                    let mut op = ConvOp { win: win.clone(), group: *group, w_shape: None, weights: None, bias: Some(b.clone()), post: Vec::new() };
                    let got_rt = op.run(&mut ctx, &Val::from_slice(&xs[..], &x), Some(&wv), None).unwrap();
                    op.pack(&wv, par).unwrap();
                    let got = op.run(&mut ctx, &Val::from_slice(&xs[..], &x), None, None).unwrap();
                    assert_eq!(got.shape, vec![xs[0], ws[0], out[0], out[1]]);
                    for (i, (&g, &r)) in got.as_slice::<f32>().iter().zip(&want).enumerate() {
                        assert!((g - r).abs() < 1e-4, "case {xs:?}/{ws:?} at {i}: {g} vs {r}");
                    }
                    assert_eq!(got_rt.as_slice::<f32>(), got.as_slice::<f32>());
                }
            });
        }
    }

    #[test]
    fn conv_transpose_matches_scatter() {
        test_ctx(|ctx| {
            // 1 -> 2 channels, 2x2 kernel, stride 2: every output pixel gets one tap.
            let x = Val::from_slice::<f32>(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
            let w = Val::from_slice::<f32>(&[1, 2, 2, 2], &[1., 2., 3., 4., -1., -2., -3., -4.]);
            let win = Window::new(&[2, 2], Some(&[2, 2]), None, None, AutoPad::NotSet).unwrap();
            let op = ConvTransposeOp { win, group: 1, output_padding: [0, 0], output_shape: None, w_shape: None, weights: None, bias: Some(vec![0.5, 0.0]), post: Vec::new() };
            let y = op.run(ctx, &x, Some(&w), None).unwrap();
            assert_eq!(y.shape, vec![1, 2, 4, 4]);
            let v = y.as_slice::<f32>();
            assert_eq!(&v[0..4], &[1.5, 2.5, 2.5, 4.5]);
            assert_eq!(&v[4..8], &[3.5, 4.5, 6.5, 8.5]);
            assert_eq!(v[16], -1.0);
            // Overlapping taps (stride 1, 3x3, pad 1) against a direct scatter.
            let x = Val::from_slice::<f32>(&[1, 2, 3, 3], &vals(18, 0.3));
            let wd = vals(2 * 3 * 9, 1.1);
            let w = Val::from_slice::<f32>(&[2, 3, 3, 3], &wd);
            let win = Window::new(&[3, 3], None, None, Some(&[1, 1, 1, 1]), AutoPad::NotSet).unwrap();
            let op = ConvTransposeOp { win, group: 1, output_padding: [0, 0], output_shape: None, w_shape: None, weights: None, bias: None, post: Vec::new() };
            let y = op.run(ctx, &x, Some(&w), None).unwrap();
            assert_eq!(y.shape, vec![1, 3, 3, 3]);
            let xd = x.as_slice::<f32>();
            let mut want = vec![0f32; 27];
            for ci in 0..2 {
                for co in 0..3 {
                    for iy in 0..3 {
                        for ix in 0..3 {
                            for i in 0..3 {
                                for j in 0..3 {
                                    let (oy, ox) = (iy as isize + i as isize - 1, ix as isize + j as isize - 1);
                                    if (0..3).contains(&oy) && (0..3).contains(&ox) {
                                        want[co * 9 + oy as usize * 3 + ox as usize] += xd[ci * 9 + iy * 3 + ix] * wd[((ci * 3 + co) * 3 + i) * 3 + j];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (g, w) in y.as_slice::<f32>().iter().zip(&want) {
                assert!((g - w).abs() < 1e-4);
            }
        });
    }

    #[test]
    fn window_output_sizes() {
        let w = Window::new(&[3, 3], Some(&[2, 2]), None, Some(&[0, 0, 0, 0]), AutoPad::NotSet).unwrap();
        assert_eq!(w.output(7, 8, false).unwrap().0, [3, 3]);
        assert_eq!(w.output(7, 8, true).unwrap().0, [3, 4]);
        let s = Window::new(&[3, 3], Some(&[2, 2]), None, None, AutoPad::SameUpper).unwrap();
        let (o, p) = s.output(7, 8, false).unwrap();
        assert_eq!(o, [4, 4]);
        assert_eq!(p, [1, 0, 1, 1]);
    }

    /// Throughput of the conv shapes that dominate PP-OCR detection:
    #[allow(clippy::type_complexity)]
    /// `cargo test -p gy-infer --release --lib conv_throughput -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn conv_throughput() {
        let cases: [(&str, [usize; 4], [usize; 4], usize, i64); 5] = [
            // (name, input NCHW, weight OIHW, group, stride)
            ("3x3 s1 96->24 @160", [1, 96, 160, 160], [24, 96, 3, 3], 1, 1),
            ("3x3 s2 3->16 @640", [1, 3, 640, 640], [16, 3, 3, 3], 1, 2),
            ("dw3x3 s1 16 @320", [1, 16, 320, 320], [16, 1, 3, 3], 16, 1),
            ("dw3x3 s2 32 @320", [1, 32, 320, 320], [32, 1, 3, 3], 32, 2),
            ("1x1 16->32 @320", [1, 16, 320, 320], [32, 16, 1, 1], 1, 1),
        ];
        let mut pool = crate::tensor::Pool::default();
        let par = Par::serial();
        let mut ctx = Ctx { pool: &mut pool, par: &par };
        for (name, xs, ws, group, s) in cases {
            let k = ws[2] as i64;
            let p = if k == 3 { 1 } else { 0 };
            let win = Window::new(&[k, k], Some(&[s, s]), None, Some(&[p, p, p, p]), AutoPad::NotSet).unwrap();
            let mut op = ConvOp { win, group, w_shape: None, weights: None, bias: Some(vals(ws[0], 1.0)), post: Vec::new() };
            op.pack(&Val::from_slice(&ws[..], &vals(ws.iter().product(), 0.3)), &par).unwrap();
            let x = Val::from_slice(&xs[..], &vals(xs.iter().product(), 0.1));
            let mut best = f64::MAX;
            let mut flops = 0.0;
            for _ in 0..8 {
                let t = std::time::Instant::now();
                let y = op.run(&mut ctx, &x, None, None).unwrap();
                best = best.min(t.elapsed().as_secs_f64());
                flops = 2.0 * (y.numel() * ws[1] * ws[2] * ws[3]) as f64;
                ctx.pool.recycle(y);
            }
            eprintln!("{name:<22} {:>7.2} ms  {:>6.1} GFLOP/s", best * 1e3, flops / best / 1e9);
        }
    }
}
