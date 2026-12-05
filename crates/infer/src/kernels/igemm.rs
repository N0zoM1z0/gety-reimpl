//! 8-bit integer GEMM for `MatMulInteger` (and the fused dynamic-quantized
//! matmul): `Y = (A - a_zp) · (B - b_zp)` with exact i32 accumulation.
//!
//! A is `u8` (activations from `DynamicQuantizeLinear`), B is the weight
//! matrix. B is always stored as `i8`: `u8` weights are shifted by -128
//! (`b ^ 0x80`) together with their zero point, which leaves
//! `B - b_zp` unchanged. The kernels then compute the raw dot products
//! `Σ a·b` and the zero points are folded in afterwards:
//!
//! ```text
//! Y[m,n] = Σ a·b - b_zp[n]·Σ_k a[m,k] - a_zp·Σ_k b[k,n] + K·a_zp·b_zp[n]
//! ```
//!
//! Kernels (6x16 register tiles):
//! - AVX-VNNI: `vpdpbusd` multiplies u8 x s8 and adds groups of four into
//!   i32 lanes without intermediate saturation (emitted with inline
//!   assembly so no unstable intrinsics are needed).
//! - AVX2: values are widened to i16 and multiplied with `vpmaddwd`
//!   (pairs of products summed into i32). This avoids the saturation of
//!   `vpmaddubsw`, whose i16 pair sums overflow for u8 x s8 inputs.
//! - Portable scalar code otherwise.
//!
//! The f32 output mode applies `(y as f32) * scale + bias` and an optional
//! activation directly on the register tile, so the i32 matrix is never
//! materialised.

use super::math::{EOp, apply_ops};
use super::{Isa, isa};
use crate::par::{Par, SyncPtr};

pub(crate) const MR: usize = 6;
pub(crate) const NR: usize = 16;

/// Packing layout, chosen from the instruction set at pack time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    /// Groups of 4 k-values (VNNI and scalar kernels).
    Quad,
    /// Groups of 2 k-values widened to i16 (AVX2 `vpmaddwd`).
    Pair,
}

impl Layout {
    fn current() -> (Layout, Isa) {
        let i = isa();
        match i {
            Isa::Avx2 => (Layout::Pair, i),
            _ => (Layout::Quad, i),
        }
    }

    fn group(self) -> usize {
        match self {
            Layout::Quad => 4,
            Layout::Pair => 2,
        }
    }
}

/// The B operand (K x N) packed into 16-column panels of `i8` with
/// per-column sums and zero points.
pub(crate) struct PackedBi {
    pub k: usize,
    pub n: usize,
    /// K rounded up to a multiple of 4.
    kp: usize,
    layout: Layout,
    isa: Isa,
    data: Vec<i8>,
    colsum: Vec<i32>,
    /// Zero point per column in the shifted (`i8`) domain.
    zp: Vec<i32>,
}

impl PackedBi {
    /// Packs `b` (row-major K x N). `b_is_u8` selects how the bytes are
    /// interpreted; `zp` holds one zero point (per-tensor) or `n` of them.
    pub fn new(b: &[u8], k: usize, n: usize, b_is_u8: bool, zp: &[i32], par: &Par<'_>) -> Self {
        assert_eq!(b.len(), k * n);
        assert!(zp.len() == 1 || zp.len() == n);
        let (layout, isa) = Layout::current();
        let kp = k.div_ceil(4) * 4;
        let panels = n.div_ceil(NR);
        let shift = if b_is_u8 { 128 } else { 0 };
        let val = |kk: usize, j: usize| -> i8 {
            let raw = b[kk * n + j];
            if b_is_u8 { (raw ^ 0x80) as i8 } else { raw as i8 }
        };
        let mut data = vec![0i8; panels * kp * NR];
        let g = layout.group();
        let ptr = SyncPtr::new(&mut data);
        par.for_ranges(panels, 4, &|r| {
            for jp in r {
                // SAFETY: each panel owns a disjoint `kp * NR` range.
                let out = unsafe { ptr.slice(jp * kp * NR, kp * NR) };
                for kk in 0..k {
                    let (grp, t) = (kk / g, kk % g);
                    for jj in 0..NR {
                        let j = jp * NR + jj;
                        if j < n {
                            out[grp * NR * g + jj * g + t] = val(kk, j);
                        }
                    }
                }
            }
        });
        let mut colsum = vec![0i32; n];
        for kk in 0..k {
            for (j, cs) in colsum.iter_mut().enumerate() {
                *cs += i32::from(val(kk, j));
            }
        }
        let zp = (0..n).map(|j| zp[if zp.len() == 1 { 0 } else { j }] - shift).collect();
        Self { k, n, kp, layout, isa, data, colsum, zp }
    }

    fn panel(&self, jp: usize) -> *const i8 {
        self.data[jp * self.kp * NR..].as_ptr()
    }

}

/// Packed A operand: MR-row panels of 32-bit groups plus row sums.
struct PackedAi {
    data: Vec<u32>,
    rowsum: Vec<i32>,
    groups: usize,
}

fn pack_a(a: &[u8], m: usize, k: usize, kp: usize, layout: Layout, par: &Par<'_>) -> PackedAi {
    let g = layout.group();
    let groups = kp / g;
    let panels = m.div_ceil(MR);
    let mut data = vec![0u32; panels * groups * MR];
    let mut rowsum = vec![0i32; m];
    let dp = SyncPtr::new(&mut data);
    let rp = SyncPtr::new(&mut rowsum);
    par.for_ranges(panels, 16, &|r| {
        for ip in r {
            // SAFETY: disjoint panel range of `data`.
            let out = unsafe { dp.slice(ip * groups * MR, groups * MR) };
            for i in 0..MR.min(m - ip * MR) {
                let row = &a[(ip * MR + i) * k..][..k];
                let mut s = 0i32;
                for (q, chunk) in row.chunks(g).enumerate() {
                    let mut w = 0u32;
                    for (t, &v) in chunk.iter().enumerate() {
                        s += i32::from(v);
                        w |= match layout {
                            Layout::Quad => u32::from(v) << (8 * t),
                            Layout::Pair => u32::from(v) << (16 * t),
                        };
                    }
                    out[q * MR + i] = w;
                }
                // SAFETY: each row index belongs to exactly one panel.
                unsafe { rp.slice(ip * MR + i, 1)[0] = s };
            }
        }
    });
    PackedAi { data, rowsum, groups }
}

/// Output of [`igemm`].
pub(crate) enum IOut<'a> {
    /// Raw `MatMulInteger` result.
    I32(&'a mut [i32]),
    /// `post((y as f32) * scale + bias)`; `scale` has 1 or N entries.
    F32 { out: &'a mut [f32], scale: &'a [f32], bias: Option<&'a [f32]>, post: &'a [EOp] },
}

/// Per-call constants for the epilogue.
struct Fix<'a> {
    /// `K·a_zp·b_zp[n] - a_zp·colsum[n]`.
    colterm: Vec<i32>,
    bzp: &'a [i32],
    rowsum: &'a [i32],
}

/// `Y[m x N] = (A - a_zp) · (B - b_zp)`; A is row-major `m x K` u8.
pub(crate) fn igemm(par: &Par<'_>, m: usize, a: &[u8], a_zp: i32, b: &PackedBi, out: IOut<'_>) {
    let (k, n) = (b.k, b.n);
    assert_eq!(a.len(), m * k);
    if m == 0 || n == 0 {
        return;
    }
    let tpar = if par.threads() > 1 && 2 * m * n * k >= (1 << 20) { par } else { &Par::serial() };
    let pa = pack_a(a, m, k, b.kp, b.layout, tpar);
    let colterm: Vec<i32> =
        (0..n).map(|j| (k as i32) * a_zp * b.zp[j] - a_zp * b.colsum[j]).collect();
    let fix = Fix { colterm, bzp: &b.zp, rowsum: &pa.rowsum };
    let (outp_i, outp_f, scale, bias, post) = match out {
        IOut::I32(o) => {
            assert!(o.len() >= m * n);
            (SyncPtr(o.as_mut_ptr()), SyncPtr(std::ptr::null_mut::<f32>()), &[][..], None, &[][..])
        }
        IOut::F32 { out, scale, bias, post } => {
            assert!(out.len() >= m * n);
            assert!(scale.len() == 1 || scale.len() == n);
            assert!(bias.is_none_or(|b| b.len() == n));
            (SyncPtr(std::ptr::null_mut::<i32>()), SyncPtr(out.as_mut_ptr()), scale, bias, post)
        }
    };
    // Tiles of C: rows in multiples of MR, columns in multiples of NR.
    let threads = tpar.threads();
    let mut mc = (120usize).min(m.div_ceil(MR) * MR);
    let mut nc = (128usize).min(n.div_ceil(NR) * NR);
    while m.div_ceil(mc) * n.div_ceil(nc) < threads * 3 {
        if nc > NR && nc >= mc {
            nc = (nc / 2).div_ceil(NR) * NR;
        } else if mc > MR {
            mc = (mc / 2).div_ceil(MR) * MR;
        } else {
            break;
        }
    }
    let tn = n.div_ceil(nc);
    let tiles = m.div_ceil(mc) * tn;
    tpar.run(tiles, &|t| {
        let (i0, j0) = ((t / tn) * mc, (t % tn) * nc);
        let (i1, j1) = ((i0 + mc).min(m), (j0 + nc).min(n));
        let mut acc = [0i32; MR * NR];
        let mut j = j0;
        while j < j1 {
            let bp = b.panel(j / NR);
            let mut i = i0;
            while i < i1 {
                let ap = pa.data[(i / MR) * pa.groups * MR..].as_ptr();
                // SAFETY: panels hold `groups` groups for MR rows / NR columns.
                unsafe { run_kernel(b.isa, b.layout, pa.groups, ap, bp, &mut acc) };
                let (mr, nr) = (MR.min(i1 - i), NR.min(j1 - j));
                for r in 0..mr {
                    let row = i + r;
                    let accr = &acc[r * NR..r * NR + nr];
                    let rs = fix.rowsum[row];
                    if !outp_i.get().is_null() {
                        // SAFETY: tiles are disjoint; (row, j..j+nr) is inside
                        // this task's tile of the m x n output.
                        let dst = unsafe { std::slice::from_raw_parts_mut(outp_i.get().add(row * n + j), nr) };
                        for c in 0..nr {
                            dst[c] = accr[c] + fix.colterm[j + c] - fix.bzp[j + c] * rs;
                        }
                    } else {
                        // SAFETY: as above for the f32 output.
                        let dst = unsafe { std::slice::from_raw_parts_mut(outp_f.get().add(row * n + j), nr) };
                        #[cfg(target_arch = "x86_64")]
                        if nr == NR && b.isa >= Isa::Avx2 {
                            let sc = if scale.len() == 1 { scale } else { &scale[j..j + NR] };
                            // SAFETY: AVX2 was detected when packing; every
                            // slice below holds 16 values (or 1 for `sc`).
                            unsafe {
                                x86::finish_f32(
                                    &acc[r * NR..r * NR + NR],
                                    &fix.colterm[j..j + NR],
                                    &fix.bzp[j..j + NR],
                                    rs,
                                    sc,
                                    bias.map(|b| &b[j..j + NR]),
                                    post,
                                    dst,
                                )
                            };
                            continue;
                        }
                        finish_f32(accr, &fix, rs, j, scale, bias, dst);
                        apply_ops(dst, post);
                    }
                }
                i += MR;
            }
            j += NR;
        }
    });
}

#[inline]
fn finish_f32(acc: &[i32], fix: &Fix<'_>, rs: i32, j: usize, scale: &[f32], bias: Option<&[f32]>, dst: &mut [f32]) {
    let nr = dst.len();
    let ct = &fix.colterm[j..j + nr];
    let bz = &fix.bzp[j..j + nr];
    if scale.len() == 1 {
        let s = scale[0];
        for c in 0..nr {
            dst[c] = (acc[c] + ct[c] - bz[c] * rs) as f32 * s;
        }
    } else {
        let sc = &scale[j..j + nr];
        for c in 0..nr {
            dst[c] = (acc[c] + ct[c] - bz[c] * rs) as f32 * sc[c];
        }
    }
    if let Some(bias) = bias {
        for (d, b) in dst.iter_mut().zip(&bias[j..j + nr]) {
            *d += b;
        }
    }
}

/// Computes one 6x16 tile of raw dot products into `acc` (row stride 16).
///
/// # Safety
/// `a` holds `groups * MR` words and `b` holds `groups * g * NR` bytes for
/// the layout's group size `g`.
unsafe fn run_kernel(isa: Isa, layout: Layout, groups: usize, a: *const u32, b: *const i8, acc: &mut [i32; MR * NR]) {
    match (isa, layout) {
        #[cfg(target_arch = "x86_64")]
        (Isa::AvxVnni, Layout::Quad) => {
            // SAFETY: VNNI was detected when the weights were packed; sizes
            // guaranteed by the caller.
            unsafe { x86::kernel_vnni(groups, a, b, acc) }
        }
        #[cfg(target_arch = "x86_64")]
        (Isa::Avx2, Layout::Pair) => {
            // SAFETY: AVX2 was detected when the weights were packed.
            unsafe { x86::kernel_madd(groups, a, b, acc) }
        }
        // SAFETY: sizes guaranteed by the caller.
        (_, Layout::Quad) => unsafe { kernel_scalar_quad(groups, a, b, acc) },
        // SAFETY: sizes guaranteed by the caller.
        (_, Layout::Pair) => unsafe { kernel_scalar_pair(groups, a, b, acc) },
    }
}

/// Portable kernel for the quad layout.
///
/// # Safety
/// See [`run_kernel`].
unsafe fn kernel_scalar_quad(groups: usize, a: *const u32, b: *const i8, acc: &mut [i32; MR * NR]) {
    // SAFETY: sizes guaranteed by the caller.
    let (a, b) = unsafe { (std::slice::from_raw_parts(a, groups * MR), std::slice::from_raw_parts(b, groups * 4 * NR)) };
    acc.fill(0);
    for q in 0..groups {
        let bq = &b[q * 4 * NR..(q + 1) * 4 * NR];
        for i in 0..MR {
            let w = a[q * MR + i].to_le_bytes();
            for j in 0..NR {
                let bj = &bq[j * 4..j * 4 + 4];
                let mut s = 0i32;
                for t in 0..4 {
                    s += i32::from(w[t]) * i32::from(bj[t]);
                }
                acc[i * NR + j] += s;
            }
        }
    }
}

/// Portable kernel for the pair layout (used only if the ISA cap changes
/// between packing and running).
///
/// # Safety
/// See [`run_kernel`].
unsafe fn kernel_scalar_pair(groups: usize, a: *const u32, b: *const i8, acc: &mut [i32; MR * NR]) {
    // SAFETY: sizes guaranteed by the caller.
    let (a, b) = unsafe { (std::slice::from_raw_parts(a, groups * MR), std::slice::from_raw_parts(b, groups * 2 * NR)) };
    acc.fill(0);
    for q in 0..groups {
        let bq = &b[q * 2 * NR..(q + 1) * 2 * NR];
        for i in 0..MR {
            let w = a[q * MR + i];
            let (a0, a1) = ((w & 0xffff) as i32, (w >> 16) as i32);
            for j in 0..NR {
                acc[i * NR + j] += a0 * i32::from(bq[j * 2]) + a1 * i32::from(bq[j * 2 + 1]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{MR, NR};
    use std::arch::asm;
    use std::arch::x86_64::*;

    /// `acc += Σ_4 u8(a) * s8(b)` per 32-bit lane (AVX-VNNI `vpdpbusd`).
    ///
    /// # Safety
    /// Requires AVX-VNNI.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dpbusd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        let mut acc = acc;
        // SAFETY: the caller guarantees AVX-VNNI; the instruction only reads
        // and writes the given registers.
        unsafe {
            asm!(
                "{{vex}} vpdpbusd {acc}, {a}, {b}",
                acc = inout(ymm_reg) acc,
                a = in(ymm_reg) a,
                b = in(ymm_reg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    /// Vectorised f32 epilogue for one 16-column row of a tile:
    /// `post(((acc + colterm - bzp * rowsum) as f32) * scale + bias)`.
    ///
    /// # Safety
    /// Requires AVX2+FMA. `acc`, `ct`, `bz`, `dst` (and `bias`) have 16
    /// elements; `scale` has 1 or 16.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn finish_f32(acc: &[i32], ct: &[i32], bz: &[i32], rs: i32, scale: &[f32], bias: Option<&[f32]>, post: &[super::EOp], dst: &mut [f32]) {
        let rsv = _mm256_set1_epi32(rs);
        for h in [0usize, 8] {
            // SAFETY: all slices have at least 16 elements (caller contract).
            unsafe {
                let a = _mm256_loadu_si256(acc.as_ptr().add(h).cast());
                let c = _mm256_loadu_si256(ct.as_ptr().add(h).cast());
                let z = _mm256_loadu_si256(bz.as_ptr().add(h).cast());
                let y = _mm256_sub_epi32(_mm256_add_epi32(a, c), _mm256_mullo_epi32(z, rsv));
                let s = if scale.len() == 1 { _mm256_set1_ps(scale[0]) } else { _mm256_loadu_ps(scale.as_ptr().add(h)) };
                let mut v = _mm256_mul_ps(_mm256_cvtepi32_ps(y), s);
                if let Some(b) = bias {
                    v = _mm256_add_ps(v, _mm256_loadu_ps(b.as_ptr().add(h)));
                }
                v = crate::kernels::math::avx2::ops8(v, post);
                _mm256_storeu_ps(dst.as_mut_ptr().add(h), v);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn store(acc: &mut [i32; MR * NR], rows: [(__m256i, __m256i); MR]) {
        for (i, (lo, hi)) in rows.into_iter().enumerate() {
            // SAFETY: row i of the 6x16 buffer has 16 lanes.
            unsafe {
                _mm256_storeu_si256(acc.as_mut_ptr().add(i * NR).cast(), lo);
                _mm256_storeu_si256(acc.as_mut_ptr().add(i * NR + 8).cast(), hi);
            }
        }
    }

    /// VNNI 6x16 kernel over the quad layout.
    ///
    /// # Safety
    /// Requires AVX2 and AVX-VNNI; sizes as in `run_kernel`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn kernel_vnni(groups: usize, a: *const u32, b: *const i8, acc: &mut [i32; MR * NR]) {
        // SAFETY (whole body): pointer ranges guaranteed by the caller; VNNI
        // presence was checked at runtime before packing.
        unsafe {
            let z = _mm256_setzero_si256();
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = (z, z, z, z, z, z);
            let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51) = (z, z, z, z, z, z);
            let mut ap = a;
            let mut bp = b;
            for _ in 0..groups {
                let b0 = _mm256_loadu_si256(bp.cast());
                let b1 = _mm256_loadu_si256(bp.add(32).cast());
                let a0 = _mm256_set1_epi32(*ap as i32);
                c00 = dpbusd(c00, a0, b0);
                c01 = dpbusd(c01, a0, b1);
                let a1 = _mm256_set1_epi32(*ap.add(1) as i32);
                c10 = dpbusd(c10, a1, b0);
                c11 = dpbusd(c11, a1, b1);
                let a2 = _mm256_set1_epi32(*ap.add(2) as i32);
                c20 = dpbusd(c20, a2, b0);
                c21 = dpbusd(c21, a2, b1);
                let a3 = _mm256_set1_epi32(*ap.add(3) as i32);
                c30 = dpbusd(c30, a3, b0);
                c31 = dpbusd(c31, a3, b1);
                let a4 = _mm256_set1_epi32(*ap.add(4) as i32);
                c40 = dpbusd(c40, a4, b0);
                c41 = dpbusd(c41, a4, b1);
                let a5 = _mm256_set1_epi32(*ap.add(5) as i32);
                c50 = dpbusd(c50, a5, b0);
                c51 = dpbusd(c51, a5, b1);
                ap = ap.add(MR);
                bp = bp.add(4 * NR);
            }
            store(acc, [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51)]);
        }
    }

    /// AVX2 6x16 kernel over the pair layout (i16 widening + `vpmaddwd`).
    ///
    /// # Safety
    /// Requires AVX2; sizes as in `run_kernel`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn kernel_madd(groups: usize, a: *const u32, b: *const i8, acc: &mut [i32; MR * NR]) {
        // SAFETY (whole body): pointer ranges guaranteed by the caller.
        unsafe {
            let z = _mm256_setzero_si256();
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = (z, z, z, z, z, z);
            let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51) = (z, z, z, z, z, z);
            let mut ap = a;
            let mut bp = b;
            for _ in 0..groups {
                let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.cast()));
                let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(16).cast()));
                let a0 = _mm256_set1_epi32(*ap as i32);
                c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(a0, b0));
                c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(a0, b1));
                let a1 = _mm256_set1_epi32(*ap.add(1) as i32);
                c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(a1, b0));
                c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(a1, b1));
                let a2 = _mm256_set1_epi32(*ap.add(2) as i32);
                c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(a2, b0));
                c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(a2, b1));
                let a3 = _mm256_set1_epi32(*ap.add(3) as i32);
                c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(a3, b0));
                c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(a3, b1));
                let a4 = _mm256_set1_epi32(*ap.add(4) as i32);
                c40 = _mm256_add_epi32(c40, _mm256_madd_epi16(a4, b0));
                c41 = _mm256_add_epi32(c41, _mm256_madd_epi16(a4, b1));
                let a5 = _mm256_set1_epi32(*ap.add(5) as i32);
                c50 = _mm256_add_epi32(c50, _mm256_madd_epi16(a5, b0));
                c51 = _mm256_add_epi32(c51, _mm256_madd_epi16(a5, b1));
                ap = ap.add(MR);
                bp = bp.add(2 * NR);
            }
            store(acc, [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::par::with_pool;

    fn rnd_bytes(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as u8
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn naive(m: usize, n: usize, k: usize, a: &[u8], azp: i32, b: &[u8], b_u8: bool, bzp: &[i32]) -> Vec<i32> {
        let mut y = vec![0i32; m * n];
        for i in 0..m {
            for j in 0..n {
                let z = bzp[if bzp.len() == 1 { 0 } else { j }];
                let mut s = 0i32;
                for p in 0..k {
                    let bv = if b_u8 { i32::from(b[p * n + j]) } else { i32::from(b[p * n + j] as i8) };
                    s += (i32::from(a[i * k + p]) - azp) * (bv - z);
                }
                y[i * n + j] = s;
            }
        }
        y
    }

    fn check_all_layouts(m: usize, n: usize, k: usize, b_u8: bool, threads: usize) {
        let a = rnd_bytes(m * k, m as u32 + 3);
        // Include the extremes so saturation bugs would show.
        let mut b = rnd_bytes(k * n, n as u32 + 11);
        if !b.is_empty() {
            b[0] = 0;
            let l = b.len() - 1;
            b[l] = 255;
        }
        let azp = 131;
        let bzp: Vec<i32> = if b_u8 { vec![255] } else { (0..n as i32).map(|j| (j % 7) - 3).collect() };
        let want = naive(m, n, k, &a, azp, &b, b_u8, &bzp);
        with_pool(threads, |par| {
            let pb = PackedBi::new(&b, k, n, b_u8, &bzp, par);
            let mut y = vec![0i32; m * n];
            igemm(par, m, &a, azp, &pb, IOut::I32(&mut y));
            assert_eq!(y, want, "m{m} n{n} k{k} u8={b_u8} isa={:?}", pb.isa);
            let scale = [0.5f32];
            let bias: Vec<f32> = (0..n).map(|j| j as f32).collect();
            let mut f = vec![0f32; m * n];
            igemm(par, m, &a, azp, &pb, IOut::F32 { out: &mut f, scale: &scale, bias: Some(&bias), post: &[] });
            for i in 0..m * n {
                assert_eq!(f[i], want[i] as f32 * 0.5 + bias[i % n]);
            }
        });
        // Exercise every kernel this machine supports on the same data.
        for (isa, layout) in [(Isa::Scalar, Layout::Quad), (Isa::Scalar, Layout::Pair), (Isa::Avx2, Layout::Pair), (Isa::AvxVnni, Layout::Quad)] {
            if !crate::kernels::available_isas().contains(&isa) {
                continue;
            }
            let mut pb = PackedBi::new(&b, k, n, b_u8, &bzp, &Par::serial());
            if pb.layout != layout {
                // Repack in the requested layout.
                let g = layout.group();
                let panels = n.div_ceil(NR);
                let mut data = vec![0i8; panels * pb.kp * NR];
                for kk in 0..k {
                    for j in 0..n {
                        let raw = b[kk * n + j];
                        let v = if b_u8 { (raw ^ 0x80) as i8 } else { raw as i8 };
                        data[(j / NR) * pb.kp * NR + (kk / g) * NR * g + (j % NR) * g + kk % g] = v;
                    }
                }
                pb.data = data;
                pb.layout = layout;
            }
            pb.isa = isa;
            let mut y = vec![0i32; m * n];
            igemm(&Par::serial(), m, &a, azp, &pb, IOut::I32(&mut y));
            assert_eq!(y, want, "kernel {isa:?}/{layout:?} m{m} n{n} k{k}");
        }
    }

    #[test]
    fn igemm_matches_naive() {
        for &(m, n, k) in &[(1, 1, 1), (3, 5, 7), (6, 16, 4), (7, 17, 9), (13, 40, 384), (64, 64, 1536), (2, 300, 33)] {
            for b_u8 in [true, false] {
                for threads in [1, 3] {
                    check_all_layouts(m, n, k, b_u8, threads);
                }
            }
        }
    }
}
