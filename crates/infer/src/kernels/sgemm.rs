//! Single-precision GEMM: `C = A · B` (optionally `C += A · B`) followed by
//! a fused epilogue (bias + activation).
//!
//! Classic BLIS structure: operands are packed into micro-panels (`MR` rows
//! of A, `NR` columns of B, k-major) and a `MR x NR` register-blocked
//! microkernel streams them. Weights are packed once at model load
//! ([`PackedA`]/[`PackedB`]); other operands are packed per call. The
//! multi-threaded path packs both operands up front and then splits C into
//! 2-D tiles that the pool processes dynamically; each tile walks K in
//! `KC` blocks so the B micro-panel stays in L1 and the A block in L2. The
//! epilogue runs on each finished tile while it is still in cache.
//!
//! Kernels: AVX2+FMA 6x16 (12 accumulators), and a portable 6x16 kernel the
//! compiler vectorises for other targets.

use super::math::{EOp, apply_ops};
#[cfg(target_arch = "x86_64")]
use super::{Isa, isa};
use crate::par::{Par, SyncPtr};

/// Microkernel rows.
pub(crate) const MR: usize = 6;
/// Microkernel columns.
pub(crate) const NR: usize = 16;
/// K block.
const KC: usize = 256;

/// A strided matrix view: element `(i, j)` is `data[i * rs + j * cs]`.
#[derive(Clone, Copy)]
pub(crate) struct MatRef<'a> {
    pub data: &'a [f32],
    pub rs: usize,
    pub cs: usize,
}

impl<'a> MatRef<'a> {
    pub fn row_major(data: &'a [f32], cols: usize) -> Self {
        Self { data, rs: cols, cs: 1 }
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.rs + j * self.cs]
    }
}

/// `A` (M x K) packed into MR-row panels, each stored as `[K][MR]`.
pub(crate) struct PackedA {
    pub m: usize,
    pub k: usize,
    data: Vec<f32>,
}

/// `B` (K x N) packed into NR-column panels, each stored as `[K][NR]`.
pub(crate) struct PackedB {
    pub k: usize,
    pub n: usize,
    data: Vec<f32>,
}

fn pack_a_panel(a: &MatRef<'_>, i0: usize, mr: usize, k0: usize, kc: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= kc * MR);
    if mr < MR {
        out[..kc * MR].fill(0.0);
    }
    if a.cs == 1 {
        for i in 0..mr {
            let row = &a.data[(i0 + i) * a.rs + k0..][..kc];
            for (p, &v) in row.iter().enumerate() {
                out[p * MR + i] = v;
            }
        }
    } else {
        for p in 0..kc {
            for i in 0..mr {
                out[p * MR + i] = a.at(i0 + i, k0 + p);
            }
        }
    }
}

fn pack_b_panel(b: &MatRef<'_>, k0: usize, kc: usize, j0: usize, nr: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= kc * NR);
    if nr < NR {
        out[..kc * NR].fill(0.0);
    }
    if b.cs == 1 {
        for p in 0..kc {
            let src = &b.data[(k0 + p) * b.rs + j0..][..nr];
            out[p * NR..p * NR + nr].copy_from_slice(src);
        }
    } else {
        for j in 0..nr {
            for p in 0..kc {
                out[p * NR + j] = b.at(k0 + p, j0 + j);
            }
        }
    }
}

impl PackedA {
    pub fn new(a: MatRef<'_>, m: usize, k: usize, par: &Par<'_>) -> Self {
        let panels = m.div_ceil(MR);
        let mut data = vec![0f32; panels * k * MR];
        let ptr = SyncPtr::new(&mut data);
        par.for_ranges(panels, 8, &|r| {
            for ip in r {
                // SAFETY: each panel index owns a disjoint `k * MR` range.
                let out = unsafe { ptr.slice(ip * k * MR, k * MR) };
                pack_a_panel(&a, ip * MR, MR.min(m - ip * MR), 0, k, out);
            }
        });
        Self { m, k, data }
    }

    #[inline]
    fn panel(&self, ip: usize, k0: usize) -> *const f32 {
        self.data[ip * self.k * MR + k0 * MR..].as_ptr()
    }
}

impl PackedB {
    pub fn new(b: MatRef<'_>, k: usize, n: usize, par: &Par<'_>) -> Self {
        let panels = n.div_ceil(NR);
        let mut data = vec![0f32; panels * k * NR];
        let ptr = SyncPtr::new(&mut data);
        par.for_ranges(panels, 4, &|r| {
            for jp in r {
                // SAFETY: each panel index owns a disjoint `k * NR` range.
                let out = unsafe { ptr.slice(jp * k * NR, k * NR) };
                pack_b_panel(&b, 0, k, jp * NR, NR.min(n - jp * NR), out);
            }
        });
        Self { k, n, data }
    }

    #[inline]
    fn panel(&self, jp: usize, k0: usize) -> *const f32 {
        self.data[jp * self.k * NR + k0 * NR..].as_ptr()
    }

}

/// The A operand of [`sgemm`].
#[derive(Clone, Copy)]
pub(crate) enum AOp<'a> {
    Mat(MatRef<'a>),
    Packed(&'a PackedA),
}

/// The B operand of [`sgemm`].
#[derive(Clone, Copy)]
pub(crate) enum BOp<'a> {
    Mat(MatRef<'a>),
    Packed(&'a PackedB),
}

/// Bias added by the epilogue.
#[derive(Clone, Copy)]
pub(crate) enum Bias<'a> {
    None,
    /// One value per row of C (e.g. conv output channels).
    Row(&'a [f32]),
    /// One value per column of C (e.g. MatMul + Add).
    Col(&'a [f32]),
}

/// Work done on each output element after accumulation:
/// `c = act(c + bias)`.
#[derive(Clone, Copy)]
pub(crate) struct Epilogue<'a> {
    pub bias: Bias<'a>,
    /// Element-wise program applied after the bias.
    pub post: &'a [EOp],
}

impl Epilogue<'_> {
    pub const NONE: Epilogue<'static> = Epilogue { bias: Bias::None, post: &[] };

    fn is_none(&self) -> bool {
        matches!(self.bias, Bias::None) && self.post.is_empty()
    }

    /// Applies the epilogue to rows `r0..r1`, columns `c0..c1` of C.
    ///
    /// # Safety
    /// `c` must point to a matrix with row stride `ldc` covering the block,
    /// and no other thread may access the block concurrently.
    unsafe fn apply(&self, c: *mut f32, ldc: usize, r0: usize, r1: usize, c0: usize, c1: usize) {
        if self.is_none() {
            return;
        }
        for r in r0..r1 {
            // SAFETY: guaranteed by the caller.
            let row = unsafe { std::slice::from_raw_parts_mut(c.add(r * ldc + c0), c1 - c0) };
            match self.bias {
                Bias::None => {}
                Bias::Row(b) => {
                    let v = b[r];
                    row.iter_mut().for_each(|x| *x += v);
                }
                Bias::Col(b) => {
                    row.iter_mut().zip(&b[c0..c1]).for_each(|(x, v)| *x += v);
                }
            }
            apply_ops(row, self.post);
        }
    }
}

type Kernel = unsafe fn(usize, *const f32, *const f32, *mut f32, usize, bool);

fn kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 {
        return avx2::kernel_6x16;
    }
    kernel_scalar
}

/// Portable 6x16 microkernel.
///
/// # Safety
/// `a` holds `kc * MR` and `b` holds `kc * NR` floats; `c` covers a 6x16
/// block with row stride `ldc`.
unsafe fn kernel_scalar(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    let mut t = [[0f32; NR]; MR];
    // SAFETY: sizes guaranteed by the caller.
    let (a, b) = unsafe { (std::slice::from_raw_parts(a, kc * MR), std::slice::from_raw_parts(b, kc * NR)) };
    for p in 0..kc {
        let bp: &[f32; NR] = b[p * NR..p * NR + NR].try_into().expect("NR");
        for (i, row) in t.iter_mut().enumerate() {
            let av = a[p * MR + i];
            for (c, &bv) in row.iter_mut().zip(bp) {
                *c = av.mul_add(bv, *c);
            }
        }
    }
    for (i, row) in t.iter().enumerate() {
        // SAFETY: the 6x16 block is inside C (caller contract).
        let dst = unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), NR) };
        if acc {
            dst.iter_mut().zip(row).for_each(|(d, v)| *d += v);
        } else {
            dst.copy_from_slice(row);
        }
    }
}

/// Runs the microkernel for a possibly partial `mr x nr` block.
///
/// # Safety
/// As for the kernel, with `c` covering `mr x nr`.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn tile(
    kern: Kernel,
    kc: usize,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
    mr: usize,
    nr: usize,
    acc: bool,
) {
    if mr == MR && nr == NR {
        // SAFETY: full block inside C.
        unsafe { kern(kc, a, b, c, ldc, acc) };
        return;
    }
    let mut t = [0f32; MR * NR];
    // SAFETY: `t` is a full 6x16 block with stride NR.
    unsafe { kern(kc, a, b, t.as_mut_ptr(), NR, false) };
    for i in 0..mr {
        // SAFETY: rows `< mr` and columns `< nr` are inside C.
        let dst = unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), nr) };
        let src = &t[i * NR..i * NR + nr];
        if acc {
            dst.iter_mut().zip(src).for_each(|(d, v)| *d += v);
        } else {
            dst.copy_from_slice(src);
        }
    }
}

/// `C[m x n] (+)= A[m x k] · B[k x n]`, then the epilogue. `C` is row-major
/// with row stride `ldc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sgemm(
    par: &Par<'_>,
    m: usize,
    n: usize,
    k: usize,
    a: AOp<'_>,
    b: BOp<'_>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    epi: &Epilogue<'_>,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(c.len() >= (m - 1) * ldc + n, "C too small");
    if let AOp::Packed(p) = a {
        assert!(p.m == m && p.k == k);
    }
    if let BOp::Packed(p) = b {
        assert!(p.k == k && p.n == n);
    }
    if k == 0 {
        for r in 0..m {
            if !accumulate {
                c[r * ldc..r * ldc + n].fill(0.0);
            }
        }
        // SAFETY: C covers the m x n block (asserted above) and is borrowed mutably.
        unsafe { epi.apply(c.as_mut_ptr(), ldc, 0, m, 0, n) };
        return;
    }
    let flops = 2 * m * n * k;
    if par.threads() <= 1 || flops < (1 << 21) {
        gemm_serial(m, n, k, a, b, c, ldc, accumulate, epi);
    } else {
        gemm_parallel(par, m, n, k, a, b, c, ldc, accumulate, epi);
    }
}

/// Serial `C[m x n] = A · B` where row `p` of B starts at
/// `base + offs[p]` and its columns are contiguous: B is read in place,
/// without packing. Convolutions use it with B rows that are shifted
/// windows of the (padded) input planes.
///
/// # Safety
/// For every `p < k` and `q < n`, `base + offs[p] + q` must be readable;
/// `c` must cover an `m x n` block with row stride `ldc` that no other
/// thread accesses concurrently.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_offset_rows(m: usize, n: usize, k: usize, pa: &PackedA, base: *const f32, offs: &[usize], c: *mut f32, ldc: usize, epi: &Epilogue<'_>) {
    assert!(pa.m == m && pa.k == k && offs.len() >= k);
    let kern = offset_kernel();
    let full = n / NR * NR;
    let mut edge = [0f32; KC * NR];
    let mut pc = 0;
    while pc < k.max(1) {
        let kc = KC.min(k - pc);
        let o = &offs[pc..pc + kc];
        let mut j = 0;
        while j < full {
            for ip in 0..m.div_ceil(MR) {
                let mr = MR.min(m - ip * MR);
                // SAFETY: columns j..j+NR < n are readable for every row
                // (caller contract); the C block is the caller's.
                unsafe {
                    let cp = c.add(ip * MR * ldc + j);
                    if mr == MR {
                        kern(kc, pa.panel(ip, pc), base.add(j), o.as_ptr(), cp, ldc, pc > 0);
                    } else {
                        let mut t = [0f32; MR * NR];
                        kern(kc, pa.panel(ip, pc), base.add(j), o.as_ptr(), t.as_mut_ptr(), NR, false);
                        for r in 0..mr {
                            let dst = std::slice::from_raw_parts_mut(cp.add(r * ldc), NR);
                            let src = &t[r * NR..(r + 1) * NR];
                            if pc > 0 {
                                dst.iter_mut().zip(src).for_each(|(d, v)| *d += v);
                            } else {
                                dst.copy_from_slice(src);
                            }
                        }
                    }
                }
            }
            j += NR;
        }
        if full < n {
            // Last partial panel: gather it so nothing past column n is read.
            let nr = n - full;
            for (p, &off) in o.iter().enumerate() {
                let dst = &mut edge[p * NR..(p + 1) * NR];
                // SAFETY: columns full..n are readable (caller contract).
                let src = unsafe { std::slice::from_raw_parts(base.add(off + full), nr) };
                dst[..nr].copy_from_slice(src);
                dst[nr..].fill(0.0);
            }
            let kern = kernel();
            for ip in 0..m.div_ceil(MR) {
                // SAFETY: `edge` holds kc packed rows; C block as above.
                unsafe { tile(kern, kc, pa.panel(ip, pc), edge.as_ptr(), c.add(ip * MR * ldc + full), ldc, MR.min(m - ip * MR), nr, pc > 0) };
            }
        }
        if k == 0 {
            break;
        }
        pc += kc;
    }
    // SAFETY: as above.
    unsafe { epi.apply(c, ldc, 0, m, 0, n) };
}

type OffsetKernel = unsafe fn(usize, *const f32, *const f32, *const usize, *mut f32, usize, bool);

fn offset_kernel() -> OffsetKernel {
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 {
        return avx2::kernel_6x16_offsets;
    }
    kernel_scalar_offsets
}

/// Portable 6x16 microkernel reading B rows at `b + offs[p]`.
///
/// # Safety
/// `a` holds `kc * MR` floats; `b + offs[p] .. + NR` is readable for
/// `p < kc`; `c` covers a 6x16 block with row stride `ldc`.
unsafe fn kernel_scalar_offsets(kc: usize, a: *const f32, b: *const f32, offs: *const usize, c: *mut f32, ldc: usize, acc: bool) {
    let mut t = [[0f32; NR]; MR];
    for p in 0..kc {
        // SAFETY: caller contract.
        let (bp, ap) = unsafe { (std::slice::from_raw_parts(b.add(*offs.add(p)), NR), std::slice::from_raw_parts(a.add(p * MR), MR)) };
        for (row, &av) in t.iter_mut().zip(ap) {
            for (cv, &bv) in row.iter_mut().zip(bp) {
                *cv = av.mul_add(bv, *cv);
            }
        }
    }
    for (i, row) in t.iter().enumerate() {
        // SAFETY: the 6x16 block is inside C (caller contract).
        let dst = unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), NR) };
        if acc {
            dst.iter_mut().zip(row).for_each(|(d, v)| *d += v);
        } else {
            dst.copy_from_slice(row);
        }
    }
}

/// Serial BLIS loop nest packing blocks on the fly.
#[allow(clippy::too_many_arguments)]
fn gemm_serial(
    m: usize,
    n: usize,
    k: usize,
    a: AOp<'_>,
    b: BOp<'_>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    epi: &Epilogue<'_>,
) {
    const MC: usize = 96;
    const NC: usize = 1024;
    let kern = kernel();
    let mut abuf = Vec::new();
    let mut bbuf = Vec::new();
    let cp = c.as_mut_ptr();
    let mut jc = 0;
    while jc < n {
        let nc = NC.min(n - jc);
        let npan = nc.div_ceil(NR);
        let mut pc = 0;
        while pc < k {
            let kc = KC.min(k - pc);
            let last_k = pc + kc == k;
            if let BOp::Mat(bm) = b {
                bbuf.resize(npan * kc * NR, 0.0);
                for jp in 0..npan {
                    let j0 = jc + jp * NR;
                    pack_b_panel(&bm, pc, kc, j0, NR.min(n - j0), &mut bbuf[jp * kc * NR..]);
                }
            }
            let mut ic = 0;
            while ic < m {
                let mc = MC.min(m - ic);
                let mpan = mc.div_ceil(MR);
                if let AOp::Mat(am) = a {
                    abuf.resize(mpan * kc * MR, 0.0);
                    for ip in 0..mpan {
                        let i0 = ic + ip * MR;
                        pack_a_panel(&am, i0, MR.min(m - i0), pc, kc, &mut abuf[ip * kc * MR..]);
                    }
                }
                for jp in 0..npan {
                    let j0 = jc + jp * NR;
                    let bptr = match b {
                        BOp::Packed(p) => p.panel(j0 / NR, pc),
                        BOp::Mat(_) => bbuf[jp * kc * NR..].as_ptr(),
                    };
                    for ip in 0..mpan {
                        let i0 = ic + ip * MR;
                        let aptr = match a {
                            AOp::Packed(p) => p.panel(i0 / MR, pc),
                            AOp::Mat(_) => abuf[ip * kc * MR..].as_ptr(),
                        };
                        // SAFETY: panels hold `kc` k-steps; the block (i0, j0)
                        // of size min(MR, m - i0) x min(NR, n - j0) is in C.
                        unsafe {
                            tile(
                                kern,
                                kc,
                                aptr,
                                bptr,
                                cp.add(i0 * ldc + j0),
                                ldc,
                                MR.min(m - i0),
                                NR.min(n - j0),
                                accumulate || pc > 0,
                            )
                        };
                    }
                }
                if last_k {
                    // SAFETY: block inside C, exclusively borrowed.
                    unsafe { epi.apply(cp, ldc, ic, ic + mc, jc, jc + nc) };
                }
                ic += mc;
            }
            pc += kc;
        }
        jc += nc;
    }
}

/// Parallel path: pack everything, then process 2-D tiles of C.
#[allow(clippy::too_many_arguments)]
fn gemm_parallel(
    par: &Par<'_>,
    m: usize,
    n: usize,
    k: usize,
    a: AOp<'_>,
    b: BOp<'_>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    epi: &Epilogue<'_>,
) {
    let pa_own;
    let pa = match a {
        AOp::Packed(p) => p,
        AOp::Mat(am) => {
            pa_own = PackedA::new(am, m, k, par);
            &pa_own
        }
    };
    let pb_own;
    let pb = match b {
        BOp::Packed(p) => p,
        BOp::Mat(bm) => {
            pb_own = PackedB::new(bm, k, n, par);
            &pb_own
        }
    };
    let threads = par.threads();
    // Tile sizes: start cache-friendly, shrink until there are enough tiles.
    let mut mc = (96usize).min(m.div_ceil(MR) * MR);
    let mut nc = (256usize).min(n.div_ceil(NR) * NR);
    loop {
        let tiles = m.div_ceil(mc) * n.div_ceil(nc);
        if tiles >= threads * 3 {
            break;
        }
        if nc >= mc * 2 && nc > NR {
            nc = (nc / 2).div_ceil(NR) * NR;
        } else if mc > MR {
            mc = (mc / 2).div_ceil(MR) * MR;
        } else if nc > NR {
            nc = (nc / 2).div_ceil(NR) * NR;
        } else {
            break;
        }
    }
    let tm = m.div_ceil(mc);
    let tn = n.div_ceil(nc);
    let kern = kernel();
    let cp = SyncPtr(c.as_mut_ptr());
    par.run(tm * tn, &|t| {
        let (ti, tj) = (t / tn, t % tn);
        let (i0, i1) = (ti * mc, ((ti + 1) * mc).min(m));
        let (j0, j1) = (tj * nc, ((tj + 1) * nc).min(n));
        let mut pc = 0;
        while pc < k {
            let kc = KC.min(k - pc);
            let mut j = j0;
            while j < j1 {
                let bptr = pb.panel(j / NR, pc);
                let mut i = i0;
                while i < i1 {
                    // SAFETY: tiles are disjoint blocks of C, so this task
                    // has exclusive access to rows i0..i1, columns j0..j1.
                    unsafe {
                        tile(
                            kern,
                            kc,
                            pa.panel(i / MR, pc),
                            bptr,
                            cp.get().add(i * ldc + j),
                            ldc,
                            MR.min(i1 - i),
                            NR.min(j1 - j),
                            accumulate || pc > 0,
                        )
                    };
                    i += MR;
                }
                j += NR;
            }
            pc += kc;
        }
        // SAFETY: exclusive tile, see above.
        unsafe { epi.apply(cp.get(), ldc, i0, i1, j0, j1) };
    });
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{MR, NR};
    use std::arch::x86_64::*;

    /// AVX2+FMA 6x16 microkernel reading row `p` of B at `b + offs[p]`.
    ///
    /// # Safety
    /// Requires AVX2 and FMA. `a` holds `kc * 6` floats, `b + offs[p] ..
    /// + 16` is readable for `p < kc`, and `c` covers a 6x16 block with row
    /// stride `ldc`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kernel_6x16_offsets(kc: usize, a: *const f32, b: *const f32, offs: *const usize, c: *mut f32, ldc: usize, acc: bool) {
        // SAFETY (whole body): pointer ranges guaranteed by the caller.
        unsafe {
            let z = _mm256_setzero_ps();
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = (z, z, z, z, z, z);
            let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51) = (z, z, z, z, z, z);
            let mut ap = a;
            for p in 0..kc {
                let bp = b.add(*offs.add(p));
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                let a0 = _mm256_broadcast_ss(&*ap);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                let a1 = _mm256_broadcast_ss(&*ap.add(1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                let a2 = _mm256_broadcast_ss(&*ap.add(2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                let a3 = _mm256_broadcast_ss(&*ap.add(3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
                let a4 = _mm256_broadcast_ss(&*ap.add(4));
                c40 = _mm256_fmadd_ps(a4, b0, c40);
                c41 = _mm256_fmadd_ps(a4, b1, c41);
                let a5 = _mm256_broadcast_ss(&*ap.add(5));
                c50 = _mm256_fmadd_ps(a5, b0, c50);
                c51 = _mm256_fmadd_ps(a5, b1, c51);
                ap = ap.add(MR);
            }
            let rows = [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51)];
            for (i, (lo, hi)) in rows.into_iter().enumerate() {
                let dst = c.add(i * ldc);
                if acc {
                    _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), lo));
                    _mm256_storeu_ps(dst.add(8), _mm256_add_ps(_mm256_loadu_ps(dst.add(8)), hi));
                } else {
                    _mm256_storeu_ps(dst, lo);
                    _mm256_storeu_ps(dst.add(8), hi);
                }
            }
        }
    }

    /// AVX2+FMA 6x16 microkernel.
    ///
    /// # Safety
    /// Requires AVX2 and FMA. `a` holds `kc * 6` floats, `b` holds `kc * 16`
    /// floats and `c` covers a 6x16 block with row stride `ldc`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kernel_6x16(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
        // SAFETY (whole body): pointer ranges guaranteed by the caller.
        unsafe {
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            let mut c40 = _mm256_setzero_ps();
            let mut c41 = _mm256_setzero_ps();
            let mut c50 = _mm256_setzero_ps();
            let mut c51 = _mm256_setzero_ps();
            let mut ap = a;
            let mut bp = b;
            for _ in 0..kc {
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                let a0 = _mm256_broadcast_ss(&*ap);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                let a1 = _mm256_broadcast_ss(&*ap.add(1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                let a2 = _mm256_broadcast_ss(&*ap.add(2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                let a3 = _mm256_broadcast_ss(&*ap.add(3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
                let a4 = _mm256_broadcast_ss(&*ap.add(4));
                c40 = _mm256_fmadd_ps(a4, b0, c40);
                c41 = _mm256_fmadd_ps(a4, b1, c41);
                let a5 = _mm256_broadcast_ss(&*ap.add(5));
                c50 = _mm256_fmadd_ps(a5, b0, c50);
                c51 = _mm256_fmadd_ps(a5, b1, c51);
                ap = ap.add(MR);
                bp = bp.add(NR);
            }
            let rows = [(c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51)];
            for (i, (lo, hi)) in rows.into_iter().enumerate() {
                let dst = c.add(i * ldc);
                if acc {
                    _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), lo));
                    _mm256_storeu_ps(dst.add(8), _mm256_add_ps(_mm256_loadu_ps(dst.add(8)), hi));
                } else {
                    _mm256_storeu_ps(dst, lo);
                    _mm256_storeu_ps(dst.add(8), hi);
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kernels::math::Act;
    use crate::par::with_pool;

    pub fn naive(m: usize, n: usize, k: usize, a: &MatRef<'_>, b: &MatRef<'_>) -> Vec<f32> {
        let mut c = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0f64;
                for p in 0..k {
                    s += f64::from(a.at(i, p)) * f64::from(b.at(p, j));
                }
                c[i * n + j] = s as f32;
            }
        }
        c
    }

    fn rnd(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn check(m: usize, n: usize, k: usize, threads: usize, trans_a: bool, trans_b: bool, packed: bool) {
        let ad = rnd(m * k, 1 + m as u32);
        let bd = rnd(k * n, 7 + n as u32);
        let a = if trans_a { MatRef { data: &ad, rs: 1, cs: m } } else { MatRef::row_major(&ad, k) };
        let b = if trans_b { MatRef { data: &bd, rs: 1, cs: k } } else { MatRef::row_major(&bd, n) };
        let want = naive(m, n, k, &a, &b);
        let bias: Vec<f32> = (0..n).map(|j| j as f32 * 0.01).collect();
        with_pool(threads, |par| {
            let pa = PackedA::new(a, m, k, par);
            let pb = PackedB::new(b, k, n, par);
            let (ao, bo) = if packed { (AOp::Packed(&pa), BOp::Packed(&pb)) } else { (AOp::Mat(a), BOp::Mat(b)) };
            let ldc = n + 3;
            let mut c = vec![f32::NAN; m * ldc];
            let epi = Epilogue { bias: Bias::Col(&bias), post: &[crate::kernels::math::EOp::Act(Act::Relu)] };
            sgemm(par, m, n, k, ao, bo, &mut c, ldc, false, &epi);
            for i in 0..m {
                for j in 0..n {
                    let w = (want[i * n + j] + bias[j]).max(0.0);
                    let g = c[i * ldc + j];
                    assert!((g - w).abs() <= 1e-4 * (1.0 + w.abs()), "m{m} n{n} k{k} ({i},{j}): {g} vs {w}");
                }
            }
        });
    }

    #[test]
    fn sgemm_matches_naive() {
        for &(m, n, k) in &[(1, 1, 1), (5, 7, 3), (6, 16, 8), (13, 33, 300), (64, 48, 513), (100, 200, 64), (7, 1000, 20)] {
            for threads in [1, 3] {
                for (ta, tb, p) in [(false, false, false), (true, true, false), (false, false, true), (true, false, true)] {
                    check(m, n, k, threads, ta, tb, p);
                }
            }
        }
    }

    #[test]
    fn sgemm_k_zero_and_accumulate() {
        let a = [0f32; 0];
        let mut c = vec![1f32; 6];
        sgemm(
            &Par::serial(),
            2,
            3,
            0,
            AOp::Mat(MatRef::row_major(&a, 0)),
            BOp::Mat(MatRef::row_major(&a, 3)),
            &mut c,
            3,
            false,
            &Epilogue::NONE,
        );
        assert!(c.iter().all(|&v| v == 0.0));
        let a = [1f32, 2.0];
        let b = [3f32, 4.0];
        let mut c = vec![10f32];
        sgemm(
            &Par::serial(),
            1,
            1,
            2,
            AOp::Mat(MatRef::row_major(&a, 2)),
            BOp::Mat(MatRef::row_major(&b, 1)),
            &mut c,
            1,
            true,
            &Epilogue::NONE,
        );
        assert_eq!(c[0], 21.0);
    }

    #[test]
    fn scalar_kernel_matches() {
        let kc = 37;
        let a = rnd(kc * MR, 3);
        let b = rnd(kc * NR, 4);
        let mut c1 = vec![0f32; MR * NR];
        // SAFETY: buffers sized for the kernel contract.
        unsafe { kernel_scalar(kc, a.as_ptr(), b.as_ptr(), c1.as_mut_ptr(), NR, false) };
        #[cfg(target_arch = "x86_64")]
        if isa() >= Isa::Avx2 {
            let mut c2 = vec![0f32; MR * NR];
            // SAFETY: AVX2 detected; buffers sized for the kernel contract.
            unsafe { avx2::kernel_6x16(kc, a.as_ptr(), b.as_ptr(), c2.as_mut_ptr(), NR, false) };
            for (x, y) in c1.iter().zip(&c2) {
                assert!((x - y).abs() < 1e-4);
            }
        }
    }
}
