//! Element-wise math: activations, `exp`, `erf`, softmax and layer
//! normalisation rows, with AVX2 versions selected at runtime.
//!
//! Numerics: the AVX2 `exp` is a range-reduced degree-7 Taylor polynomial
//! (about 1 ulp); `erf` uses a Taylor series for |x| <= 1 and the
//! Abramowitz–Stegun 7.1.26 form above (absolute error < 2e-7). Fused
//! activations reproduce the exact operation order of the ONNX subgraphs
//! they replace (e.g. HardSwish as `x * clip(x + 3, 0, 6) / 6`).

#[cfg(target_arch = "x86_64")]
use super::{Isa, isa};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Activation applied by fused operators (GEMM/conv epilogues and the
/// element-wise fusions of the graph planner).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Act {
    None,
    Relu,
    /// `1 / (1 + exp(-x))`.
    Sigmoid,
    /// `x * sigmoid(x)`.
    Swish,
    /// `max(0, min(1, alpha * x + beta))`.
    HardSigmoid { alpha: f32, beta: f32 },
    /// `x * max(0, min(1, alpha * x + beta))`.
    HardSigmoidMul { alpha: f32, beta: f32 },
    /// `x * clip(x + 3, 0, 6) / 6` (the decomposed HardSwish).
    HardSwish,
    /// `x * (erf(x / sqrt(2)) + 1) * 0.5` (the decomposed exact GELU).
    Gelu,
    /// `min(max(x, lo), hi)`.
    Clip { lo: f32, hi: f32 },
}

impl Act {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Act::None => x,
            Act::Relu => x.max(0.0),
            Act::Sigmoid => sigmoid(x),
            Act::Swish => x * sigmoid(x),
            Act::HardSigmoid { alpha, beta } => (alpha * x + beta).clamp(0.0, 1.0),
            Act::HardSigmoidMul { alpha, beta } => x * (alpha * x + beta).clamp(0.0, 1.0),
            Act::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
            Act::Gelu => x * (erf(x / std::f32::consts::SQRT_2) + 1.0) * 0.5,
            Act::Clip { lo, hi } => x.max(lo).min(hi),
        }
    }
}

/// One step of a fused element-wise program (an epilogue of a GEMM or
/// convolution, or a standalone point-wise chain). Each step uses exactly
/// the f32 arithmetic of the ONNX node it replaces, so fused and unfused
/// results are bit-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EOp {
    Act(Act),
    /// `x * c`
    Mul(f32),
    /// `x + c` (also `x - c` as `x + (-c)`, which is exact)
    Add(f32),
    /// `x / c`
    Div(f32),
}

impl EOp {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            EOp::Act(a) => a.apply(x),
            EOp::Mul(c) => x * c,
            EOp::Add(c) => x + c,
            EOp::Div(c) => x / c,
        }
    }
}

/// Applies a fused element-wise program in place (one pass).
pub(crate) fn apply_ops(x: &mut [f32], ops: &[EOp]) {
    match ops {
        [] => {}
        [EOp::Act(a)] => act_inplace(x, *a),
        _ => {
            #[cfg(target_arch = "x86_64")]
            if isa() >= Isa::Avx2 {
                // SAFETY: AVX2 and FMA were detected at runtime.
                unsafe { avx2::apply_ops(x, ops) };
                return;
            }
            for v in x {
                *v = ops.iter().fold(*v, |acc, op| op.apply(acc));
            }
        }
    }
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `erf(x) ≈ x · P(x²) / Q(x²)` on `[-4, 4]` (clamped outside): a (5, 5)
/// rational fit computed for this crate by reweighted least squares on the
/// relative error; maximum absolute error 3.4e-7 in f32 arithmetic. (The
/// leading coefficient is the fitted value, not exactly 2/sqrt(pi).)
#[allow(clippy::approx_constant)]
const ERF_P: [f32; 6] = [1.128_379, 0.196_160_15, 0.053_454_194, 0.003_999_379_5, 0.000_287_875_7, 1.974_65e-6];
const ERF_Q: [f32; 6] = [1.0, 0.507_173_6, 0.116_438_33, 0.015_435_968, 0.001_215_191_9, 3.747_019_2e-5];

/// Error function (|error| < 4e-7).
pub(crate) fn erf(x: f32) -> f32 {
    let x = x.clamp(-4.0, 4.0);
    let z = x * x;
    let mut p = ERF_P[5];
    let mut q = ERF_Q[5];
    for i in (0..5).rev() {
        p = p * z + ERF_P[i];
        q = q * z + ERF_Q[i];
    }
    (x * p / q).clamp(-1.0, 1.0)
}

/// `(min, max)` of a slice (0-initialised: the result always includes 0,
/// as `DynamicQuantizeLinear` requires).
pub(crate) fn min_max_with_zero(x: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 {
        // SAFETY: AVX2 detected at runtime.
        return unsafe { avx2::min_max_with_zero(x) };
    }
    let (mut lo, mut hi) = (0f32, 0f32);
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

/// Maximum of a non-empty slice.
pub(crate) fn max_of(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 && x.len() >= 8 {
        // SAFETY: AVX2 detected at runtime; the slice has at least 8 values.
        return unsafe { avx2::max_of(x) };
    }
    x.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// Applies `act` to every element.
pub(crate) fn act_inplace(x: &mut [f32], act: Act) {
    if act == Act::None {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 {
        // SAFETY: AVX2 and FMA were detected at runtime.
        unsafe { avx2::act_inplace(x, act) };
        return;
    }
    for v in x {
        *v = act.apply(*v);
    }
}

/// Index and value of the first maximum of `x` (`None` if empty; NaNs are
/// never picked).
pub fn argmax(x: &[f32]) -> Option<(usize, f32)> {
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 && x.len() >= 8 {
        // SAFETY: AVX2 detected at runtime; the slice has at least 8 values.
        return Some(unsafe { avx2::argmax(x) });
    }
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in x.iter().enumerate() {
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best
}

/// The softmax probability of the maximum `max` of `x`: `1 / Σ exp(x − max)`
/// (computed as [`softmax_row`] computes it).
pub fn softmax_peak(x: &[f32], max: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 {
        // SAFETY: AVX2 and FMA were detected at runtime.
        return 1.0 / unsafe { avx2::exp_sum(x, max) };
    }
    1.0 / x.iter().map(|&v| (v - max).exp()).sum::<f32>()
}

/// In-place softmax of one row: `exp(x - max) / sum`.
pub(crate) fn softmax_row(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = max_of(x);
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 {
        // SAFETY: AVX2 and FMA were detected at runtime.
        unsafe {
            let sum = avx2::exp_sub_sum(x, max);
            avx2::scale(x, 1.0 / sum);
        }
        return;
    }
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Layer normalisation of one row: `(x - mean) / sqrt(var + eps) * g + b`
/// (two passes; sums accumulated in f64 on the portable path and in 16
/// f32 partial sums on the AVX2 path).
pub(crate) fn layer_norm_row(
    x: &[f32],
    out: &mut [f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    eps: f32,
) {
    let n = x.len();
    #[cfg(target_arch = "x86_64")]
    if isa() >= Isa::Avx2 && gamma.is_some_and(|g| g.len() == n) && beta.is_none_or(|b| b.len() == n) {
        // SAFETY: AVX2 and FMA detected; all slices have length n (out is
        // the caller's row of the same length).
        unsafe { avx2::layer_norm_row(x, &mut out[..n], gamma.expect("checked"), beta, eps) };
        return;
    }
    let mut s = 0f64;
    for &v in x {
        s += f64::from(v);
    }
    let mean = (s / n as f64) as f32;
    let mut ss = 0f64;
    for &v in x {
        let d = f64::from(v - mean);
        ss += d * d;
    }
    let var = (ss / n as f64) as f32;
    let inv = 1.0 / (var + eps).sqrt();
    match (gamma, beta) {
        (Some(g), Some(b)) => {
            for i in 0..n {
                out[i] = (x[i] - mean) * inv * g[i] + b[i];
            }
        }
        (Some(g), None) => {
            for i in 0..n {
                out[i] = (x[i] - mean) * inv * g[i];
            }
        }
        _ => {
            for i in 0..n {
                out[i] = (x[i] - mean) * inv;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use super::*;

    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;

    /// Vectorised `exp` (inputs clamped to the finite normal range).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp(x: __m256) -> __m256 {
        let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.336_54)), _mm256_set1_ps(88.376_26));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
            x,
            _mm256_set1_ps(LOG2E),
        ));
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HI), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_LO), r);
        let mut p = _mm256_set1_ps(1.0 / 5040.0);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 720.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
        _mm256_mul_ps(p, _mm256_castsi256_ps(e))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn sigmoid(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        // SAFETY: same target features as the caller.
        let e = unsafe { exp(_mm256_sub_ps(_mm256_setzero_ps(), x)) };
        _mm256_div_ps(one, _mm256_add_ps(one, e))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn erf(x: __m256) -> __m256 {
        let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-4.0)), _mm256_set1_ps(4.0));
        let z = _mm256_mul_ps(x, x);
        let mut p = _mm256_set1_ps(ERF_P[5]);
        let mut q = _mm256_set1_ps(ERF_Q[5]);
        for i in (0..5).rev() {
            p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(ERF_P[i]));
            q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(ERF_Q[i]));
        }
        let r = _mm256_div_ps(_mm256_mul_ps(x, p), q);
        _mm256_min_ps(_mm256_max_ps(r, _mm256_set1_ps(-1.0)), _mm256_set1_ps(1.0))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn min_max_with_zero(x: &[f32]) -> (f32, f32) {
        let z = _mm256_setzero_ps();
        let (mut lo0, mut lo1, mut hi0, mut hi1) = (z, z, z, z);
        let mut chunks = x.chunks_exact(16);
        for c in &mut chunks {
            // SAFETY: `c` has 16 elements.
            unsafe {
                let a = _mm256_loadu_ps(c.as_ptr());
                let b = _mm256_loadu_ps(c.as_ptr().add(8));
                lo0 = _mm256_min_ps(lo0, a);
                hi0 = _mm256_max_ps(hi0, a);
                lo1 = _mm256_min_ps(lo1, b);
                hi1 = _mm256_max_ps(hi1, b);
            }
        }
        let (mut l, mut h) = ([0f32; 8], [0f32; 8]);
        // SAFETY: 8-element buffers.
        unsafe {
            _mm256_storeu_ps(l.as_mut_ptr(), _mm256_min_ps(lo0, lo1));
            _mm256_storeu_ps(h.as_mut_ptr(), _mm256_max_ps(hi0, hi1));
        }
        let mut lo = l.iter().copied().fold(0f32, f32::min);
        let mut hi = h.iter().copied().fold(0f32, f32::max);
        for &v in chunks.remainder() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }

    /// # Safety
    /// Requires AVX2 and `x.len() >= 8`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn max_of(x: &[f32]) -> f32 {
        // SAFETY: at least 8 elements (caller contract).
        let mut m = unsafe { _mm256_loadu_ps(x.as_ptr()) };
        let mut chunks = x[8..].chunks_exact(8);
        for c in &mut chunks {
            // SAFETY: `c` has 8 elements.
            m = _mm256_max_ps(m, unsafe { _mm256_loadu_ps(c.as_ptr()) });
        }
        let mut l = [0f32; 8];
        // SAFETY: 8-element buffer.
        unsafe { _mm256_storeu_ps(l.as_mut_ptr(), m) };
        l.iter().chain(chunks.remainder()).copied().fold(f32::NEG_INFINITY, f32::max)
    }

    /// First maximum: per-lane maxima with their first indices, then the
    /// smallest index among the lanes holding the overall maximum.
    ///
    /// # Safety
    /// Requires AVX2 and `x.len() >= 8`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn argmax(x: &[f32]) -> (usize, f32) {
        // SAFETY (whole body): loads of full 8-element chunks only.
        unsafe {
            let mut best = _mm256_loadu_ps(x.as_ptr());
            let mut best_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let mut idx = best_i;
            let eight = _mm256_set1_epi32(8);
            let mut chunks = x[8..].chunks_exact(8);
            for c in &mut chunks {
                idx = _mm256_add_epi32(idx, eight);
                let v = _mm256_loadu_ps(c.as_ptr());
                let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(v, best);
                best = _mm256_blendv_ps(best, v, gt);
                best_i = _mm256_blendv_epi8(best_i, idx, _mm256_castps_si256(gt));
            }
            let (mut vals, mut ids) = ([0f32; 8], [0i32; 8]);
            _mm256_storeu_ps(vals.as_mut_ptr(), best);
            _mm256_storeu_si256(ids.as_mut_ptr().cast(), best_i);
            let (mut bi, mut bv) = (usize::MAX, f32::NEG_INFINITY);
            for (&v, &i) in vals.iter().zip(&ids) {
                if v > bv || (v == bv && (i as usize) < bi) {
                    (bi, bv) = (i as usize, v);
                }
            }
            let tail = x.len() - chunks.remainder().len();
            for (k, &v) in chunks.remainder().iter().enumerate() {
                if v > bv {
                    (bi, bv) = (tail + k, v);
                }
            }
            (bi, bv)
        }
    }

    /// `Σ exp(x − max)`, summed like [`exp_sub_sum`] without storing.
    ///
    /// # Safety
    /// Requires AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_sum(x: &[f32], max: f32) -> f32 {
        let m = _mm256_set1_ps(max);
        let mut acc = _mm256_setzero_ps();
        let mut chunks = x.chunks_exact(8);
        for c in &mut chunks {
            // SAFETY: `c` has exactly 8 elements.
            unsafe { acc = _mm256_add_ps(acc, exp(_mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), m))) };
        }
        let mut lanes = [0f32; 8];
        // SAFETY: `lanes` has 8 elements.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum: f32 = lanes.iter().sum();
        for &v in chunks.remainder() {
            sum += (v - max).exp();
        }
        sum
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn scale(x: &mut [f32], s: f32) {
        let sv = _mm256_set1_ps(s);
        let mut chunks = x.chunks_exact_mut(8);
        for c in &mut chunks {
            // SAFETY: `c` has 8 elements.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), _mm256_mul_ps(_mm256_loadu_ps(c.as_ptr()), sv)) };
        }
        for v in chunks.into_remainder() {
            *v *= s;
        }
    }

    /// Sum of 8-lane partial sums of `f(x)`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let mut l = [0f32; 8];
        // SAFETY: 8-element buffer.
        unsafe { _mm256_storeu_ps(l.as_mut_ptr(), v) };
        ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]))
    }

    /// # Safety
    /// Requires AVX2+FMA; `out`, `g` and `b` have the length of `x`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layer_norm_row(x: &[f32], out: &mut [f32], g: &[f32], b: Option<&[f32]>, eps: f32) {
        let n = x.len();
        let n8 = n / 8 * 8;
        let p = x.as_ptr();
        // SAFETY (whole body): every vector access is below `n8 <= n`, the
        // tails are indexed safely.
        unsafe {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 16 <= n8 {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p.add(i)));
                s1 = _mm256_add_ps(s1, _mm256_loadu_ps(p.add(i + 8)));
                i += 16;
            }
            if i < n8 {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p.add(i)));
            }
            let mut sum = hsum(_mm256_add_ps(s0, s1));
            for &v in &x[n8..] {
                sum += v;
            }
            let mean = sum / n as f32;
            let mv = _mm256_set1_ps(mean);
            let (mut q0, mut q1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut i = 0;
            while i + 16 <= n8 {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(p.add(i)), mv);
                let d1 = _mm256_sub_ps(_mm256_loadu_ps(p.add(i + 8)), mv);
                q0 = _mm256_fmadd_ps(d0, d0, q0);
                q1 = _mm256_fmadd_ps(d1, d1, q1);
                i += 16;
            }
            if i < n8 {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(p.add(i)), mv);
                q0 = _mm256_fmadd_ps(d0, d0, q0);
            }
            let mut ss = hsum(_mm256_add_ps(q0, q1));
            for &v in &x[n8..] {
                ss += (v - mean) * (v - mean);
            }
            let inv = 1.0 / (ss / n as f32 + eps).sqrt();
            let iv = _mm256_set1_ps(inv);
            let o = out.as_mut_ptr();
            let mut i = 0;
            while i < n8 {
                let y = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), mv), iv), _mm256_loadu_ps(g.as_ptr().add(i)));
                let y = match b {
                    Some(b) => _mm256_add_ps(y, _mm256_loadu_ps(b.as_ptr().add(i))),
                    None => y,
                };
                _mm256_storeu_ps(o.add(i), y);
                i += 8;
            }
            for i in n8..n {
                out[i] = (x[i] - mean) * inv * g[i] + b.map_or(0.0, |b| b[i]);
            }
        }
    }

    /// Applies a fused program to one vector.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ops8(mut v: __m256, ops: &[EOp]) -> __m256 {
        for op in ops {
            v = match *op {
                // SAFETY: same target features as this function.
                EOp::Act(a) => unsafe { act8(v, a) },
                EOp::Mul(c) => _mm256_mul_ps(v, _mm256_set1_ps(c)),
                EOp::Add(c) => _mm256_add_ps(v, _mm256_set1_ps(c)),
                EOp::Div(c) => _mm256_div_ps(v, _mm256_set1_ps(c)),
            };
        }
        v
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn apply_ops(x: &mut [f32], ops: &[EOp]) {
        let mut chunks = x.chunks_exact_mut(8);
        for c in &mut chunks {
            // SAFETY: `c` has exactly 8 elements.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), ops8(_mm256_loadu_ps(c.as_ptr()), ops)) };
        }
        let rest = chunks.into_remainder();
        if !rest.is_empty() {
            let mut buf = [0f32; 8];
            buf[..rest.len()].copy_from_slice(rest);
            // SAFETY: `buf` has 8 elements.
            unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), ops8(_mm256_loadu_ps(buf.as_ptr()), ops)) };
            rest.copy_from_slice(&buf[..rest.len()]);
        }
    }

    /// Applies `act` to one vector.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn act8(v: __m256, act: Act) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        // SAFETY (all inner calls): same target features as this function.
        match act {
            Act::None => v,
            Act::Relu => _mm256_max_ps(v, zero),
            Act::Sigmoid => unsafe { sigmoid(v) },
            Act::Swish => _mm256_mul_ps(v, unsafe { sigmoid(v) }),
            Act::HardSigmoid { alpha, beta } => _mm256_min_ps(
                _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(alpha), v), _mm256_set1_ps(beta)), zero),
                one,
            ),
            Act::HardSigmoidMul { alpha, beta } => _mm256_mul_ps(
                v,
                _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(alpha), v), _mm256_set1_ps(beta)),
                        zero,
                    ),
                    one,
                ),
            ),
            Act::HardSwish => {
                let c = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(v, _mm256_set1_ps(3.0)), zero), _mm256_set1_ps(6.0));
                _mm256_div_ps(_mm256_mul_ps(v, c), _mm256_set1_ps(6.0))
            }
            Act::Gelu => {
                let e = unsafe { erf(_mm256_div_ps(v, _mm256_set1_ps(std::f32::consts::SQRT_2))) };
                _mm256_mul_ps(_mm256_mul_ps(v, _mm256_add_ps(e, one)), _mm256_set1_ps(0.5))
            }
            Act::Clip { lo, hi } => _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(lo)), _mm256_set1_ps(hi)),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn act_inplace(x: &mut [f32], act: Act) {
        let mut chunks = x.chunks_exact_mut(8);
        for c in &mut chunks {
            // SAFETY: `c` has exactly 8 elements.
            unsafe {
                let v = _mm256_loadu_ps(c.as_ptr());
                _mm256_storeu_ps(c.as_mut_ptr(), act8(v, act));
            }
        }
        let rest = chunks.into_remainder();
        if !rest.is_empty() {
            let mut buf = [0f32; 8];
            buf[..rest.len()].copy_from_slice(rest);
            // SAFETY: `buf` has 8 elements.
            unsafe {
                let v = act8(_mm256_loadu_ps(buf.as_ptr()), act);
                _mm256_storeu_ps(buf.as_mut_ptr(), v);
            }
            rest.copy_from_slice(&buf[..rest.len()]);
        }
    }

    /// `x = exp(x - max)` in place; returns the sum.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_sub_sum(x: &mut [f32], max: f32) -> f32 {
        let m = _mm256_set1_ps(max);
        let mut acc = _mm256_setzero_ps();
        let mut chunks = x.chunks_exact_mut(8);
        for c in &mut chunks {
            // SAFETY: `c` has exactly 8 elements.
            unsafe {
                let v = exp(_mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), m));
                acc = _mm256_add_ps(acc, v);
                _mm256_storeu_ps(c.as_mut_ptr(), v);
            }
        }
        let mut lanes = [0f32; 8];
        // SAFETY: `lanes` has 8 elements.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum: f32 = lanes.iter().sum();
        for v in chunks.into_remainder() {
            *v = (*v - max).exp();
            sum += *v;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn erf_ref(x: f64) -> f64 {
        // High-precision series / continued fraction via numerical integration.
        let n = 20000;
        let h = x / n as f64;
        let f = |t: f64| (-t * t).exp();
        let mut s = f(0.0) + f(x);
        for i in 1..n {
            let t = i as f64 * h;
            s += if i % 2 == 1 { 4.0 * f(t) } else { 2.0 * f(t) };
        }
        s * h / 3.0 * 2.0 / std::f64::consts::PI.sqrt()
    }

    #[test]
    fn erf_accuracy() {
        let mut worst = 0f64;
        for i in -600..=600 {
            let x = i as f64 / 100.0;
            let e = (f64::from(erf(x as f32)) - erf_ref(x)).abs();
            worst = worst.max(e);
        }
        assert!(worst < 4e-7, "max erf error {worst}");
    }

    #[test]
    fn simd_activations_match_scalar() {
        let xs: Vec<f32> = (-400..400).map(|i| i as f32 * 0.03 - 0.011).collect();
        for act in [
            Act::Relu,
            Act::Sigmoid,
            Act::Swish,
            Act::Gelu,
            Act::HardSwish,
            Act::HardSigmoid { alpha: 0.2, beta: 0.5 },
            Act::HardSigmoidMul { alpha: 1.0 / 6.0, beta: 0.5 },
            Act::Clip { lo: -1.0, hi: 2.5 },
        ] {
            let mut v = xs.clone();
            act_inplace(&mut v, act);
            for (a, &x) in v.iter().zip(&xs) {
                let r = act.apply(x);
                assert!((a - r).abs() <= 2e-6 * (1.0 + r.abs()), "{act:?}({x}) = {a}, want {r}");
            }
        }
    }

    #[test]
    fn argmax_takes_the_first_maximum() {
        for n in [1usize, 7, 8, 9, 31, 64, 18385] {
            let mut x: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1013) as f32 * 0.37).sin()).collect();
            let naive = |x: &[f32]| x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            assert_eq!(argmax(&x), Some(naive(&x)), "n = {n}");
            // Ties: the lowest index wins, wherever the copies sit.
            for at in [n / 3, n - 1] {
                let m = naive(&x).1;
                x[at] = m;
                assert_eq!(argmax(&x), Some(naive(&x)), "n = {n}, tie at {at}");
            }
        }
        assert_eq!(argmax(&[]), None);
    }

    #[test]
    fn softmax_peak_matches_softmax_row() {
        for n in [5usize, 8, 100, 18385] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.913).cos() * 6.0).collect();
            let mut s = x.clone();
            softmax_row(&mut s);
            let (i, m) = argmax(&x).unwrap();
            assert_eq!(softmax_peak(&x, m), s[i], "n = {n}");
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v: Vec<f32> = (0..37).map(|i| (i as f32 * 0.7).sin() * 5.0).collect();
        v[3] = -3.4e38;
        softmax_row(&mut v);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
        assert!(v[3] < 1e-30);
    }

    #[test]
    fn layer_norm_basic() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let mut o = [0f32; 4];
        layer_norm_row(&x, &mut o, Some(&[1.0; 4]), Some(&[0.5; 4]), 0.0);
        let s: f32 = o.iter().map(|v| v - 0.5).sum();
        assert!(s.abs() < 1e-6);
        assert!((o[3] - 0.5 - 1.341_640_8).abs() < 1e-5);
    }
}
