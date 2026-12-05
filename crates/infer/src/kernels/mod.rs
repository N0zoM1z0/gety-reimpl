//! Compute kernels: f32 GEMM, integer GEMM and vectorised math.
//!
//! SIMD code lives in `#[target_feature]` functions that are only called
//! after runtime detection ([`isa`]). The environment variable
//! `GY_INFER_ISA` (`scalar`, `avx2`, `vnni`) caps the instruction set, which
//! the tests use to exercise every code path on one machine.

#[cfg(test)]
mod bench;
pub(crate) mod igemm;
pub(crate) mod math;
pub(crate) mod sgemm;

use std::sync::OnceLock;

/// Instruction-set level selected for the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Isa {
    /// Portable Rust (auto-vectorised by the compiler).
    Scalar,
    /// AVX2 + FMA.
    Avx2,
    /// AVX2 + FMA + AVX-VNNI (`vpdpbusd` on 256-bit registers).
    AvxVnni,
}

fn detect() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // AVX-VNNI: CPUID.(EAX=7, ECX=1):EAX[bit 4]. The OS saves YMM
            // state (checked by the AVX2 detection above).
            // SAFETY: CPUID is available on every x86_64 processor.
            let leaf7 = unsafe { std::arch::x86_64::__cpuid_count(7, 0) };
            let vnni = if leaf7.eax >= 1 {
                // SAFETY: as above; sub-leaf 1 exists because EAX >= 1.
                let l = unsafe { std::arch::x86_64::__cpuid_count(7, 1) };
                l.eax & (1 << 4) != 0
            } else {
                false
            };
            return if vnni { Isa::AvxVnni } else { Isa::Avx2 };
        }
    }
    Isa::Scalar
}

/// The instruction set the kernels use on this machine.
pub(crate) fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let hw = detect();
        let cap = match std::env::var("GY_INFER_ISA").as_deref() {
            Ok("scalar") => Isa::Scalar,
            Ok("avx2") => Isa::Avx2,
            _ => Isa::AvxVnni,
        };
        hw.min(cap)
    })
}

/// Every instruction set usable on this machine (for tests).
#[cfg(test)]
pub(crate) fn available_isas() -> Vec<Isa> {
    let hw = detect();
    [Isa::Scalar, Isa::Avx2, Isa::AvxVnni].into_iter().filter(|&i| i <= hw).collect()
}
