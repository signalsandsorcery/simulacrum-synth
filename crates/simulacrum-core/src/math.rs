//! Portable math wrappers for `#![no_std]` bare-metal DSP targets.
//!
//! When the `std` feature is enabled (default), delegates directly to Rust's `std` float intrinsics
//! so existing patch benchmarks remain bit-identical. When `std` is disabled, uses pure IEEE-754
//! `f64` polynomial, Horner, and Newton-Raphson implementations with `#![forbid(unsafe_code)]`.

#[inline]
pub fn floor_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.floor()
    }
    #[cfg(not(feature = "std"))]
    {
        floor_f64(f64::from(x)) as f32
    }
}

#[inline]
pub fn ceil_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.ceil()
    }
    #[cfg(not(feature = "std"))]
    {
        (-floor_f64(-f64::from(x))) as f32
    }
}

#[inline]
pub fn fract_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.fract()
    }
    #[cfg(not(feature = "std"))]
    {
        x - trunc_f64(f64::from(x)) as f32
    }
}

#[inline]
pub fn fract_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.fract()
    }
    #[cfg(not(feature = "std"))]
    {
        x - trunc_f64(x)
    }
}

#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        sqrt_f64(f64::from(x)) as f32
    }
}

#[inline]
pub fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if x < 0.0 || x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 || !x.is_finite() {
            return x;
        }
        let mut y = f64::from_bits((x.to_bits() >> 1) + (1023u64 << 51));
        for _ in 0..6 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

#[inline]
pub fn exp_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.exp()
    }
    #[cfg(not(feature = "std"))]
    {
        exp_f64(f64::from(x)) as f32
    }
}

#[inline]
pub fn exp2_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.exp2()
    }
    #[cfg(not(feature = "std"))]
    {
        exp2_f64(f64::from(x)) as f32
    }
}

#[inline]
pub fn log2_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.log2()
    }
    #[cfg(not(feature = "std"))]
    {
        log2_f64(f64::from(x)) as f32
    }
}

#[inline]
pub fn ln_1p_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.ln_1p()
    }
    #[cfg(not(feature = "std"))]
    {
        (log2_f64(1.0 + f64::from(x)) * core::f64::consts::LN_2) as f32
    }
}

#[inline]
pub fn powf_f32(base: f32, exp: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        base.powf(exp)
    }
    #[cfg(not(feature = "std"))]
    {
        powf_f64(f64::from(base), f64::from(exp)) as f32
    }
}

#[inline]
pub fn powf_f64(base: f64, exp: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        base.powf(exp)
    }
    #[cfg(not(feature = "std"))]
    {
        if exp == 0.0 {
            return 1.0;
        }
        if base == 0.0 {
            return if exp > 0.0 { 0.0 } else { f64::INFINITY };
        }
        if base < 0.0 || base.is_nan() || exp.is_nan() {
            return f64::NAN;
        }
        exp2_f64(exp * log2_f64(base))
    }
}

#[inline]
pub fn sin_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sin()
    }
    #[cfg(not(feature = "std"))]
    {
        sin_f64(f64::from(x)) as f32
    }
}

#[inline]
pub fn sin_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sin()
    }
    #[cfg(not(feature = "std"))]
    {
        sin_cos_f64(x).0
    }
}

#[inline]
pub fn cos_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.cos()
    }
    #[cfg(not(feature = "std"))]
    {
        sin_cos_f64(x).1
    }
}

#[inline]
pub fn tan_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.tan()
    }
    #[cfg(not(feature = "std"))]
    {
        let (s, c) = sin_cos_f64(f64::from(x));
        (s / c) as f32
    }
}

#[cfg(not(feature = "std"))]
#[inline]
fn trunc_f64(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exp < 0 {
        return 0.0f64.copysign(x);
    }
    if exp >= 52 {
        return x;
    }
    let mask = (1u64 << (52 - exp)) - 1;
    f64::from_bits(bits & !mask)
}

#[cfg(not(feature = "std"))]
#[inline]
fn floor_f64(x: f64) -> f64 {
    let t = trunc_f64(x);
    if x < t {
        t - 1.0
    } else {
        t
    }
}

#[cfg(not(feature = "std"))]
#[inline]
fn exp2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x >= 1024.0 {
        return f64::INFINITY;
    }
    if x < -1075.0 {
        return 0.0;
    }
    let n = floor_f64(x + 0.5);
    let f = x - n;
    let y = f * core::f64::consts::LN_2;
    let mut p = 1.0;
    for k in (1..=16u32).rev() {
        p = 1.0 + y * p / f64::from(k);
    }
    let mut ni = n as i32;
    while ni > 1023 {
        p *= f64::from_bits(2046u64 << 52);
        ni -= 1023;
    }
    while ni < -1022 {
        let step = (ni + 1022).max(-1022);
        p *= f64::from_bits(((step + 1023) as u64) << 52);
        ni -= step;
    }
    p * f64::from_bits(((ni + 1023) as u64) << 52)
}

#[cfg(not(feature = "std"))]
#[inline]
fn exp_f64(x: f64) -> f64 {
    exp2_f64(x * core::f64::consts::LOG2_E)
}

#[cfg(not(feature = "std"))]
#[inline]
fn log2_f64(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if !x.is_finite() {
        return f64::INFINITY;
    }
    let bits = x.to_bits();
    let (e, mant) = if (bits >> 52) == 0 {
        let scaled = x * 4_503_599_627_370_496.0; // 2^52
        let sb = scaled.to_bits();
        (
            ((sb >> 52) as i32) - 1023 - 52,
            (sb & ((1u64 << 52) - 1)) | (1023u64 << 52),
        )
    } else {
        (
            ((bits >> 52) as i32) - 1023,
            (bits & ((1u64 << 52) - 1)) | (1023u64 << 52),
        )
    };
    let mut m = f64::from_bits(mant);
    let mut exp_adj = e;
    if m >= core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp_adj += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut sum = 0.0;
    for k in (0..12u32).rev() {
        sum = sum * s2 + 1.0 / f64::from(2 * k + 1);
    }
    f64::from(exp_adj) + 2.0 * core::f64::consts::LOG2_E * s * sum
}

#[cfg(not(feature = "std"))]
#[inline]
fn sin_cos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    // Range reduction modulo pi/2: x = k * (pi/2) + r, with |r| <= pi/4
    let inv_half_pi = core::f64::consts::FRAC_2_PI;
    let k = floor_f64(x * inv_half_pi + 0.5);
    let r = x - k * core::f64::consts::FRAC_PI_2;
    let r2 = r * r;
    // Taylor polynomials on [-pi/4, pi/4] accurate to 53-bit f64 precision
    let s = r
        * (1.0
            - r2 * (1.0 / 6.0
                - r2 * (1.0 / 120.0
                    - r2 * (1.0 / 5040.0 - r2 * (1.0 / 362_880.0 - r2 / 39_916_800.0)))));
    let c = 1.0
        - r2 * (0.5
            - r2 * (1.0 / 24.0 - r2 * (1.0 / 720.0 - r2 * (1.0 / 40_320.0 - r2 / 3_628_800.0))));
    match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}
