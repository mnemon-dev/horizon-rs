//! Exact V8 / fdlibm `Math.log(double)` port (`internal/horizon/store/jslog.go`).
//! Explicit FMA operations preserve the contractions in the reference V8 arm64 build.

pub fn js_log(mut x: f64) -> f64 {
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;
    const LG1: f64 = 6.666666666666735130e-01;
    const LG2: f64 = 3.999999999940941908e-01;
    const LG3: f64 = 2.857142874366239149e-01;
    const LG4: f64 = 2.222219843214978396e-01;
    const LG5: f64 = 1.818357216161805012e-01;
    const LG6: f64 = 1.531383769920937332e-01;
    const LG7: f64 = 1.479819860511658591e-01;

    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }

    let mut bits = x.to_bits();
    let mut hx = (bits >> 32) as i32;
    let mut k: i32 = 0;
    if hx < 0x0010_0000 {
        k -= 54;
        x *= 1.80143985094819840000e+16;
        bits = x.to_bits();
        hx = (bits >> 32) as i32;
    }
    k += (hx >> 20) - 1023;
    hx &= 0x000f_ffff;
    let mut i = (hx + 0x95f64) & 0x10_0000;
    x = f64::from_bits((((hx | (i ^ 0x3ff0_0000)) as u32 as u64) << 32) | (bits & 0xffff_ffff));
    k += i >> 20;
    let f = x - 1.0;
    let dk = k as f64;

    if (0x000f_ffff & (2 + hx)) < 3 {
        if f == 0.0 {
            if k == 0 {
                return 0.0;
            }
            return dk.mul_add(LN2_HI, dk * LN2_LO);
        }
        let r = f * f * (-0.33333333333333333_f64).mul_add(f, 0.5);
        if k == 0 {
            return f - r;
        }
        return dk.mul_add(LN2_HI, -((-dk).mul_add(LN2_LO, r) - f));
    }

    let s = f / (2.0 + f);
    let z = s * s;
    i = hx - 0x6147a;
    let w = z * z;
    let j = 0x6b851 - hx;
    let t1 = w.mul_add(w.mul_add(LG6, LG4), LG2);
    let t2 = w.mul_add(w.mul_add(w.mul_add(LG7, LG5), LG3), LG1);
    let r = (w * t1) + (z * t2);
    i |= j;
    if i > 0 {
        let hfsq = 0.5 * f * f;
        if k == 0 {
            return f + s.mul_add(hfsq + r, -hfsq);
        }
        let p = s.mul_add(hfsq + r, dk * LN2_LO);
        return dk.mul_add(LN2_HI, -((hfsq - p) - f));
    }
    if k == 0 {
        return (-s).mul_add(f - r, f);
    }
    let p = s.mul_add(f - r, -dk * LN2_LO);
    dk.mul_add(LN2_HI, -(p - f))
}
