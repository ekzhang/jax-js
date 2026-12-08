// Complex primitives that need to be implemented in software.

import { CodeGenerator } from "./wasmblr";
import { erfCoeffs, erfInvCoeffs } from "../../alu";

type WasmFloat = CodeGenerator["f32"] | CodeGenerator["f64"];

/** Given a local x, evaluate sum[i](a[i] * x^i) and push the result. */
function _poly(
  cg: CodeGenerator,
  x: number,
  a: number[],
  float: WasmFloat = cg.f32,
): void {
  if (a.length === 0) throw new Error("_poly needs at least one coefficient");
  float.const(a[a.length - 1]);
  for (let i = a.length - 2; i >= 0; i--) {
    cg.local.get(x);
    float.mul();
    if (a[i] !== 0) {
      float.const(a[i]);
      float.add();
    }
  }
}

/** Approximate exp(x) as 2^k * (1 + r + r^2 * P(r)), with |r| <= ln(2)/2. */
export function wasm_exp(cg: CodeGenerator, f64 = false): number {
  const float = f64 ? cg.f64 : cg.f32;
  const bias = f64 ? 1023 : 127;
  // Smallest exponent k for which the result can round to a nonzero value.
  const minExponent = f64 ? -1075 : -150;
  // Scaling up first keeps 2^k normal even at the bottom of the subnormal range.
  const subnormalShift = f64 ? 54 : 24;
  // Split ln(2) so k * ln2Hi is exact throughout the nonzero, finite range.
  const ln2Hi = f64 ? 0.6931471803691238 : 0.693359375;
  const ln2Lo = f64 ? 1.9082149292705877e-10 : -2.1219444e-4;
  const coefficients = f64
    ? [
        1 / 2,
        1 / 6,
        1 / 24,
        1 / 120,
        1 / 720,
        1 / 5040,
        1 / 40320,
        1 / 362880,
        1 / 3628800,
        1 / 39916800,
        1 / 479001600,
        1 / 6227020800,
      ]
    : [
        // Cephes expf polynomial for the reduced interval.
        0.5, 1.6666665459e-1, 4.1665795894e-2, 8.3334519073e-3, 1.3981999507e-3,
        1.98756915e-4,
      ];
  return cg.function([float], [float], () => {
    const kFloat = cg.local.declare(float);
    const k = cg.local.declare(cg.i32);
    const r = cg.local.declare(float);
    const result = cg.local.declare(float);
    const scale = (offset: number) => {
      cg.local.get(k);
      cg.i32.const(bias + offset);
      cg.i32.add();
      if (f64) {
        cg.i64.extend_i32_u();
        cg.i64.const(52n);
        cg.i64.shl();
        cg.f64.reinterpret_i64();
      } else {
        cg.i32.const(23);
        cg.i32.shl();
        cg.f32.reinterpret_i32();
      }
    };

    cg.local.get(0);
    float.const(Math.LOG2E);
    float.mul();
    float.nearest();
    cg.local.tee(kFloat);
    if (f64) cg.i32.trunc_sat_f64_s();
    else cg.i32.trunc_sat_f32_s();
    cg.local.set(k);

    // r = (x - k * ln2Hi) - k * ln2Lo.
    cg.local.get(0);
    cg.local.get(kFloat);
    float.const(ln2Hi);
    float.mul();
    float.sub();
    cg.local.get(kFloat);
    float.const(ln2Lo);
    float.mul();
    float.sub();
    cg.local.set(r);

    _poly(cg, r, coefficients, float);
    cg.local.get(r);
    cg.local.get(r);
    float.mul();
    float.mul();
    cg.local.get(r);
    float.add();
    float.const(1);
    float.add();
    cg.local.set(result);

    // For ordinary results, one bit-constructed power of two is enough.
    cg.local.get(k);
    cg.i32.const(bias - 1);
    cg.i32.add();
    cg.i32.const(2 * bias - 1);
    cg.i32.gt_u();
    cg.if(cg.void);
    {
      cg.local.get(k);
      cg.i32.const(bias);
      cg.i32.gt_s();
      cg.if(cg.void);
      {
        cg.local.get(k);
        cg.i32.const(bias + 1);
        cg.i32.gt_s();
        cg.if(cg.void);
        {
          float.const(Infinity);
          cg.return();
        }
        cg.end();

        // k = bias + 1 can still have a finite result if the polynomial is < 1.
        cg.local.get(result);
        scale(-1);
        float.mul();
        float.const(2);
        float.mul();
        cg.return();
      }
      cg.end();

      cg.local.get(k);
      cg.i32.const(minExponent);
      cg.i32.lt_s();
      cg.if(cg.void);
      {
        float.const(0);
        cg.return();
      }
      cg.end();

      cg.local.get(result);
      scale(subnormalShift);
      float.mul();
      float.const(2 ** -subnormalShift);
      float.mul();
      cg.return();
    }
    cg.end();

    cg.local.get(result);
    scale(0);
    float.mul();
  });
}

/**
 * Approximate ln(x). Choose x = m * 2^e with m near 1, so x just below 1
 * stays in the same interval as x just above it and avoids cancellation.
 */
export function wasm_log(cg: CodeGenerator, f64 = false): number {
  const float = f64 ? cg.f64 : cg.f32;
  const exponentShift = f64 ? 20 : 23;
  const minNormal = f64 ? 0x00100000 : 0x00800000;
  const infinity = f64 ? 0x7ff00000 : 0x7f800000;
  // High word of sqrt(1/2), used as the lower bound of the mantissa interval.
  const mantissaOffset = f64 ? 0x3fe6a09e : 0x3f3504f3;
  const subnormalShift = f64 ? 54 : 24;
  const coefficients = Array.from(
    { length: f64 ? 11 : 5 },
    (_, i) => 2 / (2 * i + 1),
  );

  return cg.function([float], [float], () => {
    const bits = cg.local.declare(cg.i32);
    const exponent = cg.local.declare(cg.i32);
    const adjustment = cg.local.declare(cg.i32);
    const mantissa = cg.local.declare(float);
    const t = cg.local.declare(float);
    const t2 = cg.local.declare(float);

    const highBits = () => {
      if (f64) {
        cg.i64.reinterpret_f64();
        cg.i64.const(32n);
        cg.i64.shr_u();
        cg.i32.wrap_i64();
      } else {
        cg.i32.reinterpret_f32();
      }
    };

    cg.local.get(0);
    highBits();
    cg.local.tee(bits);
    cg.i32.const(minNormal);
    cg.i32.sub();
    cg.i32.const(infinity - minNormal);
    cg.i32.ge_u();
    cg.if(cg.void);
    {
      // This branch covers everything outside the positive normal range.
      cg.local.get(0);
      float.const(0);
      float.eq();
      cg.if(cg.void);
      {
        float.const(-Infinity);
        cg.return();
      }
      cg.end();

      cg.local.get(0);
      float.const(0);
      float.lt();
      cg.if(cg.void);
      {
        float.const(NaN);
        cg.return();
      }
      cg.end();

      cg.local.get(bits);
      cg.i32.const(infinity);
      cg.i32.ge_u();
      cg.if(cg.void);
      {
        cg.local.get(0); // +Infinity or NaN.
        cg.return();
      }
      cg.end();

      cg.local.get(0);
      float.const(2 ** subnormalShift);
      float.mul();
      if (f64) cg.local.tee(0);
      highBits();
      cg.local.set(bits);
      cg.i32.const(subnormalShift);
      cg.local.set(adjustment);
    }
    cg.end();

    cg.local.get(bits);
    cg.i32.const(mantissaOffset);
    cg.i32.sub();
    cg.i32.const(exponentShift);
    cg.i32.shr_s();
    cg.local.set(exponent);

    // Subtract the exponent in the bit representation to form m exactly.
    if (f64) {
      cg.local.get(0);
      cg.i64.reinterpret_f64();
      cg.local.get(exponent);
      cg.i64.extend_i32_s();
      cg.i64.const(52n);
      cg.i64.shl();
      cg.i64.sub();
      cg.f64.reinterpret_i64();
    } else {
      cg.local.get(bits);
      cg.local.get(exponent);
      cg.i32.const(23);
      cg.i32.shl();
      cg.i32.sub();
      cg.f32.reinterpret_i32();
    }
    cg.local.set(mantissa);

    // ln(m) = 2 * atanh(t), where |t| <= 0.172.
    cg.local.get(mantissa);
    float.const(1);
    float.sub();
    cg.local.get(mantissa);
    float.const(1);
    float.add();
    float.div();
    cg.local.tee(t);
    cg.local.get(t);
    float.mul();
    cg.local.set(t2);

    _poly(cg, t2, coefficients, float);
    cg.local.get(t);
    float.mul();
    cg.local.get(exponent);
    cg.local.get(adjustment);
    cg.i32.sub();
    float.convert_i32_s();
    float.const(Math.LN2);
    float.mul();
    float.add();
  });
}

/** Return the next floating-point value from x toward y. */
export function wasm_nextafter(cg: CodeGenerator, f64 = false): number {
  const float = f64 ? cg.f64 : cg.f32;
  return cg.function([float, float], [float], () => {
    cg.local.get(0);
    cg.local.get(0);
    float.ne();
    cg.local.get(1);
    cg.local.get(1);
    float.ne();
    cg.i32.or();
    cg.if(cg.void);
    {
      float.const(NaN);
      cg.return();
    }
    cg.end();

    // WebAssembly comparisons preserve subnormals. For equal values, return y
    // so nextafter(+0, -0) and nextafter(-0, +0) keep the target's sign.
    cg.local.get(0);
    cg.local.get(1);
    float.eq();
    cg.if(cg.void);
    {
      cg.local.get(1);
      cg.return();
    }
    cg.end();

    cg.local.get(0);
    float.const(0);
    float.eq();
    cg.if(cg.void);
    {
      float.const(f64 ? Number.MIN_VALUE : 2 ** -149);
      cg.local.get(1);
      float.copysign();
      cg.return();
    }
    cg.end();

    // Subtract -1 to increase the bit-pattern magnitude, or 1 to decrease it.
    cg.local.get(0);
    if (f64) {
      cg.i64.reinterpret_f64();
      cg.i64.const(-1n);
      cg.i64.const(1n);
    } else {
      cg.i32.reinterpret_f32();
      cg.i32.const(-1);
      cg.i32.const(1);
    }
    cg.local.get(0);
    cg.local.get(1);
    float.lt();
    cg.local.get(0);
    float.const(0);
    float.lt();
    cg.i32.xor();
    cg.select();
    if (f64) {
      cg.i64.sub();
      cg.f64.reinterpret_i64();
    } else {
      cg.i32.sub();
      cg.f32.reinterpret_i32();
    }
  });
}

/**
 * Common helper to approximate sin(x) and cos(x).
 *
 * Method: reduce in f64 via q = round(x/(π/2)), using a split π/2 constant
 *         for z = x - q*(π/2); use one of two f32 polynomials on z:
 *         sin(z) ≈ z + z^3*(-1/6) + z^5*(1/120) + z^7*(-1/5040) + z^9*(1/362880)
 *         cos(z) ≈ 1 + z^2*(-1/2) + z^4*(1/24) + z^6*(-1/720) + z^8*(1/40320)
 *
 * The split reduction is accurate for |x| < 2^28 * (π/2).
 */
function _sincos(cg: CodeGenerator): { q: number; sz: number; cz: number } {
  const x = cg.local.declare(cg.f64);
  const qf = cg.local.declare(cg.f64);
  const q = cg.local.declare(cg.i32);
  const z = cg.local.declare(cg.f32);
  const z2 = cg.local.declare(cg.f32);
  const sz = cg.local.declare(cg.f32);
  const cz = cg.local.declare(cg.f32);

  // q = round(x / (π/2))
  cg.local.get(0);
  cg.f64.promote_f32();
  cg.local.tee(x);
  cg.f64.const(2 / Math.PI);
  cg.f64.mul();
  cg.f64.nearest();
  // Use +0 as the zero multiple so that reducing -0 preserves its sign.
  cg.f64.const(0);
  cg.f64.add();
  cg.local.tee(qf);
  cg.i32.trunc_sat_f64_s();
  cg.local.set(q);

  // z = (x - q*(π/2)_hi) - q*(π/2)_lo, with the OpenLibm split
  cg.local.get(x);
  cg.local.get(qf);
  cg.f64.const(1.5707963109016418);
  cg.f64.mul();
  cg.f64.sub();
  cg.local.get(qf);
  cg.f64.const(1.5893254773528196e-8);
  cg.f64.mul();
  cg.f64.sub();
  cg.f32.demote_f64();
  cg.local.tee(z);
  cg.local.get(z);
  cg.f32.mul();
  cg.local.set(z2);

  // sin poly
  _poly(cg, z2, [1, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880]);
  cg.local.get(z);
  cg.f32.mul();
  cg.local.set(sz);

  // cos poly
  _poly(cg, z2, [1, -1 / 2, 1 / 24, -1 / 720, 1 / 40320]);
  cg.local.set(cz);

  return { q, sz, cz };
}

/**
 * Approximate sin(x).
 *
 * Quadrant mapping: k=q mod 4: 0: +sz, 1: +cz, 2: -sz, 3: -cz
 */
export function wasm_sin(cg: CodeGenerator): number {
  return cg.function([cg.f32], [cg.f32], () => {
    const { q, sz, cz } = _sincos(cg);
    const mag = cg.local.declare(cg.f32);

    // select magnitude and apply sign: ((q & 2) ? -1 : 1) * ((q & 1) ? cz : sz)
    cg.local.get(cz);
    cg.local.get(sz);
    cg.local.get(q);
    cg.i32.const(1);
    cg.i32.and();
    cg.select();
    cg.local.tee(mag);
    cg.f32.neg();
    cg.local.get(mag);
    cg.local.get(q);
    cg.i32.const(2);
    cg.i32.and();
    cg.select();
  });
}

/**
 * Approximate cos(x).
 *
 * Quadrant mapping: k=q mod 4: 0: +cz, 1: -sz, 2: -cz, 3: +sz
 */
export function wasm_cos(cg: CodeGenerator): number {
  return cg.function([cg.f32], [cg.f32], () => {
    const { q, sz, cz } = _sincos(cg);
    const mag = cg.local.declare(cg.f32);

    // select magnitude and apply sign: ((q+1) & 2) ? -1 : 1) * ((q & 1) ? sz : cz)
    cg.local.get(sz);
    cg.local.get(cz);
    cg.local.get(q);
    cg.i32.const(1);
    cg.i32.and();
    cg.select();
    cg.local.tee(mag);
    cg.f32.neg();
    cg.local.get(mag);
    cg.local.get(q);
    cg.i32.const(1);
    cg.i32.add();
    cg.i32.const(2);
    cg.i32.and();
    cg.select();
  });
}

/** Helper function for approximating arctan(x). */
function _atan(cg: CodeGenerator) {
  const x = cg.local.declare(cg.f32);
  const abs_x = cg.local.declare(cg.f32);
  const z = cg.local.declare(cg.f32);
  const z2 = cg.local.declare(cg.f32);
  const correction = cg.local.declare(cg.f32);

  cg.local.set(x);

  // abs_x = |x|
  cg.local.get(x);
  cg.f32.abs();
  cg.local.set(abs_x);

  // z = min(|x|, 1/|x|), so the approximation is evaluated on [0, 1].
  cg.f32.const(1.0);
  cg.local.get(abs_x);
  cg.f32.div();
  cg.local.get(abs_x);
  cg.f32.min();
  cg.local.set(z);

  // z2 = z^2
  cg.local.get(z);
  cg.local.get(z);
  cg.f32.mul();
  cg.local.set(z2);

  // Rational approximation: atan(z) ≈ z + z^3 * P(z^2) / Q(z^2)
  // P(u) = A0 + A1*u + A2*u^2, where u = z^2
  // Q(u) = 1 + B1*u + B2*u^2
  // The correction preserves the slope at zero. The fit is constrained
  // to atan(1) = π/4, where the direct and reciprocal forms meet.

  // Compute P(z^2) = A0 + z^2*(A1 + z^2*A2)
  _poly(cg, z2, [-0.3333312, -0.18553267, -0.002880888]);

  // Compute Q(z^2) = 1.0 + z^2*(B1 + z^2*B2)
  _poly(cg, z2, [1.0, 1.1564765, 0.27474577]);

  // correction = (P / Q) * (z * z^2)
  cg.f32.div();
  cg.local.get(z);
  cg.local.get(z2);
  cg.f32.mul();
  cg.f32.mul();
  cg.local.set(correction);

  // if |x| >= 1, result = (π/2 - z) - correction, else z + correction
  cg.f32.const(Math.PI / 2);
  cg.local.get(z);
  cg.f32.sub();
  cg.local.get(correction);
  cg.f32.sub();
  cg.local.get(z);
  cg.local.get(correction);
  cg.f32.add();
  cg.local.get(abs_x);
  cg.f32.const(1.0);
  cg.f32.ge();
  cg.select();

  // apply sign of x
  cg.local.get(x);
  cg.f32.copysign();
}

/**
 * Approximate atan(x).
 *
 * Method: for |x| < 1, approximate atan(x) ≈ x + x^3 * P(x^2) / Q(x^2),
 *         where P and Q are quadratic polynomials.
 *         For |x| >= 1, use atan(x) = sign(x)*π/2 - atan(1/x).
 */
export function wasm_atan(cg: CodeGenerator): number {
  return cg.function([cg.f32], [cg.f32], () => {
    cg.local.get(0);
    _atan(cg);
  });
}

/**
 * Approximate asin(x).
 *
 * Method: asin(x) = 2 * atan(x / (1 + sqrt(1 - x^2)))
 */
export function wasm_asin(cg: CodeGenerator): number {
  return cg.function([cg.f32], [cg.f32], () => {
    cg.local.get(0); // x
    cg.f32.const(1.0);
    cg.local.get(0);
    cg.local.get(0);
    cg.f32.mul(); // x^2
    cg.f32.sub(); // 1 - x^2
    cg.f32.sqrt(); // sqrt(1 - x^2)
    cg.f32.const(1.0);
    cg.f32.add(); // 1 + sqrt(1 - x^2)
    cg.f32.div(); // x / (1 + sqrt(1 - x^2))
    _atan(cg);
    cg.f32.const(2.0);
    cg.f32.mul();
  });
}

/**
 * Helper function for erf/erfc approximation.
 *
 * See `_erfapprox` in alu.ts for details on the algorithm used.
 */
function _erfapprox(cg: CodeGenerator, exp_func: number) {
  const x = cg.local.declare(cg.f32);
  const t = cg.local.declare(cg.f32);

  cg.local.set(x);

  // t = 1 / (1 + p * x)
  cg.f32.const(1.0);
  cg.f32.const(1.0);
  cg.f32.const(erfCoeffs.p);
  cg.local.get(x);
  cg.f32.mul();
  cg.f32.add();
  cg.f32.div();
  cg.local.set(t);

  _poly(cg, t, [0, ...erfCoeffs.poly]);

  // Multiply by exp(-x^2)
  cg.local.get(x);
  cg.f32.neg();
  cg.local.get(x);
  cg.f32.mul();
  cg.call(exp_func);
  cg.f32.mul();
}

/** Approximate erf(x) (error function). */
export function wasm_erf(cg: CodeGenerator, exp: number): number {
  return cg.function([cg.f32], [cg.f32], () => {
    cg.f32.const(1.0);
    cg.local.get(0);
    cg.f32.abs();
    _erfapprox(cg, exp);
    cg.f32.sub();

    // Multiply by sign of x
    cg.local.get(0);
    cg.f32.copysign();
  });
}

/** Approximate erfc(x) (complementary error function). */
export function wasm_erfc(cg: CodeGenerator, exp: number): number {
  return cg.function([cg.f32], [cg.f32], () => {
    const e = cg.local.declare(cg.f32);

    cg.local.get(0);
    cg.f32.abs();
    _erfapprox(cg, exp);
    cg.local.set(e);

    // Compute E for x >= 0, or 2 - E for x < 0
    cg.f32.const(2.0);
    cg.local.get(e);
    cg.f32.sub();

    cg.local.get(e);

    cg.local.get(0);
    cg.f32.const(0.0);
    cg.f32.lt();
    cg.select();
  });
}

/** Approximate erf^{-1}(x) using Wichura's Algorithm AS 241. */
export function wasm_erf_inv(cg: CodeGenerator, log: number): number {
  return cg.function([cg.f32], [cg.f32], () => {
    const magnitude = cg.local.declare(cg.f32);
    const r = cg.local.declare(cg.f32);

    cg.local.get(0);
    cg.f32.abs();
    cg.local.tee(magnitude);
    cg.f32.const(0.85);
    cg.f32.lt();
    cg.if(cg.void);
    {
      // Evaluate the central region using x/2 directly, without forming a CDF.
      cg.f32.const(0.180625);
      cg.local.get(0);
      cg.f32.const(0.5);
      cg.f32.mul();
      cg.local.tee(r);
      cg.local.get(r);
      cg.f32.mul();
      cg.f32.sub();
      cg.local.set(r);
      _poly(cg, r, erfInvCoeffs.center.numer);
      _poly(cg, r, erfInvCoeffs.center.denom);
      cg.f32.div();
      cg.f32.const(Math.SQRT1_2 / 2);
      cg.f32.mul();
      cg.local.get(0);
      cg.f32.mul();
      cg.return();
    }
    cg.end();

    cg.local.get(magnitude);
    cg.f32.const(1);
    cg.f32.lt();
    cg.i32.eqz();
    cg.if(cg.void);
    {
      cg.local.get(magnitude);
      cg.f32.const(1);
      cg.f32.eq();
      cg.if(cg.f32);
      cg.f32.const(Infinity);
      cg.local.get(0);
      cg.f32.copysign();
      cg.else();
      cg.f32.const(NaN);
      cg.end();
      cg.return();
    }
    cg.end();

    // Reflect to the smaller tail probability to avoid cancellation near ±1.
    cg.f32.const(1);
    cg.local.get(magnitude);
    cg.f32.sub();
    cg.f32.const(0.5);
    cg.f32.mul();
    cg.call(log);
    cg.f32.neg();
    cg.f32.sqrt();

    // The square root is below 5 for every float32 input in the open domain.
    cg.f32.const(1.6);
    cg.f32.sub();
    cg.local.set(r);
    _poly(cg, r, erfInvCoeffs.tail.numer);
    _poly(cg, r, erfInvCoeffs.tail.denom);
    cg.f32.div();

    cg.f32.const(Math.SQRT1_2);
    cg.f32.mul();
    cg.local.get(0);
    cg.f32.copysign();
  });
}

/**
 * Threefry2x32 pseudorandom number generator.
 *
 * Takes two 32-bit keys and two 32-bit counters as input,
 * returns two 32-bit pseudorandom values.
 */
export function wasm_threefry2x32(cg: CodeGenerator): number {
  return cg.function([cg.i32, cg.i32, cg.i32, cg.i32], [cg.i32, cg.i32], () => {
    const ks0 = cg.local.declare(cg.i32);
    const ks1 = cg.local.declare(cg.i32);
    const ks2 = cg.local.declare(cg.i32);
    const x0 = cg.local.declare(cg.i32);
    const x1 = cg.local.declare(cg.i32);

    // x0 += x1; x1 = rotl(x1, rot) ^ x0
    const mix = (rot: number) => {
      cg.local.get(x0);
      cg.local.get(x1);
      cg.i32.add();
      cg.local.set(x0);
      cg.local.get(x1);
      cg.i32.const(rot);
      cg.i32.rotl();
      cg.local.get(x0);
      cg.i32.xor();
      cg.local.set(x1);
    };

    // x0 += k0; x1 += k1 + round
    const keySchedule = (k0: number, k1: number, round: number) => {
      cg.local.get(x0);
      cg.local.get(k0);
      cg.i32.add();
      cg.local.set(x0);
      cg.local.get(x1);
      cg.local.get(k1);
      cg.i32.add();
      cg.i32.const(round);
      cg.i32.add();
      cg.local.set(x1);
    };

    // Key schedule: ks0 = key0; ks1 = key1; ks2 = key0 ^ key1 ^ 0x1BD11BDA
    cg.local.get(0);
    cg.local.set(ks0);
    cg.local.get(1);
    cg.local.set(ks1);
    cg.local.get(0);
    cg.local.get(1);
    cg.i32.xor();
    cg.i32.const(0x1bd11bda);
    cg.i32.xor();
    cg.local.set(ks2);

    // x0 = ctr0 + ks0; x1 = ctr1 + ks1
    cg.local.get(2); // ctr0
    cg.local.get(ks0);
    cg.i32.add();
    cg.local.set(x0);
    cg.local.get(3); // ctr1
    cg.local.get(ks1);
    cg.i32.add();
    cg.local.set(x1);

    // Round 1
    (mix(13), mix(15), mix(26), mix(6));
    keySchedule(ks1, ks2, 1);

    // Round 2
    (mix(17), mix(29), mix(16), mix(24));
    keySchedule(ks2, ks0, 2);

    // Round 3
    (mix(13), mix(15), mix(26), mix(6));
    keySchedule(ks0, ks1, 3);

    // Round 4
    (mix(17), mix(29), mix(16), mix(24));
    keySchedule(ks1, ks2, 4);

    // Round 5
    (mix(13), mix(15), mix(26), mix(6));
    keySchedule(ks2, ks0, 5);

    // Return x0 and x1
    cg.local.get(x0);
    cg.local.get(x1);
  });
}
