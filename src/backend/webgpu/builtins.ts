import { erfCoeffs, erfInvCoeffs } from "../../alu";
import { floatLiteral } from "../../utils";

function horner(variable: string, coeffs: number[]): string {
  return coeffs
    .map(floatLiteral)
    .reduceRight((p, c) => `fma(${p}, ${variable}, ${c})`);
}

// Port of the JavaScript `threefry2x32()` function, see alu.ts for details.
export const threefrySrc = `
fn threefry2x32(key: vec2<u32>, ctr: vec2<u32>) -> vec2<u32> {
  let ks0: u32 = key.x;
  let ks1: u32 = key.y;
  let ks2: u32 = ks0 ^ ks1 ^ 0x1BD11BDAu;

  var x0: u32 = ctr.x + ks0;
  var x1: u32 = ctr.y + ks1;

  x0 += x1; x1 = (x1 << 13u) | (x1 >> 19u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 15u) | (x1 >> 17u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 26u) | (x1 >> 6u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 6u) | (x1 >> 26u); x1 ^= x0;
  x0 += ks1;
  x1 += ks2 + 1u;

  x0 += x1; x1 = (x1 << 17u) | (x1 >> 15u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 29u) | (x1 >> 3u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 16u) | (x1 >> 16u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 24u) | (x1 >> 8u); x1 ^= x0;
  x0 += ks2;
  x1 += ks0 + 2u;

  x0 += x1; x1 = (x1 << 13u) | (x1 >> 19u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 15u) | (x1 >> 17u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 26u) | (x1 >> 6u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 6u) | (x1 >> 26u); x1 ^= x0;
  x0 += ks0;
  x1 += ks1 + 3u;

  x0 += x1; x1 = (x1 << 17u) | (x1 >> 15u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 29u) | (x1 >> 3u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 16u) | (x1 >> 16u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 24u) | (x1 >> 8u); x1 ^= x0;
  x0 += ks1;
  x1 += ks2 + 4u;

  x0 += x1; x1 = (x1 << 13u) | (x1 >> 19u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 15u) | (x1 >> 17u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 26u) | (x1 >> 6u); x1 ^= x0;
  x0 += x1; x1 = (x1 << 6u) | (x1 >> 26u); x1 ^= x0;
  x0 += ks2;
  x1 += ks0 + 5u;

  return vec2<u32>(x0, x1);
}`;

// Port of the JavaScript `erf()` and `erfc()` functions, see alu.ts for details.
export const erfSrc = `
fn erf(x: f32) -> f32 {
  let t = 1.0 / (1.0 + ${floatLiteral(erfCoeffs.p)} * abs(x));
  let P_t = ${horner("t", erfCoeffs.poly)} * t;
  return sign(x) * (1.0 - P_t * exp(-x * x));
}
fn erfc(x: f32) -> f32 {
  let t = 1.0 / (1.0 + ${floatLiteral(erfCoeffs.p)} * abs(x));
  let P_t = ${horner("t", erfCoeffs.poly)} * t;
  let E = P_t * exp(-x * x);
  return select(2.0 - E, E, x >= 0.0);
}`;

// Port of AS 241. The far-tail region is beyond the largest float32 input below 1.
export const erfInvSrc = `
fn erfinv(x: f32) -> f32 {
  let bits = bitcast<u32>(x);
  let magnitude = bits & 0x7fffffffu;
  let sign_bit = bits & 0x80000000u;
  if (magnitude > 0x3f800000u) {
    return nan();
  }
  if (magnitude == 0x3f800000u) {
    return bitcast<f32>(sign_bit | 0x7f800000u);
  }

  let abs_x = bitcast<f32>(magnitude);
  var result: f32;
  if (abs_x < 0.85) {
    let q = 0.5 * abs_x;
    let r = 0.180625 - q * q;
    let numerator = ${horner("r", erfInvCoeffs.center.numer)};
    let denominator = ${horner("r", erfInvCoeffs.center.denom)};
    result = abs_x * ((numerator / denominator) * ${Math.SQRT1_2 / 2});
  } else {
    let r = sqrt(-log(0.5 * (1.0 - abs_x))) - 1.6;
    let numerator = ${horner("r", erfInvCoeffs.tail.numer)};
    let denominator = ${horner("r", erfInvCoeffs.tail.denom)};
    result = (numerator / denominator) * ${Math.SQRT1_2};
  }
  return bitcast<f32>(sign_bit | bitcast<u32>(result));
}`;
