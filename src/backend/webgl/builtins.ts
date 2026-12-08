import { erfCoeffs, erfInvCoeffs } from "../../alu";
import { floatLiteral } from "../../utils";

function horner(variable: string, coeffs: number[]): string {
  return coeffs
    .map(floatLiteral)
    .reduceRight((p, c) => `(${p} * ${variable} + ${c})`);
}

// Port of the JavaScript `threefry2x32()` function, see alu.ts for details.
export const threefrySrc = `
uvec2 threefry2x32(uvec2 key, uvec2 ctr) {
  uint ks0 = key.x;
  uint ks1 = key.y;
  uint ks2 = ks0 ^ ks1 ^ 0x1BD11BDAu;

  uint x0 = ctr.x + ks0;
  uint x1 = ctr.y + ks1;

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

  return uvec2(x0, x1);
}`;

// Port of the JavaScript `erf()` and `erfc()` functions, see alu.ts for details.
// GLSL ES 3.0 doesn't have fma(), so we use regular multiply-add.
export const erfSrc = `
float erf(float x) {
  float t = 1.0 / (1.0 + ${floatLiteral(erfCoeffs.p)} * abs(x));
  float P_t = ${horner("t", erfCoeffs.poly)} * t;
  return sign(x) * (1.0 - P_t * exp(-x * x));
}
float erfc(float x) {
  float t = 1.0 / (1.0 + ${floatLiteral(erfCoeffs.p)} * abs(x));
  float P_t = ${horner("t", erfCoeffs.poly)} * t;
  float E = P_t * exp(-x * x);
  return x >= 0.0 ? E : 2.0 - E;
}`;

// Port of AS 241. The far-tail region is beyond the largest float32 input below 1.
export const erfInvSrc = `
float erfinv(float x) {
  uint bits = floatBitsToUint(x);
  uint magnitude = bits & 0x7fffffffu;
  uint sign_bit = bits & 0x80000000u;
  if (magnitude > 0x3f800000u) {
    return uintBitsToFloat(0x7fc00000u);
  }
  if (magnitude == 0x3f800000u) {
    return uintBitsToFloat(sign_bit | 0x7f800000u);
  }

  float abs_x = uintBitsToFloat(magnitude);
  float result;
  if (abs_x < 0.85) {
    float q = 0.5 * abs_x;
    float r = 0.180625 - q * q;
    float numerator = ${horner("r", erfInvCoeffs.center.numer)};
    float denominator = ${horner("r", erfInvCoeffs.center.denom)};
    result = abs_x * ((numerator / denominator) * ${Math.SQRT1_2 / 2});
  } else {
    float r = sqrt(-log(0.5 * (1.0 - abs_x))) - 1.6;
    float numerator = ${horner("r", erfInvCoeffs.tail.numer)};
    float denominator = ${horner("r", erfInvCoeffs.tail.denom)};
    result = (numerator / denominator) * ${Math.SQRT1_2};
  }
  return uintBitsToFloat(sign_bit | floatBitsToUint(result));
}`;

// Compare encodings so subnormals and signed zeros never enter float arithmetic.
export const nextafterSrc = `
float nextafter_f32(float x, float y) {
  uint x_bits = floatBitsToUint(x);
  uint y_bits = floatBitsToUint(y);
  uint x_magnitude = x_bits & 0x7fffffffu;
  uint y_magnitude = y_bits & 0x7fffffffu;
  if (x_magnitude > 0x7f800000u || y_magnitude > 0x7f800000u) {
    return uintBitsToFloat(0x7fc00000u);
  }
  if (x_bits == y_bits || (x_magnitude | y_magnitude) == 0u) {
    return y;
  }
  if (x_magnitude == 0u) {
    return uintBitsToFloat((y_bits & 0x80000000u) | 1u);
  }
  bool away = ((x_bits ^ y_bits) & 0x80000000u) == 0u && x_magnitude < y_magnitude;
  return uintBitsToFloat(away ? x_bits + 1u : x_bits - 1u);
}`;

// GLSL ES 3.00 does not provide bitCount(), unlike desktop GLSL.
export const bitCountSrc = `
int bitCountFallback(uint value) {
  value = value - ((value >> 1u) & 0x55555555u);
  value = (value & 0x33333333u) + ((value >> 2u) & 0x33333333u);
  value = (value + (value >> 4u)) & 0x0f0f0f0fu;
  value = value + (value >> 8u);
  value = value + (value >> 16u);
  return int(value & 0x3fu);
}
int bitCountFallback(int value) {
  return bitCountFallback(uint(value));
}`;
