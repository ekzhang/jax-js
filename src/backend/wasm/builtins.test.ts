import { expect, test } from "vitest";

import {
  wasm_atan,
  wasm_cos,
  wasm_erf,
  wasm_erfc,
  wasm_exp,
  wasm_log,
  wasm_sin,
  wasm_threefry2x32,
} from "./builtins";
import { CodeGenerator } from "./wasmblr";
import { erf, erfc } from "../../alu";

function relativeError(wasmResult: number, jsResult: number): number {
  return Math.abs(wasmResult - jsResult) / Math.max(Math.abs(jsResult), 1e-3);
}

function ulp32(wasmResult: number, jsResult: number): number {
  const wasmBits = new Uint32Array(new Float32Array([wasmResult]).buffer)[0];
  const jsBits = new Uint32Array(new Float32Array([jsResult]).buffer)[0];
  return Math.abs(wasmBits - jsBits);
}

test("wasm_exp has error within 1 ULP", async () => {
  const cg = new CodeGenerator();

  const expFunc = wasm_exp(cg);
  cg.export(expFunc, "exp");

  const wasmBytes = cg.finish();
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const { exp } = instance.exports as { exp(x: number): number };

  const testValues = [
    -5, -2, -1, -0.5, 0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9, 0.99,
    1, 2, 3, 5, 10,
  ];
  for (const x of testValues) {
    expect(ulp32(exp(x), Math.exp(x))).toBeLessThanOrEqual(1);
  }

  // Test edge cases
  expect(exp(Infinity)).toBe(Infinity);
  expect(exp(-Infinity)).toBe(0);
  expect(exp(NaN)).toBeNaN();

  // Check representable results near overflow and through the subnormal range.
  for (const x of [88.5, -90, -103.5, -104]) {
    expect(exp(x)).toBe(Math.fround(Math.exp(x)));
  }
  for (const x of [-80, -60.75, 32, 60.75, 80]) {
    expect(ulp32(exp(x), Math.exp(x))).toBeLessThanOrEqual(1);
  }
});

test("wasm_log has error within 1 ULP", async () => {
  const cg = new CodeGenerator();

  const logFunc = wasm_log(cg);
  cg.export(logFunc, "log");

  const wasmBytes = cg.finish();
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const { log } = instance.exports as { log(x: number): number };

  const testValues = [0.01, 0.1, 0.5, 1, 1.5, 2, Math.E, 5, 10, 100];
  for (const x of testValues) {
    expect(ulp32(log(x), Math.log(x))).toBeLessThanOrEqual(1);
  }

  // Test edge cases: log(x < 0) should return NaN
  expect(log(-1)).toBeNaN();
  expect(log(0)).toBe(-Infinity);
  expect(log(-0)).toBe(-Infinity);
  expect(log(Infinity)).toBe(Infinity);
  expect(log(NaN)).toBeNaN();

  for (const x of [1 - 2 ** -24, 1 + 2 ** -23, 2 ** -149, 2 ** -130]) {
    expect(ulp32(log(x), Math.log(x))).toBeLessThanOrEqual(1);
  }
});

test("wasm_sin/wasm_cos have error within 2 ULP", async () => {
  const cg = new CodeGenerator();
  cg.export(wasm_sin(cg), "sin");
  cg.export(wasm_cos(cg), "cos");

  const { instance } = await WebAssembly.instantiate(cg.finish());
  const { sin, cos } = instance.exports as {
    sin(x: number): number;
    cos(x: number): number;
  };

  const values = [
    2 ** -149,
    2 ** -126,
    1e-6,
    0.1,
    Math.PI / 6,
    Math.PI / 4,
    Math.PI / 3,
    5,
    10,
    99.7,
    1000,
    1e6,
    1e8,
    4e8,
  ];
  // Adjacent floats near multiples of pi/2 expose reduction errors.
  const float = new Float32Array(1);
  const bits = new Uint32Array(float.buffer);
  for (const multiple of [1, 2, 3, 4, 128, 1024, 1564863]) {
    float[0] = (multiple * Math.PI) / 2;
    const center = bits[0];
    for (const offset of [-2, -1, 0, 1, 2]) {
      bits[0] = center + offset;
      values.push(float[0]);
    }
  }
  // Include the two float32 inputs immediately below the reduction limit.
  float[0] = 2 ** 28 * (Math.PI / 2);
  for (let i = 0; i < 2; i++) {
    bits[0]--;
    values.push(float[0]);
  }

  for (const x of values) {
    for (const sign of [1, -1]) {
      const input = Math.fround(sign * x);
      expect(
        ulp32(sin(input), Math.sin(input)),
        `sin(${input})`,
      ).toBeLessThanOrEqual(2);
      expect(
        ulp32(cos(input), Math.cos(input)),
        `cos(${input})`,
      ).toBeLessThanOrEqual(2);
    }
  }

  expect(sin(0)).toBe(0);
  expect(sin(-0)).toBe(-0);
  expect(cos(0)).toBe(1);
  expect(cos(-0)).toBe(1);
  for (const x of [Infinity, -Infinity, NaN]) {
    expect(sin(x)).toBeNaN();
    expect(cos(x)).toBeNaN();
  }
});

test("wasm_atan has error within 2 ULP", async () => {
  const cg = new CodeGenerator();

  const atanFunc = wasm_atan(cg);
  cg.export(atanFunc, "atan");

  const wasmBytes = cg.finish();
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const { atan } = instance.exports as { atan(x: number): number };

  // Test a range of values including critical points
  const testValues = [
    -1000, -100, -50, -10, -5, -2, -1, -0.5, -0.1, -0.01, 0, 0.01, 0.1, 0.5, 1,
    2, 5, 10, 50, 100, 1000,
  ];

  for (const x of testValues) {
    const input = Math.fround(x);
    expect(ulp32(atan(input), Math.atan(input))).toBeLessThanOrEqual(2);
  }

  // Check the switch to the reciprocal form and its neighboring floats.
  for (const x of [1 - 2 ** -24, 1, 1 + 2 ** -23]) {
    expect(atan(x)).toBe(Math.fround(Math.atan(x)));
    expect(atan(-x)).toBe(Math.fround(Math.atan(-x)));
  }

  expect(atan(0)).toBe(0);
  expect(atan(-0)).toBe(-0);
  expect(atan(Infinity)).toBeCloseTo(Math.PI / 2);
  expect(atan(-Infinity)).toBeCloseTo(-Math.PI / 2);
  expect(atan(NaN)).toBeNaN();
});

test("wasm_erf has relative error < 2e-6", async () => {
  const cg = new CodeGenerator();

  const erfFunc = wasm_erf(cg, wasm_exp(cg));
  cg.export(erfFunc, "erf");

  const wasmBytes = cg.finish();
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const { erf: wasmErf } = instance.exports as { erf(x: number): number };

  const testValues = [-3, -2, -1, -0.5, -0.1, 0, 0.01, 0.1, 0.5, 1, 2, 3];

  for (const x of testValues) {
    expect(relativeError(wasmErf(x), erf(x))).toBeLessThan(2e-6);
  }

  expect(wasmErf(Infinity)).toBe(1);
  expect(wasmErf(-Infinity)).toBe(-1);
  expect(wasmErf(NaN)).toBeNaN();
});

test("wasm_erfc has relative error < 2e-7", async () => {
  const cg = new CodeGenerator();

  const erfcFunc = wasm_erfc(cg, wasm_exp(cg));
  cg.export(erfcFunc, "erfc");

  const wasmBytes = cg.finish();
  const { instance } = await WebAssembly.instantiate(wasmBytes);
  const { erfc: wasmErfc } = instance.exports as { erfc(x: number): number };

  const testValues = [-3, -2, -1, -0.5, -0.1, 0, 0.01, 0.1, 0.5, 1, 2, 3];

  for (const x of testValues) {
    expect(relativeError(wasmErfc(x), erfc(x))).toBeLessThan(2e-7);
  }

  expect(wasmErfc(Infinity)).toBe(0);
  expect(wasmErfc(-Infinity)).toBe(2);
  expect(wasmErfc(NaN)).toBeNaN();
});

test("wasm_threefry2x32 produces expected results", async () => {
  const cg = new CodeGenerator();

  const threefryFunc = wasm_threefry2x32(cg);
  cg.export(threefryFunc, "threefry2x32");

  const wasmBytes = cg.finish();
  const { instance } = await WebAssembly.instantiate(wasmBytes);

  const threefry2x32 = instance.exports.threefry2x32 as CallableFunction;

  // Test known vector: all zeros input
  const result0 = threefry2x32(0, 0, 0, 0) as [number, number];
  expect(Array.isArray(result0)).toBe(true);
  expect(result0).toHaveLength(2);

  // Convert to unsigned 32-bit for comparison
  const x0 = result0[0] >>> 0; // Convert to unsigned 32-bit
  const x1 = result0[1] >>> 0;

  expect(x0).toBe(1797259609);
  expect(x1).toBe(2579123966);

  // Test that different inputs produce different outputs
  const result1 = threefry2x32(0, 0, 0, 0) as [number, number];
  const result2 = threefry2x32(0, 0, 0, 1) as [number, number];
  const result3 = threefry2x32(1, 0, 0, 0) as [number, number];

  expect(result1).not.toEqual(result2);
  expect(result1).not.toEqual(result3);
  expect(result2).not.toEqual(result3);

  // Test with non-zero keys
  const result4 = threefry2x32(
    0xdeadbeef,
    0xcafebabe,
    0x12345678,
    0x87654321,
  ) as [number, number];
  expect(Array.isArray(result4)).toBe(true);
  expect(result4).toHaveLength(2);
});
