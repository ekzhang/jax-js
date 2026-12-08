import { expect, suite, test } from "vitest";

import { hasWasmFeature } from "./featureProbe";
import { CodeGenerator } from "./wasmblr";

suite("CodeGenerator", () => {
  test("assembles the add() function", async () => {
    const cg = new CodeGenerator();

    const addFunc = cg.function([cg.f32, cg.f32], [cg.f32], () => {
      cg.local.get(0);
      cg.local.get(1);
      cg.f32.add();
    });
    cg.export(addFunc, "add");

    const wasmBytes = cg.finish();
    const { instance } = await WebAssembly.instantiate(wasmBytes);
    const { add } = instance.exports as { add(a: number, b: number): number };

    expect(add(1, 2)).toBe(3);
    expect(add(3.5, 4.6)).toBeCloseTo(8.1, 5);
  });

  test("assembles f64 add function", async () => {
    const cg = new CodeGenerator();

    const addFunc = cg.function([cg.f64, cg.f64], [cg.f64], () => {
      cg.local.get(0);
      cg.local.get(1);
      cg.f64.add();
    });
    cg.export(addFunc, "add");

    const wasmBytes = cg.finish();
    const { instance } = await WebAssembly.instantiate(wasmBytes);
    const { add } = instance.exports as { add(a: number, b: number): number };

    expect(add(1, 2)).toBe(3);
    expect(add(3.5, 4.6)).toBeCloseTo(8.1, 10);
    // Test f64 precision beyond f32 range
    expect(add(1e-15, 2e-15)).toBeCloseTo(3e-15, 25);
  });

  test("reinterprets f64 exponent bits through i64", async () => {
    const cg = new CodeGenerator();
    const fromExponent = cg.function([cg.i32], [cg.f64], () => {
      cg.local.get(0);
      cg.i64.extend_i32_s();
      cg.i64.const(-1023n);
      cg.i64.sub();
      cg.i64.const(52n);
      cg.i64.shl();
      cg.f64.reinterpret_i64();
    });
    const toExponent = cg.function([cg.f64], [cg.i32], () => {
      cg.local.get(0);
      cg.i64.reinterpret_f64();
      cg.i64.const(52n);
      cg.i64.shr_u();
      cg.i32.wrap_i64();
    });
    const negativeZero = cg.function([], [cg.f64], () => {
      cg.i64.const(0x8000000000000000n);
      cg.f64.reinterpret_i64();
    });
    cg.export(fromExponent, "fromExponent");
    cg.export(toExponent, "toExponent");
    cg.export(negativeZero, "negativeZero");

    const { instance } = await WebAssembly.instantiate(cg.finish());
    const wasm = instance.exports as {
      fromExponent(exponent: number): number;
      toExponent(value: number): number;
      negativeZero(): number;
    };
    expect(wasm.fromExponent(-1022)).toBe(2 ** -1022);
    expect(wasm.fromExponent(1023)).toBe(2 ** 1023);
    expect(wasm.toExponent(2 ** 1023)).toBe(2046);
    expect(wasm.negativeZero()).toBe(-0);
    expect(wasm.toExponent(-0)).toBe(2048);
  });

  test("assembles recursive factorial", async () => {
    const cg = new CodeGenerator();

    const factorialFunc = cg.function([cg.f32], [cg.f32], () => {
      cg.local.get(0);
      cg.f32.const(1.0);
      cg.f32.lt();
      cg.if(cg.f32); // base case
      {
        cg.f32.const(1.0);
      }
      cg.else();
      {
        cg.local.get(0);
        cg.local.get(0);
        cg.f32.const(1.0);
        cg.f32.sub();
        cg.call(factorialFunc);
        cg.f32.mul();
      }
      cg.end();
    });
    cg.export(factorialFunc, "factorial");

    const wasmBytes = cg.finish();
    const { instance } = await WebAssembly.instantiate(wasmBytes);
    const { factorial } = instance.exports as { factorial(x: number): number };

    expect(factorial(0)).toBe(1);
    expect(factorial(1)).toBe(1);
    expect(factorial(2)).toBe(2);
    expect(factorial(3)).toBe(6);
    expect(factorial(7)).toBe(5040);
  });

  test("can run SIMD on f32x4", async () => {
    const cg = new CodeGenerator();

    cg.memory.pages(1).export("memory");

    const vectorSumFunc = cg.function([cg.i32], [cg.f32], () => {
      const vec = cg.local.declare(cg.f32x4);
      const i = cg.local.declare(cg.i32);

      // All locals are initialized to zero in Wasm.
      // cg.i32.const(0); cg.local.set(i);
      // cg.f32.const(0); cg.f32x4.splat(); cg.local.set(vec);

      cg.loop(cg.void);
      {
        // if (i >= length) break;
        cg.block(cg.void);
        cg.local.get(i);
        cg.local.get(0);
        cg.i32.ge_u();
        cg.br_if(0);

        // vec += array[i..i+4];
        cg.local.get(i);
        cg.i32.const(4); // number of bytes per f32 element
        cg.i32.mul();
        cg.f32x4.load(4);
        cg.local.get(vec);
        cg.f32x4.add();
        cg.local.set(vec);

        // i += 4;
        cg.local.get(i);
        cg.i32.const(4);
        cg.i32.add();
        cg.local.set(i);

        cg.br(1); // continue loop
        cg.end();
      }
      cg.end();

      cg.f32.const(0);
      for (let i = 0; i < 4; i++) {
        cg.local.get(vec);
        cg.f32x4.extract_lane(i);
        cg.f32.add();
      }
    });
    cg.export(vectorSumFunc, "vectorSum");

    const wasmBytes = cg.finish();
    const { instance } = await WebAssembly.instantiate(wasmBytes);

    const { memory, vectorSum } = instance.exports as {
      memory: WebAssembly.Memory;
      vectorSum: (length: number) => number;
    };
    new Float32Array(memory.buffer).set([1, 2, 3, 4, 5, 6, 7, 8]);
    const result = vectorSum(8);
    expect(result).toBe(36);
  });

  test("assembles exported memory with min and max pages", () => {
    const cg = new CodeGenerator();
    cg.memory.pages(1, 2).export("memory");

    const noopFunc = cg.function([], [], () => {});
    cg.export(noopFunc, "noop");

    const wasmBytes = cg.finish();
    expect(WebAssembly.validate(wasmBytes)).toBe(true);

    const instance = new WebAssembly.Instance(
      new WebAssembly.Module(wasmBytes),
    );
    const { memory, noop } = instance.exports as {
      memory: WebAssembly.Memory;
      noop: () => void;
    };
    expect(memory.buffer.byteLength).toBe(65536);
    expect(noop()).toBeUndefined();
  });

  test("can run relaxed SIMD madd and nmadd on f32x4", async () => {
    if (!hasWasmFeature("relaxed-madd")) return;

    const cg = new CodeGenerator();
    cg.memory.pages(1).export("memory");

    const maddFunc = cg.function([cg.i32, cg.i32, cg.i32, cg.i32], [], () => {
      cg.local.get(3); // dst
      cg.local.get(0); // a
      cg.f32x4.load(4);
      cg.local.get(1); // b
      cg.f32x4.load(4);
      cg.local.get(2); // c
      cg.f32x4.load(4);
      cg.f32x4.relaxed_madd();
      cg.v128.store(4);
    });
    cg.export(maddFunc, "madd");

    const nmaddFunc = cg.function([cg.i32, cg.i32, cg.i32, cg.i32], [], () => {
      cg.local.get(3); // dst
      cg.local.get(0); // a
      cg.f32x4.load(4);
      cg.local.get(1); // b
      cg.f32x4.load(4);
      cg.local.get(2); // c
      cg.f32x4.load(4);
      cg.f32x4.relaxed_nmadd();
      cg.v128.store(4);
    });
    cg.export(nmaddFunc, "nmadd");

    const wasmBytes = cg.finish();
    const { instance } = await WebAssembly.instantiate(wasmBytes);
    const { memory, madd, nmadd } = instance.exports as {
      memory: WebAssembly.Memory;
      madd: (a: number, b: number, c: number, dst: number) => void;
      nmadd: (a: number, b: number, c: number, dst: number) => void;
    };

    const values = new Float32Array(memory.buffer);
    values.set([2, 3, 4, 5], 0);
    values.set([10, 20, 30, 40], 4);
    values.set([1, 2, 3, 5], 8);

    madd(0, 16, 32, 48);
    nmadd(0, 16, 32, 64);

    expect([...values.slice(12, 16)]).toEqual([21, 62, 123, 205]);
    expect([...values.slice(16, 20)]).toEqual([-19, -58, -117, -195]);
  });

  test("select() wasm operation", () => {
    const cg = new CodeGenerator();

    const selectFunc = cg.function([cg.i32, cg.i32, cg.i32], [cg.i32], () => {
      cg.local.get(1); // true value
      cg.local.get(2); // false value
      cg.local.get(0); // condition
      cg.select();
    });
    cg.export(selectFunc, "select");

    const wasmBytes = cg.finish();
    const instance = new WebAssembly.Instance(
      new WebAssembly.Module(wasmBytes),
    );
    const { select } = instance.exports as {
      select(condition: number, trueValue: number, falseValue: number): number;
    };
    expect(select(1, 10, 20)).toBe(10);
    expect(select(0, 10, 20)).toBe(20);
  });

  test("can import and call JavaScript functions", () => {
    const cg = new CodeGenerator();

    const importedAdd = cg.importFunction(
      "env",
      "jsAdd",
      [cg.f32, cg.f32],
      [cg.f32],
    );

    const wrapperFunc = cg.function([cg.f32, cg.f32], [cg.f32], () => {
      cg.local.get(0);
      cg.local.get(1);
      cg.call(importedAdd);
    });
    cg.export(wrapperFunc, "callImported");

    const wasmBytes = cg.finish();
    const instance = new WebAssembly.Instance(
      new WebAssembly.Module(wasmBytes),
      { env: { jsAdd: (a: number, b: number) => a + b + 1 } },
    );
    const { callImported } = instance.exports as {
      callImported(a: number, b: number): number;
    };

    expect(callImported(2, 3)).toBe(6); // 2 + 3 + 1
    expect(callImported(5.5, 4.5)).toBe(11); // 5.5 + 4.5 + 1
  });

  test("i32x4.trunc_sat_f32x4_s converts f32x4 to i32x4", async () => {
    const cg = new CodeGenerator();
    cg.memory.pages(1).export("memory");

    // Loads 4 floats from memory, truncates to i32x4, stores back
    const func = cg.function([cg.i32, cg.i32], [], () => {
      cg.local.get(1); // dst addr (pushed first for store)
      cg.local.get(0); // src addr
      cg.v128.load(4);
      cg.i32x4.trunc_sat_f32x4_s();
      cg.v128.store(4);
    });
    cg.export(func, "truncSat");

    const wasmBytes = cg.finish();
    const { instance } = await WebAssembly.instantiate(wasmBytes);
    const { memory, truncSat } = instance.exports as {
      memory: WebAssembly.Memory;
      truncSat: (src: number, dst: number) => void;
    };

    new Float32Array(memory.buffer).set([1.9, -2.7, 3.1, -4.8]);
    truncSat(0, 16);
    const result = new Int32Array(memory.buffer, 16, 4);
    expect([...result]).toEqual([1, -2, 3, -4]);
  });

  test("f32x4.convert_i32x4_s converts i32x4 to f32x4", async () => {
    const cg = new CodeGenerator();
    cg.memory.pages(1).export("memory");

    // Loads 4 ints from memory, converts to f32x4, stores back
    const func = cg.function([cg.i32, cg.i32], [], () => {
      cg.local.get(1); // dst addr (pushed first for store)
      cg.local.get(0); // src addr
      cg.v128.load(4);
      cg.f32x4.convert_i32x4_s();
      cg.v128.store(4);
    });
    cg.export(func, "convert");

    const wasmBytes = cg.finish();
    const { instance } = await WebAssembly.instantiate(wasmBytes);
    const { memory, convert } = instance.exports as {
      memory: WebAssembly.Memory;
      convert: (src: number, dst: number) => void;
    };

    new Int32Array(memory.buffer).set([1, -2, 3, -4]);
    convert(0, 16);
    const result = new Float32Array(memory.buffer, 16, 4);
    expect([...result]).toEqual([1, -2, 3, -4]);
  });
});
