import { beforeEach, expect, suite, test } from "vitest";

import { hasStrictNumerics } from "../../test/setup";
import { DType } from "../alu";
import { defaultDevice, devices, init } from "../backend";
import { ScatterOp } from "../routine";
import { arange, array, eye, Array as JaxArray, ones, zeros } from "./array";
import { reshape, scatter, shrink } from "./core";

const devicesAvailable = await init();

suite.each(devices)("device:%s", (device) => {
  const skipped = !devicesAvailable.includes(device);

  beforeEach(({ skip }) => {
    if (skipped) skip();
    defaultDevice(device);
  });

  test("can construct zeros()", async () => {
    const ar = zeros([3, 3]);
    expect(ar.shape).toEqual([3, 3]);
    expect(ar.dtype).toEqual("float32");
    expect(await ar.ref.data()).toEqual(
      new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    expect(await ar.ref.transpose().data()).toEqual(
      new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    expect(ar.transpose().dataSync()).toEqual(
      new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
  });

  test("can construct ones()", async () => {
    const ar = ones([2, 2]);
    expect(ar.shape).toEqual([2, 2]);
    expect(ar.dtype).toEqual("float32");
    expect(await ar.data()).toEqual(new Float32Array([1, 1, 1, 1]));
  });

  test("can add two arrays", async () => {
    const ar1 = ones([2, 2]);
    const ar2 = ones([2, 2]);
    const ar3 = ar1.add(ar2);
    expect(ar3.shape).toEqual([2, 2]);
    expect(ar3.dtype).toEqual("float32");
    expect(await ar3.data()).toEqual(new Float32Array([2, 2, 2, 2]));
  });

  if (device !== "webgl") {
    test("scatter maps multiple indexed axes", () => {
      const result = scatter(
        array([
          [10, 20],
          [30, 40],
          [50, 60],
        ]),
        [
          array([1, 3], { dtype: DType.Int32 }),
          array([0, 1], { dtype: DType.Int32 }),
        ],
        {
          op: ScatterOp.Update,
          shape: [2, 3, 4],
          axis: [2, 0],
          outDim: 1,
          uniqueIndices: true,
        },
      ) as JaxArray;
      expect(result.js()).toEqual([
        [
          [0, 10, 0, 0],
          [0, 30, 0, 0],
          [0, 50, 0, 0],
        ],
        [
          [0, 0, 0, 20],
          [0, 0, 0, 40],
          [0, 0, 0, 60],
        ],
      ]);
    });

    test("scatter reads only its view of a larger buffer", () => {
      // Row 0 of a [3, 2] array is contiguous at offset 0, so it is passed to
      // the routine as the whole buffer.
      const rows = array([
        [1, 2],
        [3, 4],
        [5, 6],
      ]);
      const row0 = reshape(
        shrink(rows, [
          [0, 1],
          [0, 2],
        ]),
        [2],
      );
      const result = scatter(row0, [array([0, 1], { dtype: DType.Int32 })], {
        op: ScatterOp.Update,
        shape: [2],
        axis: [0],
        outDim: 0,
        uniqueIndices: true,
      }) as JaxArray;
      expect(result.js()).toEqual([1, 2]);
    });

    test("scatterAdd sums repeated indices", async () => {
      const result = scatter(
        array([1, 2, 3]),
        [array([1, 1, 3], { dtype: DType.Int32 })],
        {
          op: ScatterOp.Add,
          shape: [4],
          axis: [0],
          outDim: 0,
          uniqueIndices: false,
        },
      ) as JaxArray;
      expect(Array.from(await result.data())).toEqual([0, 3, 0, 3]);
    });

    if (device === "cpu" || device === "webgpu") {
      test("scatterAdd preserves adjacent float16 destinations", () => {
        const result = scatter(
          array([1, 2, 3, 4], { dtype: DType.Float16 }),
          [array([0, 1, 0, 1], { dtype: DType.Int32 })],
          {
            op: ScatterOp.Add,
            shape: [2],
            axis: [0],
            outDim: 0,
            uniqueIndices: false,
          },
        ) as JaxArray;
        expect(result.js()).toEqual([4, 6]);
      });
    }

    test.each([
      [DType.Int32, [1, 2, 3], [0, 3, 0, 3]],
      [DType.Uint32, [1, 2, 3], [0, 3, 0, 3]],
      [DType.Bool, [false, true, true], [false, true, false, true]],
    ])("scatterAdd supports %s", (dtype, updates, expected) => {
      const result = scatter(
        array(updates, { dtype }),
        [array([1, 1, 3], { dtype: DType.Int32 })],
        {
          op: ScatterOp.Add,
          shape: [4],
          axis: [0],
          outDim: 0,
          uniqueIndices: false,
        },
      ) as JaxArray;
      expect(result.js()).toEqual(expected);
    });

    test("scatterAdd accepts a unique-index promise", () => {
      const result = scatter(
        array([10, 20, 30]),
        [array([3, 0, 2], { dtype: DType.Int32 })],
        {
          op: ScatterOp.Add,
          shape: [4],
          axis: [0],
          outDim: 0,
          uniqueIndices: true,
        },
      ) as JaxArray;
      expect(result.js()).toEqual([20, 0, 30, 10]);
    });

    test("scatterAdd broadcasts index arrays", () => {
      const result = scatter(
        array([
          [1, 2, 3],
          [4, 5, 6],
        ]),
        [
          array([[0], [2]], { dtype: DType.Int32 }),
          array([[0, 1, 1]], { dtype: DType.Int32 }),
        ],
        {
          op: ScatterOp.Add,
          shape: [3, 4],
          axis: [0, 1],
          outDim: 0,
          uniqueIndices: false,
        },
      ) as JaxArray;
      expect(result.js()).toEqual([
        [1, 5, 0, 0],
        [0, 0, 0, 0],
        [4, 11, 0, 0],
      ]);
    });

    test.each([
      [2000, 398], // a few updates per output
      [4096, 8], // hundreds of updates per output
      [3000, 1], // every update on one output
      [1 << 20, 1024], // about a thousand updates on each of many outputs
    ])(
      "float32 scatterAdd of %i updates into %i outputs adds in update order",
      async (numUpdates, numOutputs) => {
        // Magnitudes from 1e-3 to 1e3, so the order of additions matters.
        const updates = Array.from(
          { length: numUpdates },
          (_, i) =>
            ((((i * 2654435761) % 1997) - 998) / 7) * 10 ** ((i % 7) - 3),
        );
        // Some indices fall outside the output and are dropped.
        const indices = Array.from(
          { length: numUpdates },
          (_, i) => ((i * 40503) % (numOutputs + 2)) - 1,
        );
        const expected = new Float32Array(numOutputs);
        for (let i = 0; i < numUpdates; i++) {
          const o = indices[i];
          if (o >= 0 && o < numOutputs)
            expected[o] = Math.fround(expected[o] + Math.fround(updates[i]));
        }
        for (let run = 0; run < 10; run++) {
          const result = scatter(
            array(updates),
            [array(indices, { dtype: DType.Int32 })],
            {
              op: ScatterOp.Add,
              shape: [numOutputs],
              axis: [0],
              outDim: 0,
              uniqueIndices: false,
            },
          ) as JaxArray;
          expect(await result.data()).toEqual(expected);
        }
      },
    );
  }

  test("can construct arrays from data", () => {
    const a = array([1, 2, 3, 4]);
    const b = array([10, 5, 2, -8.5]);
    const c = a.mul(b);
    expect(c.shape).toEqual([4]);
    expect(c.dtype).toEqual("float32");
    expect(c.ref.dataSync()).toEqual(new Float32Array([10, 10, 6, -34]));
    expect(c.reshape([2, 2]).transpose().dataSync()).toEqual(
      new Float32Array([10, 6, 10, -34]),
    );
  });

  test("common broadcasting", () => {
    // Start with arrays of shape [2, 2] and [2, 3].
    // Reshape first one to [2, 1, 2] and second one to [2, 3, 1].
    const a = array([
      [1, 22],
      [3, 9],
    ]).reshape([2, 1, 2]);
    const b = array([
      [10, 5, -2],
      [-8, 0, 3],
    ]).reshape([2, 3, 1]);

    // Multiply them together -- outer products of a[i] and b[i].
    const c = a.mul(b);
    expect(c.shape).toEqual([2, 3, 2]);
    expect(c.ref.js()).toEqual([
      [
        [10, 220],
        [5, 110],
        [-2, -44],
      ],
      [
        [-24, -72],
        [0, 0],
        [9, 27],
      ],
    ]);
  });

  test("flatten and ravel", () => {
    const a = array([
      [
        [1, 2],
        [3, 4],
      ],
    ]); // 3D
    expect(a.shape).toEqual([1, 2, 2]);
    expect(a.ref.flatten().js()).toEqual([1, 2, 3, 4]);
    expect(a.ravel().js()).toEqual([1, 2, 3, 4]);
    expect(array(3).flatten().js()).toEqual([3]);
  });

  test("can add array to itself", () => {
    const a = array([1, 2, 3]);
    // Make sure duplicate references don't trip up the backend.
    const b = a.ref.add(a.ref).add(a);
    expect(b.dataSync()).toEqual(new Float32Array([3, 6, 9]));
  });

  test("can coerce array to primitive", () => {
    const a = array(42);
    expect(a.ref).toBeCloseTo(42);

    // https://github.com/microsoft/TypeScript/issues/42218
    expect(+(a.ref as any)).toEqual(42);
    expect((a.ref as any) + 1).toEqual(43);
    expect((a as any) ** 2).toEqual(42 ** 2);
  });

  test("construct bool array", () => {
    const a = array([true, false, true]);
    expect(a.shape).toEqual([3]);
    expect(a.dtype).toEqual("bool");

    expect(a.ref.dataSync()).toEqual(new Int32Array([1, 0, 1]));
    expect(a.ref.js()).toEqual([true, false, true]);

    const b = array([1, 3, 4]);
    expect(b.ref.greater(2).js()).toEqual([false, true, true]);
    expect(b.ref.greater(2).dataSync()).toEqual(new Int32Array([0, 1, 1]));

    expect(b.ref.equal(3).js()).toEqual([false, true, false]);
    expect(b.notEqual(array([2, 3, 4])).js()).toEqual([true, false, false]);
  });

  test("comparison operators async", async () => {
    const x = array([1, 2, 3]);
    expect(await x.ref.greater(2).jsAsync()).toEqual([false, false, true]);
    expect(await x.ref.greaterEqual(2).jsAsync()).toEqual([false, true, true]);
    expect(await x.ref.less(2).jsAsync()).toEqual([true, false, false]);
    expect(await x.ref.lessEqual(2).jsAsync()).toEqual([true, true, false]);
    expect(await x.ref.equal(2).jsAsync()).toEqual([false, true, false]);
    expect(await x.ref.notEqual(2).jsAsync()).toEqual([true, false, true]);
    x.dispose();

    let ar = arange(0, 5000, 1, { dtype: DType.Float32 });
    await ar.ref.data(); // Ensure data is loaded
    ar = ar.add(1);
    const vals = (await ar.less(2500).data()) as Int32Array;
    for (let i = 0; i < vals.length; i++) {
      expect(vals[i]).toEqual(i + 1 < 2500 ? 1 : 0);
    }
  });

  test("comparison ops handle nan", async () => {
    const x = array([NaN, 0]);
    expect(await x.ref.greater(NaN).jsAsync()).toEqual([false, false]);
    expect(await x.ref.less(NaN).jsAsync()).toEqual([false, false]);
    expect(await x.ref.equal(NaN).jsAsync()).toEqual([false, false]);
    expect(await x.ref.notEqual(NaN).jsAsync()).toEqual([true, true]);
    expect(await x.ref.greaterEqual(NaN).jsAsync()).toEqual([false, false]);
    expect(await x.ref.lessEqual(NaN).jsAsync()).toEqual([false, false]);
    x.dispose();
  });

  test("slicing arrays", () => {
    const x = array([
      [1, 2, 3],
      [4, 5, 6],
    ]);

    // Basic slicing and element access.
    expect(x.ref.slice(0, 0).js()).toEqual(1);
    expect(x.ref.slice(0, 2).js()).toEqual(3);
    expect(x.ref.slice(1, 2).js()).toEqual(6);
    expect(x.ref.slice(1).js()).toEqual([4, 5, 6]);
    expect(x.ref.slice().js()).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ]);

    // Try slicing with negative indices.
    expect(x.ref.slice(-1, -1).js()).toEqual(6);
    expect(x.ref.slice(-2, -1).js()).toEqual(3);
    expect(x.ref.slice(-1, -3).js()).toEqual(4);

    // Try adding new axes.
    expect(x.ref.slice(0, 0, null).js()).toEqual([1]);
    expect(x.ref.slice(0, null, 0).js()).toEqual([1]);
    expect(x.ref.slice(null).js()).toEqual([x.ref.js()]);

    x.dispose();
  });

  test("sum along negative axis", () => {
    const x = array([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(x.ref.sum(-1).js()).toEqual([6, 15]);
    expect(x.sum(-2).js()).toEqual([5, 7, 9]);
  });

  test("mean along multiple axes", () => {
    const x = array([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(x.ref.mean().js()).toEqual(3.5);
    expect(x.ref.mean([0, 1]).js()).toEqual(3.5);
    expect(x.ref.mean(0).js()).toEqual([2.5, 3.5, 4.5]);
    expect(x.ref.mean(1).js()).toEqual([2, 5]);
    x.dispose();
  });

  test("advanced indexing with gather", () => {
    const x = array([1, 3, 2], { dtype: DType.Int32 });
    // np.eye(5)[[1, 3, 2]]
    expect(eye(5).slice(x.ref).js()).toEqual([
      [0, 1, 0, 0, 0],
      [0, 0, 0, 1, 0],
      [0, 0, 1, 0, 0],
    ]);
    // np.eye(5)[[1, 3, 2], np.newaxis]
    expect(eye(5).slice(x.ref, null).js()).toEqual([
      [[0, 1, 0, 0, 0]],
      [[0, 0, 0, 1, 0]],
      [[0, 0, 1, 0, 0]],
    ]);
    // np.eye(5)[1:4, [1, 3, 2]]
    expect(eye(5).slice([1, 4], x).js()).toEqual([
      [1, 0, 0],
      [0, 0, 1],
      [0, 1, 0],
    ]);
  });

  // This checks to make sure that index calculations don't suddenly break for
  // large arrays, covering workgroups > 65535 in WebGPU for instance.
  if (device !== "cpu" && device !== "webgl") {
    test("large array dispatch", async () => {
      const x = ones([100, 1000, 1000], { dtype: DType.Int32 }); // 100M elements
      await x.blockUntilReady();
      expect(await x.sum().jsAsync()).toEqual(100_000_000);
    });
  }

  test("iterate over an array", () => {
    const [a, b] = array([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(a.js()).toEqual([1, 2, 3]);
    expect(b.js()).toEqual([4, 5, 6]);

    const [[x, y], z] = array([1, 2, 3, 4]).reshape([2, 2]);
    expect(x.js()).toEqual(1);
    expect(y.js()).toEqual(2);
    expect(z.js()).toEqual([3, 4]);
  });

  test("u32 data type", () => {
    const a = array([1, 2, 3], { dtype: DType.Uint32 });
    expect(a.dtype).toBe(DType.Uint32);
    expect(a.ref.dataSync()).toEqual(new Uint32Array([1, 2, 3]));
    expect(a.ref.js()).toEqual([1, 2, 3]);

    const b = a.sub(array(2, { dtype: DType.Uint32 }));
    expect(b.dtype).toBe(DType.Uint32);
    expect(b.ref.dataSync()).toEqual(new Uint32Array([4294967295, 0, 1]));
    expect(b.js()).toEqual([4294967295, 0, 1]);
  });

  test("casting arrays", () => {
    const a = array([1, 2, 3], { dtype: DType.Int32 });
    expect(a.dtype).toBe(DType.Int32);
    expect(a.ref.dataSync()).toEqual(new Int32Array([1, 2, 3]));
    expect(a.ref.js()).toEqual([1, 2, 3]);

    const b = a.astype(DType.Float32);
    expect(b.dtype).toBe(DType.Float32);
    expect(b.ref.dataSync()).toEqual(new Float32Array([1, 2, 3]));
    expect(b.js()).toEqual([1, 2, 3]);
  });

  if (hasStrictNumerics(device)) {
    test("cast saturates from large f32 -> i32", () => {
      const a = array([1e20, -1e20, 1e10, -1e10, 1e5, -1e5], {
        dtype: DType.Float32,
      });
      const b = a.astype(DType.Int32);
      expect(b.js()).toEqual([
        2147483647, -2147483648, 2147483647, -2147483648, 100000, -100000,
      ]);
    });

    test("cast saturates from large f32 -> u32", () => {
      const a = array([1e20, -1e20, 1e10, -1e10, 1e5, -1e5], {
        dtype: DType.Float32,
      });
      const b = a.astype(DType.Uint32);
      expect(b.js()).toEqual([4294967295, 0, 4294967295, 0, 100000, 0]);
    });
  }

  test("view float32 -> int32 bitcast", () => {
    // IEEE 754: 1.0f = 0x3F800000 = 1065353216
    const a = array([1.0, 2.0], { dtype: DType.Float32 });
    const b = a.view(DType.Int32);
    expect(b.dtype).toBe(DType.Int32);
    expect(b.ref.js()).toEqual([1065353216, 1073741824]);

    // Round-trip back to float32.
    const c = b.view(DType.Float32);
    expect(c.dtype).toBe(DType.Float32);
    expect(c.js()).toEqual([1.0, 2.0]);
  });

  test("view int32 -> float32 bitcast", () => {
    const a = array([1065353216, 1073741824], { dtype: DType.Int32 });
    const b = a.view(DType.Float32);
    expect(b.dtype).toBe(DType.Float32);
    expect(b.js()).toEqual([1.0, 2.0]);
  });

  test("view identity and invalid values", () => {
    const a = array([1, 2, 3], { dtype: DType.Float32 });
    const b = a.ref.view(DType.Float32);
    expect(b.dtype).toBe(DType.Float32);
    expect(b.js()).toEqual([1, 2, 3]);

    // Bool cannot be cast currently.
    const c = array([true, false]);
    expect(() => c.view(DType.Int32)).toThrow();
    c.dispose();

    const d = array([1, 0], { dtype: DType.Int32 });
    expect(() => d.view(DType.Bool)).toThrow();
    d.dispose();
  });

  test("view preserves special float values", () => {
    const a = array([Infinity, -Infinity, NaN], { dtype: DType.Float32 });
    const b = a.view(DType.Int32);
    expect(b.dtype).toBe(DType.Int32);
    // Round-trip through int32 and back.
    const c = b.view(DType.Float32);
    expect(c.dtype).toBe(DType.Float32);
    const vals = c.js() as number[];
    expect(vals[0]).toBe(Infinity);
    expect(vals[1]).toBe(-Infinity);
    expect(vals[2]).toBeNaN();
  });
});
