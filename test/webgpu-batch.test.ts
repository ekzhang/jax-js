// WebGPU records kernels into one command buffer and submits them in batches.
// These check that queue order holds across batches and other queue work.

import { defaultDevice, init, jit, numpy as np } from "@jax-js/jax";
import { beforeEach, expect, suite, test } from "vitest";

const devicesAvailable = await init();

suite("webgpu command batching", () => {
  beforeEach(({ skip }) => {
    if (!devicesAvailable.includes("webgpu")) skip();
    defaultDevice("webgpu");
  });

  test("dependent kernels across several batches", async () => {
    // Each step reduces and adds, so it dispatches separate kernels.
    let x = np.arange(8).astype(np.float32);
    let expected = [0, 1, 2, 3, 4, 5, 6, 7];
    for (let i = 0; i < 60; i++) {
      x = x.ref.sub(x.mean());
      expected = expected.map(
        (v, _, a) => v - a.reduce((s, w) => s + w, 0) / 8,
      );
      x = x.add(i);
      expected = expected.map((v) => v + i);
    }
    expect(await x.data()).toBeAllclose(expected);
  });

  test("writes new data between recorded kernels", async () => {
    const a = np.ones([256]).mul(2).sum(); // recorded, not yet submitted
    const b = np.array(Float32Array.from({ length: 256 }, (_, i) => i));
    const c = b.sum().add(a); // reads data written after `a` was recorded
    expect(await c.data()).toBeAllclose([256 * 2 + (255 * 256) / 2]);
  });

  test("frees a large intermediate that recorded kernels read", async () => {
    // Over the 64 MiB pool limit, so freeing destroys the GPUBuffer. The jitted
    // program frees `y` right after recording the two reductions that read it.
    const n = 17 * 1024 * 1024;
    const f = jit((x: np.Array) => {
      const y = np.exp(x.mul(0.5));
      return [y.ref.max(), y.min()];
    });
    const [hi, lo] = f(np.zeros([n]));
    expect(await hi.data()).toEqual(new Float32Array([1]));
    expect(await lo.data()).toEqual(new Float32Array([1]));
  });
});
