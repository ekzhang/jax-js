import { expect, test, vi } from "vitest";

import { AluExp, DType } from "../alu";
import { defaultDevice, getBackend, init } from "../backend";
import { jit, numpy as np } from "../index";
import { ShapedArray } from "./core";
import { makeJaxpr } from "./jaxpr";
import { jitCompile } from "./jit";

await init("cpu");

/**
 * Largest number of distinct ALU nodes in any expression handed to a kernel
 * during compilation, counted before the kernel's simplify() dedupes it.
 */
function maxFusedNodes(f: (...args: any[]) => any, ...args: any[]): number {
  const { jaxpr } = makeJaxpr(f)(...args);
  const simplify = vi.spyOn(AluExp.prototype, "simplify");
  try {
    jitCompile(getBackend("cpu"), jaxpr.jaxpr);
    // A top-level simplify() call has no cache; recursive calls pass one.
    const roots = (simplify.mock.contexts as AluExp[]).filter(
      (_, i) => simplify.mock.calls[i][0] === undefined,
    );
    let max = 0;
    for (const root of roots) {
      const seen = new Set<AluExp>();
      root.fold((node) => void seen.add(node));
      max = Math.max(max, seen.size);
    }
    return max;
  } finally {
    simplify.mockRestore();
  }
}

test("jit reuses operands in swapped order without duplicating expressions", () => {
  // Pin to cpu: other tests may leave a device that inlines shared values.
  defaultDevice("cpu");

  // Each step uses y and x as (y, x) and as (x, y). Gids used to be numbered by
  // first-use order per equation, so the two references disagreed and the
  // shared expression was copied, doubling the kernel at every step.
  const depth = 16;
  const step = (y: np.Array, x: np.Array, swap: boolean) =>
    np.add(
      np.sin(np.subtract(y.ref, x.ref)),
      np.cos(swap ? np.subtract(x, y) : np.subtract(y, x)),
    );
  const chain = (swap: boolean) => (x: np.Array, y: np.Array) => {
    for (let i = 0; i < depth; i++) y = step(y, x.ref, swap);
    return y;
  };

  const aval = new ShapedArray([4], DType.Float32, false);
  expect(maxFusedNodes(chain(true), aval, aval)).toBeLessThan(32 * depth);
  // The unswapped order must stay linear too.
  expect(maxFusedNodes(chain(false), aval, aval)).toBeLessThan(32 * depth);

  // Sharing must not change the result.
  const x = [0.5, -1, 2, 0];
  const y0 = [0, 1, -0.5, 3];
  const out = jit(chain(true))(np.array(x), np.array(y0)).js() as number[];
  for (let i = 0; i < x.length; i++) {
    let y = Math.fround(y0[i]);
    for (let j = 0; j < depth; j++) {
      y = Math.fround(Math.sin(y - x[i]) + Math.cos(x[i] - y));
    }
    expect(out[i]).toBeCloseTo(y, 4);
  }
});

test("splits kernels that exceed maxArgs when an input is already black", () => {
  // WebGPU and WebGL allow 7-8 buffers per kernel. Lower the limit on the cpu
  // backend so a small program has to be split.
  defaultDevice("cpu");
  const maxArgs = vi
    .spyOn(getBackend("cpu"), "maxArgs", "get")
    .mockReturnValue(3);
  try {
    // The where() sees 4 buffers: w through its condition, and a, b, c through
    // y and sin(y). The condition is marked black first, which is not enough,
    // so y must be marked black next instead of the condition again.
    const f = jit((w: np.Array, a: np.Array, b: np.Array, c: np.Array) => {
      const y = a.add(b).add(c);
      return np.where(w.greater(0), y.ref, np.sin(y));
    });
    const out = f(
      np.array([1, -1]),
      np.array([1, 2]),
      np.array([3, 4]),
      np.array([5, 6]),
    );
    const [x0, x1] = out.js() as number[];
    expect(x0).toBeCloseTo(9);
    expect(x1).toBeCloseTo(Math.sin(12));
  } finally {
    maxArgs.mockRestore();
  }
});
