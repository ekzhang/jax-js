import { expect, suite, test } from "vitest";

import { AluExp, DType } from "./alu";
import { FpHash, toposort } from "./utils";

suite("FpHash", () => {
  test("is deterministic and a safe integer", () => {
    const h = FpHash.hash("add", 3, 1.5, true, null, undefined, 7n);
    expect(FpHash.hash("add", 3, 1.5, true, null, undefined, 7n)).toBe(h);
    expect(Number.isSafeInteger(h)).toBe(true);
    expect(h).toBeGreaterThanOrEqual(0);
  });

  test("distinguishes types and order", () => {
    const hashes = [
      FpHash.hash(1),
      FpHash.hash("1"),
      FpHash.hash(1n),
      FpHash.hash(true),
      FpHash.hash(null),
      FpHash.hash(undefined),
      FpHash.hash(1, 2),
      FpHash.hash(2, 1),
      FpHash.hash("ab", "c"),
      FpHash.hash("a", "bc"),
    ];
    expect(new Set(hashes).size).toBe(hashes.length);
  });

  test("distinguishes special floats", () => {
    const xs = [
      0,
      -0,
      NaN,
      Infinity,
      -Infinity,
      0.5,
      -0.5,
      2 ** 60,
      -(2 ** 60),
    ];
    expect(new Set(xs.map((x) => FpHash.hash(x))).size).toBe(xs.length);
    const c = (x: number) => AluExp.const(DType.Float32, x).getHash();
    expect(c(Infinity)).not.toBe(c(-Infinity));
    expect(c(NaN)).not.toBe(c(Infinity));
    expect(c(0)).not.toBe(c(-0));
  });

  test("has no collisions on nearby integers and strings", () => {
    const seen = new Set<number>();
    for (let i = -50000; i < 50000; i++) seen.add(FpHash.hash(i));
    for (let i = 0; i < 50000; i++) seen.add(FpHash.hash(`v${i}`));
    for (let i = 0; i < 2 ** 53; i += 2 ** 47) seen.add(FpHash.hash(i, 1));
    expect(seen.size).toBe(100000 + 50000 + 64);
  });
});

suite("toposort()", () => {
  test("orders terminals that are ancestors of other terminals", () => {
    // Edges are a -> b -> c, where b and c are both terminals.
    const parents: Record<string, string[]> = { a: [], b: ["a"], c: ["b"] };
    expect(toposort(["c", "b"], (n) => parents[n])).toEqual(["a", "b", "c"]);
    expect(toposort(["b", "c", "b"], (n) => parents[n])).toEqual([
      "a",
      "b",
      "c",
    ]);
  });
});
