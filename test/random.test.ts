import {
  defaultDevice,
  devices,
  init,
  jit,
  numpy as np,
  random,
  vmap,
} from "@jax-js/jax";
import { beforeEach, expect, suite, test } from "vitest";

import { hasStrictNumerics } from "./setup";

const devicesAvailable = await init();

suite.each(devices)("device:%s", (device) => {
  const skipped = !devicesAvailable.includes(device);
  beforeEach(({ skip }) => {
    if (skipped) skip();
    defaultDevice(device);
  });

  suite("PRNG correctness", () => {
    test("random bits", () => {
      // jax.random.bits(jax.random.key(0))
      const x = random.bits(random.key(0));
      expect(x.shape).toEqual([]);
      expect(x.dtype).toEqual(np.uint32);
      expect(x.js()).toEqual(4070199207);

      // jax.random.bits(jax.random.key(0), shape=(4,))
      const y = random.bits(random.key(10), [4]);
      expect(y.shape).toEqual([4]);
      expect(y.dtype).toEqual(np.uint32);
      expect(y.js()).toEqual([169096361, 1572511259, 2689743692, 2228103506]);
    });

    test("random split is consistent with jax", () => {
      const splits = random.split(random.key(1), 3);
      expect(splits.shape).toEqual([3, 2]);
      expect(splits.dtype).toEqual(np.uint32);
      expect(splits.js()).toEqual([
        [507451445, 1853169794],
        [1948878966, 4237131848],
        [2441914641, 3819641963],
      ]);
    });

    test("generate uniform random", () => {
      const key = random.key(42);
      const [a, b, c] = random.split(key, 3);

      const x = random.uniform(a);
      expect(x.js()).toBeWithinRange(0, 1);

      const y = random.uniform(b, [0]);
      expect(y.js()).toEqual([]);

      const z = random.uniform(c, [2, 3], { minval: 10, maxval: 15 });
      expect(z.shape).toEqual([2, 3]);
      expect(z.dtype).toEqual(np.float32);
      const zx = z.js() as number[][];
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 3; j++) {
          expect(zx[i][j]).toBeWithinRange(10, 15);
        }
      }
    });

    test("uniform is consistent with jax", () => {
      // jax.random.uniform(jax.random.key(51), shape=(4,))
      const x = random.uniform(random.key(51), [4]);
      expect(x).toBeAllclose([0.471269, 0.12344253, 0.17550635, 0.5663593]);
    });

    test("vmap random is consistent", () => {
      const keys = random.split(random.key(1234), 5);
      const samples = vmap((k: np.Array) => random.uniform(k, [100]))(keys.ref);
      expect(samples.shape).toEqual([5, 100]);

      // Also generate samples with looped calls
      const samplesRef: np.Array[] = [];
      for (const key of keys) {
        samplesRef.push(random.uniform(key, [100]));
      }
      expect(samples).toBeAllclose(np.stack(samplesRef), { rtol: 0, atol: 0 });
    });

    test("can vmap a key", () => {
      const keys = vmap(random.key)(np.arange(5));
      expect(keys.shape).toEqual([5, 2]);
      expect(keys.js()).toEqual([
        [0, 0],
        [0, 1],
        [0, 2],
        [0, 3],
        [0, 4],
      ]);
    });
  });

  suite("random distributions", () => {
    test("normal distribution", () => {
      const key = random.key(123);
      const count = 20000;
      const values: number[] = random.normal(key, [count]).js();
      let onesigma = 0;
      let twosigma = 0;
      let threesigma = 0;
      for (const v of values) {
        if (Math.abs(v) <= 1) onesigma++;
        if (Math.abs(v) <= 2) twosigma++;
        if (Math.abs(v) <= 3) threesigma++;
      }
      // Approximately 68.27% within 1σ, 95.45% within 2σ, 99.73% within 3σ.
      expect(onesigma / count).toBeCloseTo(0.6827);
      expect(twosigma / count).toBeCloseTo(0.9545);
      expect(threesigma / count).toBeCloseTo(0.9973);
    });

    test("normal samples stay finite and symmetric at the ends of the grid", () => {
      // The top 24 bits from these keys are 0 and 0xffffff, respectively.
      const seeds = np.array([29018832, 20192286], { dtype: np.uint32 });
      const keys = vmap(random.key)(seeds);
      const samples = jit(vmap((key: np.Array) => random.normal(key)))(keys);
      expect(samples.shape).toEqual([2]);
      expect(samples.dtype).toBe(np.float32);
      // sqrt(2) * erfInv(1 - 2^-24), computed with mpmath.
      expect(samples).toBeAllclose([-5.419983174916868, 5.419983174916868]);
    });

    suite("truncated normal distribution", () => {
      test("samples within the bounds with the expected moments", () => {
        const count = 8000;
        const samples: number[] = random
          .truncatedNormal(random.key(123), -2, 2, [count])
          .js();
        expect(samples.every((x) => -2 < x && x < 2)).toBe(true);
        const mean = samples.reduce((sum, x) => sum + x, 0) / count;
        const meanSquare = samples.reduce((sum, x) => sum + x ** 2, 0) / count;
        expect(mean).toBeWithinRange(-0.04, 0.04);
        expect(meanSquare).toBeWithinRange(0.73, 0.82); // Expected ≈ 0.774.
      });

      test("samples per-lane bounds under jit and vmap", () => {
        const sample = jit(
          vmap((key: np.Array, lower: np.Array, upper: np.Array) =>
            random.truncatedNormal(key, lower, upper, [256]),
          ),
        );
        const bounds = [
          [-2, -1],
          [1, 2],
          [0, 1],
        ];
        const draws = sample(
          random.split(random.key(20), 3),
          np.array(bounds.map(([lower]) => [lower])),
          np.array(bounds.map(([, upper]) => [upper])),
        );
        expect(draws.shape).toEqual([3, 256]);
        expect(draws.dtype).toBe(np.float32);
        const means = [-1.383, 1.383, 0.46];
        const samples: number[][] = draws.js();
        for (const [i, row] of samples.entries()) {
          const [lower, upper] = bounds[i];
          expect(row.every((x) => lower < x && x < upper)).toBe(true);
          const mean = row.reduce((sum, x) => sum + x, 0) / row.length;
          expect(mean).toBeWithinRange(means[i] - 0.07, means[i] + 0.07);
        }
      });

      test("infers the shape by broadcasting both bounds", () => {
        const lower = [-2, -1];
        const upper = [0, 1, 2];
        const draws = random.truncatedNormal(
          random.key(12),
          np.array(lower.map((x) => [x])),
          np.array(upper),
        );
        expect(draws.shape).toEqual([2, 3]);
        const samples: number[][] = draws.js();
        expect(
          samples.every((row, i) =>
            row.every((x, j) => lower[i] < x && x < upper[j]),
          ),
        ).toBe(true);
      });

      if (hasStrictNumerics(device)) {
        test("returns NaN when a bound is invalid or no float32 is inside", () => {
          const values = random.truncatedNormal(
            random.key(12),
            np.array([1, 1, 2, NaN]),
            np.array([1 + 2 ** -23, 1 + 2 ** -22, 1, 2]),
          );
          expect(values.js()).toEqual([NaN, 1 + 2 ** -23, NaN, NaN]);
        });

        test("supports infinite bounds", () => {
          const positive: number[] = random
            .truncatedNormal(random.key(12), 0, Infinity, [128])
            .js();
          expect(positive.every((x) => Number.isFinite(x) && x > 0)).toBe(true);
          const unbounded: number[] = random
            .truncatedNormal(random.key(12), -Infinity, Infinity, [128])
            .js();
          expect(unbounded.every(Number.isFinite)).toBe(true);
          expect(unbounded.some((x) => x < 0)).toBe(true);
          expect(unbounded.some((x) => x > 0)).toBe(true);
        });
      }
    });

    test("bernoulli distribution", () => {
      const key = random.key(2024);
      const count = 500;
      const p = np.array([[0.25], [0.8]]); // try array of p
      const samples: boolean[][] = random.bernoulli(key, p, [2, count]).js();
      const trues = [0, 0];
      for (let i = 0; i < 2; i++) {
        for (const s of samples[i]) {
          if (s) trues[i]++;
        }
      }
      expect(trues[0] / count).toBeCloseTo(0.25, 1);
      expect(trues[1] / count).toBeCloseTo(0.8, 1);
    });

    suite("categorical distribution", () => {
      test("samples match expected probabilities", () => {
        const key = random.key(555);
        const count = 10000;
        const probs = [0.1, 0.2, 0.3, 0.4];
        const logits = np.log(np.array(probs));
        const samples: number[] = random
          .categorical(key, logits, { shape: [count] })
          .js();

        // Count occurrences of each category
        const counts = samples.reduce(
          (acc, s) => (acc[s]++, acc),
          probs.map(() => 0),
        );

        // Check empirical frequencies match expected probabilities
        probs.forEach((p, i) => {
          expect(counts[i] / count).toBeCloseTo(p, 1);
        });
      });

      test("default shape returns scalar", () => {
        const key = random.key(444);
        const logits = np.array([1.0, 2.0, 3.0]);
        const sample = random.categorical(key, logits);

        // Default shape should be scalar (logits shape with axis removed)
        expect(sample.shape).toEqual([]);
        expect(sample.dtype).toEqual(np.int32);
        const value: number = sample.js();
        expect(value).toBeGreaterThanOrEqual(0);
        expect(value).toBeLessThan(3);
      });

      test("batched logits", () => {
        const key = random.key(333);
        // 2 batches of 3 categories each
        const logits = np.array([
          [10.0, 0.0, 0.0], // strongly prefer category 0
          [0.0, 0.0, 10.0], // strongly prefer category 2
        ]);
        const count = 100;
        const samples = random.categorical(key, logits, { shape: [count, 2] });

        expect(samples.shape).toEqual([count, 2]);

        // With such strong logits, samples should be deterministic
        const js: number[][] = samples.js();
        for (let i = 0; i < count; i++) {
          expect(js[i][0]).toEqual(0); // First batch should always pick category 0
          expect(js[i][1]).toEqual(2); // Second batch should always pick category 2
        }
      });

      test("non-default axis", () => {
        const key = random.key(123);
        // Shape [3, 2]: 3 categories, 2 batches (axis=0 is categories)
        const logits = np.array([
          [10.0, 0.0], // category 0: strongly prefer for batch 0
          [0.0, 10.0], // category 1: strongly prefer for batch 1
          [0.0, 0.0], // category 2: low probability
        ]);
        const samples = random.categorical(key, logits, {
          axis: 0,
          shape: [100, 2],
        });
        expect(samples.shape).toEqual([100, 2]);

        const js: number[][] = samples.js();
        for (let i = 0; i < 100; i++) {
          expect(js[i][0]).toEqual(0); // batch 0 picks category 0
          expect(js[i][1]).toEqual(1); // batch 1 picks category 1
        }
      });

      test("shape mismatch throws error", () => {
        const key = random.key(999);
        const logits = np.array([
          [1.0, 2.0, 3.0],
          [4.0, 5.0, 6.0],
        ]); // shape [2, 3]

        expect(() => {
          random.categorical(key, logits, { shape: [10, 5] }); // suffix [5] != batchShape [2]
        }).toThrow(
          /Incompatible array broadcast shapes|not broadcast-compatible/i,
        );
      });

      test("shape doesn't dominate batch shape throws error", () => {
        const key = random.key(998);
        const logits = np.ones([4, 5]); // batchShape = [4] (axis=-1)

        // [1] broadcasts with [4] → [4], but [4] != [1], so our error fires
        expect(() => {
          random.categorical(key, logits, { shape: [1] });
        }).toThrow(/not broadcast-compatible/);
      });

      test("multi-dimensional shape prefix", () => {
        const key = random.key(888);
        const logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0]); // 5 categories
        const samples = random.categorical(key, logits, { shape: [2, 3] }); // 6 samples reshaped to [2,3]

        expect(samples.shape).toEqual([2, 3]);
        const js: number[][] = samples.js();
        for (const row of js) {
          for (const val of row) {
            expect(val).toBeGreaterThanOrEqual(0);
            expect(val).toBeLessThan(5);
          }
        }
      });

      // Argsort not supported on webgl
      if (device !== "webgl") {
        test("without replacement returns unique samples", () => {
          const key = random.key(222);
          // 5 categories
          const logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0]);

          // Sample 3 without replacement
          const samples = random.categorical(key, logits, {
            shape: [3],
            replace: false,
          });
          expect(samples.shape).toEqual([3]);

          // All samples should be unique (no replacement)
          const js: number[] = samples.js();
          const unique = new Set(js);
          expect(unique.size).toEqual(3);

          // All should be valid category indices
          for (const s of js) {
            expect(s).toBeGreaterThanOrEqual(0);
            expect(s).toBeLessThan(5);
          }
        });

        test("without replacement throws if k > num_categories", () => {
          const key = random.key(111);
          const logits = np.array([1.0, 2.0, 3.0]); // 3 categories

          // Trying to sample 5 without replacement should fail
          expect(() => {
            random.categorical(key, logits, { shape: [5], replace: false });
          }).toThrow(/cannot exceed/);
        });

        test("batched without replacement", () => {
          const key = random.key(777);
          // 2 batches of 5 categories each
          const logits = np.array([
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [5.0, 4.0, 3.0, 2.0, 1.0],
          ]);
          const samples = random.categorical(key, logits, {
            shape: [3, 2],
            replace: false,
          });

          expect(samples.shape).toEqual([3, 2]);
          const js: number[][] = samples.js();

          // Each column (batch) should have unique values
          const batch0 = js.map((row) => row[0]);
          const batch1 = js.map((row) => row[1]);
          expect(new Set(batch0).size).toEqual(3);
          expect(new Set(batch1).size).toEqual(3);
        });

        test("k=numCategories samples all categories", () => {
          const key = random.key(105);
          const logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0]);
          const samples = random.categorical(key, logits, {
            shape: [5],
            replace: false,
          });

          expect(samples.shape).toEqual([5]);
          const js: number[] = samples.js();
          expect(js.toSorted((a, b) => a - b)).toEqual([0, 1, 2, 3, 4]);
        });

        test("multi-dimensional shape prefix without replacement", () => {
          const key = random.key(106);
          const logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]); // 6 categories
          const samples = random.categorical(key, logits, {
            shape: [2, 3],
            replace: false,
          });

          expect(samples.shape).toEqual([2, 3]);
          const flat: number[] = samples.ravel().js();
          expect(flat.toSorted((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5]);
        });
      }

      test("3D logits and negative axis", () => {
        const logits = np.ones([2, 5, 3]); // 5 categories at axis=1

        // Default shape removes axis
        const s1 = random.categorical(random.key(100), logits.ref, { axis: 1 });
        expect(s1.shape).toEqual([2, 3]);

        // With shape prefix
        const s2 = random.categorical(random.key(101), logits.ref, {
          axis: 1,
          shape: [10, 2, 3],
        });
        expect(s2.shape).toEqual([10, 2, 3]);

        // Negative axis (-2 means axis=1)
        const s3 = random.categorical(random.key(102), logits.ref, {
          axis: -2,
          shape: [4, 2, 3],
        });
        expect(s3.shape).toEqual([4, 2, 3]);
      });
    });

    test("cauchy distribution", () => {
      const key = random.key(999);
      const count = 20000;
      const samples: number[] = random.cauchy(key, [count]).js();

      // Cauchy has heavy tails, so we can't use mean/variance tests.
      // Instead, check that the median is close to 0 and that quartiles
      // are close to ±1 (since tan(π/4) = 1).
      const sorted = samples.slice().sort((a, b) => a - b);
      const q1 = sorted[Math.floor(count * 0.25)];
      const median = sorted[Math.floor(count * 0.5)];
      const q3 = sorted[Math.floor(count * 0.75)];

      expect(median).toBeCloseTo(0, 1); // Median should be near 0
      expect(q1).toBeCloseTo(-1, 1); // 25th percentile should be near -1
      expect(q3).toBeCloseTo(1, 1); // 75th percentile should be near 1
    });

    test("laplace distribution", () => {
      const key = random.key(888);
      const count = 20000;
      const samples: number[] = random.laplace(key, [count]).js();

      // Laplace(0, 1) has mean 0 and variance 2
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      const variance =
        samples.reduce((a, b) => a + (b - mean) ** 2, 0) / (count - 1);

      expect(mean).toBeCloseTo(0, 1);
      expect(variance).toBeCloseTo(2, 0); // variance = 2 * scale^2 = 2, relaxed to 0 decimal places
    });

    test("gumbel distribution", () => {
      const key = random.key(777);
      const count = 20000;
      const samples: number[] = random.gumbel(key, [count]).js();

      // Gumbel(0, 1) has mean = Euler-Mascheroni constant ≈ 0.5772
      // and variance = π²/6 ≈ 1.6449
      const eulerGamma = 0.5772156649;
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      const variance =
        samples.reduce((a, b) => a + (b - mean) ** 2, 0) / (count - 1);

      expect(mean).toBeCloseTo(eulerGamma, 1);
      expect(variance).toBeCloseTo(Math.PI ** 2 / 6, 1);
    });

    test("randint distribution", () => {
      const samples: number[] = random
        .randint(random.key(1201), { minval: -3, maxval: 7, shape: [5000] })
        .js();
      const counts = Array(10).fill(0);
      for (const x of samples) {
        expect(Number.isInteger(x)).toBe(true);
        expect(x).toBeGreaterThanOrEqual(-3);
        expect(x).toBeLessThan(7);
        counts[x + 3]++;
      }
      for (const count of counts)
        expect(count / samples.length).toBeCloseTo(0.1, 1);
    });

    test("rademacher distribution", () => {
      const count = 5000;
      const samples: number[] = random
        .rademacher(random.key(1202), { shape: [count] })
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      for (const x of samples) expect([-1, 1]).toContain(x);
      expect(mean).toBeWithinRange(-0.08, 0.08);
    });

    test("logistic distribution", () => {
      const count = 10000;
      const samples: number[] = random.logistic(random.key(1203), [count]).js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      const variance =
        samples.reduce((a, b) => a + (b - mean) ** 2, 0) / (count - 1);
      expect(mean).toBeWithinRange(-0.1, 0.1);
      expect(variance).toBeWithinRange(3.0, 3.6); // pi^2 / 3
    });

    test("lognormal distribution", () => {
      const count = 10000;
      const samples: number[] = random
        .lognormal(random.key(1204), 1, [count])
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      expect(samples.every((x) => x > 0)).toBe(true);
      expect(mean).toBeWithinRange(1.45, 1.85); // exp(1/2)
    });

    test("rayleigh distribution", () => {
      const count = 10000;
      const scale = 2;
      const samples: number[] = random
        .rayleigh(random.key(1205), scale, [count])
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      expect(samples.every((x) => x >= 0)).toBe(true);
      expect(mean).toBeWithinRange(2.35, 2.65); // scale * sqrt(pi / 2)
    });

    test("pareto distribution", () => {
      const count = 10000;
      const samples: number[] = random
        .pareto(random.key(1206), 3, [count])
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      expect(samples.every((x) => x >= 1)).toBe(true);
      expect(mean).toBeWithinRange(1.35, 1.65); // b / (b - 1)
    });

    test("weibullMin distribution", () => {
      const count = 10000;
      const samples: number[] = random
        .weibullMin(random.key(1207), 2, 1, [count])
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      expect(samples.every((x) => x >= 0)).toBe(true);
      expect(mean).toBeWithinRange(1.8, 2.2); // concentration=1 => exponential(scale)
    });

    test("geometric distribution", () => {
      const count = 10000;
      const samples: number[] = random
        .geometric(random.key(1208), 0.25, { shape: [count] })
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      for (const x of samples) {
        expect(Number.isInteger(x)).toBe(true);
        expect(x).toBeGreaterThanOrEqual(1);
      }
      expect(mean).toBeWithinRange(3.7, 4.3); // 1 / p
    });

    test("triangular distribution", () => {
      const count = 10000;
      const samples: number[] = random
        .triangular(random.key(1209), -1, 0, 2, [count])
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      expect(samples.every((x) => x >= -1 && x <= 2)).toBe(true);
      expect(mean).toBeWithinRange(0.23, 0.43); // (left + mode + right) / 3
    });

    test("maxwell distribution", () => {
      const count = 10000;
      const samples: number[] = random.maxwell(random.key(1210), [count]).js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      expect(samples.every((x) => x >= 0)).toBe(true);
      expect(mean).toBeWithinRange(1.45, 1.75); // 2 * sqrt(2 / pi)
    });

    test("doubleSidedMaxwell distribution", () => {
      const count = 10000;
      const samples: number[] = random
        .doubleSidedMaxwell(random.key(1211), 0, 1, [count])
        .js();
      const mean = samples.reduce((a, b) => a + b, 0) / count;
      const absMean = samples.reduce((a, b) => a + Math.abs(b), 0) / count;
      expect(mean).toBeWithinRange(-0.12, 0.12);
      expect(absMean).toBeWithinRange(1.45, 1.75);
    });

    test("ball distribution", () => {
      const count = 5000;
      const d = 3;
      const samples: number[][] = random
        .ball(random.key(1212), d, { shape: [count] })
        .js();
      expect(samples).toHaveLength(count);
      expect(samples[0]).toHaveLength(d);
      let meanRadius2 = 0;
      for (const x of samples) {
        const r2 = x.reduce((a, b) => a + b * b, 0);
        expect(r2).toBeLessThanOrEqual(1.0001);
        meanRadius2 += r2;
      }
      meanRadius2 /= count;
      expect(meanRadius2).toBeWithinRange(0.55, 0.65); // d / (d + 2)
    });

    test("choice with replacement", () => {
      const samples: number[] = random
        .choice(random.key(1213), 5, { shape: [200] })
        .js();
      for (const x of samples) {
        expect(Number.isInteger(x)).toBe(true);
        expect(x).toBeGreaterThanOrEqual(0);
        expect(x).toBeLessThan(5);
      }

      const values = np.array([10, 20, 30, 40, 50]);
      const picked: number[] = random
        .choice(random.key(1214), values, { shape: [200] })
        .js();
      for (const x of picked) expect([10, 20, 30, 40, 50]).toContain(x);
    });

    // Permutation and sampling without replacement rely on argsort, unsupported on webgl.
    if (device !== "webgl") {
      test("permutation", () => {
        const p: number[] = random.permutation(random.key(1215), 8).js();
        expect(p.toSorted((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);

        const values = np.array([10, 20, 30, 40]);
        const permuted: number[] = random
          .permutation(random.key(1216), values)
          .js();
        expect(permuted.toSorted((a, b) => a - b)).toEqual([10, 20, 30, 40]);
      });

      test("choice without replacement", () => {
        const samples: number[] = random
          .choice(random.key(1217), 6, { shape: [4], replace: false })
          .js();
        expect(new Set(samples).size).toBe(4);
        for (const x of samples) {
          expect(x).toBeGreaterThanOrEqual(0);
          expect(x).toBeLessThan(6);
        }
      });
    }

    if (device === "cpu" || device === "wasm") {
      // TODO: cholesky not yet supported on webgpu
      test("multivariate normal distribution", () => {
        const key = random.key(42);
        const count = 20_000;
        const mean = np.array([1.0, 2.0]);
        const cov = np.array([
          [1.0, 0.5],
          [0.5, 2.0],
        ]);
        const y = random.multivariateNormal(key, mean.ref, cov.ref, [count]);
        expect(y.shape).toEqual([count, 2]);

        expect(np.mean(y.ref, 0)).toBeAllclose(mean, { atol: 3e-2 });
        expect(np.cov(y, null, { rowvar: false })).toBeAllclose(cov, {
          atol: 3e-2,
        });
      });
    }
  });
});
