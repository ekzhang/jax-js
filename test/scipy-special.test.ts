// Tests for functions in `jax.scipySpecial`.

import {
  defaultDevice,
  devices,
  grad,
  init,
  jit,
  lax,
  numpy as np,
  scipySpecial as special,
  vmap,
} from "@jax-js/jax";
import { beforeEach, expect, suite, test } from "vitest";

const devicesAvailable = await init();

suite.each(devices)("device:%s", (device) => {
  const skipped = !devicesAvailable.includes(device);
  beforeEach(({ skip }) => {
    if (skipped) skip();
    defaultDevice(device);
  });

  suite("jax.scipySpecial.erf()", () => {
    const erfValues = [
      [-10, -5, -1, -0.5, 0, 0.001, 0.1, 1, 5, 10],
      [
        // Reference was computed in float64 for comparison accuracy.
        -1, -1, -0.84270079, -0.52049988, 0, 0.00112838, 0.11246292, 0.84270079,
        1, 1,
      ],
    ];

    test("erf values", () => {
      const x = np.array(erfValues[0]);
      const y = special.erf(x);
      expect(y).toBeAllclose(erfValues[1]);
    });

    test("erfc values", () => {
      const x = np.array(erfValues[0]);
      const y = special.erfc(x);
      const expected = erfValues[1].map((v) => 1 - v);
      expect(y).toBeAllclose(expected);
    });

    test("erf derivative", () => {
      const x = np.linspace(-3, 3, 10);
      const dy = vmap(grad(special.erf))(x.ref);
      const expected = np.multiply(
        2 / Math.sqrt(Math.PI),
        np.exp(np.negative(np.square(x))),
      );
      expect(dy).toBeAllclose(expected);
    });

    test("erfc derivative", () => {
      const x = np.linspace(-3, 3, 10);
      const dy = vmap(grad(special.erfc))(x.ref);
      const expected = np.multiply(
        -2 / Math.sqrt(Math.PI),
        np.exp(np.negative(np.square(x))),
      );
      expect(dy).toBeAllclose(expected);
    });
  });

  suite("jax.scipySpecial.erfInv()", () => {
    const inputs = [
      -1 + 2 ** -24,
      -0.875,
      -0.5,
      0,
      2 ** -26,
      0.125,
      0.875,
      1 - 2 ** -24,
    ];
    // Reference values computed with mpmath.erfinv.
    const expected = [
      -3.832506856900711, -1.0847870400692832, -0.4769362762044699, 0,
      1.3205810270499558e-8, 0.1112354518409499, 1.0847870400692832,
      3.832506856900711,
    ];

    test("central and tail values in eager and compiled execution", () => {
      const x = np.array(inputs, { dtype: np.float32 });
      const eager = lax.erfInv(x.ref);
      expect(eager.dtype).toBe(np.float32);
      expect(eager).toBeAllclose(expected, { rtol: 2e-6, atol: 0 });
      expect(jit(special.erfInv)(x)).toBeAllclose(expected, {
        rtol: 2e-6,
        atol: 0,
      });
    });

    test("differentiates elementwise under vmap and jit", () => {
      const x = np.array([-0.875, 0, 0.875]);
      const y = [expected[1], 0, -expected[1]];
      const derivative = y.map(
        (value) => (Math.sqrt(Math.PI) / 2) * Math.exp(value ** 2),
      );
      expect(jit(vmap(grad(special.erfInv)))(x)).toBeAllclose(derivative, {
        rtol: 1e-5,
      });
    });

    if (device === "cpu" || device === "wasm") {
      test("preserves float64 values near the endpoints", () => {
        const x = np.array([-1 + 2 ** -53, 1 - 2 ** -53], {
          dtype: np.float64,
        });
        const y = jit(special.erfInv)(x);
        expect(y.dtype).toBe(np.float64);
        const expected = np.array([-5.8635847487551676, 5.8635847487551676], {
          dtype: np.float64,
        });
        expect(y).toBeAllclose(expected, { rtol: 1e-13, atol: 0 });
      });
    }

    if (device === "cpu" || device === "webgpu") {
      test("preserves float16 dtype in the tails", () => {
        const x = np.array([-1 + 2 ** -11, 1 - 2 ** -11], {
          dtype: np.float16,
        });
        const y = jit(special.erfInv)(x);
        expect(y.dtype).toBe(np.float16);
        expect(y).toBeAllclose([-2.465754958722755, 2.465754958722755], {
          rtol: 5e-4,
        });
      });
    }
  });

  suite("jax.scipySpecial.logit()", () => {
    test("logit values", () => {
      const x = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]);
      const y = special.logit(x);
      const expected = [
        -4.59511985, -2.19722458, -1.09861229, 0, 1.09861229, 2.19722458,
        4.59511985,
      ];
      expect(y).toBeAllclose(expected);
    });
  });
});
