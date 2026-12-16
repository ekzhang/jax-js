// Port of the `jax.numpy` module, typically imported as `np`.

import { AluOp, DType, isFloatDtype, promoteTypes } from "../alu";
import {
  arange,
  Array,
  array,
  type ArrayLike,
  type DTypeAndDevice,
  DTypeShapeAndDevice,
  eye,
  fudgeArray,
  full,
  fullLike as fullLikeTracer,
  geomspace,
  identity,
  linspace,
  logspace,
  ones,
  onesLike as onesLikeTracer,
  tri,
  tril,
  triu,
  zeros,
  zerosLike as zerosLikeTracer,
} from "../frontend/array";
import * as core from "../frontend/core";
import { jit } from "../frontend/jaxpr";
import { moveaxis as moveaxisTracer, vmap } from "../frontend/vmap";
import { Pair } from "../shape";
import { type JsTree, type MapJsTree, map as treeMap } from "../tree";
import {
  checkAxis,
  DEBUG,
  deepEqual,
  generalBroadcast,
  prod as iprod,
  normalizeAxis,
  range,
  rep,
  zip,
} from "../utils";
import * as lax from "./lax";
import { iinfo } from "./numpy";
import { finfo } from "./numpy";
import {
  computeEinsumPath,
  EinsumInput,
  parseEinsumExpression,
} from "./numpy/einsum";

const JsArray = globalThis.Array;

export {
  arange,
  Array,
  type ArrayLike,
  array,
  DType,
  eye,
  full,
  geomspace,
  identity,
  linspace,
  logspace,
  ones,
  promoteTypes,
  tri,
  tril,
  triu,
  zeros,
};

export * as fft from "./numpy-fft";
export * as linalg from "./numpy-linalg";

export const float32 = DType.Float32;
export const int32 = DType.Int32;
export const uint32 = DType.Uint32;
export const bool = DType.Bool;
export const float16 = DType.Float16;
export const float64 = DType.Float64;

export { finfo, iinfo } from "./numpy/dtype-info";

// Constants section

/** Euler's constant, `e = 2.7182818284590...` */
export const e = Math.E;

/** Euler-Mascheroni constant, `γ = 0.5772156649...` */
export const eulerGamma = 0.5772156649015329;

/** Positive infinity. */
export const inf = Number.POSITIVE_INFINITY;

/** Floating-point representation of NaN. */
export const nan = Number.NaN;

/** This is Pi, `π = 3.14159265358979...` */
export const pi = Math.PI;

// Note: These primitive wrappers have fudged types.
//
// They can take any `TracerValue` and return any `Tracer` subclass based on the
// current stack of interpreters. But we hide that away from users to mimic
// JAX's composable tracing transformations.

/** @function Element-wise addition, with broadcasting. */
export const add = core.add as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Element-wise multiplication, with broadcasting. */
export const multiply = core.mul as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Numerical negative of every element of an array. */
export const negative = core.neg as (x: ArrayLike) => Array;
/** @function Calculate element-wise reciprocal of the input. This is `1/x`. */
export const reciprocal = core.reciprocal as (x: ArrayLike) => Array;
/** @function Round input down to the nearest integer. */
export const floor = core.floor as (x: ArrayLike) => Array;
/** @function Round input up to the nearest integer. */
export const ceil = core.ceil as (x: ArrayLike) => Array;
/** @function Element-wise sine function (takes radians). */
export const sin = core.sin as (x: ArrayLike) => Array;
/** @function Element-wise cosine function (takes radians). */
export const cos = core.cos as (x: ArrayLike) => Array;
/** @function Element-wise inverse sine function (inverse of sin). */
export const asin = core.asin as (x: ArrayLike) => Array;
/** @function Element-wise inverse tangent function (inverse of tan). */
export const atan = core.atan as (x: ArrayLike) => Array;
/** @function Calculate the exponential of all elements in the input array. */
export const exp = core.exp as (x: ArrayLike) => Array;
/** @function Calculate the natural logarithm of all elements in the input array. */
export const log = core.log as (x: ArrayLike) => Array;
/** @function Calculate the square root of all elements in the input array. */
export const sqrt = core.sqrt as (x: ArrayLike) => Array;
/** @function Return element-wise minimum of the input arrays. */
export const minimum = core.min as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Return element-wise maximum of the input arrays. */
export const maximum = core.max as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Compare two arrays element-wise. */
export const greater = core.greater as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Compare two arrays element-wise. */
export const less = core.less as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Compare two arrays element-wise. */
export const equal = core.equal as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Compare two arrays element-wise. */
export const notEqual = core.notEqual as (x: ArrayLike, y: ArrayLike) => Array;
/** @function Compare two arrays element-wise. */
export const greaterEqual = core.greaterEqual as (
  x: ArrayLike,
  y: ArrayLike,
) => Array;
/** @function Compare two arrays element-wise. */
export const lessEqual = core.lessEqual as (
  x: ArrayLike,
  y: ArrayLike,
) => Array;

/** Compute element-wise logical AND. */
export function logicalAnd(x: ArrayLike, y: ArrayLike): Array {
  return astype(x, bool).mul(astype(y, bool));
}

/** Compute element-wise logical OR. */
export function logicalOr(x: ArrayLike, y: ArrayLike): Array {
  return astype(x, bool).add(astype(y, bool));
}

/** Compute element-wise logical XOR. */
export function logicalXor(x: ArrayLike, y: ArrayLike): Array {
  return notEqual(astype(x, bool), astype(y, bool));
}

/** Compute element-wise logical NOT. */
export function logicalNot(x: ArrayLike): Array {
  return notEqual(astype(x, bool), true);
}

/** Compute element-wise bitwise AND. */
export function bitwiseAnd(x: ArrayLike, y: ArrayLike): Array {
  return core.bitCombine(x, y, "and") as Array;
}

/** Compute element-wise bitwise OR. */
export function bitwiseOr(x: ArrayLike, y: ArrayLike): Array {
  return core.bitCombine(x, y, "or") as Array;
}

/** Compute element-wise bitwise XOR. */
export function bitwiseXor(x: ArrayLike, y: ArrayLike): Array {
  return core.bitCombine(x, y, "xor") as Array;
}

/**
 * Count the number of 1 bits in the binary representation of the absolute
 * value of each element.
 */
export function bitwiseCount(x: ArrayLike): Array {
  const arr = fudgeArray(x);
  switch (arr.dtype) {
    case DType.Bool:
      return astype(arr, int32);
    case DType.Uint32:
      return core.bitCount(arr) as Array;
    case DType.Int32:
      // Count the bits of the absolute value, similar to JAX.
      return core.bitCount(absolute(arr)) as Array;
    default:
      throw new TypeError(`bitwiseCount: unsupported dtype ${arr.dtype}`);
  }
}

/** Compute element-wise bitwise NOT (inversion). */
export function invert(x: ArrayLike): Array {
  const arr = fudgeArray(x);
  let allOnes: ArrayLike;
  switch (arr.dtype) {
    case DType.Bool:
      allOnes = true;
      break;
    case DType.Uint32:
      allOnes = 0xffffffff;
      break;
    case DType.Int32:
      allOnes = -1;
      break;
    default:
      throw new TypeError(`invert: unsupported dtype ${arr.dtype}`);
  }
  return core.bitCombine(arr, allOnes, "xor") as Array;
}

export { invert as bitwiseInvert, invert as bitwiseNot };

/** Compute element-wise left bit shift. */
export function leftShift(x: ArrayLike, y: ArrayLike): Array {
  return core.bitShift(x, y, "shl") as Array;
}

/** Compute element-wise right bit shift. */
export function rightShift(x: ArrayLike, y: ArrayLike): Array {
  return core.bitShift(x, y, "shr") as Array;
}

export { leftShift as bitwiseLeftShift, rightShift as bitwiseRightShift };

/** @function Element-wise ternary operator, evaluates to `x` if cond else `y`. */
export const where = core.where as (
  cond: ArrayLike,
  x: ArrayLike,
  y: ArrayLike,
) => Array;
/**
 * @function
 * Permute the dimensions of an array. Defaults to reversing the axis order.
 */
export const transpose = core.transpose as (
  x: ArrayLike,
  perm?: number[],
) => Array;
/**
 * @function
 * Give a new shape to an array without changing its data.
 *
 * One shape dimension can be -1. In this case, the value is inferred from the
 * length of the array and remaining dimensions.
 */
export const reshape = core.reshape as (x: ArrayLike, shape: number[]) => Array;
/**
 * @function
 * Move axes of an array to new positions. Other axes retain original order.
 */
export const moveaxis = moveaxisTracer as (
  x: ArrayLike,
  src: number,
  dst: number,
) => Array;
/**
 * @function
 * Add padding (zeros) to an array.
 *
 * The `width` argument is either an integer or pair of integers, in which case
 * all axes are padded with the same width. Or if it is an array of pairs, each
 * pair specifies the padding for its corresponding axis.
 */
export const pad = core.pad as (
  x: ArrayLike,
  width: number | Pair | Pair[] | Record<number, Pair>,
) => Array;

/**
 * @function
 * Return the number of dimensions of an array. Does not consume array reference.
 */
export const ndim = core.ndim as (x: ArrayLike) => number;

/** @function Return the shape of an array. Does not consume array reference. */
export const shape = core.getShape as (x: ArrayLike) => number[];

/**
 * @function
 * Return an array of zeros with the same shape and type as a given array.
 */
export const zerosLike = zerosLikeTracer as (
  a: ArrayLike,
  opts?: DTypeShapeAndDevice,
) => Array;

/**
 * @function
 * Return an array of ones with the same shape and type as a given array.
 */
export const onesLike = onesLikeTracer as (
  a: ArrayLike,
  opts?: DTypeShapeAndDevice,
) => Array;

/**
 * @function
 * Return a full array with the same shape and type as a given array.
 */
export const fullLike = fullLikeTracer as (
  a: ArrayLike,
  fillValue: number | boolean | Array,
  opts?: DTypeShapeAndDevice,
) => Array;

/**
 * Return the number of elements in an array, optionally along an axis.
 * Does not consume array reference.
 */
export function size(a: ArrayLike, axis?: number): number {
  const s = shape(a);
  return axis === undefined ? iprod(s) : s[axis];
}

/**
 * Return true if the input is a scalar.
 *
 * Like JAX (and unlike NumPy), this treats zero-dimensional arrays as
 * scalars. Returns true for numbers, booleans, and 0-dimensional arrays,
 * and false for any other value. Does not consume array reference.
 */
export function isscalar(element: unknown): boolean {
  if (element instanceof core.Tracer) return element.ndim === 0;
  return typeof element === "number" || typeof element === "boolean";
}

/** Convert an array to a specified dtype. */
export function astype(a: ArrayLike, dtype: DType): Array {
  return fudgeArray(a).astype(dtype);
}

/**
 * Return the dtype resulting from applying type promotion rules to the
 * arguments, which may be arrays, JS numbers or booleans, or dtypes.
 *
 * Weakly typed values (e.g., JS numbers) only affect the result when every
 * argument is weakly typed, following the same rules as `promoteTypes()`.
 * Does not consume array references.
 */
export function resultType(...args: (ArrayLike | DType)[]): DType {
  if (args.length === 0)
    throw new TypeError("resultType requires at least one argument");
  const avals = args.map((x) => {
    if (typeof x === "string") {
      if (!Object.values(DType).includes(x))
        throw new TypeError(`resultType: invalid dtype '${x}'`);
      return new core.ShapedArray([], x, false);
    }
    const { dtype, weakType } = core.getAval(x);
    return new core.ShapedArray([], dtype, weakType);
  });
  return avals.reduce((a, b) => core.promoteAvals(a, b)).dtype;
}

/** Sum of the elements of the array over a given axis, or axes. */
export function sum(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return core.reduce(a, AluOp.Add, axis, opts) as Array;
}

/**
 * Sum of the elements of the array over a given axis, or axes, treating NaNs
 * as zero.
 */
export function nansum(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  if (isFloatDtype(a.dtype)) a = where(isnan(a.ref), 0, a);
  return sum(a, axis, opts);
}

/** Count the number of non-zero elements along the specified axis. */
export function countNonzero(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return sum(astype(notEqual(a, 0), int32), axis, opts);
}

/** Product of the array elements over a given axis. */
export function prod(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return core.reduce(a, AluOp.Mul, axis, opts) as Array;
}

/** Product of the array elements over a given axis, treating NaNs as one. */
export function nanprod(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  if (isFloatDtype(a.dtype)) a = where(isnan(a.ref), 1, a);
  return prod(a, axis, opts);
}

/** Return the minimum of array elements along a given axis. */
export function min(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return core.reduce(a, AluOp.Min, axis, opts) as Array;
}

/** Return the maximum of array elements along a given axis. */
export function max(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return core.reduce(a, AluOp.Max, axis, opts) as Array;
}

/**
 * Return the maximum of array elements along a given axis, ignoring NaNs.
 *
 * Slices that contain only NaN values return NaN.
 */
export function nanmax(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  axis = normalizeAxis(axis, a.ndim);
  if (axis.some((i) => a.shape[i] === 0)) {
    throw new Error(
      "zero-size array to reduction operation max which has no identity",
    );
  }
  if (!isFloatDtype(a.dtype)) return max(a, axis, opts);
  const mask = isnan(a.ref);
  const out = max(where(mask.ref, -Infinity, a), axis, opts);
  return where(all(mask, axis, opts), NaN, out);
}

/**
 * Test whether any array element along a given axis evaluates to True.
 *
 * Returns a boolean array with the same shape as `a` with the specified axis
 * removed. If axis is None, returns a scalar.
 */
export function any(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return fudgeArray(a).any(axis, opts);
}

/**
 * Test whether all array elements along a given axis evaluate to True.
 *
 * Returns a boolean array with the same shape as `a` with the specified axis
 * removed. If axis is None, returns a scalar.
 */
export function all(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return fudgeArray(a).all(axis, opts);
}

/** Return the peak-to-peak range along a given axis (`max - min`). */
export function ptp(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  return max(a.ref, axis, opts).sub(min(a, axis, opts));
}

/** Compute the average of the array elements along the specified axis. */
export function mean(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  return fudgeArray(a).mean(axis, opts);
}

/**
 * Compute the average of the array elements along the specified axis, ignoring
 * NaNs. Slices that are all-NaN produce NaN.
 */
export function nanmean(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  if (!isFloatDtype(a.dtype)) return mean(a, axis, opts);
  const normalizer = sum(astype(logicalNot(isnan(a.ref)), a.dtype), axis, opts);
  return nansum(a, axis, opts).div(normalizer);
}

/**
 * Compute the weighted average along the specified axis.
 *
 * If no axis is specified, mean is computed along all the axes. The weights
 * should have shape matching that of `a`, or if an axis is specified, it should
 * match the shape along those axes.
 */
export function average(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: { weights?: ArrayLike } & core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  if (opts?.weights == null) {
    return mean(a, axis, opts);
  }
  const weights = fudgeArray(opts.weights);
  axis = normalizeAxis(axis, ndim(a));

  const wShape = weights.shape;
  const aShape = a.shape;

  if (deepEqual(wShape, aShape)) {
    // weights match shape of a exactly
    const scl = sum(weights.ref, axis, opts);
    return sum(multiply(a, weights) as Array, axis, opts).div(scl);
  } else if (
    axis.length === 1 &&
    wShape.length === 1 &&
    wShape[0] === aShape[axis[0]]
  ) {
    // 1-D weights along a single axis: reshape to broadcast
    const broadcastShape = aShape.map((_, i) =>
      i === axis[0] ? wShape[0] : 1,
    );
    const wReshaped = reshape(weights, broadcastShape);
    const scl = sum(wReshaped.ref, axis, opts);
    return sum(multiply(a, wReshaped) as Array, axis, opts).div(scl);
  } else {
    weights.dispose();
    a.dispose();
    throw new Error(
      `average: weights shape ${JSON.stringify(wShape)} is not compatible with array shape ${JSON.stringify(aShape)} and axis ${JSON.stringify(axis)}`,
    );
  }
}

/**
 * Returns the indices of the minimum values along an axis.
 *
 * By default, index is into the flatted array, otherwise it is along the
 * specified axis.
 */
export function argmin(
  a: ArrayLike,
  axis?: number,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  let flattenedNdim: number | undefined;
  if (axis === undefined) {
    flattenedNdim = a.ndim;
    a = a.ravel();
    axis = 0; // Default to the first axis of the flattened array.
  } else {
    axis = checkAxis(axis, a.ndim);
  }
  const shape = a.shape;
  if (shape[axis] === 0) {
    throw new Error("attempt to get argmin of an empty sequence");
  }
  const isMax = equal(a, min(a.ref, axis, { keepdims: true }));
  const length = array(shape[axis], { dtype: int32, device: a.device });
  const idx = isMax.astype(DType.Int32).mul(
    // Index by length-i instead of i, so we can take the max and get the first i.
    arange(shape[axis], 0, -1, { dtype: int32, device: a.device }).reshape([
      shape[axis],
      ...rep(shape.length - axis - 1, 1),
    ]),
  );
  const result = length.sub(max(idx, axis, opts));
  return flattenedNdim !== undefined && opts?.keepdims
    ? result.reshape(rep(flattenedNdim, 1))
    : result;
}

/**
 * Returns the indices of the minimum values along an axis, ignoring NaNs.
 *
 * By default, index is into the flattened array, otherwise it is along the
 * specified axis. Unlike NumPy, which raises an error for all-NaN slices, this
 * returns -1 for those slices, matching JAX.
 */
export function nanargmin(
  a: ArrayLike,
  axis?: number,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  if (!isFloatDtype(a.dtype)) return argmin(a, axis, opts);
  const nanMask = isnan(a.ref);
  const result = argmin(where(nanMask.ref, Infinity, a), axis, opts);
  return where(all(nanMask, axis ?? null, opts), -1, result);
}

/**
 * Returns the indices of the maximum values along an axis.
 *
 * By default, index is into the flatted array, otherwise it is along the
 * specified axis.
 */
export function argmax(
  a: ArrayLike,
  axis?: number,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  let flattenedNdim: number | undefined;
  if (axis === undefined) {
    flattenedNdim = a.ndim;
    a = a.ravel();
    axis = 0; // Default to the first axis of the flattened array.
  } else {
    axis = checkAxis(axis, a.ndim);
  }
  const shape = a.shape;
  if (shape[axis] === 0) {
    throw new Error("attempt to get argmax of an empty sequence");
  }
  const isMax = equal(a, max(a.ref, axis, { keepdims: true }));
  const length = array(shape[axis], { dtype: int32, device: a.device });
  const idx = isMax.astype(DType.Int32).mul(
    // Index by length-i instead of i, so we can take the max and get the first i.
    arange(shape[axis], 0, -1, { dtype: int32, device: a.device }).reshape([
      shape[axis],
      ...rep(shape.length - axis - 1, 1),
    ]),
  );
  const result = length.sub(max(idx, axis, opts));
  return flattenedNdim !== undefined && opts?.keepdims
    ? result.reshape(rep(flattenedNdim, 1))
    : result;
}

/**
 * Returns the indices of the maximum values along an axis, ignoring NaNs.
 *
 * By default, index is into the flattened array, otherwise it is along the
 * specified axis. Unlike NumPy, which raises an error for all-NaN slices, this
 * returns -1 for those slices, matching JAX.
 */
export function nanargmax(
  a: ArrayLike,
  axis?: number,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  if (!isFloatDtype(a.dtype)) return argmax(a, axis, opts);
  const nanMask = isnan(a.ref);
  const result = argmax(where(nanMask.ref, -Infinity, a), axis, opts);
  return where(all(nanMask, axis ?? null, opts), -1, result);
}

/**
 * Direct O(n^2) cumulative reduction of the last axis, by a masked reduction.
 * The diagonal offset `k` selects an inclusive (0) or exclusive (-1) scan.
 */
function cumulativeQuadratic(
  op: AluOp.Add | AluOp.Mul,
  a: Array,
  padValue: number,
  k: number = 0,
): Array {
  const n = a.shape[a.ndim - 1];
  a = core.broadcast(a, a.shape.concat(n), [-2]) as Array;
  return core.reduce(
    where(tri(n, n, k, { dtype: bool }), a, padValue),
    op,
    -1,
  ) as Array;
}

function cumulativeHelper(
  op: AluOp.Add | AluOp.Mul,
  a: ArrayLike,
  axis: number,
): Array {
  const padValue = op === AluOp.Add ? 0 : 1; // identity element of `op`
  a = fudgeArray(a);
  if (a.ndim === 0) a = a.reshape([1]);
  axis = checkAxis(axis, a.ndim);
  if (a.size === 0) return a;
  a = moveaxis(a, axis, -1);
  const n = a.shape[a.ndim - 1];

  const split = 256; // Chunk size for two-stage reduction
  if (n <= split * 2) {
    return moveaxis(cumulativeQuadratic(op, a, padValue), -1, axis);
  }
  // Two-stage: scan chunks of `split` independently, then offset each chunk by
  // an exclusive scan of the chunk totals. Zero-padding the axis up to a
  // multiple of `split` is safe even for products, since the padded tail only
  // reaches outputs that are sliced off and the last chunk's unused total.
  const batch = a.shape.slice(0, -1);
  const cols = batch.map((): [] => []);
  const m = Math.ceil(n / split);
  a = core.pad(a, { [a.ndim - 1]: [0, m * split - n] }) as Array;
  const scans = cumulativeQuadratic(
    op,
    a.reshape([...batch, m, split]),
    padValue,
  );
  const totals = scans.ref.slice(...cols, [], -1);
  const offsets = cumulativeQuadratic(op, totals, padValue, -1);
  const out =
    op === AluOp.Add
      ? scans.add(offsets.reshape([...batch, m, 1]))
      : scans.mul(offsets.reshape([...batch, m, 1]));
  const result = out.reshape([...batch, m * split]).slice(...cols, [0, n]);
  return moveaxis(result, -1, axis);
}

/** Cumulative sum of elements along an axis. */
export function cumsum(a: ArrayLike, axis?: number): Array {
  if (axis === undefined) ((a = ravel(a)), (axis = 0));
  return cumulativeHelper(AluOp.Add, a, axis);
}

/** Alternative API for `jax.numpy.cumsum()`. */
export function cumulativeSum(
  x: ArrayLike,
  opts?: { axis?: number; includeInitial?: boolean },
): Array {
  x = fudgeArray(x);
  if (x.ndim === 0) x = x.reshape([1]);
  if (x.ndim > 1 && opts?.axis == undefined)
    throw new Error("cumulativeSum: axis is required for arrays of ndim > 1");
  const axis = checkAxis(opts?.axis ?? 0, x.ndim);
  if (opts?.includeInitial) {
    const pad = zerosLike(x.ref, { shape: x.shape.toSpliced(axis, 1, 1) });
    x = concatenate([pad, x], axis);
  }
  return cumulativeHelper(AluOp.Add, x, axis);
}

/** Cumulative product of elements along an axis. */
export function cumprod(a: ArrayLike, axis?: number): Array {
  if (axis === undefined) ((a = ravel(a)), (axis = 0));
  return cumulativeHelper(AluOp.Mul, a, axis);
}

/** Alternative API for `jax.numpy.cumprod()`. */
export function cumulativeProd(
  x: ArrayLike,
  opts?: { axis?: number; includeInitial?: boolean },
): Array {
  x = fudgeArray(x);
  if (x.ndim === 0) x = x.reshape([1]);
  if (x.ndim > 1 && opts?.axis == undefined)
    throw new Error("cumulativeProd: axis is required for arrays of ndim > 1");
  const axis = checkAxis(opts?.axis ?? 0, x.ndim);
  if (opts?.includeInitial) {
    const pad = onesLike(x.ref, { shape: x.shape.toSpliced(axis, 1, 1) });
    x = concatenate([pad, x], axis);
  }
  return cumulativeHelper(AluOp.Mul, x, axis);
}

/** Cumulative product of elements along an axis, treating NaNs as one. */
export function nancumprod(a: ArrayLike, axis?: number): Array {
  a = fudgeArray(a);
  if (isFloatDtype(a.dtype)) a = where(isnan(a.ref), 1, a);
  return cumprod(a, axis);
}

/** Cumulative sum of elements along an axis, treating NaNs as zero. */
export function nancumsum(a: ArrayLike, axis?: number): Array {
  a = fudgeArray(a);
  if (isFloatDtype(a.dtype)) a = where(isnan(a.ref), 0, a);
  return cumsum(a, axis);
}

/**
 * Integrate along the given axis using the composite trapezoidal rule.
 *
 * If `x` is provided, the integral is computed with respect to those sample
 * points. Otherwise, the samples are assumed to be evenly spaced with step
 * `dx`. Both `x` and `dx` may be arrays that broadcast against `y`.
 *
 * @param y - Values to integrate.
 * @param x - Optional sample points corresponding to the `y` values.
 * @param opts - Options `dx`, the spacing between samples when `x` is not
 * given (default 1), and `axis`, the axis to integrate along (default -1).
 */
export function trapezoid(
  y: ArrayLike,
  x: ArrayLike | null = null,
  opts?: { dx?: ArrayLike; axis?: number },
): Array {
  y = fudgeArray(y);
  const requestedAxis = opts?.axis ?? -1;
  const axis = checkAxis(requestedAxis, y.ndim);
  const sliceAxis = (a: Array, ax: number, s: [number] | Pair): Array =>
    a.slice(...rep(ax, [] as []), s);

  // Spacing between consecutive sample points, aligned to the last axis of y.
  let dx: Array;
  if (x === null) {
    y = core.promoteToFloat(y);
    dx = fudgeArray(opts?.dx ?? 1);
    if (dx.ndim > 0) {
      if (dx.ndim < y.ndim) {
        dx = dx.reshape(rep(y.ndim - dx.ndim, 1).concat(dx.shape));
      }
      dx = moveaxis(dx, requestedAxis, -1);
    }
  } else {
    x = fudgeArray(x);
    let dtype = promoteTypes(y.dtype, x.dtype);
    if (!isFloatDtype(dtype)) dtype = float32;
    if (y.dtype !== dtype) y = y.astype(dtype);
    if (x.dtype !== dtype) x = x.astype(dtype);
    const xAxis = x.ndim === 1 ? 0 : checkAxis(requestedAxis, x.ndim);
    const diff = sliceAxis(x.ref, xAxis, [1]).sub(sliceAxis(x, xAxis, [0, -1]));
    dx = x.ndim === 1 ? diff : moveaxis(diff, xAxis, -1);
  }

  y = moveaxis(y, axis, -1);
  const yAvg = sliceAxis(y.ref, y.ndim - 1, [1])
    .add(sliceAxis(y, y.ndim - 1, [0, -1]))
    .mul(0.5);
  return yAvg.mul(dx).sum(-1);
}

/**
 * Calculate the n-th discrete difference along the given axis.
 *
 * The first difference is given by `out[i] = a[i+1] - a[i]` along the given
 * axis, and higher differences are calculated by applying this recursively.
 * Boolean arrays are differenced with `notEqual` instead of subtraction.
 *
 * The `prepend` and `append` options attach values along `axis` before the
 * differences are taken. Scalars are broadcast to size 1 along `axis`.
 */
export function diff(
  a: ArrayLike,
  n: number = 1,
  axis: number = -1,
  opts?: { prepend?: ArrayLike; append?: ArrayLike },
): Array {
  a = fudgeArray(a);
  if (!Number.isInteger(n) || n < 0) {
    a.dispose();
    throw new Error(`diff: order must be a non-negative integer, got ${n}`);
  }
  if (n === 0) return a;
  if (a.ndim === 0) {
    a.dispose();
    throw new Error("diff: input must be at least one-dimensional");
  }
  axis = checkAxis(axis, a.ndim);

  if (opts?.prepend !== undefined || opts?.append !== undefined) {
    const edgeShape = a.shape.toSpliced(axis, 1, 1);
    const combined: Array[] = [a];
    if (opts.prepend !== undefined) {
      let prepend = fudgeArray(opts.prepend);
      if (prepend.ndim === 0) prepend = broadcastTo(prepend, edgeShape);
      combined.unshift(prepend);
    }
    if (opts.append !== undefined) {
      let append = fudgeArray(opts.append);
      if (append.ndim === 0) append = broadcastTo(append, edgeShape);
      combined.push(append);
    }
    a = concatenate(combined, axis);
  }

  const op = a.dtype === bool ? notEqual : subtract;
  const upper = a.shape.map((_, i): [] | [number] => (i === axis ? [1] : []));
  const lower = a.shape.map((_, i): [] | Pair => (i === axis ? [0, -1] : []));
  for (let i = Math.min(n, a.shape[axis]); i > 0; i--) {
    a = op(a.ref.slice(...upper), a.slice(...lower));
  }
  return a;
}

/**
 * Compute the differences between consecutive elements of an array.
 *
 * The input is flattened before taking differences. `opts.toBegin` and
 * `opts.toEnd` are flattened, cast to the input dtype, and prepended or
 * appended to the result.
 */
export function ediff1d(
  ary: ArrayLike,
  opts?: { toEnd?: ArrayLike; toBegin?: ArrayLike },
): Array {
  const arr = ravel(ary);
  const n = arr.size;
  const dtype = arr.dtype;
  const diff = arr.ref
    .slice([Math.min(n, 1)])
    .sub(arr.slice([0, Math.max(n - 1, 0)]));
  const parts = [diff];
  if (opts?.toBegin !== undefined)
    parts.unshift(ravel(opts.toBegin).astype(dtype));
  if (opts?.toEnd !== undefined) parts.push(ravel(opts.toEnd).astype(dtype));
  return parts.length === 1 ? parts[0] : concatenate(parts, 0);
}

/** Reverse the elements in an array along the given axes. */
export function flip(x: ArrayLike, axis: core.Axis = null): Array {
  const nd = ndim(x);
  axis = normalizeAxis(axis, nd);
  return core.flip(x, axis) as Array;
}

/**
 * Split an array into multiple sub-arrays along an axis.
 *
 * @param a - The input array to split.
 * @param indicesOrSections - If an integer, it indicates the number of equal
 * sections to create along the specified axis. If a list of integers, it
 * specifies the indices at which to split the array.
 * @param axis - The axis along which to split the array. Default is 0.
 */
export function split(
  a: ArrayLike,
  indicesOrSections: number | number[],
  axis: number = 0,
): Array[] {
  a = fudgeArray(a);
  axis = checkAxis(axis, a.ndim);
  const size = a.shape[axis];
  let sizes: number[];
  if (typeof indicesOrSections === "number") {
    if (size % indicesOrSections !== 0) {
      throw new Error(
        `Array of size ${size} cannot be split into ${indicesOrSections} equal parts`,
      );
    }
    const partSize = size / indicesOrSections;
    sizes = rep(indicesOrSections, partSize);
  } else {
    const indices = indicesOrSections.map((i) => (i < 0 ? i + size : i));
    const bounds = [0, ...indices, size];
    sizes = range(bounds.length - 1).map((i) => bounds[i + 1] - bounds[i]);
  }
  return splitBySizes(a, sizes, axis);
}

/**
 * Split an array into multiple sub-arrays, allowing unevenly sized sections.
 *
 * If the axis does not divide evenly, the first sections are one element
 * larger than the remaining sections.
 */
export function arraySplit(
  a: ArrayLike,
  indicesOrSections: number | number[],
  axis: number = 0,
): Array[] {
  a = fudgeArray(a);
  axis = checkAxis(axis, a.ndim);
  if (typeof indicesOrSections !== "number") {
    return split(a, indicesOrSections, axis);
  }

  const size = a.shape[axis];
  const partSize = Math.floor(size / indicesOrSections);
  const remainder = size % indicesOrSections;
  const sizes = [
    ...rep(remainder, partSize + 1),
    ...rep(indicesOrSections - remainder, partSize),
  ];
  return splitBySizes(a, sizes, axis);
}

/**
 * Split an array into multiple sub-arrays along the depth (third) axis.
 *
 * Equivalent to `split()` with `axis=2`. The input array must have at least
 * three dimensions.
 */
export function dsplit(
  a: ArrayLike,
  indicesOrSections: number | number[],
): Array[] {
  a = fudgeArray(a);
  if (a.ndim < 3) {
    throw new Error("dsplit only works on arrays of 3 or more dimensions");
  }
  return split(a, indicesOrSections, 2);
}

/**
 * Split an array into multiple sub-arrays horizontally (column-wise).
 *
 * Equivalent to `split()` along axis 1 for arrays of rank 2 or higher, or
 * along axis 0 for rank-1 arrays.
 */
export function hsplit(
  a: ArrayLike,
  indicesOrSections: number | number[],
): Array[] {
  a = fudgeArray(a);
  if (a.ndim === 0) {
    throw new Error("hsplit only works on arrays of 1 or more dimensions");
  }
  return split(a, indicesOrSections, a.ndim > 1 ? 1 : 0);
}

/**
 * Split an array into multiple sub-arrays vertically (row-wise).
 *
 * Equivalent to `split` with `axis=0`.
 */
export function vsplit(
  a: ArrayLike,
  indicesOrSections: number | number[],
): Array[] {
  return split(a, indicesOrSections, 0);
}

function splitBySizes(a: Array, sizes: number[], axis: number): Array[] {
  // Split in groups of up to 8 outputs, as the transpose rule turns into a
  // Concatenate primitive that has limited input arguments.
  const results: Array[] = [];
  for (let i = 0; i < sizes.length; i += 7) {
    if (i === sizes.length) {
      results.push(a);
      break;
    } else if (i + 8 >= sizes.length) {
      results.push(...(core.split(a, axis, sizes.slice(i)) as Array[]));
      break;
    } else {
      const groupSizes = [
        ...sizes.slice(i, i + 7),
        sizes.slice(i + 7).reduce((x, y) => x + y, 0),
      ];
      const outs = core.split(a, axis, groupSizes) as Array[];
      results.push(...outs.slice(0, -1));
      a = outs[outs.length - 1];
    }
  }
  return results;
}

/**
 * Join a sequence of arrays along an existing axis.
 *
 * The arrays must have the same shape, except in the dimension corresponding to
 * `axis` (the first, by default).
 *
 * No scalars can be passed to this function, as the axis is then ambiguous.
 */
export function concatenate(xs: Array[], axis: number = 0): Array {
  if (xs.length === 0)
    throw new Error("Need at least one array to concatenate");
  const shapes = xs.map(shape);
  axis = checkAxis(axis, shapes[0].length);
  for (let i = 1; i < shapes.length; i++) {
    if (
      shapes[i].length !== shapes[0].length ||
      !shapes[i].every((d, j) => j === axis || d === shapes[0][j])
    ) {
      throw new Error(
        `Cannot concatenate arrays ${xs[0].aval} and ${xs[i].aval} along axis ${axis}`,
      );
    }
  }
  // Concatenate the arrays in groups of 8 to avoid possibly exceeding the
  // `maxArgs` of the backend.
  let result = xs[0];
  for (let i = 1; i < xs.length; i += 7) {
    const group = xs.slice(i, i + 7);
    result = core.concatenate([result, ...group], axis) as Array;
  }
  return result;
}

/**
 * Join a sequence of arrays along a new axis.
 *
 * The `axis` parameter specifies the index of the new axis in the dimensions of
 * the result. For example, if `axis=0` it will be the first dimension and if
 * `axis=-1` it will be the last dimension.
 *
 * All shapes must have the same shape.
 */
export function stack(xs: ArrayLike[], axis: number = 0): Array {
  if (xs.length === 0) {
    throw new Error("Need at least one array to stack");
  }
  const shapes = xs.map((x) => shape(x));
  if (!shapes.every((s) => deepEqual(s, shapes[0]))) {
    throw new Error(
      `Cannot stack arrays with different shapes: ${JSON.stringify(shapes)}`,
    );
  }
  axis = checkAxis(axis, shapes[0].length + 1); // +1 for the new axis
  const newShape = shapes[0].toSpliced(axis, 0, 1);
  const newArrays = xs.map((x) => fudgeArray(x).reshape(newShape));
  return concatenate(newArrays, axis) as Array;
}

/**
 * Split an array into a sequence of arrays along the given axis.
 *
 * The `axis` parameter specifies the dimension of the input array to unstack
 * along; it is removed from the shape of each output array. This is the
 * inverse operation of `stack()`.
 */
export function unstack(x: ArrayLike, axis: number = 0): Array[] {
  x = fudgeArray(x);
  if (x.ndim === 0) {
    throw new Error("unstack requires arrays with rank > 0");
  }
  axis = checkAxis(axis, x.ndim);
  const size = x.shape[axis];
  if (size === 0) {
    x.dispose();
    return [];
  }
  return split(x, size, axis).map((part) => squeeze(part, axis));
}

/**
 * Horizontally stack arrays. Inputs are promoted to rank at least 1, then
 * concatenated along axis 1 (if rank-2 or higher) or 0 (if rank-1).
 */
export function hstack(xs: ArrayLike[]): Array {
  if (xs.length === 0) {
    throw new Error("Need at least one array to hstack");
  }
  const nds = xs.map(ndim);
  if (nds.some((n) => n !== nds[0])) {
    throw new Error(`Cannot stack different ranks: ${JSON.stringify(nds)}`);
  }
  if (nds[0] === 0) {
    return stack(xs); // Rank-0 arrays become rank-1
  } else if (nds[0] === 1) {
    return concatenate(xs as Array[]); // Rank-1 arrays become rank-1
  } else {
    // Rank-2 or higher arrays are concatenated along axis 1
    return concatenate(xs as Array[], 1);
  }
}

/**
 * Vertically stack arrays. Inputs are promoted to rank at least 2, then
 * concatenated along axis 0.
 */
export function vstack(xs: ArrayLike[]): Array {
  if (xs.length === 0) {
    throw new Error("Need at least one array to vstack");
  }
  const nds = xs.map(ndim);
  if (nds.some((n) => n !== nds[0])) {
    throw new Error(`Cannot stack different ranks: ${JSON.stringify(nds)}`);
  }
  if (nds[0] === 0) {
    return stack(xs).reshape([-1, 1]); // Rank-0 arrays become rank-2
  } else if (nds[0] === 1) {
    return stack(xs); // Rank-1 arrays become rank-2
  } else {
    // Rank-2 or higher arrays are concatenated along axis 0
    return concatenate(xs as Array[]);
  }
}

/**
 * Stack arrays depth-wise. Inputs are promoted to rank at least 3, then
 * concatenated along axis 2.
 */
export function dstack(xs: ArrayLike[]): Array {
  if (xs.length === 0) {
    throw new Error("Need at least one array to dstack");
  }
  const nds = xs.map(ndim);
  if (nds.some((n) => n !== nds[0])) {
    throw new Error(`Cannot stack different ranks: ${JSON.stringify(nds)}`);
  }
  if (nds[0] === 0) {
    return stack(xs).reshape([1, 1, -1]); // Rank-0 arrays become rank-3
  } else if (nds[0] === 1) {
    const ret = stack(xs, -1); // Tricky!
    return ret.reshape([1, ...ret.shape]);
  } else if (nds[0] === 2) {
    return stack(xs, -1);
  } else {
    return concatenate(xs as Array[], 2);
  }
}

/**
 * Stack arrays column-wise. Inputs are promoted to rank at least 2, then
 * concatenated along axis 1.
 */
export function columnStack(xs: ArrayLike[]): Array {
  if (xs.length === 0) {
    throw new Error("Need at least one array to columnStack");
  }
  const nds = xs.map(ndim);
  if (nds.some((n) => n !== nds[0])) {
    throw new Error(`Cannot stack different ranks: ${JSON.stringify(nds)}`);
  }
  if (nds[0] === 0) {
    return stack(xs).reshape([1, -1]); // Rank-0 arrays become rank-2
  } else if (nds[0] === 1) {
    return stack(xs, -1); // Rank-1 arrays become rank-2
  } else {
    // Rank-2 or higher arrays are concatenated along axis 1
    return concatenate(xs as Array[], 1);
  }
}

/** Flip an array vertically (axis=0). */
export function flipud(x: ArrayLike): Array {
  return flip(x, 0);
}

/** Flip an array horizontally (axis=1). */
export function fliplr(x: ArrayLike): Array {
  return flip(x, 1);
}

/** Rotate an array by 90 degrees in the plane specified by axes. */
export function rot90(
  m: ArrayLike,
  k: number = 1,
  axes: number[] = [0, 1],
): Array {
  if (!Number.isInteger(k)) throw new Error(`rot90: k must be an integer`);
  if (!JsArray.isArray(axes) || axes.length !== 2)
    throw new Error(`rot90: axes must contain exactly two axes`);

  const a = fudgeArray(m);
  const [axis1, axis2] = normalizeAxis(axes, a.ndim, false);
  switch (((k % 4) + 4) % 4) {
    case 0:
      return a;
    case 1:
      return swapaxes(flip(a, axis2), axis1, axis2);
    case 2:
      return flip(a, [axis1, axis2]);
    case 3:
      return flip(swapaxes(a, axis1, axis2), axis2);
    default:
      throw new Error(`rot90: unreachable ${k}`);
  }
}

/**
 * Roll the elements of an array along a specified axis.
 * @param a - Input array.
 * @param shift - The number of places by which elements are shifted. If multiple,
 * the shift is specified for each axis individually.
 * @param axis - The axis or axes to roll. If `null`, the array is flattened,
 * shifted, and then reshaped to its original shape.
 */
export function roll(
  a: ArrayLike,
  shift: number | number[],
  axis: core.Axis = null,
): Array {
  a = fudgeArray(a);
  if (axis === null) {
    return roll(a.ravel(), shift, 0).reshape(a.shape);
  }
  axis = normalizeAxis(axis, a.ndim, false);
  if (typeof shift === "number") {
    shift = rep(axis.length, shift);
  } else if (shift.length !== axis.length) {
    throw new Error(
      `roll: shift and axis must have the same length, got ` +
        `shift=${JSON.stringify(shift)} and axis=${JSON.stringify(axis)}`,
    );
  }
  for (const [s, ax] of zip(shift, axis)) {
    if (!Number.isInteger(s))
      throw new Error(`roll: shift must be an integer, got ${s}`);
    const n = a.shape[ax];
    const s1 = ((s % n) + n) % n;
    if (s1 !== 0) {
      const parts = split(a, [n - s1], ax);
      a = concatenate([parts[1], parts[0]], ax);
    }
  }
  return a;
}

export { transpose as permuteDims };

/** Interchange two axes of an array. */
export function swapaxes(a: ArrayLike, axis1: number, axis2: number): Array {
  a = fudgeArray(a);
  axis1 = checkAxis(axis1, a.ndim);
  axis2 = checkAxis(axis2, a.ndim);
  if (axis1 === axis2) return a;
  const perm = range(a.ndim);
  perm[axis1] = axis2;
  perm[axis2] = axis1;
  return transpose(a, perm);
}

/** Transpose the last two dimensions of an array. */
export function matrixTranspose(a: ArrayLike): Array {
  if (ndim(a) < 2)
    throw new Error(`matrixTranspose: input array must be at least 2D`);
  return moveaxis(a, -1, -2);
}

/** Return a 1-D flattened array containing the elements of the input. */
export function ravel(a: ArrayLike): Array {
  return fudgeArray(a).ravel();
}

/** Remove one or more length-1 axes from an array. */
export function squeeze(a: ArrayLike, axis: core.Axis = null): Array {
  const as = shape(a);
  if (axis === null) {
    axis = range(as.length).filter((i) => as[i] === 1);
  } else if (typeof axis === "number") {
    axis = [axis];
  }
  axis = axis.map((a) => checkAxis(a, as.length));
  for (const a of axis) {
    if (as[a] !== 1) throw new Error("Cannot squeeze axis with size != 1");
  }
  const newShape = as.filter((_, i) => !axis.includes(i));
  return reshape(a, newShape);
}

/**
 * Expand the shape of an array by inserting new axes of length 1.
 *
 * @param a - Input array.
 * @param axis - Position(s) in the expanded axes where the new axis (or axes)
 *   is placed. Can be a single integer or an array of integers.
 * @returns Array with the number of dimensions increased.
 *
 * @example
 * ```ts
 * const x = np.array([1, 2]);
 * np.expandDims(x, 0); // Shape [1, 2]
 * np.expandDims(x, 1); // Shape [2, 1]
 * np.expandDims(x, [0, 2]); // Shape [1, 2, 1]
 * ```
 */
export function expandDims(a: ArrayLike, axis: number | number[]): Array {
  const as = shape(a);
  axis = typeof axis === "number" ? [axis] : axis;
  axis = normalizeAxis(axis, as.length + axis.length);

  const newShape: number[] = [];
  let srcIdx = 0;
  for (let i = 0; i < as.length + axis.length; i++) {
    if (axis.includes(i)) {
      newShape.push(1);
    } else {
      newShape.push(as[srcIdx++]);
    }
  }
  return reshape(a, newShape);
}

/**
 * Repeat each element of an array after themselves.
 *
 * If no axis is provided, use the flattened input array, and return a flat
 * output array.
 */
export function repeat(a: ArrayLike, repeats: number, axis?: number): Array {
  if (!Number.isInteger(repeats) || repeats < 0) {
    throw new Error(
      `repeat: repeats must be a non-negative integer, got ${repeats}`,
    );
  }
  a = fudgeArray(a);
  if (axis === undefined) {
    a = ravel(a);
    axis = 0;
  }
  axis = checkAxis(axis, a.ndim);
  if (repeats === 1) {
    return a;
  }
  const broadcastedShape = a.shape.toSpliced(axis + 1, 0, repeats);
  const finalShape = a.shape.toSpliced(axis, 1, a.shape[axis] * repeats);
  return core
    .broadcast(a, broadcastedShape, [axis + 1])
    .reshape(finalShape) as Array;
}

/**
 * Construct an array by repeating A the number of times given by reps.
 *
 * If `A` is an array of shape `(d1, d2, ..., dn)` and `reps` is a sequence of
 * integers, the resulting array will have a shape of `(reps[0] * d1,
 * reps[1] * d2, ..., reps[n] * dn)`, with `A` tiled along each dimension.
 */
export function tile(a: ArrayLike, reps: number | number[]): Array {
  a = fudgeArray(a);
  if (typeof reps === "number") reps = [reps];
  if (!reps.every((r) => Number.isInteger(r) && r >= 0)) {
    throw new Error(
      `tile: reps must be non-negative integers, got ${JSON.stringify(reps)}`,
    );
  }
  // Prepend 1s to match dimensions
  const ndiff = reps.length - a.ndim;
  if (ndiff > 0) a = a.reshape([...rep(ndiff, 1), ...a.shape]);
  if (ndiff < 0) reps = [...rep(-ndiff, 1), ...reps];
  // Build broadcasted shape by interleaving reps where > 1: [r1, d1, r2, d2, ...]
  const broadcastedShape: number[] = [];
  const broadcastAxes: number[] = [];
  for (let i = 0; i < a.ndim; i++) {
    if (reps[i] > 1) {
      broadcastedShape.push(reps[i]);
      broadcastAxes.push(broadcastedShape.length - 1);
    }
    broadcastedShape.push(a.shape[i]);
  }
  const finalShape = a.shape.map((d, i) => reps[i] * d);
  return core
    .broadcast(a, broadcastedShape, broadcastAxes)
    .reshape(finalShape) as Array;
}

/**
 * Kronecker product of two arrays.
 *
 * The result has one axis per dimension of the higher-rank input, with size
 * `a.shape[i] * b.shape[i]`. The lower-rank input is promoted by prepending
 * singleton dimensions, matching NumPy's broadcasting rules.
 */
export function kron(a: ArrayLike, b: ArrayLike): Array {
  let x = fudgeArray(a);
  let y = fudgeArray(b);
  const nd = Math.max(x.ndim, y.ndim);
  if (nd === 0) return x.mul(y);
  if (x.ndim < nd) x = x.reshape([...rep(nd - x.ndim, 1), ...x.shape]);
  if (y.ndim < nd) y = y.reshape([...rep(nd - y.ndim, 1), ...y.shape]);
  // Interleave singleton axes so that broadcasting multiplies every pair of
  // elements, then collapse each `(a_i, b_i)` axis pair back into one axis.
  const xShape: number[] = [];
  const yShape: number[] = [];
  for (let i = 0; i < nd; i++) {
    xShape.push(x.shape[i], 1);
    yShape.push(1, y.shape[i]);
  }
  const outShape = x.shape.map((d, i) => d * y.shape[i]);
  return x.reshape(xShape).mul(y.reshape(yShape)).reshape(outShape);
}

/**
 * Return a new array with the specified shape.
 *
 * If the new array is larger than the original, the original data is repeated
 * cyclically to fill it. If it is smaller, the data is truncated. An empty
 * input, or an output with no elements, gives an array of zeros.
 */
export function resize(a: ArrayLike, newShape: number | number[]): Array {
  const arr = fudgeArray(a);
  const shape = typeof newShape === "number" ? [newShape] : newShape;
  if (!shape.every((d) => Number.isInteger(d) && d >= 0)) {
    throw new Error(
      `resize: newShape must be non-negative integers, got ${JSON.stringify(shape)}`,
    );
  }

  const { dtype, device } = arr;
  const size = iprod(arr.shape);
  const total = iprod(shape);
  if (size === 0 || total === 0) {
    arr.dispose();
    return zeros(shape, { dtype, device });
  }

  const flat = arr.ravel();
  const reps = Math.ceil(total / size);
  const tiled = reps > 1 ? tile(flat, reps) : flat;
  const trimmed =
    total === tiled.shape[0]
      ? tiled
      : take(tiled, arange(0, total, 1, { dtype: int32 }));
  return trimmed.reshape(shape);
}

/**
 * Broadcast an array to a shape, with NumPy-style broadcasing rules.
 *
 * In other words, this lets you append axes to the left, and/or expand
 * dimensions where the shape is 1.
 */
export function broadcastTo(a: ArrayLike, shape: number[]) {
  const nd = ndim(a);
  if (shape.length < nd) {
    throw new Error(
      `broadcastTo: target shape ${JSON.stringify(shape)} has fewer dimensions than input array: ${nd}`,
    );
  }
  return core.broadcast(a, shape, range(shape.length - nd)) as Array;
}

/** Broadcast input shapes to a common output shape. */
export function broadcastShapes(...shapes: number[][]): number[] {
  if (shapes.length === 0) return [];
  return shapes.reduce(generalBroadcast);
}

/** Broadcast arrays to a common shape. */
export function broadcastArrays(...arrays: ArrayLike[]): Array[] {
  const shapes = arrays.map((a) => shape(a));
  const outShape = broadcastShapes(...shapes);
  return arrays.map((a) => broadcastTo(a, outShape));
}

/**
 * Return specified diagonals.
 *
 * If a is 2D, return the diagonal of the array with the given offset. If a is
 * 3D or higher, compute diagonals along the two given axes (default: 0, 1).
 *
 * This returns a view over the existing array. The shape of the resulting array
 * is determined by removing the two axes along which the diagonal is taken,
 * then appending a new axis to the right with holding the diagonals.
 */
export function diagonal(
  a: ArrayLike,
  offset?: number,
  axis1?: number,
  axis2?: number,
): Array {
  return fudgeArray(a).diagonal(offset, axis1, axis2);
}

/**
 * Extract a diagonal or construct a diagonal array.
 *
 * If v is a 2D array, return the k-th diagonal of v (as a view). If v is a 1D
 * array, return a 2D array with v on the k-th diagonal.
 */
export function diag(v: ArrayLike, k = 0): Array {
  const a = fudgeArray(v);
  if (!Number.isInteger(k)) throw new Error(`k must be an integer, got ${k}`);
  if (a.ndim === 1) {
    const n = a.shape[0];
    const ret = where(eye(n).equal(1), a.ref, zerosLike(a));
    if (k > 0) {
      return pad(ret, [
        [0, k],
        [k, 0],
      ]);
    } else if (k < 0) {
      return pad(ret, [
        [-k, 0],
        [0, -k],
      ]);
    } else {
      return ret;
    }
  } else if (a.ndim === 2) {
    return diagonal(a, k);
  } else {
    throw new Error("numpy.diag only supports 1D and 2D arrays");
  }
}

/**
 * Create a two-dimensional array with the flattened input on the k-th
 * diagonal.
 */
export function diagflat(v: ArrayLike, k = 0): Array {
  return diag(ravel(v), k);
}

/**
 * Return the indices to access the main diagonal of an array.
 *
 * This returns a list of `ndim` index arrays, each holding `[0, 1, ..., n-1]`.
 * They can be used with advanced indexing to access the main diagonal of an
 * array with `ndim` dimensions, each of length `n`.
 */
export function diagIndices(n: number, ndim: number = 2): Array[] {
  if (!Number.isInteger(n) || n < 0)
    throw new Error(`n must be a nonnegative integer, got ${n}`);
  if (!Number.isInteger(ndim) || ndim < 0)
    throw new Error(`ndim must be a nonnegative integer, got ${ndim}`);
  if (ndim === 0) return [];
  const index = arange(n);
  return [index, ...range(ndim - 1).map(() => index.ref)];
}

/**
 * Return the indices to access the main diagonal of an array.
 *
 * The input array must be at least 2D, and all dimensions must be of equal
 * length. Returns a list of `ndim` index arrays of dtype `int32`, which can be
 * used to access the main diagonal of the array with `Array.slice()`.
 */
export function diagIndicesFrom(arr: ArrayLike): Array[] {
  const a = fudgeArray(arr);
  const nd = a.ndim;
  const aShape = a.shape;
  a.dispose();
  if (nd < 2) {
    throw new Error(
      `diagIndicesFrom: input array must be at least 2D, got ${nd}D`,
    );
  }
  if (!aShape.every((s) => s === aShape[0])) {
    throw new Error(
      `diagIndicesFrom: all dimensions of input must be equal, got shape ${JSON.stringify(aShape)}`,
    );
  }
  return diagIndices(aShape[0], nd);
}

/** Calculate the sum of the diagonal of an array along the given axes. */
export function trace(a: ArrayLike, offset = 0, axis1 = 0, axis2 = 1): Array {
  return diagonal(a, offset, axis1, axis2).sum(-1);
}

/**
 * Return a sorted copy of an array.
 *
 * The array is sorted along a specified axis (the last by default). This may be
 * an unstable sort, and it dispatches to device-specific implementation.
 */
export function sort(a: ArrayLike, axis: number = -1): Array {
  return fudgeArray(a).sort(axis);
}

/**
 * Return indices that would sort an array. Unlike `sort`, this is guaranteed to
 * be a stable sorting algorithm; it always returns the smaller index first in
 * event of ties.
 *
 * Returns an array of `int32` indices.
 *
 * The array is sorted along a specified axis (the last by default).
 */
export function argsort(a: ArrayLike, axis: number = -1): Array {
  return fudgeArray(a).argsort(axis);
}

/**
 * Append values to the end of an array.
 *
 * If `axis` is `null`, both inputs are flattened before concatenation.
 */
export function append(
  arr: ArrayLike,
  values: ArrayLike,
  axis: number | null = null,
): Array {
  if (axis === null) {
    return concatenate([ravel(arr), ravel(values)], 0);
  }
  const a = fudgeArray(arr);
  axis = checkAxis(axis, a.ndim);
  return concatenate([a, fudgeArray(values)], axis);
}

/**
 * Take elements from an array along an axis.
 *
 * This is equivalent to advanced indexing with integer indices over that
 * numbered axis. By default, the flattened array is used.
 */
export function take(
  a: ArrayLike,
  indices: ArrayLike,
  axis: number | null = null,
): Array {
  if (axis === null) {
    a = ravel(a);
    axis = 0;
  }
  axis = checkAxis(axis, ndim(a));
  return core.gather(a, [indices], [axis], axis) as Array;
}

/**
 * Take values from an array by matching 1D index slices along an axis.
 *
 * The input array and indices must have the same rank. Dimensions other than
 * `axis` follow standard broadcasting rules, and the output shape is the
 * broadcasted shape with the size of `indices` along `axis`.
 */
export function takeAlongAxis(
  a: ArrayLike,
  indices: ArrayLike,
  axis: number = -1,
): Array {
  a = fudgeArray(a);
  indices = fudgeArray(indices);
  if (a.ndim !== indices.ndim) {
    const aShape = a.shape;
    const indexShape = indices.shape;
    a.dispose();
    indices.dispose();
    throw new Error(
      `takeAlongAxis: input and indices must have the same rank, got ` +
        `${JSON.stringify(aShape)} and ${JSON.stringify(indexShape)}`,
    );
  }

  axis = checkAxis(axis, a.ndim);
  const outShape = indices.shape.slice();
  for (let i = 0; i < a.ndim; i++) {
    if (i === axis) continue;
    const aDim = a.shape[i];
    const indexDim = indices.shape[i];
    if (aDim !== indexDim && aDim !== 1 && indexDim !== 1) {
      const aShape = a.shape;
      const indexShape = indices.shape;
      a.dispose();
      indices.dispose();
      throw new Error(
        `takeAlongAxis: non-axis dimensions must broadcast, got ` +
          `${JSON.stringify(aShape)} and ${JSON.stringify(indexShape)}`,
      );
    }
    outShape[i] = Math.max(aDim, indexDim);
  }

  const coords: Array[] = [];
  for (let i = 0; i < a.ndim; i++) {
    if (i === axis) {
      coords.push(broadcastTo(indices, outShape));
    } else {
      const shape = rep(a.ndim, 1);
      shape[i] = a.shape[i];
      coords.push(
        broadcastTo(
          arange(0, a.shape[i], 1, { dtype: int32, device: a.device }).reshape(
            shape,
          ),
          outShape,
        ),
      );
    }
  }
  return core.gather(a, coords, range(a.ndim), 0) as Array;
}

/**
 * Select values from a list of choices based on a list of conditions.
 *
 * At each position, the output takes the value of the choice corresponding to
 * the first true condition. Where no condition is true, `defaultValue` is
 * used. Conditions are converted to boolean arrays, and all entries must be
 * mutually broadcast-compatible.
 *
 * @param condlist - List of array-like conditions, converted to booleans.
 * @param choicelist - List of arrays to choose from, same length as
 * `condlist`.
 * @param defaultValue - Value used where every condition is false. Default 0.
 */
export function select(
  condlist: ArrayLike[],
  choicelist: ArrayLike[],
  defaultValue: ArrayLike = 0,
): Array {
  if (condlist.length !== choicelist.length) {
    throw new Error(
      `select: condlist must have length equal to choicelist ` +
        `(${condlist.length} vs ${choicelist.length})`,
    );
  }
  if (condlist.length === 0) {
    throw new Error("select: condlist must be non-empty");
  }
  let output = fudgeArray(defaultValue);
  for (let i = condlist.length - 1; i >= 0; i--) {
    output = where(astype(condlist[i], bool), choicelist[i], output);
  }
  return output;
}

/**
 * Apply a function to 1D array slices along an axis.
 *
 * This is implemented internally with applications of `jax.vmap()`, rather than
 * iterating the function over a loop.
 */
export function applyAlongAxis(
  func1d: (x: Array) => Array,
  axis: number,
  x: ArrayLike,
): Array {
  const nd = ndim(x);
  axis = checkAxis(axis, nd);
  let func = func1d;
  for (let i = 1; i < nd - axis; i++) func = vmap(func, i) as any;
  for (let i = 0; i < axis; i++) func = vmap(func, 0) as any;
  // Example: If axis = 2 and then func now takes in [0, 1, 2, 3, 4] and returns
  // [0, 1, 4, 3, 2], so we need to transpose the results.
  const y = func(fudgeArray(x));
  const post = nd - axis - 1;
  return y.transpose([
    ...range(axis),
    ...range(axis + post, y.ndim),
    ...range(axis, axis + post).reverse(),
  ]);
}

/** Apply a function repeatedly over specified axes. */
export function applyOverAxes(
  func: (x: Array, axis: number) => Array,
  a: ArrayLike,
  axes: number[],
): Array {
  a = fudgeArray(a);
  for (const axis of axes) {
    const b = func(a, axis);
    if (b.ndim === a.ndim) a = b;
    else if (b.ndim === a.ndim - 1) a = expandDims(b, axis);
    else throw new Error("function must return array of the correct shape");
  }
  return a;
}

/**
 * Return if two arrays are element-wise equal within a tolerance.
 *
 * The formula used is `|actual - expected| <= atol + rtol * |expected|`, with
 * NaN values comparing equal if `equalNaN` is true.
 */
export function allclose(
  actual: Parameters<typeof array>[0],
  expected: Parameters<typeof array>[0],
  options?: { rtol?: number; atol?: number; equalNaN?: boolean },
): boolean {
  const { rtol = 1e-5, atol = 1e-7, equalNaN = false } = options ?? {};

  const x = array(actual);
  const y = array(expected);
  if (!deepEqual(x.shape, y.shape)) {
    return false;
  }

  const xData = x.dataSync();
  const yData = y.dataSync();
  for (let i = 0; i < xData.length; i++) {
    if (
      equalNaN
        ? isNaN(xData[i]) !== isNaN(yData[i])
        : isNaN(xData[i]) || isNaN(yData[i])
    ) {
      return false;
    }
    if (Math.abs(xData[i] - yData[i]) > atol + rtol * Math.abs(yData[i])) {
      return false;
    }
  }
  return true;
}

/**
 * Check if two arrays are element-wise equal.
 *
 * Returns False if the arrays have different shapes. If `equalNaN` is True,
 * NaNs in the same position are considered equal.
 */
export function arrayEqual(
  a1: ArrayLike,
  a2: ArrayLike,
  opts?: { equalNaN?: boolean },
): Array {
  a1 = fudgeArray(a1);
  a2 = fudgeArray(a2);
  if (!deepEqual(a1.shape, a2.shape)) {
    a1.dispose();
    a2.dispose();
    return array(false);
  }
  if (opts?.equalNaN) {
    // Where both are NaN, treat as equal; otherwise use element-wise equal
    const nanMask = isnan(a1.ref).mul(isnan(a2.ref));
    return where(nanMask, true, equal(a1, a2)).all();
  }
  return equal(a1, a2).all();
}

/**
 * Check if two arrays are element-wise equal after broadcasting.
 *
 * Unlike `arrayEqual`, this allows inputs with different but
 * broadcast-compatible shapes.
 */
export function arrayEquiv(a1: ArrayLike, a2: ArrayLike): Array {
  a1 = fudgeArray(a1);
  a2 = fudgeArray(a2);
  try {
    const [b1, b2] = broadcastArrays(a1, a2);
    return equal(b1, b2).all();
  } catch {
    a1.dispose();
    a2.dispose();
    return array(false);
  }
}

/** Matrix product of two arrays. */
export function matmul(x: ArrayLike, y: ArrayLike) {
  if (ndim(x) === 0 || ndim(y) === 0) {
    throw new Error("matmul: x and y must be at least 1D");
  }
  ((x = x as Array), (y = y as Array));
  if (y.ndim === 1) {
    // Matrix-vector product
    return core.dot(x, y) as Array;
  } else if (x.ndim === 1) {
    // Vector-matrix product
    return core.dot(x, swapaxes(y, -1, -2)) as Array;
  }
  // Otherwise, we multiply x: [..., N, K] and y: [..., K, M].
  return einsum("...nk,...km->...nm", x, y);
}

/** Matrix-vector product. x1 is [..., M, N], x2 is [..., N] → [..., M]. */
export function matvec(x1: ArrayLike, x2: ArrayLike): Array {
  if (ndim(x1) < 2 || ndim(x2) < 1)
    throw new Error("matvec: x1 must be at least 2D and x2 at least 1D");
  return einsum("...mn,...n->...m", x1, x2);
}

/** Vector-matrix product. x1 is [..., N], x2 is [..., N, M] → [..., M]. */
export function vecmat(x1: ArrayLike, x2: ArrayLike): Array {
  if (ndim(x1) < 1 || ndim(x2) < 2)
    throw new Error("vecmat: x1 must be at least 1D and x2 at least 2D");
  return einsum("...n,...nm->...m", x1, x2);
}

/** Dot product of two arrays. */
export function dot(x: ArrayLike, y: ArrayLike): Array {
  if (ndim(x) === 0 || ndim(y) === 0) {
    // Standard, scalar multiplication
    return multiply(x, y);
  }
  ((x = x as Array), (y = y as Array));
  if (y.ndim === 1) {
    // Matrix-vector product
    return core.dot(x, y) as Array;
  }
  // Otherwise, this is the "sum product" between the last axis of x, and the
  // second-to-last axis of y. (y.ndim >= 2)
  //
  // dot(x, y)[i,j,k,m] = sum(x[i,j,:] * y[k,:,m])
  return lax.dot(x, y, {
    lhsContractingDims: [-1],
    rhsContractingDims: [-2],
  });
}

/**
 * Compute the tensor dot product of two N-dimensional arrays.
 *
 * The behavior is determined by `axes`. If an integer `k`, sum over the last
 * `k` axes of x and the first `k` axes of y. If a tuple, then the first array
 * corresponds to the axes of x and the second to the axes of y.
 */
export function tensordot(
  x: ArrayLike,
  y: ArrayLike,
  axes: number | [number[], number[]] = 2,
): Array {
  x = fudgeArray(x);
  y = fudgeArray(y);
  if (typeof axes === "number") axes = [range(-axes, 0), range(axes)];
  return lax.dot(x, y, {
    lhsContractingDims: axes[0],
    rhsContractingDims: axes[1],
  });
}

/**
 * Einstein summation with string subscripts.
 *
 * @example
 * ```ts
 * import { numpy as np } from "@jax-js/jax";
 *
 * const a = np.ones([2, 3]);
 * const b = np.ones([3]);
 * np.einsum("ij,j", a, b); // Shape [2]
 * ```
 */
export function einsum(subscripts: string, ...operands: ArrayLike[]): Array;

/**
 * Einstein summation alternating between arrays and numeric indices.
 *
 * @example
 * ```ts
 * import { numpy as np } from "@jax-js/jax";
 *
 * const a = np.ones([2, 3]);
 * const b = np.ones([3]);
 * np.einsum(a, [0, 1], b, [1]); // Shape [2]
 * ```
 */
export function einsum(...args: (ArrayLike | number[])[]): Array;

/**
 * Einstein summation.
 *
 * This is a general API for performing tensor reductions, products,
 * transpositions, and traces using Einstein notation for referring to named
 * axes. See the docs for `numpy.einsum()` for more information.
 *
 * <https://numpy.org/doc/stable/reference/generated/numpy.einsum.html>
 *
 * The full einsum API is implemented, including implicit and explicit output
 * indices, ellipsis broadcasting, Unicode subscripts, and an optimal path
 * ordering algorithm. It lowers to one or more calls to:
 *
 * - `jax.lax.dot()`
 * - `jax.numpy.diagonal()`
 * - `jax.numpy.sum()`
 * - `jax.numpy.transpose()`
 */
export function einsum(...args: any[]): Array {
  if (args.length === 0)
    throw new Error("einsum: must provide at least one argument");
  let input: EinsumInput;
  let operands: Array[] = [];
  if (typeof args[0] === "string") {
    // Subscripts mode with remaining arguments as arrays.
    operands = args.slice(1).map(fudgeArray);
    input = parseEinsumExpression(
      args[0],
      operands.map((x) => x.shape),
    );
  } else {
    // Alternating arrays and index arrays.
    const n = args.length >> 1;
    const shapes: number[][] = [];
    const lhsIndices: number[][] = [];
    for (let i = 0; i < n; i++) {
      operands.push(fudgeArray(args[2 * i]));
      shapes.push(operands[i].shape);
      lhsIndices.push(args[2 * i + 1] as number[]);
    }
    let rhsIndex: number[];
    if (args.length % 2 === 1) {
      rhsIndex = args[2 * n] as number[];
    } else {
      // Implicit output indices: all indices that appear only once in the
      // inputs, in the order they appear.
      const indexCount: number[] = [];
      for (const i of lhsIndices.flat()) {
        indexCount[i] = (indexCount[i] ?? 0) + 1;
      }
      rhsIndex = [...indexCount.entries()]
        .filter(([_, count]) => count === 1)
        .map(([i, _]) => i);
    }
    input = { lhsIndices, rhsIndex, shapes };
  }

  const path = computeEinsumPath(input);
  if (DEBUG >= 3)
    console.info(`einsum: computed path: ${path.approximateFlops} flops`);

  // These will be mutated as we do each step of the einsum.
  const indexUsageCounts: number[] = [];
  for (const idx of [...input.lhsIndices.flat(), ...input.rhsIndex]) {
    indexUsageCounts[idx] = (indexUsageCounts[idx] ?? 0) + 1;
  }
  const indices = [...input.lhsIndices];

  // Process a tensor by reducing all indices not used in any other expressions,
  // and also taking diagonals for duplicate indices.
  const processSingleTensor = (
    ar: Array,
    index: number[],
    doNotReduce: number[] = [],
  ): [Array, number[]] => {
    index = index.slice();
    // 1. Take diagonal to remove all duplicated indices.
    diag: while (true) {
      for (let i = 0; i < index.length; i++) {
        const idx = index[i];
        const j = index.indexOf(idx, i + 1);
        if (j !== -1) {
          ar = diagonal(ar, 0, i, j);
          index.splice(j, 1);
          index.splice(i, 1);
          index.push(idx);
          continue diag;
        }
      }
      break;
    }
    // 2. Reduce all indices that are not in `doNotReduce` and have zero usage.
    for (let i = index.length - 1; i >= 0; i--) {
      const idx = index[i];
      if (indexUsageCounts[idx] === 0 && !doNotReduce.includes(idx)) {
        ar = sum(ar, i);
        index.splice(i, 1);
      }
    }
    return [ar, index];
  };

  for (const [i, j] of path.path) {
    let indexReduced: number[] = [];
    const indexGroup: number[] = [];
    for (const idx of [...indices[i], ...indices[j]]) {
      if (!indexGroup.includes(idx)) indexGroup.push(idx);
      // If the index is not in the output and isn't in any other inputs,
      // we can consider it reduced here.
      if (--indexUsageCounts[idx] === 0) indexReduced.push(idx);
    }
    const [a, aidx] = processSingleTensor(operands[i], indices[i], indices[j]);
    const [b, bidx] = processSingleTensor(operands[j], indices[j], indices[i]);
    // At this point, aidx and bidx are both unique index sets that need to be
    // in the output. We can use dot to combine them along reduction dims.
    indexReduced = indexReduced.filter((idx) => aidx.includes(idx));
    const indexBatch = aidx.filter(
      (idx) => bidx.includes(idx) && !indexReduced.includes(idx),
    );
    const result = lax.dot(a, b, {
      lhsContractingDims: indexReduced.map((idx) => aidx.indexOf(idx)),
      rhsContractingDims: indexReduced.map((idx) => bidx.indexOf(idx)),
      lhsBatchDims: indexBatch.map((idx) => aidx.indexOf(idx)),
      rhsBatchDims: indexBatch.map((idx) => bidx.indexOf(idx)),
    });
    operands.push(result);
    indices.push([
      ...indexBatch,
      ...aidx.filter((idx) => !bidx.includes(idx)),
      ...bidx.filter((idx) => !aidx.includes(idx)),
    ]);
    for (const idx of indices[indices.length - 1]) ++indexUsageCounts[idx];
  }

  // Special case: Einsum with just one operand produces an empty path, but we
  // may still need to do any reductions or traces. Process one more time.
  for (const idx of indices[operands.length - 1]) --indexUsageCounts[idx];
  const [ar, index] = processSingleTensor(
    operands[operands.length - 1],
    indices[operands.length - 1],
  );

  // At this point, `index` _must_ be some permutation of `rhsIndex`.
  const finalPerm = input.rhsIndex.map((idx) => index.indexOf(idx));
  return ar.transpose(finalPerm);
}

/**
 * Compute the inner product of two arrays.
 *
 * Unlike `jax.numpy.matmul()` or `jax.numpy.dot()`, this always performs a
 * contraction on the last axis.
 *
 * Returned array has shape `[...x.shape[:-1], ...y.shape[:-1]]`.
 */
export function inner(x: ArrayLike, y: ArrayLike): Array {
  return lax.dot(fudgeArray(x), fudgeArray(y), {
    lhsContractingDims: [-1],
    rhsContractingDims: [-1],
  });
}

/**
 * Compute the outer product of two arrays.
 *
 * If the input arrays are not 1D, they will be flattened. Returned array will
 * be of shape `[x.size, y.size]`.
 */
export function outer(x: ArrayLike, y: ArrayLike): Array {
  x = ravel(x);
  y = ravel(y);
  return multiply(x.reshape([x.shape[0], 1]), y);
}

/**
 * Generate a Vandermonde matrix from a 1D input vector.
 *
 * @param x - Input vector.
 * @param n - Number of columns. Defaults to `x.shape[0]`.
 * @param increasing - If true, powers increase from left to right.
 */
export function vander(
  x: ArrayLike,
  { n, increasing = false }: { n?: number; increasing?: boolean } = {},
): Array {
  x = fudgeArray(x);
  if (x.ndim !== 1) {
    const ndim = x.ndim;
    x.dispose();
    throw new Error(`vander: input must be 1D, got ${ndim}D`);
  }
  n ??= x.shape[0];
  if (!Number.isInteger(n) || n < 0) {
    x.dispose();
    throw new Error(`vander: n must be a non-negative integer, got ${n}`);
  }
  const rows = x.shape[0];
  if (n <= 1) return onesLike(x, { shape: [rows, n] });
  const tiled = broadcastTo(x.reshape([rows, 1]), [rows, n - 1]);
  const result = cumulativeProd(tiled, { axis: 1, includeInitial: true });
  return increasing ? result : flip(result, 1);
}

/**
 * Evaluate a polynomial at specific values.
 *
 * If `p` has length N, this returns the value
 * `p[0]*x**(N-1) + p[1]*x**(N-2) + ... + p[N-2]*x + p[N-1]`. Additional
 * dimensions in `p` are broadcast against `x`.
 *
 * @param p - Array of polynomial coefficients along the leading axis, from
 *   highest degree to the constant term.
 * @param x - Values at which to evaluate the polynomial.
 */
export function polyval(p: ArrayLike, x: ArrayLike): Array {
  p = fudgeArray(p);
  x = fudgeArray(x);
  if (p.ndim === 0) {
    const ndim = p.ndim;
    p.dispose();
    x.dispose();
    throw new Error(
      `polyval: coefficients must have at least one dimension, got ${ndim}D`,
    );
  }
  const n = p.shape[0];
  const powers = vander(ravel(x), { n }).reshape([...x.shape, n]);
  const coeffs = moveaxis(p, 0, -1);
  return vecdot(coeffs, powers);
}

/**
 * Return the sum of two polynomials.
 *
 * The first axis contains polynomial coefficients, ordered from highest degree
 * to the constant term. Remaining axes are broadcast batch dimensions. The
 * shorter coefficient axis is aligned with the end of the longer one.
 */
export function polyadd(a1: ArrayLike, a2: ArrayLike): Array {
  a1 = fudgeArray(a1);
  a2 = fudgeArray(a2);
  if (a1.ndim === 0 || a2.ndim === 0) {
    const [ndim1, ndim2] = [a1.ndim, a2.ndim];
    a1.dispose();
    a2.dispose();
    throw new Error(
      `polyadd: both inputs must be at least 1D arrays, got ${ndim1}D and ${ndim2}D`,
    );
  }

  // Match JAX's indexed-update semantics: the input with the longer
  // coefficient axis determines the result shape. For equal lengths, a1 does.
  let base = a1;
  let update = a2;
  if (a2.shape[0] > a1.shape[0]) [base, update] = [a2, a1];

  const updateShape = [update.shape[0], ...base.shape.slice(1)];
  try {
    update = broadcastTo(update, updateShape);
  } catch (e) {
    base.dispose();
    update.dispose();
    throw e;
  }
  const leading = base.shape[0] - update.shape[0];
  if (leading > 0) update = pad(update, { 0: [leading, 0] });
  return add(base, update);
}

/**
 * Return the difference of two polynomials.
 *
 * The first axis contains polynomial coefficients, ordered from highest degree
 * to the constant term. Remaining axes are broadcast batch dimensions. The
 * shorter coefficient axis is aligned with the end of the longer one.
 */
export function polysub(a1: ArrayLike, a2: ArrayLike): Array {
  a1 = fudgeArray(a1);
  a2 = fudgeArray(a2);
  if (a1.ndim === 0 || a2.ndim === 0) {
    const [ndim1, ndim2] = [a1.ndim, a2.ndim];
    a1.dispose();
    a2.dispose();
    throw new Error(
      `polysub: both inputs must be at least 1D arrays, got ${ndim1}D and ${ndim2}D`,
    );
  }

  // Match JAX's indexed-update semantics: the input with the longer
  // coefficient axis determines the result shape. For equal lengths, a1 does.
  const a2IsLonger = a2.shape[0] > a1.shape[0];
  let base = a1;
  let update = a2;
  if (a2IsLonger) [base, update] = [a2, a1];

  const updateShape = [update.shape[0], ...base.shape.slice(1)];
  try {
    update = broadcastTo(update, updateShape);
  } catch (e) {
    base.dispose();
    update.dispose();
    throw e;
  }
  const leading = base.shape[0] - update.shape[0];
  if (leading > 0) update = pad(update, { 0: [leading, 0] });
  return a2IsLonger ? subtract(update, base) : subtract(base, update);
}

/**
 * Return the derivative of the specified order of a polynomial.
 *
 * The first axis contains polynomial coefficients, ordered from highest degree
 * to the constant term. Remaining axes are batch dimensions. Coefficients are
 * promoted to a floating-point dtype. If `m` is at least the number of
 * coefficients, the result is empty, following JAX.
 *
 * @param p - Array of polynomial coefficients along the leading axis.
 * @param m - Order of differentiation, a non-negative integer. Default is 1.
 */
export function polyder(p: ArrayLike, m: number = 1): Array {
  p = fudgeArray(core.promoteToFloat(p));
  if (!Number.isInteger(m) || m < 0) {
    p.dispose();
    throw new Error(
      `polyder: order of derivative must be a non-negative integer, got ${m}`,
    );
  }
  if (m === 0) return p;
  if (p.ndim === 0) {
    const ndim = p.ndim;
    p.dispose();
    throw new Error(
      `polyder: coefficients must have at least one dimension, got ${ndim}D`,
    );
  }
  const n = p.shape[0];
  const length = Math.max(n - m, 0);
  // coeff[j] = (n - 1 - j) * (n - 2 - j) * ... * (n - m - j)
  const coeff: number[] = [];
  for (let j = 0; j < length; j++) {
    let c = 1;
    for (let i = 1; i <= m; i++) c *= n - j - i;
    coeff.push(c);
  }
  const batchBroadcastDims = rep(p.ndim - 1, 1);
  const scale = array(coeff, { dtype: p.dtype, device: p.device }).reshape([
    length,
    ...batchBroadcastDims,
  ]);
  const survivingCoeffs = p.slice([0, length]);
  return multiply(survivingCoeffs, scale);
}

/**
 * Return the product of two polynomials.
 */
export function polymul(a1: ArrayLike, a2: ArrayLike): Array {
  a1 = fudgeArray(a1);
  a2 = fudgeArray(a2);
  if (a1.ndim !== 1 || a2.ndim !== 1) {
    const [ndim1, ndim2] = [a1.ndim, a2.ndim];
    a1.dispose();
    a2.dispose();
    throw new Error(
      `polymul: both inputs must be 1D arrays, got ${ndim1}D and ${ndim2}D`,
    );
  }
  const promotedDtype = resultType(a1, a2);
  const dtype = isFloatDtype(promotedDtype) ? promotedDtype : DType.Float32;
  a1 = a1.astype(dtype);
  a2 = a2.astype(dtype);
  if (a1.shape[0] === 0) {
    a1.dispose();
    a1 = zeros([1], { dtype });
  }
  if (a2.shape[0] === 0) {
    a2.dispose();
    a2 = zeros([1], { dtype });
  }
  return convolve(a1, a2, "full");
}

/**
 * @function Compute the cross product of two arrays.
 *
 * Supports 2D (scalar result) and 3D cross products, with optional axis
 * arguments. If `axis` is given, it overrides `axisa`, `axisb`, and `axisc`.
 */
export const cross = jit(
  function cross(
    a: ArrayLike,
    b: ArrayLike,
    {
      axisa = -1,
      axisb = -1,
      axisc = -1,
      axis,
    }: { axisa?: number; axisb?: number; axisc?: number; axis?: number } = {},
  ): Array {
    if (axis !== undefined) {
      axisa = axis;
      axisb = axis;
      axisc = axis;
    }
    axisa = checkAxis(axisa, ndim(a));
    axisb = checkAxis(axisb, ndim(b));
    a = moveaxis(a, axisa, -1);
    b = moveaxis(b, axisb, -1);
    const da = a.shape.at(-1)!;
    const db = b.shape.at(-1)!;
    if ((da !== 2 && da !== 3) || (db !== 2 && db !== 3)) {
      throw new Error(
        `cross: incompatible dimensions for cross product (got ${da} and ${db})`,
      );
    }

    if (da === 2 && db === 2) {
      const [a0, a1] = split(a, 2, -1);
      const [b0, b1] = split(b, 2, -1);
      return squeeze(a0.mul(b1).sub(a1.mul(b0)), -1);
    }

    // Pad 2D inputs to 3D with a zero third component
    if (da === 2) {
      const zeroShape = [...a.shape.slice(0, -1), 1];
      a = concatenate([a, zeros(zeroShape)], -1);
    }
    if (db === 2) {
      const zeroShape = [...b.shape.slice(0, -1), 1];
      b = concatenate([b, zeros(zeroShape)], -1);
    }

    const [a0, a1, a2] = split(a, 3, -1);
    const [b0, b1, b2] = split(b, 3, -1);
    const c0 = a1.ref.mul(b2.ref).sub(a2.ref.mul(b1.ref));
    const c1 = a2.mul(b0.ref).sub(a0.ref.mul(b2));
    const c2 = a0.mul(b1).sub(a1.mul(b0));
    return moveaxis(concatenate([c0, c1, c2], -1), -1, axisc);
  },
  { staticArgnums: [2] },
);

/** Vector dot product of two arrays along a given axis. */
export function vecdot(
  x: ArrayLike,
  y: ArrayLike,
  { axis }: { axis?: number } = {},
): Array {
  const xaxis = checkAxis(axis ?? -1, ndim(x));
  const yaxis = checkAxis(axis ?? -1, ndim(y));
  if (shape(x)[xaxis] !== shape(y)[yaxis]) {
    throw new Error(
      "vecdot: shapes " +
        `${JSON.stringify(shape(x))} and ${JSON.stringify(shape(y))} ` +
        `not aligned along axis ${axis}: ${shape(x)[xaxis]} != ${shape(y)[yaxis]}`,
    );
  }
  x = moveaxis(x, xaxis, -1);
  y = moveaxis(y, yaxis, -1);
  return core.dot(x, y) as Array;
}

/**
 * Return the dot product of two vectors.
 *
 * Like vecdot() but flattens the arguments first into vectors.
 */
export function vdot(x: ArrayLike, y: ArrayLike): Array {
  return core.dot(ravel(x), ravel(y)) as Array;
}

function _convImpl(name: string, x: Array, y: Array, mode: string): Array {
  if (x.ndim !== 1 || y.ndim !== 1) {
    throw new Error(
      `${name}: both inputs must be 1D arrays, got ${x.ndim}D and ${y.ndim}D`,
    );
  }
  let flipOutput = false; // for correlate: output[k] = sum(x[i + k] * y[i]) = sum(y[i + (-k)] * x[i])
  if (x.shape[0] < y.shape[0]) {
    [x, y] = [y, x];
    if (name === "correlate") flipOutput = true;
  }
  if (name === "convolve") y = flip(y);

  let padding: lax.PaddingType;
  if (mode === "valid") padding = "VALID";
  else if (mode === "same") padding = "SAME_LOWER";
  else if (mode === "full") padding = [[y.shape[0] - 1, y.shape[0] - 1]];
  else {
    throw new Error(
      `${name}: invalid mode ${mode}, expected "full", "same", or "valid"`,
    );
  }

  const z = lax
    .conv(x.slice(null, null), y.slice(null, null), [1], padding)
    .slice(0, 0);
  return flipOutput ? flip(z) : z;
}

/** Convolution of two one-dimensional arrays. */
export function convolve(
  x: Array,
  y: Array,
  mode: "full" | "same" | "valid" = "full",
): Array {
  return _convImpl("convolve", x, y, mode);
}

/** Correlation of two one dimensional arrays. */
export function correlate(
  x: Array,
  y: Array,
  mode: "full" | "same" | "valid" = "valid",
): Array {
  return _convImpl("correlate", x, y, mode);
}

/**
 * Return a tuple of coordinate matrices from coordinate vectors.
 *
 * Make N-D coordinate arrays for vectorized evaluations of N-D scalar/vector
 * fields over N-D grids, given one-dimensional coordinate arrays x1, x2,…, xn.
 */
export function meshgrid(
  xs: Array[],
  { indexing }: { indexing?: "xy" | "ij" } = {},
): Array[] {
  indexing ??= "xy"; // Default for numpy is "xy"

  for (const x of xs) {
    if (x.ndim !== 1) {
      throw new Error(
        `meshgrid: all inputs must be 1D arrays, got ${x.ndim}D array`,
      );
    }
  }
  if (xs.length <= 1) return xs;
  if (indexing === "xy") {
    // For "xy" indexing, we just have to reverse the first two values.
    const [a, b, ...rest] = xs;
    const [rb, ra, ...rrest] = meshgrid([b, a, ...rest], { indexing: "ij" });
    return [ra, rb, ...rrest];
  }

  // Now do the actual meshgrid construction, using movement operators.
  const shape = xs.map((x) => x.shape[0]);
  return xs.map(
    (x, i) =>
      core.broadcast(x, shape, [
        ...range(i),
        ...range(i + 1, xs.length),
      ]) as Array,
  );
}

/**
 * Return an array representing the indices of a grid.
 *
 * Computes an array where the subarrays contain index values 0, 1, … varying
 * only along the corresponding axis. The result has shape
 * `[dimensions.length, ...dimensions]`.
 *
 * If `sparse` is set, returns one array per dimension instead, each with shape
 * 1 in all dimensions except its own.
 */
export function indices(
  dimensions: number[],
  opts?: DTypeAndDevice & { sparse?: false },
): Array;
export function indices(
  dimensions: number[],
  opts: DTypeAndDevice & { sparse: true },
): Array[];
export function indices(
  dimensions: number[],
  opts: DTypeAndDevice & { sparse: boolean },
): Array | Array[];
export function indices(
  dimensions: number[],
  { dtype, device, sparse }: DTypeAndDevice & { sparse?: boolean } = {},
): Array | Array[] {
  dtype = dtype ?? int32;
  if (dimensions.some((d) => !Number.isInteger(d) || d < 0)) {
    throw new Error(
      `indices: dimensions must be non-negative integers, got ${JSON.stringify(dimensions)}`,
    );
  }
  const output = dimensions.map((dim, i) => {
    const shape = rep(dimensions.length, 1);
    shape[i] = dim;
    const x = arange(0, dim, 1, { dtype, device }).reshape(shape);
    return sparse ? x : broadcastTo(x, dimensions);
  });
  if (sparse) return output;
  return output.length > 0 ? stack(output) : zeros([0], { dtype, device });
}

/** Construct an array by applying a function over each coordinate. */
export function fromfunction(
  func: (...indices: Array[]) => ArrayLike,
  shape: number[],
  opts?: DTypeAndDevice,
): Array;
export function fromfunction<
  Tree extends JsTree<ArrayLike>[] | { [key: string]: JsTree<ArrayLike> },
>(
  func: (...indices: Array[]) => Tree,
  shape: number[],
  opts?: DTypeAndDevice,
): MapJsTree<Tree, ArrayLike, Array>;
export function fromfunction(
  func: (...indices: Array[]) => JsTree<ArrayLike>,
  shape: number[],
  { dtype, device }: DTypeAndDevice = {},
): JsTree<Array> {
  dtype = dtype ?? float32;
  if (shape.some((d) => !Number.isInteger(d) || d < 0)) {
    throw new Error(
      `fromfunction: shape must be non-negative integers, got ${JSON.stringify(shape)}`,
    );
  }
  let f = func;
  for (let loopIndex = 0; loopIndex < shape.length; loopIndex++) {
    const mappedIndex = shape.length - 1 - loopIndex;
    const inputAxes = shape.map((_, dimensionIndex) =>
      dimensionIndex === mappedIndex ? 0 : null,
    );
    f = vmap(f, inputAxes) as typeof f;
  }
  return treeMap(
    fudgeArray,
    f(...shape.map((s) => arange(0, s, 1, { dtype, device }))),
  );
}

/**
 * Clip (limit) the values in an array.
 *
 * Given an interval, values outside the interval are clipped to the interval
 * edges. For example, if an interval of [0, 1] is specified, values smaller
 * than 0 become 0, and values larger than 1 become 1.
 *
 * If either bound is undefined, it is ignored.
 */
export function clip(a: ArrayLike, min?: ArrayLike, max?: ArrayLike): Array {
  a = fudgeArray(a);
  if (max !== undefined) {
    a = minimum(a, max);
  }
  if (min !== undefined) {
    a = maximum(a, min);
  }
  return a; // No clipping, just return the original array.
}

/**
 * Calculate the absolute value element-wise.
 *
 * This is the same function as `jax.numpy.abs()`.
 */
export function absolute(x: ArrayLike): Array {
  x = fudgeArray(x);
  return where(less(x.ref, 0), x.ref.mul(-1), x);
}

export { absolute as abs };

/**
 * Return an element-wise indication of sign of the input.
 *
 * NaN is returned for NaN input. Every comparison against a NaN is false, so it
 * has to be selected explicitly rather than falling out of the sign tests.
 */
export function sign(x: ArrayLike): Array {
  x = fudgeArray(x);
  const signs = where(notEqual(x.ref, 0), where(less(x.ref, 0), -1, 1), 0);
  return where(isnan(x), NaN, signs);
}

/**
 * Test element-wise whether the sign bit is set.
 *
 * Unlike comparisons with zero, this distinguishes `-0` from `0`. The sign of
 * NaN is also preserved, except where the platform canonicalizes NaN: JS
 * engines may do so when the cpu backend reads floats out of typed arrays, and
 * conversions of f16 NaN on GPU backends may lose the sign as well.
 */
export function signbit(x: ArrayLike): Array {
  const arr = fudgeArray(x);
  switch (arr.dtype) {
    case DType.Bool:
    case DType.Uint32:
      return zerosLike(arr, { dtype: DType.Bool });
    case DType.Int32:
      return less(arr, 0);
    default:
      // Read the sign bit of floats through a bitcast. There is no 16- or
      // 64-bit integer dtype, so f16 and f64 go through f32 first; the cast
      // keeps the sign bit for every value class.
      return less(arr.astype(DType.Float32).view(DType.Int32), 0);
  }
}

/**
 * @function
 * Return the value with the magnitude of x and the sign of y, element-wise.
 *
 * The sign is read from the sign bit of `y`, so `-0` counts as negative, and a
 * zero or NaN `y` still keeps the magnitude of `x`.
 */
export const copysign = jit(function copysign(x: Array, y: Array): Array {
  const magnitude = absolute(x);
  return where(signbit(y), magnitude.ref.mul(-1), magnitude);
});

/**
 * @function
 * Return the next representable value after `x` toward `toward`, element-wise.
 * Both inputs must be float32. Equal inputs return `toward`.
 */
export const nextafter = jit(function nextafter(
  x: Array,
  toward: Array,
): Array {
  if (x.dtype !== float32 || toward.dtype !== float32) {
    throw new TypeError("nextafter: both inputs must be float32");
  }
  const bits = x.view(int32);
  const target = toward.view(int32);
  const mask = array(0x7fffffff, { dtype: int32, device: bits.device });
  const magnitude = bitwiseAnd(bits.ref, mask.ref);
  const targetMagnitude = bitwiseAnd(target.ref, mask);

  const zero = magnitude.ref.equal(0);
  const same = bits.ref
    .equal(target.ref)
    .add(zero.ref.mul(targetMagnitude.ref.equal(0)));
  const nan = magnitude.ref
    .greater(0x7f800000)
    .add(targetMagnitude.ref.greater(0x7f800000));

  // Integer comparisons preserve subnormals on devices that flush them in
  // floating-point arithmetic. The magnitude bits increase away from zero.
  const targetSign = bitwiseAnd(target.ref, -0x80000000);
  const away = bits.ref
    .less(0)
    .equal(targetSign.ref.less(0))
    .mul(magnitude.less(targetMagnitude));
  const step = bits.add(where(away, 1, -1));
  const result = where(same, target, where(zero, targetSign.add(1), step));
  return where(nan, 0x7fc00000, result).view(float32);
});

/**
 * @function
 * Element-wise maximum of two arrays, ignoring NaNs.
 *
 * Unlike `maximum`, if one of the two elements is NaN, the other is returned.
 * NaN is only propagated when both elements are NaN.
 */
export const fmax = jit(function fmax(x1: Array, x2: Array): Array {
  return where(greater(x1.ref, x2.ref).add(isnan(x2.ref)), x1, x2);
});

/**
 * @function
 * Return element-wise minimum of the input arrays, ignoring NaNs.
 *
 * Unlike `minimum()`, if one of the elements is NaN, the other element is
 * returned. NaN is only propagated when both elements are NaN.
 */
export const fmin = jit(function fmin(x1: Array, x2: Array): Array {
  return where(logicalOr(less(x1.ref, x2.ref), isnan(x2.ref)), x1, x2);
});

/** @function Return element-wise positive values of the input (no-op). */
export const positive = fudgeArray;

/**
 * Return the Bartlett window of size M, a triangular taper.
 *
 * `w(n) = 1 - |2n - (M-1)| / (M-1)` for `0 <= n <= M-1`.
 */
export function bartlett(M: number): Array {
  if (M < 0 || !Number.isInteger(M)) {
    throw new RangeError(
      `Invalid window size for bartlett: ${M}. Must be a non-negative integer.`,
    );
  }
  if (M <= 1) return ones([M]);
  return subtract(1, absolute(linspace(-1, 1, M)));
}

/**
 * Return the Hann window of size M, a taper with a weighted cosine bell.
 *
 * `w(n) = 0.5 - 0.5 * cos(2πn/(M-1))` for `0 <= n <= M-1`.
 */
export function hann(M: number): Array {
  return cos(linspace(0, 2 * Math.PI, M))
    .mul(-0.5)
    .add(0.5);
}

/**
 * Return the Blackman window of size M, a taper formed with the first three
 * terms of a summation of cosines.
 *
 * `w(n) = 0.42 - 0.5 * cos(2πn/(M-1)) + 0.08 * cos(4πn/(M-1))` for
 * `0 <= n <= M-1`.
 */
export function blackman(M: number): Array {
  if (M < 0 || !Number.isInteger(M)) {
    throw new RangeError(
      `Invalid window size for blackman: ${M}. Must be a non-negative integer.`,
    );
  }
  if (M <= 1) {
    return ones([M]);
  }
  return cos(linspace(0, 2 * Math.PI, M))
    .mul(-0.5)
    .add(cos(linspace(0, 4 * Math.PI, M)).mul(0.08))
    .add(0.42);
}

/**
 * @function
 * Compute the Heaviside step function. It is defined piecewise:
 * - `heaviside(x1, x2) = 0` for `x1 < 0`,
 * - `heaviside(x1, x2) = x2` for `x1 == 0`,
 * - `heaviside(x1, x2) = 1` for `x1 > 0`.
 */
export const heaviside = jit(function heaviside(x1: Array, x2: Array) {
  return where(
    less(x1.ref, 0),
    0,
    where(greater(x1.ref, 0), 1, where(equal(x1, 0), x2, NaN)),
  );
});

/** Calculate element-wise square of the input array. */
export function square(x: ArrayLike): Array {
  x = fudgeArray(x);
  return x.ref.mul(x);
}

/** Element-wise tangent function (takes radians). */
export function tan(x: ArrayLike): Array {
  x = fudgeArray(x);
  return sin(x.ref).div(cos(x));
}

/**
 * @function
 * Return the normalized sinc function.
 *
 * The sinc function is defined as `sin(πx) / (πx)` for `x != 0`, and `1` for `x = 0`.
 * This is the normalized sinc function commonly used in signal processing.
 *
 * **Note:** JVP is not supported at x=0 due to discontinuous derivative. This
 * requires a custom JVP rule to handle properly (see JAX implementation).
 */
export const sinc = jit(function sinc(x: Array): Array {
  const pix = x.ref.mul(Math.PI);
  // sinc(0) = 1, otherwise sin(πx) / (πx)
  return where(equal(x, 0), 1, sin(pix.ref).div(pix));
});

/** Element-wise inverse cosine function (inverse of cos). */
export function acos(x: ArrayLike): Array {
  return subtract(pi / 2, asin(x));
}

/**
 * @function
 * Return element-wise hypotenuse for the given legs of a right triangle.
 *
 * In the original NumPy/JAX implementation, this function is more numerically
 * stable than `sqrt(x1**2 + x2**2)`. We don't currently implement those
 * stability improvements.
 */
export const hypot = jit(function hypot(x1: Array, x2: Array) {
  return sqrt(square(x1).add(square(x2)));
});

/**
 * @function
 * Element-wise arc tangent of y/x with correct quadrant.
 *
 * Returns the angle in radians between the positive x-axis and the point (x, y).
 * The result is in the range [-π, π].
 *
 * Uses numerically stable formulas:
 * - When x >= 0: atan2(y, x) = 2 * atan(y / (sqrt(x^2 + y^2) + x))
 * - When x < 0:  atan2(y, x) = 2 * atan((sqrt(x^2 + y^2) - x) / y)
 *
 * The output is ill-defined when both x and y are zero.
 */
export const atan2 = jit(function atan2(y: Array, x: Array) {
  const r = sqrt(square(x.ref).add(square(y.ref)));
  const xNeg = less(x.ref, 0);

  // Select numerator and denominator based on sign of x
  // When x >= 0: numer = y,     denom = r + x
  // When x < 0:  numer = r - x, denom = y
  const numer = where(xNeg.ref, r.ref.sub(x.ref), y.ref);
  const denom = where(xNeg, y, r.add(x));

  return atan(numer.div(denom)).mul(2);
});

export { asin as arcsin, acos as arccos, atan as arctan, atan2 as arctan2 };

/** Element-wise subtraction, with broadcasting. */
export function subtract(x: ArrayLike, y: ArrayLike): Array {
  x = fudgeArray(x);
  y = fudgeArray(y);
  return x.sub(y);
}

/** Calculates the floating-point division of x by y element-wise. */
export function trueDivide(x: ArrayLike, y: ArrayLike): Array {
  return multiply(core.promoteToFloat(x), reciprocal(y));
}

export { trueDivide as divide };

/**
 * Return the largest integer smaller or equal to the division of the inputs.
 *
 * The result is always rounded towards negative infinity.
 *
 * For floating-point inputs, this is equivalent to `floor(x / y)`.
 * For integer inputs, we use `(x - remainder(x, y)) / y` to handle
 * negative values correctly (note: may overflow near int32 boundaries).
 *
 * @param x - Dividend array.
 * @param y - Divisor array.
 * @returns Element-wise floor division of x by y.
 */
export function floorDivide(x: ArrayLike, y: ArrayLike): Array {
  x = fudgeArray(x);
  y = fudgeArray(y);
  if (isFloatDtype(x.dtype) || isFloatDtype(y.dtype)) {
    // For floats, floor(x / y) works correctly
    return floor(trueDivide(x, y));
  }
  // For integers, use (x - remainder(x, y)) / y to round toward -infinity
  // This avoids the truncation behavior of idiv which rounds toward zero
  return subtract(x, remainder(x.ref, y.ref)).div(y) as Array;
}

/**
 * @function
 * Calculate element-wise floating-point modulo operation.
 */
export const fmod = jit(function fmod(x: Array, y: Array): Array {
  return x.ref.sub(y.ref.mul(core.idiv(x, y) as Array));
});

/**
 * @function
 * Calculate element-wise remainder of the division (matches sign of y).
 */
export const remainder = jit(function remainder(x: Array, y: Array): Array {
  // The `Mod` primitive matches the sign of x, following JS rounding rules.
  // This function must match the sign of y instead.
  return core.mod(core.mod(x, y.ref).add(y.ref), y) as Array;
});

/**
 * Return element-wise quotient and remainder simultaneously.
 *
 * Equivalent to `[floorDivide(x, y), remainder(x, y)]`.
 *
 * @param x - Dividend array.
 * @param y - Divisor array.
 * @returns Tuple of [quotient, remainder].
 */
export function divmod(x: ArrayLike, y: ArrayLike): [Array, Array] {
  const xArr = fudgeArray(x);
  const yArr = fudgeArray(y);
  // floorDivide and remainder both consume their inputs, so use .ref for the first call
  return [floorDivide(xArr.ref, yArr.ref), remainder(xArr, yArr)];
}

/** Round input to the nearest integer towards zero. */
export function trunc(x: ArrayLike): Array {
  return core.idiv(x, 1) as Array; // Integer division truncates the decimal part.
}

/**
 * Return the fractional and integral parts of an array, element-wise.
 *
 * Both parts have the same sign as the input, and satisfy
 * `x == fractional + integral`. Integer inputs are promoted to float32.
 *
 * @param x - Input array.
 * @returns Tuple of [fractional part, integral part].
 */
export function modf(x: ArrayLike): [Array, Array] {
  x = fudgeArray(core.promoteToFloat(x));
  const whole = trunc(x.ref);
  return [x.sub(whole.ref), whole];
}

/**
 * @function
 * Round to the given number of decimals.
 *
 * Uses banker's rounding (round half to even) to match NumPy/JAX behavior.
 */
export const round = jit(
  function round(a: Array, decimals: number = 0): Array {
    if (decimals === 0) {
      return rint(a);
    }
    const factor = 10 ** decimals;
    return rint(a.mul(factor)).mul(1 / factor);
  },
  { staticArgnums: [1] },
);

export { round as around };

/**
 * @function
 * Round to the nearest integer, with ties going to the nearest even integer.
 */
export const rint = jit(function rint(x: Array): Array {
  // Banker's rounding: round half to even.
  const rounded = floor(x.ref.add(0.5));
  // When the fractional part is exactly 0.5, round to even.
  const half = x.ref.sub(floor(x)).equal(0.5);
  const odd = remainder(rounded.ref, 2).notEqual(0);
  return where(half.mul(odd), rounded.ref.sub(1), rounded);
});

/**
 * Compute `x1 * 2 ** x2` as a standard multiplication and exponentiation.
 *
 * This is the inverse of `frexp()`.
 */
export function ldexp(x1: ArrayLike, x2: ArrayLike): Array {
  return multiply(x1, exp2(x2));
}

/**
 * Decompose floating-point values into mantissa and two's exponent.
 *
 * The mantissa is returned in the range `(-1, 1)` with magnitude `>= 0.5` if
 * `x != 0`, and the exponent is an integer such that
 * `x = mantissa * 2**exponent`.
 */
export function frexp(x: ArrayLike): [Array, Array] {
  x = fudgeArray(x);
  const absx = absolute(x.ref);
  const exponent = where(
    equal(x.ref, 0),
    0,
    floor(log2(absx)).add(1).astype(DType.Int32),
  );
  const mantissa = x.div(exp2(exponent.ref.astype(x.dtype)));
  return [mantissa, exponent];
}

/** Calculate `2**p` for all p in the input array. */
export function exp2(p: ArrayLike): Array {
  return exp(multiply(p, Math.LN2));
}

/** Return the base-2 logarithm of x, element-wise. */
export function log2(x: ArrayLike): Array {
  return log(x).mul(Math.LOG2E);
}

/** Return the base-10 logarithm of x, element-wise. */
export function log10(x: ArrayLike): Array {
  return log(x).mul(Math.LOG10E);
}

/** Calculate `exp(x) - 1` element-wise. */
export function expm1(x: ArrayLike): Array {
  x = fudgeArray(core.promoteToFloat(x));

  const cutoff = x.dtype === DType.Float64 ? 0.01 : 0.1;
  const useSeries = absolute(x.ref).lessEqual(cutoff);
  // Clip past the cutoff, so that |x| == cutoff is not a tie in clip().
  const seriesX = clip(x.ref, -2 * cutoff, 2 * cutoff);
  // Evaluate through x^7 using Horner's method. At the cutoff, omitted terms
  // are below the dtype's precision.
  const series = seriesX.ref
    .mul(1 / 5040)
    .add(1 / 720)
    .mul(seriesX.ref)
    .add(1 / 120)
    .mul(seriesX.ref)
    .add(1 / 24)
    .mul(seriesX.ref)
    .add(1 / 6)
    .mul(seriesX.ref)
    .add(1 / 2)
    .mul(seriesX.ref)
    .add(1)
    .mul(seriesX);
  return where(useSeries, series, exp(x).sub(1));
}

/** Calculate the natural logarithm of `1 + x` element-wise. */
export function log1p(x: ArrayLike): Array {
  x = fudgeArray(core.promoteToFloat(x));

  const cutoff = x.dtype === DType.Float64 ? 0.01 : 0.2;
  const useSeries = absolute(x.ref).lessEqual(cutoff);
  // Clip past the cutoff, so that |x| == cutoff is not a tie in clip().
  const seriesX = clip(x.ref, -2 * cutoff, 2 * cutoff);
  // Evaluate through x^10 using Horner's method. At the cutoff, omitted terms
  // are below the dtype's precision.
  const series = seriesX.ref
    .mul(-1 / 10)
    .add(1 / 9)
    .mul(seriesX.ref)
    .sub(1 / 8)
    .mul(seriesX.ref)
    .add(1 / 7)
    .mul(seriesX.ref)
    .sub(1 / 6)
    .mul(seriesX.ref)
    .add(1 / 5)
    .mul(seriesX.ref)
    .sub(1 / 4)
    .mul(seriesX.ref)
    .add(1 / 3)
    .mul(seriesX.ref)
    .sub(1 / 2)
    .mul(seriesX.ref)
    .add(1)
    .mul(seriesX);
  return where(useSeries, series, log(x.add(1)));
}

/**
 * @function
 * Compute `log(exp(x1) + exp(x2))` avoiding overflow.
 */
export const logaddexp = jit(function logaddexp(x1: Array, x2: Array): Array {
  const xmax = maximum(x1.ref, x2.ref);
  const shift = where(isinf(xmax.ref), 0, xmax);
  return log(exp(x1.sub(shift.ref)).add(exp(x2.sub(shift.ref)))).add(shift);
});

/**
 * @function
 * Logarithm of the sum of exponentials of inputs in base-2 avoiding overflow.
 */
export const logaddexp2 = jit(function logaddexp2(x1: Array, x2: Array): Array {
  const xmax = maximum(x1.ref, x2.ref);
  const shift = where(isinf(xmax.ref), 0, xmax);
  return log2(exp2(x1.sub(shift.ref)).add(exp2(x2.sub(shift.ref)))).add(shift);
});

/** Convert angles from degrees to radians. */
export function deg2rad(x: ArrayLike): Array {
  return multiply(x, pi / 180);
}

/** @function Alias of `jax.numpy.deg2rad()`. */
export const radians = deg2rad;

/** Convert angles from radians to degrees. */
export function rad2deg(x: ArrayLike): Array {
  return multiply(x, 180 / pi);
}

/** @function Alias of `jax.numpy.rad2deg()`. */
export const degrees = rad2deg;

/**
 * Unwrap a periodic signal.
 *
 * Shifts values by multiples of `period` to reduce large differences between
 * consecutive values.
 *
 * @param p - Input array.
 * @param discont - Maximum discontinuity between values. Defaults to
 * `period / 2`. Values below `period / 2` are treated as `period / 2`.
 * @param axis - Axis along which unwrap will operate, default is the last axis.
 * @param period - Size of the range over which the input wraps. Default is
 * `2 * pi`.
 */
export function unwrap(
  p: ArrayLike,
  discont: number | null = null,
  axis: number = -1,
  period: number = 2 * pi,
): Array {
  const x = fudgeArray(core.promoteToFloat(p));
  axis = checkAxis(axis, x.ndim);
  if (x.shape[axis] <= 1) return x;

  // Round scalar constants to the array's dtype so backends agree on
  // boundary cases like a delta of `period / 2`.
  const toDtype =
    x.dtype === DType.Float64
      ? (v: number) => v
      : x.dtype === DType.Float16
        ? Math.f16round
        : Math.fround;
  const T = toDtype(period);
  const interval = toDtype(T / 2);
  const disc = toDtype(discont ?? T / 2);

  const skip = rep<[]>(axis, []);
  const [head, tail] = split(x.ref, [1], axis);
  const dd = tail.ref.sub(x.slice(...skip, [0, -1])); // p[1:] - p[:-1]

  // Compute `ddmod = mod(dd + interval, T) - interval` using Python modulo
  // semantics. Since `core.mod` follows `fmod`, adjust remainders whose sign
  // differs from `T`.
  const r = core.mod(dd.ref.add(interval), T) as Array;
  const pymod =
    T >= 0
      ? where(less(r.ref, 0), r.ref.add(T), r)
      : where(greater(r.ref, 0), r.ref.add(T), r);
  let ddmod = pymod.sub(interval);
  ddmod = where(
    logicalAnd(equal(ddmod.ref, -interval), greater(dd.ref, 0)),
    interval,
    ddmod,
  );
  const phaseCorrection = where(less(absolute(dd.ref), disc), 0, ddmod.sub(dd));
  return concatenate([head, tail.add(cumsum(phaseCorrection, axis))], axis);
}

/**
 * @function
 * Computes first array raised to power of second array, element-wise.
 */
export const power = jit(function power(x1: Array, x2: Array) {
  // TODO: This is a little bit inefficient since we need to handle negative
  // numbers to integer exponents, should eventually move it into the backend.
  const x2i = trunc(x2.ref);
  // Should be NaN if x1 < 0 and x2 is non-integer.
  const shouldBeNaN = multiply(x2.ref.notEqual(x2i.ref), x1.ref.less(0));
  // If x2 is odd integer, result sign matches x1, else it's positive.
  const resultSign = where(
    core.mod(x2i, 2).notEqual(0) as Array,
    where(x1.ref.less(0), -1, 1),
    1,
  );
  // For ensuring pow(x, +-0) == 1 for every x, and pow(+-1, +-inf) == 1.
  const isOne = logicalAnd(absolute(x1.ref).equal(1), isinf(x2.ref));
  // The derivative of log() is infinite at zero, so a zero base needs its own
  // branch for x2 >= 1. It is x1 if x2 = 1, x1^2 if x2 = 2 and 0 otherwise,
  // which has the first and second derivatives of x1^x2 at zero.
  const isZero = logicalAnd(x1.ref.equal(0), greaterEqual(x2.ref, 1));
  const powerOfZero = where(
    x2.ref.equal(1),
    x1.ref,
    where(x2.ref.equal(2), square(x1.ref), 0),
  );
  const base = where(isZero.ref, 1, absolute(x1));
  return where(
    logicalOr(x2.ref.equal(0), isOne),
    1,
    where(
      shouldBeNaN,
      nan,
      where(isZero, powerOfZero, exp(log(base).mul(x2)).mul(resultSign)),
    ),
  );
});

export { power as pow };

/**
 * Computes first array raised to power of second array, element-wise, after
 * promoting inputs to a floating-point dtype.
 */
export function floatPower(x1: ArrayLike, x2: ArrayLike): Array {
  x1 = fudgeArray(x1);
  x2 = fudgeArray(x2);
  const promotedDtype = core.promoteAvals(x1.aval, x2.aval).dtype;
  const dtype = isFloatDtype(promotedDtype) ? promotedDtype : DType.Float32;
  x1 = x1.astype(dtype);
  x2 = x2.astype(dtype);
  return power(x1, x2);
}

/** @function Calculate the element-wise cube root of the input array. */
export const cbrt = jit(function cbrt(x: Array) {
  // This isn't just power(x, 1/3) since we need to handle negative numbers.
  const sgn = where(less(x.ref, 0), -1, 1);
  return sgn.ref.mul(exp(log(x.mul(sgn)).mul(1 / 3)));
});

/**
 * @function
 * Calculate element-wise hyperbolic sine of input.
 *
 * `sinh(x) = (exp(x) - exp(-x)) / 2`
 */
export const sinh = jit(function sinh(x: Array) {
  const ex = exp(x);
  const emx = reciprocal(ex.ref);
  return ex.sub(emx).mul(0.5);
});

/**
 * @function
 * Calculate element-wise hyperbolic cosine of input.
 *
 * `cosh(x) = (exp(x) + exp(-x)) / 2`
 */
export const cosh = jit(function cosh(x: Array) {
  const ex = exp(x);
  const emx = reciprocal(ex.ref);
  return ex.add(emx).mul(0.5);
});

/**
 * @function
 * Calculate element-wise hyperbolic tangent of input.
 *
 * `tanh(x) = sinh(x)/cosh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))`
 */
export const tanh = jit(function tanh(x: Array) {
  // Avoid overflow for large x by taking advantage of alternate representations:
  // tanh(x) = -tanh(-x) = (1 - e^{-2x}) / (1 + e^{-2x})
  const negsgn = where(less(x.ref, 0), 1, -1);
  const en2x = exp(x.mul(negsgn.ref).mul(2));
  return en2x.ref.sub(1).div(en2x.add(1)).mul(negsgn);
});

/**
 * @function
 * Calculate element-wise inverse hyperbolic sine of input.
 *
 * `arcsinh(x) = ln(x + sqrt(x^2 + 1))`
 */
export const arcsinh = jit(function arcsinh(x: Array) {
  return log(x.ref.add(sqrt(square(x).add(1))));
});

/**
 * @function
 * Calculate element-wise inverse hyperbolic cosine of input.
 *
 * `arccosh(x) = ln(x + sqrt(x^2 - 1))`
 */
export const arccosh = jit(function arccosh(x: Array) {
  return log(x.ref.add(sqrt(square(x).sub(1))));
});

/**
 * @function
 * Calculate element-wise inverse hyperbolic tangent of input.
 *
 * `arctanh(x) = 0.5 * ln((1 + x) / (1 - x))`
 */
export const arctanh = jit(function arctanh(x: Array) {
  return log(add(1, x.ref).div(subtract(1, x))).mul(0.5);
});

export { arcsinh as asinh, arccosh as acosh, arctanh as atanh };

/**
 * Compute the variance of an array.
 *
 * The variance is computed for the flattened array by default, otherwise over
 * the specified axis.
 *
 * If `correction` is provided, the divisor in calculation is `N - correction`,
 * where `N` represents the number of elements (e.g., for Bessel's correction).
 */
export function var_(
  x: ArrayLike,
  axis: core.Axis = null,
  opts?: { mean?: ArrayLike; correction?: number } & core.ReduceOpts,
): Array {
  x = fudgeArray(x);
  axis = normalizeAxis(axis, x.ndim);
  const n = axis.reduce((acc, a) => acc * x.shape[a], 1);
  if (n === 0) {
    throw new Error("var: cannot compute variance over zero-length axis");
  }
  const mu =
    opts?.mean !== undefined
      ? opts.mean
      : mean(x.ref, axis, { keepdims: true });
  return square(x.sub(mu))
    .sum(axis, { keepdims: opts?.keepdims })
    .mul(1 / (n - (opts?.correction ?? 0)));
}

/**
 * Compute the variance of an array along the specified axis, ignoring NaNs.
 *
 * If `correction` is provided, the divisor in calculation is `N - correction`,
 * where `N` represents the number of non-NaN elements. Slices where
 * `N - correction` is not positive (including all-NaN slices) produce NaN.
 */
export function nanvar(
  x: ArrayLike,
  axis: core.Axis = null,
  opts?: { correction?: number } & core.ReduceOpts,
): Array {
  x = fudgeArray(x);
  if (!isFloatDtype(x.dtype)) x = x.astype(float32);
  const nanMask = isnan(x.ref);
  const count = sum(astype(logicalNot(nanMask.ref), int32), axis, {
    keepdims: opts?.keepdims,
  });
  const mu = nanmean(x.ref, axis, { keepdims: true });
  const centered = where(nanMask, 0, x.sub(mu));
  const sq = sum(square(centered), axis, { keepdims: opts?.keepdims });
  const divisor = count.sub(opts?.correction ?? 0);
  const invalid = divisor.ref.lessEqual(0);
  const numerator = where(invalid.ref, NaN, sq);
  return numerator.div(astype(where(invalid, 1, divisor), numerator.dtype));
}

/**
 * Compute the standard deviation of an array.
 *
 * The standard deviation is computed for the flattened array by default,
 * otherwise over the specified axis.
 *
 * If `correction` is provided, the divisor in calculation is `N - correction`,
 * where `N` represents the number of elements (e.g., for Bessel's correction).
 */
export function std(
  x: ArrayLike,
  axis: core.Axis = null,
  opts?: { mean?: ArrayLike; correction?: number } & core.ReduceOpts,
): Array {
  return sqrt(var_(x, axis, opts));
}

/**
 * Compute the standard deviation of an array along the specified axis,
 * ignoring NaNs.
 *
 * If `correction` is provided, the divisor in calculation is `N - correction`,
 * where `N` represents the number of non-NaN elements. Slices where
 * `N - correction` is not positive (including all-NaN slices) produce NaN.
 */
export function nanstd(
  x: ArrayLike,
  axis: core.Axis = null,
  opts?: { correction?: number } & core.ReduceOpts,
): Array {
  return sqrt(nanvar(x, axis, opts));
}

/** Estimate the sample covariance of a set of variables. */
export function cov(
  x: ArrayLike,
  y: ArrayLike | null = null,
  { rowvar = true }: { rowvar?: boolean } = {},
): Array {
  // x should shape (M, N) or (N,), representing N observations of M variables.
  x = fudgeArray(x);
  if (x.ndim === 1) x = x.reshape([1, x.shape[0]]);
  // optional set of additional observations, concatenated to m
  if (y !== null) {
    y = fudgeArray(y);
    if (y.ndim === 1) y = y.reshape([1, y.shape[0]]);
    x = vstack([x, y]);
  }
  if (!rowvar) x = x.transpose();
  const [_M, N] = x.shape;
  x = x.ref.sub(x.mean(1, { keepdims: true })); // Center variables
  return dot(x.ref, x.transpose()).div(N - 1); // [M, M]
}

/** Compute the Pearson correlation coefficients (in range `[-1, 1]`). */
export function corrcoef(x: ArrayLike, y?: ArrayLike): Array {
  const c = cov(x, y);
  const variances = diag(c.ref);
  const norm = sqrt(outer(variances.ref, variances));
  return c.div(norm);
}

/**
 * Test whether each element of an array is also present in a second array.
 *
 * Returns a boolean array of the same shape as `element` that is true where
 * the element is in `testElements`, and false otherwise. If `invert` is true,
 * the result is negated, as if by `logicalNot(isin(...))`.
 */
export function isin(
  element: ArrayLike,
  testElements: ArrayLike,
  opts?: { invert?: boolean },
): Array {
  element = fudgeArray(element);
  const outShape = element.shape;
  if (iprod(outShape) === 0) {
    fudgeArray(testElements).dispose();
    return astype(element, bool);
  }
  const elt = expandDims(ravel(element), 1);
  const test = ravel(testElements);
  const result = any(equal(elt, test), 1);
  return reshape(opts?.invert ? logicalNot(result) : result, outShape);
}

/** Test element-wise for positive or negative infinity, return bool array. */
export function isinf(x: ArrayLike): Array {
  x = fudgeArray(x);
  return isFloatDtype(x.dtype)
    ? x.ref.equal(Infinity).add(x.equal(-Infinity))
    : fullLike(x, false);
}

/** Test element-wise for NaN (Not a Number). */
export function isnan(x: ArrayLike): Array {
  x = fudgeArray(x);
  return isFloatDtype(x.dtype) ? x.ref.notEqual(x) : fullLike(x, false);
}

/** Test element-wise for negative infinity, return bool array. */
export function isneginf(x: ArrayLike): Array {
  x = fudgeArray(x);
  return isFloatDtype(x.dtype) ? x.equal(-Infinity) : fullLike(x, false);
}

/** Test element-wise for positive infinity, return bool array. */
export function isposinf(x: ArrayLike): Array {
  x = fudgeArray(x);
  return isFloatDtype(x.dtype) ? x.equal(Infinity) : fullLike(x, false);
}

/**
 * Replace NaN and infinite entries in an array.
 *
 * By default, NaNs are replaced with `0.0`, and infinities are are substituted
 * with the corresponding maximum or minimum finite values.
 */
export function nanToNum(
  x: ArrayLike,
  {
    nan = 0.0,
    posinf = null,
    neginf = null,
  }: {
    nan?: ArrayLike;
    posinf?: ArrayLike | null;
    neginf?: ArrayLike | null;
  } = {},
): Array {
  x = fudgeArray(x);
  x = where(isnan(x.ref), nan, x);
  posinf ??= isFloatDtype(x.dtype) ? finfo(x.dtype).max : iinfo(x.dtype).max;
  neginf ??= isFloatDtype(x.dtype) ? finfo(x.dtype).min : iinfo(x.dtype).min;
  x = where(isposinf(x.ref), posinf, x);
  x = where(isneginf(x.ref), neginf, x);
  return x;
}

/** Return the minimum of array elements along a given axis, ignoring NaNs. */
export function nanmin(
  a: ArrayLike,
  axis: core.Axis = null,
  opts?: core.ReduceOpts,
): Array {
  a = fudgeArray(a);
  if (!isFloatDtype(a.dtype)) return min(a, axis, opts);
  const nanMask = isnan(a.ref);
  const result = min(where(nanMask.ref, Infinity, a), axis, opts);
  return where(all(nanMask, axis, opts), NaN, result);
}

/**
 * @function
 * Test element-wise for finite values (not infinity or NaN).
 */
export const isfinite = jit(function isfinite(x: Array): Array {
  if (!isFloatDtype(x.dtype)) return fullLike(x, true);
  return isnan(x.ref).add(isinf(x)).notEqual(true);
});
