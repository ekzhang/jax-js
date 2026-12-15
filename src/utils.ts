/** @file Generic programming utilities with no dependencies on library code. */

export let DEBUG: number = 0;

/**
 * Set the debug level for verbose logging.
 *
 * 1. JIT compile logs
 * 2. Shader code
 * 3. Expressions and metadata
 * 4. JIT programs, tuning details
 * 5. Most verbose operation traces
 *
 * This is an experimental API and may change in behavior. Do not rely on this
 * in production.
 */
export function setDebug(level: number) {
  DEBUG = level;
}

export function assertNonNull<T>(_value: T): asserts _value is NonNullable<T> {}

export function unzip2<T, U>(pairs: Iterable<[T, U]>): [T[], U[]] {
  const lst1: T[] = [];
  const lst2: U[] = [];
  for (const [x, y] of pairs) {
    lst1.push(x);
    lst2.push(y);
  }
  return [lst1, lst2];
}

export function zip<T, U>(xs: T[], ys: U[]): [T, U][] {
  return xs.map((x, i) => [x, ys[i]]);
}

export function zipn<T>(...arrays: T[][]): T[][] {
  const minLength = Math.min(...arrays.map((x) => x.length));
  return Array.from({ length: minLength }, (_, i) =>
    arrays.map((arr) => arr[i]),
  );
}

export function sorted(arr: Iterable<number>): number[] {
  return [...arr].sort((a, b) => a - b);
}

export function rep<T>(
  length: number,
  value: T,
): (T extends (...args: any) => infer R ? R : T)[] {
  if (value instanceof Function) {
    return new Array(length).fill(0).map((_, i) => value(i));
  }
  return new Array(length).fill(value);
}

export function prod(arr: number[]): number {
  return arr.reduce((acc, x) => acc * x, 1);
}

export function gcd(...values: number[]): number {
  let a = 0;
  for (let b of values) {
    while (b !== 0) [a, b] = [b, a % b];
  }
  return Math.abs(a);
}

/** Shorthand for integer division, like in Python. */
export function intdiv(a: number, b: number): number {
  return Math.floor(a / b);
}

/** Clamp `x` to the range `[min, max]`. */
export function clamp(x: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, x));
}

/** Check if two objects are deep equal. */
export function deepEqual(a: any, b: any): boolean {
  if (a === b) {
    return true;
  }
  if (typeof a !== "object" || typeof b !== "object") {
    return false;
  }
  if (a === null || b === null) {
    return false;
  }
  if (Object.keys(a).length !== Object.keys(b).length) {
    return false;
  }
  for (const key of Object.keys(a)) {
    if (!deepEqual(a[key], b[key])) {
      return false;
    }
  }
  return true;
}

/** Produces a union of maps of sets. This mutates `a`. */
export function mapSetUnion<T, U>(
  a: Map<T, Set<U>>,
  b?: Map<T, Set<U>>,
): Map<T, Set<U>> {
  if (!b) return a;
  for (const [key, setB] of b.entries()) {
    const setA = a.get(key);
    if (setA) {
      for (const val of setB) {
        setA.add(val);
      }
    } else {
      a.set(key, setB);
    }
  }
  return a;
}

/** Splits the list based on a condition, `false` first then `true`. */
export function partitionList<T>(which: boolean[], array: T[]): [T[], T[]] {
  const falseList: T[] = [];
  const trueList: T[] = [];
  for (let i = 0; i < which.length; i++) {
    if (which[i]) {
      trueList.push(array[i]);
    } else {
      falseList.push(array[i]);
    }
  }
  return [falseList, trueList];
}

/** Compare two arrays of numbers lexicographically. */
export function lexCompare(a: number[], b: number[]): number {
  const minLength = Math.min(a.length, b.length);
  for (let i = 0; i < minLength; i++) {
    if (a[i] < b[i]) return -1;
    if (a[i] > b[i]) return 1;
  }
  return a.length - b.length;
}

/** Check if an object is a number pair, i.e., a tuple of two numbers. */
export function isNumberPair(x: unknown): x is [number, number] {
  return (
    Array.isArray(x) &&
    x.length === 2 &&
    typeof x[0] === "number" &&
    typeof x[1] === "number"
  );
}

/** Check an axis against number of dimensions, and resolve negative axes. */
export function checkAxis(axis: number, ndim: number): number {
  if (axis < -ndim || axis >= ndim) {
    throw new Error(
      `Axis ${axis} out of bounds for array of dimension ${ndim}`,
    );
  }
  return axis < 0 ? axis + ndim : axis;
}

/** Normalize common axis argument for functions, defaulting to all axes. */
export function normalizeAxis(
  axis: number | number[] | null,
  ndim: number,
  sort: boolean = true,
): number[] {
  if (axis === null) {
    return range(ndim); // default to all axes
  } else if (typeof axis === "number") {
    return [checkAxis(axis, ndim)];
  } else {
    const seen = new Set<number>();
    for (const a of axis) {
      const ca = checkAxis(a, ndim);
      if (seen.has(ca))
        throw new Error(`Duplicate axis ${ca} passed to function`);
      seen.add(ca);
    }
    return sort ? sorted(seen) : [...seen];
  }
}

/** Check that a shape ends in square matrix dimensions, and return the size. */
export function checkSquare(name: string, shape: number[]): number {
  if (shape.length < 2 || shape[shape.length - 1] !== shape[shape.length - 2]) {
    throw new Error(
      `${name}: input must be at least 2D square matrix, got shape ${JSON.stringify(shape)}`,
    );
  }
  return shape[shape.length - 1];
}

/** Check for an array of integers with no duplicates. */
export function checkInts(indices: number | number[]) {
  if (typeof indices === "number") {
    if (!Number.isInteger(indices))
      throw new TypeError(`Expected integer index, got ${indices}`);
  } else {
    const seen = new Set<number>();
    for (const i of indices) {
      if (!Number.isInteger(i))
        throw new TypeError(`Expected integer indices, got ${i}`);
      if (seen.has(i))
        throw new Error(`Duplicate index ${i} passed to function`);
      seen.add(i);
    }
  }
}

export function range(
  start: number,
  stop?: number,
  step: number = 1,
): number[] {
  if (stop === undefined) {
    stop = start;
    start = 0;
  }
  const result = [];
  for (let i = start; i < stop; i += step) {
    result.push(i);
  }
  return result;
}

export function isPermutation(axis: number[], n: number): boolean {
  if (axis.length !== n) return false;
  const seen = new Set<number>();
  for (const x of axis) {
    if (x < 0 || x >= n) return false;
    seen.add(x);
  }
  return seen.size === n;
}

export function invertPermutation(axis: number[]): number[] {
  const n = axis.length;
  if (!isPermutation(axis, n))
    throw new Error("invertPermutation: axis is not a permutation");
  const result = new Array(n);
  for (let i = 0; i < n; i++) {
    result[axis[i]] = i;
  }
  return result;
}

/** Topologically sort a DAG, given terminal nodes and an ancestor function. */
export function toposort<T>(terminals: T[], parents: (node: T) => T[]): T[] {
  const uniqueTerminals = [...new Set(terminals)];

  // Terminals are seeded with no children, so one that is also a parent of
  // another node is not pushed onto the stack (and counted) a second time.
  const childCounts: Map<T, number> = new Map(
    uniqueTerminals.map((node) => [node, 0]),
  );

  // First iteartion counts the number of children for each node.
  const stack = [...uniqueTerminals];
  while (true) {
    const node = stack.pop();
    if (!node) break;
    for (const parent of parents(node)) {
      if (childCounts.has(parent)) {
        childCounts.set(parent, childCounts.get(parent)! + 1);
      } else {
        childCounts.set(parent, 1);
        stack.push(parent);
      }
    }
  }

  // Second iteration produces a reverse topological order.
  const order: T[] = [];
  const frontier = uniqueTerminals.filter((n) => !childCounts.get(n));
  while (true) {
    const node = frontier.pop();
    if (!node) break;
    order.push(node);
    for (const parent of parents(node)) {
      const c = childCounts.get(parent)! - 1;
      childCounts.set(parent, c);
      if (c == 0) {
        frontier.push(parent);
      }
    }
  }

  return order.reverse();
}

/**
 * Returns the largest power of 2 less than or equal to `max`.
 *
 * If `hint` is nonzero, it will not return a number greater than the first
 * power of 2 that is greater than or equal to `hint`.
 */
export function findPow2(hint: number, max: number): number {
  if (max < 1) {
    throw new Error("max must be a positive integer");
  }
  let ret = 1;
  while ((hint === 0 || ret < hint) && 2 * ret <= max) {
    ret *= 2;
  }
  return ret;
}

/**
 * Implements a NumPy-style generalized broadcast rule on two array shapes.
 *
 * "When operating on two arrays, NumPy compares their shapes element-wise. It
 * starts with the trailing (i.e. rightmost) dimension and works its way left.
 * Two dimensions are compatible when:
 *   1. they are equal, or
 *   2. one of them is 1."
 *
 * Throws a TypeError if the broadcast is not possible.
 *
 * <https://numpy.org/doc/stable/user/basics.broadcasting.html#general-broadcasting-rules>
 */
export function generalBroadcast(a: number[], b: number[]): number[] {
  const out: number[] = [];
  let i = a.length - 1;
  let j = b.length - 1;
  for (; i >= 0 && j >= 0; i--, j--) {
    const x = a[i];
    const y = b[j];
    if (x === y) {
      out.push(x);
    } else if (x === 1) {
      out.push(y);
    } else if (y === 1) {
      out.push(x);
    } else {
      throw new TypeError(`Incompatible array broadcast shapes: ${a} vs ${b}`);
    }
  }
  for (; i >= 0; i--) {
    out.push(a[i]);
  }
  for (; j >= 0; j--) {
    out.push(b[j]);
  }
  return out.reverse();
}

/** @inline */
export type RecursiveArray<T> = T | RecursiveArray<T>[];

export function recursiveFlatten<T>(ar: RecursiveArray<T>): T[] {
  if (!Array.isArray(ar)) return [ar];
  return (ar as any).flat(Infinity); // Escape infinite type depth
}

/**
 * Print a finite number as a float literal for shader source. Integer-valued
 * numbers below 1e21 print without a decimal point in JS, which WGSL and GLSL
 * parse as integer literals: 2^63, for example, then overflows and the shader
 * fails to compile.
 */
export function floatLiteral(value: number): string {
  const s = value.toString();
  return /[.eE]/.test(s) ? s : s + ".0";
}

/** Strip an outermost pair of nested parentheses from an expression, if any. */
export function strip1(str: string): string {
  if (str[0] === "(" && str[str.length - 1] === ")") {
    return str.slice(1, -1);
  }
  return str;
}

export interface FpHashable {
  hash(state: FpHash): void;
}

const _stagingbuf = new DataView(new ArrayBuffer(8));

/** Murmur3 finalizer: spreads every input bit over the 32-bit output. */
function fmix32(h: number): number {
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

/**
 * Streaming hash for deduplicating compiler expressions, kernels and jaxprs.
 *
 * Two independent 32-bit lanes (murmur3-style mixing, `Math.imul`) are folded
 * into a 53-bit integer, so `value` is an exact JS number usable as a `Map`
 * key. This avoids BigInt arithmetic, which allocates on every update and made
 * hashing a large share of tracing time. It is good enough to deduplicate
 * expressions, though not adversarially collision-resistant.
 */
export class FpHash {
  #a = 8773157;
  #b = 0x9e3779b9 | 0;

  #word(x: number) {
    let k = Math.imul(x, 0xcc9e2d51);
    k = (k << 15) | (k >>> 17);
    k = Math.imul(k, 0x1b873593);
    let a = this.#a ^ k;
    a = (a << 13) | (a >>> 19);
    this.#a = (Math.imul(a, 5) + 0xe6546b64) | 0;
    let b = (this.#b + Math.imul(x ^ 0x7f4a7c15, 0x85ebca6b)) | 0;
    b ^= b >>> 15;
    this.#b = Math.imul(b, 0xc2b2ae35) ^ this.#a;
  }

  /** Hash an integer exactly, up to 2^53 in magnitude. */
  #int(x: number) {
    this.#word(x >>> 0);
    this.#word(Math.floor(x / 4294967296) | 0);
  }

  /** The current hash, an integer in [0, 2^53). */
  get value(): number {
    return (
      (fmix32(this.#a) & 0x1fffff) * 4294967296 + fmix32(this.#b ^ this.#a)
    );
  }

  update(
    x: string | boolean | number | bigint | null | undefined | FpHashable,
  ): this {
    if (typeof x === "string") {
      this.#word(0x51ed27 ^ x.length);
      for (let i = 0; i < x.length; i++) this.#word(x.charCodeAt(i));
    } else if (typeof x === "number") {
      if (Number.isSafeInteger(x) && !Object.is(x, -0)) {
        this.#word(0x2f9be6cc);
        this.#int(x);
      } else {
        // Floats (and -0, NaN, +/-Infinity) by their bit pattern.
        _stagingbuf.setFloat64(0, x, true);
        this.#word(0x3c6ef372);
        this.#word(_stagingbuf.getUint32(0, true));
        this.#word(_stagingbuf.getUint32(4, true));
      }
    } else if (typeof x === "boolean") {
      this.#word(x ? 69069841 : 63640693);
    } else if (typeof x === "bigint") {
      // Low 64 bits.
      this.#word(0x71657401);
      this.#word(Number(BigInt.asUintN(32, x)));
      this.#word(Number(BigInt.asUintN(32, x >> 32n)));
    } else if (x === null) {
      this.#word(37832657);
    } else if (x === undefined) {
      this.#word(18145117);
    } else {
      // If the object has a hash method, call it.
      x.hash(this);
    }
    return this;
  }

  static hash(
    ...values: (
      | string
      | boolean
      | number
      | bigint
      | null
      | undefined
      | FpHashable
    )[]
  ): number {
    const h = new FpHash();
    for (const x of values) h.update(x);
    return h.value;
  }
}

/** Run a function while caching it inline inside a `Map`. */
export function runWithCache<V>(
  cache: Map<string, V>,
  key: unknown,
  thunk: () => V,
): V {
  const keyStr = JSON.stringify(key);
  if (cache.has(keyStr)) {
    return cache.get(keyStr)!;
  } else {
    const value = thunk();
    cache.set(keyStr, value);
    return value;
  }
}

/** Async version of `runWithCache`. */
export async function runWithCacheAsync<V>(
  cache: Map<string, V>,
  key: unknown,
  thunk: () => Promise<V>,
): Promise<V> {
  const keyStr = JSON.stringify(key);
  if (cache.has(keyStr)) {
    return cache.get(keyStr)!;
  } else {
    const value = await thunk();
    cache.set(keyStr, value);
    return value;
  }
}
