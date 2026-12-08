/**
 * @file Minimalist WebAssembly assembler. This allows you to emit WebAssembly
 * bytecode directly from the browser.
 *
 * Self-contained port of https://github.com/bwasti/wasmblr to TypeScript.
 * Some operation names in this module are written in `snake_case` to match
 * their names in the Wasm specification.
 *
 * Reference: https://pengowray.github.io/wasm-ops/.
 */

const magicModuleHeader = [0x00, 0x61, 0x73, 0x6d];
const moduleVersion = [0x01, 0x00, 0x00, 0x00];

function assert(condition: boolean, message?: string): asserts condition {
  if (!condition) {
    throw new Error(message || "Assertion failed");
  }
}

// From LLVM
function encodeSigned(n: number): number[] {
  const out: number[] = [];
  let more = true;
  while (more) {
    let byte = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (byte & 0x40) === 0) || (n === -1 && (byte & 0x40) !== 0)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    out.push(byte);
  }
  return out;
}

function encodeSigned64(value: bigint): number[] {
  const out: number[] = [];
  let n = BigInt.asIntN(64, value);
  while (true) {
    const byte = Number(n & 0x7fn);
    n >>= 7n;
    if (
      (n === 0n && (byte & 0x40) === 0) ||
      (n === -1n && (byte & 0x40) !== 0)
    ) {
      out.push(byte);
      return out;
    }
    out.push(byte | 0x80);
  }
}

function encodeUnsigned(n: number): number[] {
  const out: number[] = [];
  do {
    let byte = n & 0x7f;
    n = n >>> 7;
    if (n !== 0) {
      byte |= 0x80;
    }
    out.push(byte);
  } while (n !== 0);
  return out;
}

function encodeString(s: string): number[] {
  const bytes = new TextEncoder().encode(s);
  return [bytes.length, ...bytes];
}

function encodeBlocktype(type: Type[]): number[] {
  assert(type.length > 0, "blocktype must have at least one type");
  if (type.length === 1) return [type[0].typeId];
  // multi-value block: https://github.com/WebAssembly/multi-value
  return [
    0x60, // function type
    ...encodeUnsigned(0),
    ...encodeUnsigned(type.length),
    ...type.map((t) => t.typeId),
  ];
}

function encodeOpcode(opcode: number | [number, number]): number[] {
  if (typeof opcode === "number") return [opcode];
  return [opcode[0], ...encodeUnsigned(opcode[1])];
}

function appendLengthEncodedBlock(out: number[], inp: number[]): void {
  out.push(...encodeUnsigned(inp.length));
  for (const b of inp) out.push(b); // avoid RangeError if inp is too large
}

class Function_ {
  inputTypes: Type[];
  outputTypes: Type[];
  body: () => void;
  locals: Type[] = [];
  constructor(inputTypes: Type[], outputTypes: Type[], body?: () => void) {
    this.inputTypes = inputTypes;
    this.outputTypes = outputTypes;
    this.body = body || (() => {});
  }
  emit(): void {
    this.locals = [];
    this.body();
  }
}

interface ImportedFunction {
  module: string;
  name: string;
  inputTypes: Type[];
  outputTypes: Type[];
}

class Memory {
  min = 0;
  max = 0;
  isShared = false;
  aString = "";
  bString = "";

  constructor(readonly cg: CodeGenerator) {}

  /** Declare the size of the memory. Each page is 64 KiB. */
  pages(min: number, max: number = 0): this {
    assert(this.min === 0 && this.max === 0);
    this.min = min;
    this.max = max;
    return this;
  }

  export(a: string): this {
    assert(!this.isImport && !this.isExport, "already set");
    this.aString = a;
    return this;
  }

  shared(isShared: boolean): this {
    this.isShared = isShared;
    return this;
  }

  import(a: string, b: string): this {
    assert(!this.isImport && !this.isExport, "already set");
    this.aString = a;
    this.bString = b;
    return this;
  }

  size() {
    this.cg._emit(0x3f);
    this.cg._emit(0x00);
  }

  grow() {
    this.cg._emit(0x40);
    this.cg._emit(0x00);
  }

  get isImport(): boolean {
    return this.aString.length > 0 && this.bString.length > 0;
  }
  get isExport(): boolean {
    return this.aString.length > 0 && this.bString.length === 0;
  }
}

////////////////////////////////////////
// CodeGenerator class
////////////////////////////////////////

interface Type {
  typeId: number;
  name: string;
}

/** Public API of WebAssembly assembler. */
export class CodeGenerator {
  local: Local;
  i32: I32;
  i64: I64;
  f32: F32;
  f64: F64;
  v128: V128;
  i32x4: I32x4;
  f32x4: F32x4;
  memory: Memory;
  void: Type = { typeId: 0x40, name: "void" };

  #functions: Function_[] = [];
  #importedFunctions: ImportedFunction[] = [];
  #exportedFunctions = new Map<number, string>();
  #curFunction: Function_ | null = null;
  #curBytes: number[] = [];
  #typeStack: Type[] = [];
  #blockFrames: { idx: number; ty: Type[] }[] = [];

  constructor() {
    this.local = new Local(this);
    this.i32 = new I32(this);
    this.i64 = new I64(this);
    this.f32 = new F32(this);
    this.f64 = new F64(this);
    this.v128 = new V128(this);
    this.i32x4 = new I32x4(this);
    this.f32x4 = new F32x4(this);
    this.memory = new Memory(this);
  }

  // Control and branching instructions
  unreachable() {
    this._emit(0x00);
  }
  nop() {
    this._emit(0x01);
  }
  block(...type: Type[]) {
    this.#blockFrames.push({ idx: this.#typeStack.length, ty: type });
    this._emit(0x02);
    this._emit(encodeBlocktype(type));
  }
  loop(...type: Type[]) {
    this.#blockFrames.push({ idx: this.#typeStack.length, ty: type });
    this._emit(0x03);
    this._emit(encodeBlocktype(type));
  }
  if(...type: Type[]) {
    assert(this._pop().typeId === this.i32.typeId, "if_: expected i32");
    this.#blockFrames.push({ idx: this.#typeStack.length, ty: type });
    this._emit(0x04);
    this._emit(encodeBlocktype(type));
  }
  else() {
    assert(this.#blockFrames.length > 0, "else: no block to else");
    const frame = this.#blockFrames[this.#blockFrames.length - 1];
    this.#typeStack = this.#typeStack.slice(0, frame.idx);
    this._emit(0x05);
  }
  /** End a block (`block`, `if`/`else`, `loop`, or function). */
  end() {
    const frame = this.#blockFrames.pop();
    assert(frame !== undefined, "end: no block to end");
    this.#typeStack = this.#typeStack.slice(0, frame.idx);
    for (const ty of frame.ty) {
      if (ty.typeId !== this.void.typeId) this._push(ty);
    }
    this._emit(0x0b);
  }
  /** Branch to a block a certain depth outward on the stack. */
  br(depth: number) {
    this._emit(0x0c);
    this._emit(encodeUnsigned(depth));
  }
  /** Conditional branch to a block a certain depth outward on the stack. */
  br_if(depth: number) {
    assert(this._pop().typeId === this.i32.typeId, "br_if: expected i32");
    this._emit(0x0d);
    this._emit(encodeUnsigned(depth));
  }
  /** Jump table that indexes into a label vector (like switch). */
  br_table(...depths: number[]) {
    assert(this._pop().typeId === this.i32.typeId, "br_table: expected i32");
    assert(depths.length > 0, "br_table: expected at least one default depth");
    this._emit(0x0e);
    this._emit(encodeUnsigned(depths.length - 1));
    for (const d of depths) this._emit(encodeUnsigned(d));
  }
  /** Return from a function, branching out of the outermost block. */
  return() {
    this._emit(0x0f);
  }
  /** Call a function with the given ID. */
  call(fn: number) {
    const totalFunctions =
      this.#importedFunctions.length + this.#functions.length;
    assert(fn < totalFunctions, "function index does not exist");

    // Validate types are correct on the stack.
    const func =
      fn < this.#importedFunctions.length
        ? this.#importedFunctions[fn]
        : this.#functions[fn - this.#importedFunctions.length];
    for (let i = func.inputTypes.length - 1; i >= 0; i--) {
      const argType = this._pop();
      assert(
        argType.typeId === func.inputTypes[i].typeId,
        `call: argument ${i} type mismatch, expected ${func.inputTypes[i].name} got ${argType.name}`,
      );
    }
    for (const outputType of func.outputTypes) {
      this._push(outputType);
    }

    this._emit(0x10);
    this._emit(encodeUnsigned(fn));
  }
  /** Throw away an operand on the stack. */
  drop() {
    this._pop();
    this._emit(0x1a);
  }
  /** Select one of the first two operands (T, F) based on the third operand (i32)'s value. */
  select() {
    assert(
      this._pop().typeId === this.i32.typeId,
      "select: expected i32 condition",
    );
    // condition ? a : b
    const [b, a] = [this._pop(), this._pop()];
    assert(
      a.typeId === b.typeId,
      "select: expected same type for both operands",
    );
    this._push(a);
    this._emit(0x1b);
  }

  /** Import a JavaScript function; returns its index. */
  importFunction(
    module: string,
    name: string,
    inputTypes: Type[],
    outputTypes: Type[],
  ): number {
    if (this.#functions.length > 0)
      throw new Error("function imports must precede defining functions");
    const idx = this.#importedFunctions.length;
    this.#importedFunctions.push({ module, name, inputTypes, outputTypes });
    return idx;
  }

  /** Export a function. */
  export(fn: number, name: string) {
    this.#exportedFunctions.set(fn, name);
  }

  /** Declare a new function; returns its index. */
  function(inputTypes: Type[], outputTypes: Type[], body: () => void): number {
    const idx = this.#importedFunctions.length + this.#functions.length;
    this.#functions.push(new Function_(inputTypes, outputTypes, body));
    return idx;
  }

  // --- Implementation helpers

  _declareLocal(type: Type): number {
    assert(this.#curFunction !== null, "No current function");
    const idx =
      this.#curFunction.locals.length + this.#curFunction.inputTypes.length;
    this.#curFunction.locals.push(type);
    return idx;
  }

  _inputTypes(): Type[] {
    assert(this.#curFunction !== null, "No current function");
    return this.#curFunction.inputTypes;
  }

  _locals(): Type[] {
    assert(this.#curFunction !== null, "No current function");
    return this.#curFunction.locals;
  }

  _push(type: Type) {
    if (!type) throw new Error(`pushing type ${type}`);
    this.#typeStack.push(type);
  }
  _pop(): Type {
    assert(this.#typeStack.length > 0, "popping empty stack");
    return this.#typeStack.pop()!;
  }

  _emit(bytes: number | number[]) {
    if (typeof bytes === "number") this.#curBytes.push(bytes);
    else this.#curBytes.push(...bytes);
  }

  // Emit the complete module as an array of bytes.
  finish(): Uint8Array<ArrayBuffer> {
    this.#curBytes = [];
    const emittedBytes: number[] = [];
    emittedBytes.push(...magicModuleHeader);
    emittedBytes.push(...moduleVersion);

    // Type section
    const typeSectionBytes: number[] = [];
    const totalFunctionTypes =
      this.#importedFunctions.length + this.#functions.length;
    typeSectionBytes.push(...encodeUnsigned(totalFunctionTypes));

    for (const f of [...this.#importedFunctions, ...this.#functions]) {
      typeSectionBytes.push(0x60);
      typeSectionBytes.push(...encodeUnsigned(f.inputTypes.length));
      for (const t of f.inputTypes) {
        typeSectionBytes.push(t.typeId);
      }
      typeSectionBytes.push(...encodeUnsigned(f.outputTypes.length));
      for (const t of f.outputTypes) {
        typeSectionBytes.push(t.typeId);
      }
    }

    emittedBytes.push(0x01);
    appendLengthEncodedBlock(emittedBytes, typeSectionBytes);

    // Import section (for function and memory imports)
    const importSectionBytes: number[] = [];
    const numImports =
      this.#importedFunctions.length + (this.memory.isImport ? 1 : 0);

    if (numImports > 0) {
      importSectionBytes.push(...encodeUnsigned(numImports));

      // Add function imports first
      for (let i = 0; i < this.#importedFunctions.length; i++) {
        const f = this.#importedFunctions[i];
        importSectionBytes.push(...encodeString(f.module));
        importSectionBytes.push(...encodeString(f.name));
        importSectionBytes.push(0x00); // function import flag
        importSectionBytes.push(...encodeUnsigned(i)); // type index
      }

      // Add memory import if present
      if (this.memory.isImport) {
        importSectionBytes.push(...encodeString(this.memory.aString));
        importSectionBytes.push(...encodeString(this.memory.bString));
        importSectionBytes.push(0x02); // memory flag
        if (this.memory.max) {
          if (this.memory.isShared) {
            importSectionBytes.push(0x03);
          } else {
            importSectionBytes.push(0x01);
          }
          importSectionBytes.push(...encodeUnsigned(this.memory.min));
          importSectionBytes.push(...encodeUnsigned(this.memory.max));
        } else {
          assert(!this.memory.isShared, "shared memory must have a max size");
          importSectionBytes.push(0x00);
          importSectionBytes.push(...encodeUnsigned(this.memory.min));
        }
      }

      emittedBytes.push(0x02);
      appendLengthEncodedBlock(emittedBytes, importSectionBytes);
    }

    // Function section
    const functionSectionBytes: number[] = [];
    functionSectionBytes.push(...encodeUnsigned(this.#functions.length));
    for (let i = 0; i < this.#functions.length; i++) {
      const typeIndex = this.#importedFunctions.length + i;
      functionSectionBytes.push(...encodeUnsigned(typeIndex));
    }
    emittedBytes.push(0x03);
    appendLengthEncodedBlock(emittedBytes, functionSectionBytes);

    // Memory section (if defined locally)
    const memorySectionBytes: number[] = [];
    if (!this.memory.isImport && (this.memory.min || this.memory.max)) {
      memorySectionBytes.push(0x01); // always one memory
      if (this.memory.min && this.memory.max) {
        if (this.memory.isShared) {
          memorySectionBytes.push(0x03);
        } else {
          memorySectionBytes.push(0x01);
        }
        memorySectionBytes.push(...encodeUnsigned(this.memory.min));
        memorySectionBytes.push(...encodeUnsigned(this.memory.max));
      } else {
        assert(!this.memory.isShared, "shared memory must have a max size");
        memorySectionBytes.push(0x00);
        memorySectionBytes.push(...encodeUnsigned(this.memory.min));
      }
      emittedBytes.push(0x05);
      appendLengthEncodedBlock(emittedBytes, memorySectionBytes);
    }

    // Export section
    const exportSectionBytes: number[] = [];
    const numExports =
      this.#exportedFunctions.size + (this.memory.isExport ? 1 : 0);
    exportSectionBytes.push(...encodeUnsigned(numExports));
    if (this.memory.isExport) {
      exportSectionBytes.push(...encodeString(this.memory.aString));
      exportSectionBytes.push(0x02);
      exportSectionBytes.push(0x00); // one memory at index 0
    }
    for (const [key, name] of this.#exportedFunctions.entries()) {
      exportSectionBytes.push(...encodeString(name));
      exportSectionBytes.push(0x00);
      exportSectionBytes.push(...encodeUnsigned(key));
    }
    emittedBytes.push(0x07);
    appendLengthEncodedBlock(emittedBytes, exportSectionBytes);

    // Code section
    const codeSectionBytes: number[] = [];
    codeSectionBytes.push(...encodeUnsigned(this.#functions.length));
    for (const f of this.#functions) {
      this.#typeStack = [];
      this.#blockFrames = [{ idx: 0, ty: f.outputTypes }];
      this.#curFunction = f;
      this.#curBytes = [];
      f.emit();
      this.end();
      const bodyBytes = this.#curBytes;
      this.#curBytes = [];
      // Header: local declarations
      this.#curBytes.push(...encodeUnsigned(f.locals.length));
      for (const l of f.locals) {
        this._emit(0x01);
        this._emit(l.typeId);
      }
      const fnBytes = this.#curBytes.concat(bodyBytes);
      appendLengthEncodedBlock(codeSectionBytes, fnBytes);
    }
    this.#curFunction = null;

    emittedBytes.push(0x0a);
    appendLengthEncodedBlock(emittedBytes, codeSectionBytes);

    return new Uint8Array(emittedBytes);
  }
}

////////////////////////////////////////
// Local variables
////////////////////////////////////////

class Local {
  constructor(readonly cg: CodeGenerator) {}

  // Mimic operator()(type)
  declare(type: Type): number {
    return this.cg._declareLocal(type);
  }
  get(idx: number) {
    assert(Number.isInteger(idx), "getting non-integer local");
    const inputTypes = this.cg._inputTypes();
    if (idx < inputTypes.length) {
      this.cg._push(inputTypes[idx]);
    } else {
      this.cg._push(this.cg._locals()[idx - inputTypes.length]);
    }
    this.cg._emit(0x20);
    this.cg._emit(encodeUnsigned(idx));
  }
  set(idx: number) {
    const t = this.cg._pop();
    const inputTypes = this.cg._inputTypes();
    const expectedType =
      idx < inputTypes.length
        ? inputTypes[idx]
        : this.cg._locals()[idx - inputTypes.length];
    assert(
      expectedType.typeId === t.typeId,
      "can't set local to this value (wrong type)",
    );
    this.cg._emit(0x21);
    this.cg._emit(encodeUnsigned(idx));
  }
  tee(idx: number) {
    const t = this.cg._pop();
    const inputTypes = this.cg._inputTypes();
    const expectedType =
      idx < inputTypes.length
        ? inputTypes[idx]
        : this.cg._locals()[idx - inputTypes.length];
    assert(
      expectedType.typeId === t.typeId,
      "can't tee local to this value (wrong type)",
    );
    this.cg._emit(0x22);
    this.cg._emit(encodeUnsigned(idx));
    this.cg._push(expectedType);
  }
}

type TypeSpec = "i32" | "i64" | "f32" | "f64";

function UNARY_OP(
  op: string,
  opcode: number | [number, number],
  inType: TypeSpec,
  outType: TypeSpec,
) {
  return function (this: { cg: CodeGenerator }) {
    const t = this.cg._pop();
    assert(
      t.typeId === this.cg[inType].typeId,
      `invalid type for ${op} (${inType} -> ${outType})`,
    );
    this.cg._emit(encodeOpcode(opcode));
    this.cg._push(this.cg[outType]);
  };
}

function BINARY_OP(
  op: string,
  opcode: number | [number, number],
  typeA: TypeSpec,
  typeB: TypeSpec,
  outType: TypeSpec,
) {
  return function (this: { cg: CodeGenerator }) {
    const b = this.cg._pop();
    const a = this.cg._pop();
    assert(
      a.typeId === this.cg[typeA].typeId && b.typeId === this.cg[typeB].typeId,
      `invalid type for ${op} (${typeA}, ${typeB} -> ${outType})`,
    );
    this.cg._emit(encodeOpcode(opcode));
    this.cg._push(this.cg[outType]);
  };
}

function LOAD_OP(
  op: string,
  opcode: number | [number, number],
  outType: TypeSpec,
) {
  return function (
    this: { cg: CodeGenerator },
    align: number = 0,
    offset: number = 0,
  ) {
    const idxType = this.cg._pop();
    assert(idxType.typeId === this.cg.i32.typeId, `invalid type for ${op}`);
    this.cg._emit(encodeOpcode(opcode));
    this.cg._emit(encodeUnsigned(align));
    this.cg._emit(encodeUnsigned(offset));
    this.cg._push(this.cg[outType]);
  };
}

function STORE_OP(
  op: string,
  opcode: number | [number, number],
  inType: TypeSpec,
) {
  return function (
    this: { cg: CodeGenerator },
    align: number = 0,
    offset: number = 0,
  ) {
    const valType = this.cg._pop();
    const idxType = this.cg._pop();
    assert(
      valType.typeId === this.cg[inType].typeId,
      `invalid value type for ${op} (${inType})`,
    );
    assert(idxType.typeId === this.cg.i32.typeId, `invalid type for ${op}`);
    this.cg._emit(encodeOpcode(opcode));
    this.cg._emit(encodeUnsigned(align));
    this.cg._emit(encodeUnsigned(offset));
  };
}

////////////////////////////////////////
// I32 class
////////////////////////////////////////

class I32 implements Type {
  constructor(readonly cg: CodeGenerator) {}
  get typeId(): number {
    return 0x7f;
  }
  get name(): string {
    return "i32";
  }

  const(i: number) {
    this.cg._emit(0x41);
    this.cg._emit(encodeSigned(i));
    this.cg._push(this);
  }
  clz = UNARY_OP("clz", 0x67, "i32", "i32");
  ctz = UNARY_OP("ctz", 0x68, "i32", "i32");
  popcnt = UNARY_OP("popcnt", 0x69, "i32", "i32");
  lt_s = BINARY_OP("lt_s", 0x48, "i32", "i32", "i32");
  lt_u = BINARY_OP("lt_u", 0x49, "i32", "i32", "i32");
  gt_s = BINARY_OP("gt_s", 0x4a, "i32", "i32", "i32");
  gt_u = BINARY_OP("gt_u", 0x4b, "i32", "i32", "i32");
  le_s = BINARY_OP("le_s", 0x4c, "i32", "i32", "i32");
  le_u = BINARY_OP("le_u", 0x4d, "i32", "i32", "i32");
  ge_s = BINARY_OP("ge_s", 0x4e, "i32", "i32", "i32");
  ge_u = BINARY_OP("ge_u", 0x4f, "i32", "i32", "i32");
  add = BINARY_OP("add", 0x6a, "i32", "i32", "i32");
  sub = BINARY_OP("sub", 0x6b, "i32", "i32", "i32");
  mul = BINARY_OP("mul", 0x6c, "i32", "i32", "i32");
  div_s = BINARY_OP("div_s", 0x6d, "i32", "i32", "i32");
  div_u = BINARY_OP("div_u", 0x6e, "i32", "i32", "i32");
  rem_s = BINARY_OP("rem_s", 0x6f, "i32", "i32", "i32");
  rem_u = BINARY_OP("rem_u", 0x70, "i32", "i32", "i32");
  and = BINARY_OP("and", 0x71, "i32", "i32", "i32");
  or = BINARY_OP("or", 0x72, "i32", "i32", "i32");
  xor = BINARY_OP("xor", 0x73, "i32", "i32", "i32");
  shl = BINARY_OP("shl", 0x74, "i32", "i32", "i32");
  shr_s = BINARY_OP("shr_s", 0x75, "i32", "i32", "i32");
  shr_u = BINARY_OP("shr_u", 0x76, "i32", "i32", "i32");
  rotl = BINARY_OP("rotl", 0x77, "i32", "i32", "i32");
  rotr = BINARY_OP("rotr", 0x78, "i32", "i32", "i32");
  eqz = UNARY_OP("eqz", 0x45, "i32", "i32");
  eq = BINARY_OP("eq", 0x46, "i32", "i32", "i32");
  ne = BINARY_OP("ne", 0x47, "i32", "i32", "i32");
  wrap_i64 = UNARY_OP("wrap_i64", 0xa7, "i64", "i32");
  trunc_f32_s = UNARY_OP("trunc_f32_s", 0xa8, "f32", "i32");
  trunc_f32_u = UNARY_OP("trunc_f32_u", 0xa9, "f32", "i32");
  trunc_f64_s = UNARY_OP("trunc_f64_s", 0xaa, "f64", "i32");
  trunc_f64_u = UNARY_OP("trunc_f64_u", 0xab, "f64", "i32");
  load = LOAD_OP("load", 0x28, "i32");
  load8_s = LOAD_OP("load8_s", 0x2c, "i32");
  load8_u = LOAD_OP("load8_u", 0x2d, "i32");
  load16_s = LOAD_OP("load16_s", 0x2e, "i32");
  load16_u = LOAD_OP("load16_u", 0x2f, "i32");
  store = STORE_OP("store", 0x36, "i32");
  store8 = STORE_OP("store8", 0x3a, "i32");
  store16 = STORE_OP("store16", 0x3b, "i32");
  reinterpret_f32 = UNARY_OP("reinterpret_f32", 0xbc, "f32", "i32");

  trunc_sat_f32_s = UNARY_OP("trunc_sat_f32_s", [0xfc, 0x00], "f32", "i32");
  trunc_sat_f32_u = UNARY_OP("trunc_sat_f32_u", [0xfc, 0x01], "f32", "i32");
  trunc_sat_f64_s = UNARY_OP("trunc_sat_f64_s", [0xfc, 0x02], "f64", "i32");
  trunc_sat_f64_u = UNARY_OP("trunc_sat_f64_u", [0xfc, 0x03], "f64", "i32");
}

////////////////////////////////////////
// I64 class
////////////////////////////////////////

class I64 implements Type {
  constructor(readonly cg: CodeGenerator) {}
  get typeId(): number {
    return 0x7e;
  }
  get name(): string {
    return "i64";
  }

  const(i: bigint) {
    this.cg._emit(0x42);
    this.cg._emit(encodeSigned64(i));
    this.cg._push(this);
  }

  sub = BINARY_OP("sub", 0x7d, "i64", "i64", "i64");
  shl = BINARY_OP("shl", 0x86, "i64", "i64", "i64");
  shr_u = BINARY_OP("shr_u", 0x88, "i64", "i64", "i64");
  extend_i32_s = UNARY_OP("extend_i32_s", 0xac, "i32", "i64");
  extend_i32_u = UNARY_OP("extend_i32_u", 0xad, "i32", "i64");
  reinterpret_f64 = UNARY_OP("reinterpret_f64", 0xbd, "f64", "i64");
}

////////////////////////////////////////
// F32 class
////////////////////////////////////////

class F32 implements Type {
  constructor(readonly cg: CodeGenerator) {}
  get typeId(): number {
    return 0x7d;
  }
  get name(): string {
    return "f32";
  }

  const(f: number) {
    this.cg._emit(0x43);
    const buffer = new ArrayBuffer(4);
    new DataView(buffer).setFloat32(0, f, true);
    const bytes = new Uint8Array(buffer);
    for (let i = 0; i < 4; i++) {
      this.cg._emit(bytes[i]);
    }
    this.cg._push(this);
  }

  load = LOAD_OP("load", 0x2a, "f32");
  store = STORE_OP("store", 0x38, "f32");
  eq = BINARY_OP("eq", 0x5b, "f32", "f32", "i32");
  ne = BINARY_OP("ne", 0x5c, "f32", "f32", "i32");
  lt = BINARY_OP("lt", 0x5d, "f32", "f32", "i32");
  gt = BINARY_OP("gt", 0x5e, "f32", "f32", "i32");
  le = BINARY_OP("le", 0x5f, "f32", "f32", "i32");
  ge = BINARY_OP("ge", 0x60, "f32", "f32", "i32");
  abs = UNARY_OP("abs", 0x8b, "f32", "f32");
  neg = UNARY_OP("neg", 0x8c, "f32", "f32");
  ceil = UNARY_OP("ceil", 0x8d, "f32", "f32");
  floor = UNARY_OP("floor", 0x8e, "f32", "f32");
  trunc = UNARY_OP("trunc", 0x8f, "f32", "f32");
  nearest = UNARY_OP("nearest", 0x90, "f32", "f32");
  sqrt = UNARY_OP("sqrt", 0x91, "f32", "f32");
  add = BINARY_OP("add", 0x92, "f32", "f32", "f32");
  sub = BINARY_OP("sub", 0x93, "f32", "f32", "f32");
  mul = BINARY_OP("mul", 0x94, "f32", "f32", "f32");
  div = BINARY_OP("div", 0x95, "f32", "f32", "f32");
  min = BINARY_OP("min", 0x96, "f32", "f32", "f32");
  max = BINARY_OP("max", 0x97, "f32", "f32", "f32");
  copysign = BINARY_OP("copysign", 0x98, "f32", "f32", "f32");
  convert_i32_s = UNARY_OP("convert_i32_s", 0xb2, "i32", "f32");
  convert_i32_u = UNARY_OP("convert_i32_u", 0xb3, "i32", "f32");
  demote_f64 = UNARY_OP("demote_f64", 0xb6, "f64", "f32");
  reinterpret_i32 = UNARY_OP("reinterpret_i32", 0xbe, "i32", "f32");
}

////////////////////////////////////////
// F64 class
////////////////////////////////////////

class F64 implements Type {
  constructor(readonly cg: CodeGenerator) {}
  get typeId(): number {
    return 0x7c;
  }
  get name(): string {
    return "f64";
  }

  const(f: number) {
    this.cg._emit(0x44);
    const buffer = new ArrayBuffer(8);
    new DataView(buffer).setFloat64(0, f, true);
    const bytes = new Uint8Array(buffer);
    for (let i = 0; i < 8; i++) {
      this.cg._emit(bytes[i]);
    }
    this.cg._push(this);
  }

  load = LOAD_OP("load", 0x2b, "f64");
  store = STORE_OP("store", 0x39, "f64");
  eq = BINARY_OP("eq", 0x61, "f64", "f64", "i32");
  ne = BINARY_OP("ne", 0x62, "f64", "f64", "i32");
  lt = BINARY_OP("lt", 0x63, "f64", "f64", "i32");
  gt = BINARY_OP("gt", 0x64, "f64", "f64", "i32");
  le = BINARY_OP("le", 0x65, "f64", "f64", "i32");
  ge = BINARY_OP("ge", 0x66, "f64", "f64", "i32");
  abs = UNARY_OP("abs", 0x99, "f64", "f64");
  neg = UNARY_OP("neg", 0x9a, "f64", "f64");
  ceil = UNARY_OP("ceil", 0x9b, "f64", "f64");
  floor = UNARY_OP("floor", 0x9c, "f64", "f64");
  trunc = UNARY_OP("trunc", 0x9d, "f64", "f64");
  nearest = UNARY_OP("nearest", 0x9e, "f64", "f64");
  sqrt = UNARY_OP("sqrt", 0x9f, "f64", "f64");
  add = BINARY_OP("add", 0xa0, "f64", "f64", "f64");
  sub = BINARY_OP("sub", 0xa1, "f64", "f64", "f64");
  mul = BINARY_OP("mul", 0xa2, "f64", "f64", "f64");
  div = BINARY_OP("div", 0xa3, "f64", "f64", "f64");
  min = BINARY_OP("min", 0xa4, "f64", "f64", "f64");
  max = BINARY_OP("max", 0xa5, "f64", "f64", "f64");
  copysign = BINARY_OP("copysign", 0xa6, "f64", "f64", "f64");
  convert_i32_s = UNARY_OP("convert_i32_s", 0xb7, "i32", "f64");
  convert_i32_u = UNARY_OP("convert_i32_u", 0xb8, "i32", "f64");
  promote_f32 = UNARY_OP("promote_f32", 0xbb, "f32", "f64");
  reinterpret_i64 = UNARY_OP("reinterpret_i64", 0xbf, "i64", "f64");
}

////////////////////////////////////////
// Vector types (SIMD)
////////////////////////////////////////

type VectorTypeSpec = TypeSpec | "v128";

function VECTOR_OP(
  op: string,
  vopcode: number,
  inTypes: VectorTypeSpec[],
  outType: VectorTypeSpec,
) {
  return function (this: { cg: CodeGenerator }) {
    for (const inType of inTypes.toReversed()) {
      const actualType = this.cg._pop();
      assert(
        actualType.typeId === this.cg[inType].typeId,
        `invalid type for ${op} (${inTypes.join(", ")} -> ${outType})`,
      );
    }
    this.cg._emit(encodeOpcode([0xfd, vopcode]));
    this.cg._push(this.cg[outType]);
  };
}

// Like VECTOR_OP but also takes a lane.
function VECTOR_OPL(
  op: string,
  vopcode: number,
  inTypes: VectorTypeSpec[],
  outType: VectorTypeSpec,
) {
  return function (this: { cg: CodeGenerator }, lane: number) {
    for (const inType of inTypes.toReversed()) {
      const actualType = this.cg._pop();
      assert(
        actualType.typeId === this.cg[inType].typeId,
        `invalid type for ${op} (${inTypes} -> ${outType})`,
      );
    }
    this.cg._emit(encodeOpcode([0xfd, vopcode]));
    this.cg._emit(lane); // 1 byte
    this.cg._push(this.cg[outType]);
  };
}

function VECTOR_LOAD_OP(op: string, vopcode: number) {
  return function (
    this: { cg: CodeGenerator },
    align: number = 0,
    offset: number = 0,
  ) {
    const idxType = this.cg._pop();
    assert(idxType.typeId === this.cg.i32.typeId, `invalid type for ${op}`);
    this.cg._emit(encodeOpcode([0xfd, vopcode]));
    this.cg._emit(encodeUnsigned(align));
    this.cg._emit(encodeUnsigned(offset));
    this.cg._push(this.cg.v128);
  };
}

class V128 implements Type {
  constructor(readonly cg: CodeGenerator) {}
  get typeId(): number {
    return 0x7b;
  }
  get name(): string {
    return "v128";
  }

  load = VECTOR_LOAD_OP("load", 0x00);
  load32x2_s = VECTOR_LOAD_OP("load32x2_s", 0x05);
  load32x2_u = VECTOR_LOAD_OP("load32x2_u", 0x06);
  load32_splat = VECTOR_LOAD_OP("load32_splat", 0x09);
  load32_zero = VECTOR_LOAD_OP("load32_zero", 0x5c);

  store(align: number = 0, offset: number = 0) {
    const valType = this.cg._pop();
    assert(valType.typeId === this.cg.v128.typeId, `invalid type for store`);
    const idxType = this.cg._pop();
    assert(idxType.typeId === this.cg.i32.typeId, `invalid type for store`);
    this.cg._emit(0xfd);
    this.cg._emit(encodeUnsigned(0x0b));
    this.cg._emit(encodeUnsigned(align));
    this.cg._emit(encodeUnsigned(offset));
  }

  not = VECTOR_OP("not", 0x4d, ["v128"], "v128");
  and = VECTOR_OP("and", 0x4e, ["v128", "v128"], "v128");
  andnot = VECTOR_OP("andnot", 0x4f, ["v128", "v128"], "v128");
  or = VECTOR_OP("or", 0x50, ["v128", "v128"], "v128");
  xor = VECTOR_OP("xor", 0x51, ["v128", "v128"], "v128");
  bitselect = VECTOR_OP("bitselect", 0x52, ["v128", "v128", "v128"], "v128");
  any_true = VECTOR_OP("any_true", 0x53, ["v128"], "i32");
}

class I32x4 extends V128 {
  splat = VECTOR_OP("splat", 0x11, ["i32"], "v128");
  extract_lane = VECTOR_OPL("extract_lane", 0x1b, ["v128"], "i32");
  replace_lane = VECTOR_OPL("replace_lane", 0x1c, ["v128", "i32"], "v128");

  eq = VECTOR_OP("eq", 0x37, ["v128", "v128"], "v128");
  ne = VECTOR_OP("ne", 0x38, ["v128", "v128"], "v128");
  lt_s = VECTOR_OP("lt_s", 0x39, ["v128", "v128"], "v128");
  lt_u = VECTOR_OP("lt_u", 0x3a, ["v128", "v128"], "v128");
  gt_s = VECTOR_OP("gt_s", 0x3b, ["v128", "v128"], "v128");
  gt_u = VECTOR_OP("gt_u", 0x3c, ["v128", "v128"], "v128");
  le_s = VECTOR_OP("le_s", 0x3d, ["v128", "v128"], "v128");
  le_u = VECTOR_OP("le_u", 0x3e, ["v128", "v128"], "v128");
  ge_s = VECTOR_OP("ge_s", 0x3f, ["v128", "v128"], "v128");
  ge_u = VECTOR_OP("ge_u", 0x40, ["v128", "v128"], "v128");

  abs = VECTOR_OP("abs", 0xa0, ["v128"], "v128");
  neg = VECTOR_OP("neg", 0xa1, ["v128"], "v128");
  all_true = VECTOR_OP("all_true", 0xa3, ["v128"], "i32");
  bitmask = VECTOR_OP("bitmask", 0xa4, ["v128"], "i32");
  shl = VECTOR_OP("shl", 0xab, ["v128", "i32"], "v128");
  shr_s = VECTOR_OP("shr_s", 0xac, ["v128", "i32"], "v128");
  shr_u = VECTOR_OP("shr_u", 0xad, ["v128", "i32"], "v128");
  add = VECTOR_OP("add", 0xae, ["v128", "v128"], "v128");
  sub = VECTOR_OP("sub", 0xb1, ["v128", "v128"], "v128");
  mul = VECTOR_OP("mul", 0xb5, ["v128", "v128"], "v128");
  min_s = VECTOR_OP("min_s", 0xb6, ["v128", "v128"], "v128");
  min_u = VECTOR_OP("min_u", 0xb7, ["v128", "v128"], "v128");
  max_s = VECTOR_OP("max_s", 0xb8, ["v128", "v128"], "v128");
  max_u = VECTOR_OP("max_u", 0xb9, ["v128", "v128"], "v128");
  trunc_sat_f32x4_s = VECTOR_OP("trunc_sat_f32x4_s", 0xf8, ["v128"], "v128");
  trunc_sat_f32x4_u = VECTOR_OP("trunc_sat_f32x4_u", 0xf9, ["v128"], "v128");
}

class F32x4 extends V128 {
  splat = VECTOR_OP("splat", 0x13, ["f32"], "v128");
  extract_lane = VECTOR_OPL("extract_lane", 0x1f, ["v128"], "f32");
  replace_lane = VECTOR_OPL("replace_lane", 0x20, ["v128", "f32"], "v128");

  eq = VECTOR_OP("eq", 0x41, ["v128", "v128"], "v128");
  ne = VECTOR_OP("ne", 0x42, ["v128", "v128"], "v128");
  lt = VECTOR_OP("lt", 0x43, ["v128", "v128"], "v128");
  gt = VECTOR_OP("gt", 0x44, ["v128", "v128"], "v128");
  le = VECTOR_OP("le", 0x45, ["v128", "v128"], "v128");
  ge = VECTOR_OP("ge", 0x46, ["v128", "v128"], "v128");

  ceil = VECTOR_OP("ceil", 0x67, ["v128"], "v128");
  floor = VECTOR_OP("floor", 0x68, ["v128"], "v128");
  trunc = VECTOR_OP("trunc", 0x69, ["v128"], "v128");
  nearest = VECTOR_OP("nearest", 0x6a, ["v128"], "v128");

  abs = VECTOR_OP("abs", 0xe0, ["v128"], "v128");
  neg = VECTOR_OP("neg", 0xe1, ["v128"], "v128");
  sqrt = VECTOR_OP("sqrt", 0xe3, ["v128"], "v128");
  add = VECTOR_OP("add", 0xe4, ["v128", "v128"], "v128");
  sub = VECTOR_OP("sub", 0xe5, ["v128", "v128"], "v128");
  mul = VECTOR_OP("mul", 0xe6, ["v128", "v128"], "v128");
  div = VECTOR_OP("div", 0xe7, ["v128", "v128"], "v128");
  min = VECTOR_OP("min", 0xe8, ["v128", "v128"], "v128");
  max = VECTOR_OP("max", 0xe9, ["v128", "v128"], "v128");
  pmin = VECTOR_OP("pmin", 0xea, ["v128", "v128"], "v128");
  pmax = VECTOR_OP("pmax", 0xeb, ["v128", "v128"], "v128");
  convert_i32x4_s = VECTOR_OP("convert_i32x4_s", 0xfa, ["v128"], "v128");
  convert_i32x4_u = VECTOR_OP("convert_i32x4_u", 0xfb, ["v128"], "v128");

  relaxed_madd = VECTOR_OP(
    "relaxed_madd",
    0x105,
    ["v128", "v128", "v128"],
    "v128",
  );
  relaxed_nmadd = VECTOR_OP(
    "relaxed_nmadd",
    0x106,
    ["v128", "v128", "v128"],
    "v128",
  );
}
