function check(condition, context) {
    if (!condition) throw new Error(context);
}

export async function verify(bytes) {
    const {module, instance} = await WebAssembly.instantiate(bytes);
    const lib = instance.exports;
    check(WebAssembly.Module.imports(module).length === 0, "unexpected imports");
    check(!lib.infer(0) && !lib.setup(99, 2, 17), "invalid setup");

    // Two F16 rows, including a partial vector at the end of each row.
    check(lib.setup(1, 2, 17) === 68, "weight layout");
    const memory = lib.memory.buffer;
    const w = new DataView(memory, lib.weights_ptr(), 68);
    for (let i = 0; i < 34; i++) w.setUint16(i * 2, i < 17 ? 0x3c00 : 0xbc00, true);
    new Float32Array(memory, lib.input_ptr(), 17).fill(1);
    const y = new Float32Array(memory, lib.output_ptr(), 2);
    check(lib.infer(0) && y[0] === 17 && y[1] === -17, "projection");
    check(lib.infer(1) && Math.abs(y[0] + y[1] - 1) < 1e-6, "softmax");
    check(memory === lib.memory.buffer, "unexpected memory growth");

    check(lib.setup(8, 1, 32) === 34, "Q8_0 block layout");
    const block = new Uint8Array(lib.memory.buffer, lib.weights_ptr(), 34);
    block.set([0, 0x3c]); // unit scale
    block.fill(1, 2);
    new Float32Array(lib.memory.buffer, lib.input_ptr(), 32).fill(1);
    check(lib.infer(0) && new Float32Array(lib.memory.buffer, lib.output_ptr(), 1)[0] === 32, "Q8_0");
    return {simd: Boolean(lib.simd()), bytes: bytes.byteLength};
}

if (typeof process !== "undefined" && process.versions?.node) {
    const {readFile} = await import("node:fs/promises");
    const files = process.argv.slice(2);
    if (!files.length) files.push("target/wasm32-unknown-unknown/wasm/examples/web.wasm");
    for (const filename of files) console.log(await verify(await readFile(filename)));
}
