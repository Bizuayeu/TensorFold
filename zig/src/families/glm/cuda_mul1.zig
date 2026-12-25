//! One stream's bounded scratch around the shared EXL3 linear; composed outputs are copied after rounding.
const cuda = @import("cuda");

pub const Runtime = struct {
    dense: cuda.exl3.Dense,
    input: ?cuda.DeviceBuffer = null,
    output: ?cuda.DeviceBuffer = null,
    owns_module: bool = true,

    pub fn init(d: *const cuda.Driver) !Runtime {
        return .{ .dense = try cuda.exl3.Dense.load(d) };
    }

    pub fn deinit(r: *Runtime) void {
        if (r.input) |*b| b.free();
        if (r.output) |*b| b.free();
        if (r.owns_module) r.dense.unload() else {
            inline for (.{ "xh", "z", "counters" }) |field| if (@field(r.dense, field)) |*b| b.free();
        }
        r.* = undefined;
    }

    fn grow(r: *Runtime, slot: *?cuda.DeviceBuffer, bytes: usize) !void {
        if (slot.* != null and slot.*.?.len >= bytes) return;
        const b = try cuda.DeviceBuffer.alloc(r.dense.d, bytes);
        if (slot.*) |*old| old.free();
        slot.* = b;
    }

    /// Called during loading, before graph capture; every subsequent projection call fits without allocating.
    pub fn reserve(r: *Runtime, stream: cuda.Stream, w: cuda.exl3.Weight) !void {
        try r.dense.reserve(stream, w);
        try r.grow(&r.input, 128 * @as(usize, w.k) * 2);
        try r.grow(&r.output, 128 * @as(usize, w.n) * 4);
    }

    /// A shared-expert side stream borrows the kernels and owns every mutable buffer, including the counters.
    pub fn clone(r: *const Runtime, stream: cuda.Stream) !Runtime {
        var other: Runtime = .{ .dense = .{ .d = r.dense.d, .lin = r.dense.lin }, .owns_module = false };
        errdefer other.deinit();
        inline for (.{ "input", "output" }) |field| if (@field(r, field)) |b| {
            @field(other, field) = try cuda.DeviceBuffer.alloc(r.dense.d, b.len);
        };
        inline for (.{ "xh", "z", "counters" }) |field| if (@field(r.dense, field)) |b| {
            @field(other.dense, field) = try cuda.DeviceBuffer.alloc(r.dense.d, b.len);
        };
        if (other.dense.counters) |*b| try b.fill8(0, stream.handle);
        return other;
    }

    /// Strided bf16 inputs and bf16/fp32 outputs, with each row retaining the shared linear's shape-fixed plan.
    pub fn run(r: *const Runtime, stream: cuda.Stream, w: cuda.exl3.Weight, x: u64, ldx: usize, out: u64, ldy: usize, rows: usize, wide: bool, prompt: bool) !void {
        return r.runFirst(stream, w, x, ldx, out, ldy, rows, wide, prompt, w.n);
    }

    /// Two projections of one input into consecutive columns of each row, the second's first `rest`. Up to 16 rows of
    /// 4-bit weights take one rotation and one launch (exl3.Linear.matmulGroup: each keeps its own bits).
    pub fn runPair(r: *const Runtime, stream: cuda.Stream, ws: [2]cuda.exl3.Weight, x: u64, ldx: usize, out: u64, ldy: usize, rows: usize, wide: bool, prompt: bool, rest: usize) !void {
        const elem: usize = if (wide) 4 else 2;
        const n0: usize = ws[0].n;
        const n1: usize = ws[1].n;
        const second = out + n0 * elem;
        if (!r.pairs(ws, rows) or (rows > 1 and ldx != ws[0].k)) {
            try r.run(stream, ws[0], x, ldx, out, ldy, rows, wide, prompt);
            return r.runFirst(stream, ws[1], x, ldx, second, ldy, rows, wide, prompt, rest);
        }
        if (rest == 0 or rest > n1 or ldy < n0 + rest) return error.RowStride;
        const xh = r.dense.xh.?.ptr;
        const z: u64 = if (r.dense.z) |b| b.ptr else 0;
        const held = (r.output orelse return error.Exl3Scratch).ptr;
        const y: cuda.exl3.DType = if (wide) .f32 else .bf16;
        if (rows == 1) { // the first in its place; a padded second beside it first
            const ys = [2]u64{ out, if (rest == n1) second else held };
            try r.dense.lin.matmulGroup(stream, &ws, x, .bf16, 1, &ys, y, xh, z, r.dense.counters.?.ptr);
            if (rest != n1) try copy(stream, second, rest * elem, held, rest * elem, rest * elem, 1);
            return;
        }
        const ys = [2]u64{ held, held + rows * n0 * elem };
        try r.dense.lin.matmulGroup(stream, &ws, x, .bf16, rows, &ys, y, xh, z, r.dense.counters.?.ptr);
        try copy(stream, out, ldy * elem, ys[0], n0 * elem, n0 * elem, rows);
        try copy(stream, second, ldy * elem, ys[1], n1 * elem, rest * elem, rows);
    }

    /// Whether `ws` run as one group at `rows`: a shape the kernel takes and scratch `reservePair` made.
    fn pairs(r: *const Runtime, ws: [2]cuda.exl3.Weight, rows: usize) bool {
        if (!cuda.exl3.groupable(&ws, rows)) return false;
        const L = cuda.exl3.Linear;
        const zb = L.zBytes(ws[0], rows) + L.zBytes(ws[1], rows);
        const have = struct {
            fn f(b: ?cuda.DeviceBuffer, n: usize) bool {
                return n == 0 or (b != null and b.?.len >= n);
            }
        }.f;
        return have(r.dense.xh, 2 * rows * ws[0].k * 2) and have(r.dense.z, zb) and
            have(r.dense.counters, L.counterBytes(ws[0]) + L.counterBytes(ws[1])) and
            have(r.output, rows * (@as(usize, ws[0].n) + ws[1].n) * 4);
    }

    /// `reserve` for a pair `runPair` launches at once.
    pub fn reservePair(r: *Runtime, stream: cuda.Stream, ws: [2]cuda.exl3.Weight) !void {
        try r.dense.reserveGroup(stream, &ws);
    }

    /// `run` that writes each row's first `cols` outputs: a projection stored padded to whole 128-blocks.
    pub fn runFirst(r: *const Runtime, stream: cuda.Stream, w: cuda.exl3.Weight, x: u64, ldx: usize, out: u64, ldy: usize, rows: usize, wide: bool, prompt: bool, cols: usize) !void {
        _ = prompt; // Dense.prompt and Dense.decode both use the same 128-row linear calls.
        if (r.dense.xh == null or r.dense.counters == null) return error.Exl3Scratch;
        if (ldx < w.k or cols == 0 or cols > w.n or ldy < cols) return error.RowStride;
        const input = r.input orelse return error.Exl3Scratch;
        const output = r.output orelse return error.Exl3Scratch;
        if (input.len < 128 * @as(usize, w.k) * 2 or output.len < 128 * @as(usize, w.n) * 4)
            return error.Exl3Scratch;
        const zb = cuda.exl3.Linear.zBytes(w, 128);
        if (r.dense.xh.?.len < 128 * @as(usize, w.k) * 2 or
            r.dense.counters.?.len < cuda.exl3.Linear.counterBytes(w) or
            (zb > 0 and (r.dense.z == null or r.dense.z.?.len < zb))) return error.Exl3Scratch;
        const elem: usize = if (wide) 4 else 2;
        var start: usize = 0;
        while (start < rows) : (start += 128) {
            const count = @min(rows - start, 128);
            const src = x + start * ldx * 2;
            const packed_in = ldx == w.k or count == 1;
            const contiguous_in = if (packed_in) src else input.ptr;
            if (!packed_in) try copy(stream, input.ptr, w.k * 2, src, ldx * 2, w.k * 2, count);
            const dest = out + start * ldy * elem;
            const whole = cols == w.n and (ldy == w.n or count == 1);
            const contiguous = if (whole) dest else output.ptr;
            try r.dense.lin.matmul(stream, w, contiguous_in, .bf16, count, contiguous, if (wide) .f32 else .bf16, r.dense.xh.?.ptr, if (r.dense.z) |b| b.ptr else 0, r.dense.counters.?.ptr);
            if (!whole) try copy(stream, dest, ldy * elem, output.ptr, w.n * elem, cols * elem, count);
        }
    }
};

fn copy(stream: cuda.Stream, dst: u64, dpitch: usize, src: u64, spitch: usize, width: usize, height: usize) !void {
    const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = spitch, .dst = dst, .dst_pitch = dpitch, .width = width, .height = height };
    try stream.d.check(stream.d.api.cuMemcpy2DAsync_v2(&p, stream.handle), "cuMemcpy2DAsync");
}

test {
    _ = @import("cuda_mul1_test.zig");
}
