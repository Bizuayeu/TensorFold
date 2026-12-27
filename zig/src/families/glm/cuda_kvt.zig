//! Full GLM's latent rows as TFQ v6 turbo rows: read back (TF_GLM_KV4_ROUND=tfq..), or stored (TF_GLM_KV4=tfq4.5).
const std = @import("std");
const cuda = @import("cuda");

const available = @import("kernel_options").with_kernels;

fn Blob(comptime name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(name).*;
    };
}

/// The embedded glm_kvt fatbin, outside the pinned cuda/kernels.zig; empty in host-only builds.
pub const image: []const u8 = if (available) &Blob("fatbin_glm_kvt").bytes else &.{};

const latent = 512;
const tiles_a_row = 2;
/// Rows a launch encodes: the search keeps 32 KiB a tile while it runs.
const at_once = 704;
const search_words = 64 * 128;
const keep = 64; // TFQ's turbo

/// What TF_GLM_KV4_ROUND's value names: 0 for its own 4-bit rows, or twice the bits a value.
pub fn rateOf(text: []const u8) ?u8 {
    inline for (.{ .{ "tfq4.5", 9 }, .{ "tfq5", 10 }, .{ "tfq5.5", 11 } }) |x| if (std.mem.eql(u8, text, x[0])) return x[1];
    return null;
}

/// TF_GLM_KV4's stored rate.
pub const stored_rate = 9;

/// Turned bf16 rows to store: sets of `each`, `step` apart from `first` on, in rings of `ring` rows at `src`.
pub const Rows = struct { src: u64, ring: usize, first: usize, step: usize, each: usize };

fn wordsOf(rate: u8) usize {
    return 4 * @as(usize, rate); // a tile's
}

pub const Kernels = struct {
    mod: cuda.Module,
    turn_fn: cuda.Function,
    beam_fn: cuda.Function,
    back_fn: cuda.Function,
    rows_fn: cuda.Function,
    rope_fn: cuda.Function,
    unit_fn: cuda.Function,
    put_fn: cuda.Function,
    weave_fn: cuda.Function,
    split_fn: cuda.Function,
    rate: u8,
    room: cuda.DeviceBuffer, // tiles, rms, search, words and stats of at_once rows

    pub fn load(d: *const cuda.Driver, rate: u8) !Kernels {
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        const beam, const back = switch (rate) {
            inline 9, 10, 11 => |r| .{ try mod.function(std.fmt.comptimePrint("tf_glm_kvt_beam_r{d}", .{r})), try mod.function(std.fmt.comptimePrint("tf_glm_kvt_back_r{d}", .{r})) },
            else => return error.LatentShape,
        };
        return .{ .mod = mod, .turn_fn = try mod.function("tf_glm_kvt_turn"), .beam_fn = beam, .back_fn = back, .rows_fn = try mod.function("tf_glm_kvt_rows"), .rope_fn = try mod.function("tf_glm_kvt_rope"), .unit_fn = try mod.function("tf_glm_kvt_unit"), .put_fn = try mod.function("tf_glm_kvt_put"), .weave_fn = try mod.function("tf_glm_kvt_weave"), .split_fn = try mod.function("tf_glm_kvt_split"), .rate = rate, .room = try .alloc(d, at_once * (latent * 4 + 4 + tiles_a_row * (search_words + wordsOf(rate) + 3) * 4)) };
    }

    pub fn unload(k: *Kernels) void {
        k.room.free();
        k.mod.unload();
    }

    /// `room`'s parts.
    fn parts(k: *const Kernels) struct { tiles: u64, rms: u64, search: u64, words: u64, stats: u64 } {
        const tiles = k.room.ptr;
        const rms = tiles + at_once * latent * 4;
        const search = rms + at_once * 4;
        const words = search + at_once * tiles_a_row * search_words * 4;
        return .{ .tiles = tiles, .rms = rms, .search = search, .words = words, .stats = words + at_once * tiles_a_row * wordsOf(k.rate) * 4 };
    }

    /// The tiles of n rows to their words.
    fn encode(k: *const Kernels, s: cuda.Stream, n: usize) !void {
        const p = k.parts();
        try launch(k.beam_fn, s, n * tiles_a_row, 256, .{ p.tiles, p.search, p.words, p.stats, @as(c_int, @intCast(n * tiles_a_row)), @as(c_int, keep) });
    }

    /// Rows of x (bf16, `stride` values apart), their first 512 values turned in place.
    pub fn turn(k: *const Kernels, s: cuda.Stream, x: u64, stride: usize, rows: usize) !void {
        if (stride < latent) return error.LatentShape;
        if (rows > 0) try launch(k.rows_fn, s, rows, 128, .{ x, @as(i64, @intCast(stride)) });
    }

    /// Turned rows as stored ones, from row `to` on of each set's cache (`caches`: u64 [sets]) or of `out`.
    pub fn store(k: *const Kernels, s: cuda.Stream, x: Rows, sets: usize, out: u64, caches: u64, to: usize) !void {
        if (k.rate != stored_rate or x.each == 0 or (caches == 0) == (out == 0) or (caches == 0 and sets != 1)) return error.LatentShape;
        const p = k.parts();
        const from = .{ x.src, @as(i64, @intCast(x.ring)), @as(i64, @intCast(x.first)), @as(c_int, @intCast(x.step)), @as(c_int, @intCast(x.each)) };
        var b: usize = 0;
        while (b < x.each * sets) : (b += at_once) {
            const n: usize = @min(at_once, x.each * sets - b);
            try launch(k.unit_fn, s, n, 128, from ++ .{ @as(i64, @intCast(b)), p.tiles, p.rms });
            try k.encode(s, n);
            try launch(k.put_fn, s, n, 64, .{ p.words, p.tiles, p.rms } ++ from ++ .{ @as(i64, @intCast(b)), out, caches, @as(i64, @intCast(to)) });
        }
    }

    /// Turned rows in place as store()'s rows read back: what a bf16 cache of the same values holds.
    pub fn readBack(k: *const Kernels, s: cuda.Stream, lat: u64, stride: usize, rows: usize) !void {
        if (stride != latent + 64) return error.LatentShape;
        try k.ropes(s, lat, stride, rows);
        const p = k.parts();
        var r: usize = 0;
        while (r < rows) : (r += at_once) {
            const n: usize = @min(at_once, rows - r);
            try launch(k.unit_fn, s, n, 128, .{ lat, @as(i64, @intCast(rows)), @as(i64, @intCast(r)), @as(c_int, 1), @as(c_int, @intCast(rows)), @as(i64, 0), p.tiles, p.rms });
            try k.encode(s, n);
            try launch(k.back_fn, s, n, 64, .{ p.words, p.tiles, p.rms, lat + r * stride * 2, @as(i64, @intCast(stride)), @as(c_int, 1) });
        }
    }

    fn ropes(k: *const Kernels, s: cuda.Stream, lat: u64, stride: usize, rows: usize) !void {
        if (rows > 0) try launch(k.rope_fn, s, rows, 64, .{ lat, @as(i64, @intCast(stride)) });
    }

    /// Rows of `lat` (bf16, `stride` values apart) in place: encoded, and read back.
    pub fn round(k: *const Kernels, s: cuda.Stream, lat: u64, stride: usize, rows: usize) !void {
        if (stride < latent + 64) return error.LatentShape;
        try k.ropes(s, lat, stride, rows);
        const p = k.parts();
        var r: usize = 0;
        while (r < rows) : (r += at_once) {
            const n: usize = @min(at_once, rows - r); // its own type would be as narrow as at_once
            const at = lat + r * stride * 2;
            try launch(k.turn_fn, s, n, 128, .{ at, @as(i64, @intCast(stride)), p.tiles, p.rms });
            try k.encode(s, n);
            try launch(k.back_fn, s, n, 64, .{ p.words, p.tiles, p.rms, at, @as(i64, @intCast(stride)), @as(c_int, 0) });
        }
    }

    /// The weights of `w`'s backbone that read latent rows, turned as the rows are: each layer's says so.
    pub fn turnWeights(k: *const Kernels, s: cuda.Stream, w: *@import("cuda_weights.zig").Weights) !void {
        for (w.layers) |*l| switch (l.mixer) {
            .mla => |*a| {
                if (a.turned or a.lw != latent) return error.LatentShape;
                try k.turn(s, a.wk, latent, a.heads * a.qk);
                try k.turn(s, a.wv, latent, a.heads * a.dv);
                a.turned = true;
            },
            else => return error.LatentShape,
        };
    }
};

fn launch(f: cuda.Function, s: cuda.Stream, blocks: usize, threads: usize, args: anytype) !void {
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = @intCast(threads) } }, s, &a);
}

test "GLM KV4: TF_GLM_KV4_ROUND's TFQ rates, and nothing near them" {
    try std.testing.expectError(if (image.len == 0) error.BuiltWithoutKernels else error.LatentShape, Kernels.load(undefined, 12)); // no such rate, or no kernels
    std.mem.doNotOptimizeAway(&Kernels.round);
    inline for (.{ Kernels.unload, Kernels.store, Kernels.readBack, Kernels.turnWeights }) |f| std.mem.doNotOptimizeAway(&f);
    try std.testing.expectEqual(@as(?u8, 9), rateOf("tfq4.5"));
    try std.testing.expectEqual(@as(?u8, 10), rateOf("tfq5"));
    try std.testing.expectEqual(@as(?u8, 11), rateOf("tfq5.5"));
    for ([_][]const u8{ "", "1", "tfq", "tfq4", "4.5", "TFQ5", "tfq5.0" }) |x| try std.testing.expectEqual(@as(?u8, null), rateOf(x));
    try std.testing.expectEqual(@as(usize, 36), wordsOf(9));
}
