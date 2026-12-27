//! GLM's 4-bit latent cache rows on CUDA (kernels/cuda/kv_fp4.cuh), 360 bytes each, and its index keys in 132.
const std = @import("std");
const cuda = @import("cuda");
const mla = cuda.mla;

const available = @import("kernel_options").with_kernels;

fn Blob(comptime name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(name).*;
    };
}

/// The embedded glm_kv4 fatbin, outside the pinned cuda/kernels.zig; empty in host-only builds.
pub const image: []const u8 = if (available) &Blob("fatbin_glm_kv4").bytes else &.{};

pub const row_bytes = @import("config.zig").kv4_row_bytes;
pub const width = mla.latent_width + mla.rope_width;

/// TF_GLM_KV4's rows (or TF_GLM_KV4_ROUND's rounding) on `c`, refused where a cache's reader still takes bf16 rows.
pub fn admit(c: *@import("config.zig").Config, s: @import("cuda_ranks.zig").Settings) !void {
    if (!s.kv4 and !s.kv4_round) return;
    if (c.latentRow() != width or c.i_dim != 128 or c.kpool != 1) return error.Kv4NeedsRopedRows;
    if ((s.kv4 and s.kv4_round) or s.kv8 or s.kv_host != 0 or s.graphs) return error.Kv4Alone;
    if (s.kvt and !s.kv_ranks) return error.KvtNeedsRanks;
    c.kv4 = s.kv4;
    c.kvt = s.kvt;
    if (s.kvt) return std.log.info("glm: TF_GLM_KV4=tfq4.5, latent rows as TFQ v6 turbo ones (360 bytes a row, 1152 in bf16), the newest {d} read in bf16, index keys in 8 bits", .{@import("cuda_kvt_ranks.zig").reach});
    if (s.kvt_rate != 0) return std.log.info("glm: TF_GLM_KV4_ROUND=tfq{d}, bf16 latent rows holding what TFQ v6 turbo rows of that rate read back, index keys what 8-bit ones do", .{@as(f32, @floatFromInt(s.kvt_rate)) / 2});
    std.log.info("glm: {s}", .{if (s.kv4) "TF_GLM_KV4=1, latent rows in 4 bits (360 bytes a row, 1152 in bf16), index keys in 8 (132, 256 in bf16)" else "TF_GLM_KV4_ROUND=1, bf16 latent rows and index keys holding what 4-bit and 8-bit ones read back"});
}

/// Heads one block takes, and the rows from which it beats two blocks of 16 for a rank with more than those.
const whole_heads = 24;
const whole_from = 7;
/// common/mla.cuh's wide4_smem<32, 24>().
const whole_smem: u32 = chunks_smem + ((whole_heads - mla.heads_tile) * width + mla.heads_tile * 32) * 2 + mla.heads_tile * 6 * 4;

/// common/mla.cuh's wide4_smem<16>(): 16 heads' q, one 32-key bf16 tile, two of stored rows, p and the reductions.
pub const chunks_smem: u32 = mla.chunksSmem(mla.heads_tile) - 32 * width * 2 + 2 * 32 * row_bytes;

pub const Kernels = struct {
    mod: cuda.Module,
    write_fn: cuda.Function,
    round_fn: cuda.Function,
    chunks_fn: cuda.Function,
    key_fn: cuda.Function,
    query_fn: cuda.Function,
    scores_fn: cuda.Function,
    int8_scores_fn: cuda.Function,
    window_fn: cuda.Function,
    turbo_fn: cuda.Function,
    whole_fn: [2]cuda.Function, // chunks_fn and turbo_fn, whole_heads a block
    near_fn: cuda.Function,
    turbo: ?@import("cuda_kvt.zig").Kernels = null, // TFQ v6 rows: TF_GLM_KV4=tfq4.5 stores them, TF_GLM_KV4_ROUND=tfq.. rounds by them

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        const k: Kernels = .{ .mod = mod, .write_fn = try mod.function("tf_glm_kv4_write"), .round_fn = try mod.function("tf_glm_kv4_round"), .chunks_fn = try mod.function("tf_glm_kv4_chunks_r16"), .turbo_fn = try mod.function("tf_glm_kvt_chunks_r16"), .whole_fn = .{ try mod.function("tf_glm_kv4_chunks_r24"), try mod.function("tf_glm_kvt_chunks_r24") }, .near_fn = try mod.function("tf_glm_kvt_near_r16"), .key_fn = try mod.function("tf_glm_kv4_key"), .query_fn = try mod.function("tf_glm_kv4_query"), .scores_fn = try mod.function("tf_glm_kv4_scores"), .int8_scores_fn = try mod.function("tf_glm_kvt_scores"), .window_fn = try mod.function("tf_glm_kv4_window") };
        try k.chunks_fn.allowDynamicShared(chunks_smem);
        try k.turbo_fn.allowDynamicShared(chunks_smem);
        for (k.whole_fn) |f| try f.allowDynamicShared(whole_smem);
        try k.near_fn.allowDynamicShared(mla.chunksSmem(mla.heads_tile));
        return k;
    }

    pub fn unload(k: *Kernels) void {
        if (k.turbo) |*x| x.unload();
        k.mod.unload();
    }

    /// bf16 rows of `lat` (`stride` values apart) into slots pos + r of `cache`, on pages `ps` bytes apart with `pt`.
    pub fn write(k: *const Kernels, s: cuda.Stream, lat: u64, stride: usize, cache: u64, pos: u64, pt: u64, ps: usize, rows: usize) !void {
        if (stride < width or cache % 8 != 0 or ps % 8 != 0) return error.LatentShape;
        if (rows == 0) return;
        var a: cuda.Args = .{};
        inline for (.{ lat, @as(i64, @intCast(stride)), cache, pos, pt, @as(i64, @intCast(ps)) }) |v| a.add(v);
        try cuda.launch.launch(k.write_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 64 } }, s, &a);
    }

    /// Rows of `lat` rounded in place to the values their 4-bit rows read back.
    pub fn round(k: *const Kernels, s: cuda.Stream, lat: u64, stride: usize, rows: usize) !void {
        if (stride < width) return error.LatentShape;
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(lat);
        a.add(@as(i64, @intCast(stride)));
        if (k.turbo) |*x| return x.round(s, lat, stride, rows);
        try cuda.launch.launch(k.round_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 64 } }, s, &a);
    }

    /// Index keys ik [pos + r][128] turned, in 8 bits at pk (pages `ps` apart with `pt`), int8 by TFQ v6 rows; `bf16`: their values.
    pub fn writeKeys(k: *const Kernels, s: cuda.Stream, ik: u64, pk: u64, pos: u64, pt: u64, ps: usize, rows: usize, bf16: bool) !void {
        if (rows == 0) return;
        if (!bf16 and (pk % 16 != 0 or ps % 16 != 0)) return error.LatentShape;
        var a: cuda.Args = .{};
        inline for (.{ ik, pk, pos, pt, @as(i64, @intCast(ps)), @as(c_int, @intFromBool(bf16)), @as(c_int, @intFromBool(k.turbo != null)) }) |v| a.add(v);
        try cuda.launch.launch(k.key_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 32 } }, s, &a);
    }

    /// Index queries qi [rows][heads][128] in place: roped at pos + r, then turned as the stored keys are.
    pub fn turnQueries(k: *const Kernels, s: cuda.Stream, qi: u64, pos: u64, rows: usize, heads: usize, rope: usize, inv: u64) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        inline for (.{ qi, pos, @as(c_int, @intCast(rope)), inv }) |v| a.add(v);
        try cuda.launch.launch(k.query_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = 32 } }, s, &a);
    }

    /// cuda_index.zig's scoresTiles over 8-bit keys and turned queries: the scores a bf16 cache of their values gives.
    pub fn scores(k: *const Kernels, s: cuda.Stream, qi: u64, wts: u64, w_stride: usize, pk: u64, out: u64, at: u64, rows: usize, np: usize, nb: usize, scale: f32, wscale: f32, heads: usize, pt: u64, ps: u64, loop: usize) !void {
        const index = @import("cuda_index.zig");
        var a: cuda.Args = .{};
        inline for (.{ qi, wts, @as(i64, @intCast(w_stride)), pk, out, at, @as(i64, @intCast(rows)), @as(i64, @intCast(np)), @as(i64, @intCast(nb)), scale, wscale, @as(i64, @intCast(heads)), @as(c_int, @intCast(loop)), pt, @as(i64, @intCast(ps)) }) |v| a.add(v);
        const grid: [2]u32 = .{ @intCast((rows + index.score_rows - 1) / index.score_rows), @intCast((nb + loop - 1) / loop) };
        try cuda.launch.launch(if (k.turbo != null) k.int8_scores_fn else k.scores_fn, .{ .grid = .{ .x = grid[0], .y = grid[1] }, .block = .{ .x = index.threads } }, s, &a);
    }

    /// Each row's newest `keys` positions at `pos` into tokens i32 [rows][keys], and how many into counts.
    pub fn window(k: *const Kernels, s: cuda.Stream, pos: u64, keys: usize, tokens: u64, counts: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        inline for (.{ pos, @as(c_int, @intCast(keys)), tokens, counts }) |v| a.add(v);
        try cuda.launch.launch(k.window_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Mla.chunksOn over 4-bit rows: the same partials a bf16 cache of the rounded rows gives.
    pub fn chunksOn(k: *const Kernels, s: cuda.Stream, qa: u64, cache: u64, pos: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
        if (whole(rows, heads)) return tiles(k.whole_fn[0], whole_smem, whole_heads, s, qa, cache, pos, on, p, rows, heads, nch, scale);
        return tiles(k.chunks_fn, chunks_smem, mla.heads_tile, s, qa, cache, pos, on, p, rows, heads, nch, scale);
    }

    /// The same over TFQ v6 rows (cuda_kvt.zig), their latent and qa's turned.
    pub fn turboChunks(k: *const Kernels, s: cuda.Stream, qa: u64, cache: u64, pos: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
        if (whole(rows, heads)) return tiles(k.whole_fn[1], whole_smem, whole_heads, s, qa, cache, pos, on, p, rows, heads, nch, scale);
        return tiles(k.turbo_fn, chunks_smem, mla.heads_tile, s, qa, cache, pos, on, p, rows, heads, nch, scale);
    }

    /// Mla.chunksOn over lists of 64 bf16 keys at most: one chunk's partials.
    pub fn nearChunk(k: *const Kernels, s: cuda.Stream, qa: u64, keys: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, scale: f32) !void {
        if (!on.sparse or on.w > 64) return error.LatentShape;
        return tiles(k.near_fn, mla.chunksSmem(mla.heads_tile), mla.heads_tile, s, qa, keys, 0, on, p, rows, heads, 1, scale);
    }

    fn whole(rows: usize, heads: usize) bool {
        return heads > mla.heads_tile and heads <= whole_heads and rows >= whole_from;
    }

    fn tiles(f: cuda.Function, shared: u32, hb: usize, s: cuda.Stream, qa: u64, cache: u64, pos: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
        if (rows == 0 or nch == 0) return;
        var a: cuda.Args = .{};
        inline for (.{ qa, cache, pos, on.tokens, on.counts, p.po, p.pm, p.pl, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(i64, @intCast(on.w)), scale, @as(c_int, @intFromBool(on.sparse)), on.pt, @as(i64, @intCast(on.ps)) }) |v| a.add(v);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((heads + hb - 1) / hb), .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = shared }, s, &a);
    }
};

test "GLM KV4: the chunk tiles' shared memory is the kernel's, within the 99 KiB a GB10 block may take" {
    try std.testing.expectEqual(@as(u32, 79744), chunks_smem); // common/mla.cuh's wide4_smem<16>()
    try std.testing.expectEqual(@as(u32, 90368), whole_smem); // and its wide4_smem<32, 24>()
    try std.testing.expect(whole_smem <= 99 << 10);
    try std.testing.expect(Kernels.whole(2048, 22) and Kernels.whole(7, 21) and !Kernels.whole(6, 22) and !Kernels.whole(2048, 16) and !Kernels.whole(2048, 32));
}
