//! TF_ERNIE55_MEMORY_DUMP writes the DSA rows of each kept state of at most `max_rows` positions to a folder.
//! TF_ERNIE55_MEMORY selects one file to validate against the model and its folder and load at startup.
//! In selected DSA layers, each query attends to memory rows alongside the stream rows.
//! TF_ERNIE55_MEMORY_MERGE defaults to add, which adds alpha times the separately normalized memory output.
//! With share, memory rows, stream rows and the sink share one softmax. Alpha multiplies the memory rows' weights.
const std = @import("std");
const cuda = @import("cuda");
const profile = @import("profile");
const model = @import("model.zig");
const snap = @import("snap.zig");
const attention = @import("memory_attention.zig");

pub const load_env = "TF_ERNIE55_MEMORY";
pub const dump_env = "TF_ERNIE55_MEMORY_DUMP";
pub const alpha_env = "TF_ERNIE55_MEMORY_ALPHA";
pub const merge_env = "TF_ERNIE55_MEMORY_MERGE";
pub const layers_env = "TF_ERNIE55_MEMORY_LAYERS";
pub const offset_env = "TF_ERNIE55_MEMORY_OFFSET";

/// The most rows a memory holds: its branch reads every row, where the indexer picks a stream's top 2,048.
/// cc-defer: a memory keeps the rotated rows of a prefix at positions 0..count-1 only; the k_pe before rotation and the
/// index keys wait for appending to a memory (stage 7) or a memory past 2,048 rows.
pub const max_rows: u32 = 2048;
/// A file's most layers (ERNIE 5.5 has 6 DSA layers of 43).
const max_layers = 64;
/// The largest file `load` reads: max_layers layers of max_rows rows of 4 KiB, and its head.
pub const max_file: usize = 1 << 30;
const magic = "MERNIEM1";
const fixed = magic.len + 4 * 4;

/// What a file shares with the folder that loads it: config.json's and the index's sha256 (zeros: no index), and
/// TENSORFOLD_CHECKPOINT_SHA256's digest (zeros: not given).
pub const Ident = struct { config: [32]u8, index: [32]u8, checkpoint: [32]u8 };

/// A memory file's parts: `rows` are every listed layer's rows 0..count-1 in turn, `row_bytes` each.
pub const File = struct {
    count: u32,
    layers: []const u32,
    row_bytes: u32,
    ident: Ident,
    /// The sha256 of the binary that wrote it, for the record: a later binary may load it.
    program: [32]u8,
    /// The prompt's tokens at positions 0..count-1.
    tokens: []const u32,
    rows: []const u8,
};

/// The branch's settings: its weight, the DSA layers that run it (bit l: layer l; none: every one) and its q's offset
/// from each row's position (none: the memory's count, as if the memory stood before the stream).
/// cc-defer: fixed at startup for every stream; per-conversation memories (a load call, the cache key, a tp op) wait
/// for stage 7.
pub const Settings = struct { alpha: f32 = 1, layers: ?u64 = null, offset: ?u32 = null, merge: Merge = .add };
pub const Merge = enum(u8) { add, share };

/// A loaded memory on the device: every DSA layer's rows ([layers][count][row bytes]), the file's sha256, and the
/// branch's settings and work buffers (forward.MemBranch).
pub const Memory = struct {
    ptr: u64,
    count: u32,
    layers: u32,
    digest: [32]u8,
    alpha: f32,
    on: u64, // bit l: layer l runs the branch
    offset: u32,
    tok: u64, // i32 [count]: 0 .. count - 1
    cnt: u64, // i32 [model rows]: count
    pos: u64, // i32 [positions]: p + offset; 0 at offset 0 (the attention's q as it is)
    qm: u64, // bf16 [model rows][heads][row]; 0 at offset 0
    om: u64, // add: bf16 [model rows][heads][value]
    shared: ?cuda.mla.Partials = null,
};

/// Where kept states write their rows, and what each memory file records.
pub const Dump = struct { io: std.Io, dir: []const u8, ident: Ident, program: [32]u8 };

pub fn encode(a: std.mem.Allocator, f: File) ![]u8 {
    if (f.layers.len == 0 or f.layers.len > max_layers or f.count == 0 or f.count > max_rows or f.row_bytes == 0) return error.MemoryShape;
    if (f.tokens.len != f.count or f.rows.len != f.layers.len * f.count * f.row_bytes) return error.MemoryShape;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, magic);
    for ([_]u32{ f.count, @intCast(f.layers.len), f.row_bytes, @intCast(f.tokens.len) }) |v| try word(a, &out, v);
    for (f.layers) |v| try word(a, &out, v);
    for ([_][32]u8{ f.ident.config, f.ident.index, f.ident.checkpoint, f.program }) |h| try out.appendSlice(a, &h);
    for (f.tokens) |v| try word(a, &out, v);
    try out.appendSlice(a, f.rows);
    return out.toOwnedSlice(a);
}

fn word(a: std.mem.Allocator, out: *std.ArrayList(u8), v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try out.appendSlice(a, &b);
}

/// A file's parts (the layers and tokens in `a`, the rows in `bytes`); its own shape only, `check` matches a model.
pub fn decode(a: std.mem.Allocator, bytes: []const u8) !File {
    if (bytes.len < fixed or !std.mem.eql(u8, bytes[0..magic.len], magic)) return error.MemoryMagic;
    var at: usize = magic.len;
    const count = next(bytes, &at);
    const layers = next(bytes, &at);
    const row_bytes = next(bytes, &at);
    const tokens = next(bytes, &at);
    if (count == 0 or count > max_rows) return error.MemoryRows;
    if (layers == 0 or layers > max_layers or row_bytes == 0 or tokens != count) return error.MemoryShape;
    const head = fixed + 4 * @as(usize, layers) + 4 * 32 + 4 * @as(usize, tokens);
    if (bytes.len != head + @as(usize, layers) * count * row_bytes) return error.MemoryShape;
    const ls = try a.alloc(u32, layers);
    for (ls) |*v| v.* = next(bytes, &at);
    var f: File = .{ .count = count, .layers = ls, .row_bytes = row_bytes, .ident = undefined, .program = undefined, .tokens = &.{}, .rows = bytes[head..] };
    for ([_]*[32]u8{ &f.ident.config, &f.ident.index, &f.ident.checkpoint, &f.program }) |h| {
        h.* = bytes[at..][0..32].*;
        at += 32;
    }
    const ts = try a.alloc(u32, tokens);
    for (ts) |*v| v.* = next(bytes, &at);
    f.tokens = ts;
    return f;
}

fn next(bytes: []const u8, at: *usize) u32 {
    defer at.* += 4;
    return std.mem.readInt(u32, bytes[at.*..][0..4], .little);
}

/// A file for this model and folder: the same DSA layers, row bytes, files and checkpoint.
pub fn check(f: *const File, layers: []const u32, row_bytes: u32, id: Ident) !void {
    if (!std.mem.eql(u32, f.layers, layers)) return error.MemoryLayers;
    if (f.row_bytes != row_bytes) return error.MemoryRowBytes;
    if (!std.mem.eql(u8, &f.ident.config, &id.config) or !std.mem.eql(u8, &f.ident.index, &id.index)) return error.MemoryFolder;
    if (!std.mem.eql(u8, &f.ident.checkpoint, &id.checkpoint)) return error.MemoryCheckpoint;
}

/// The model's DSA layers, in order.
pub fn dsaLayers(m: *const model.Model, buf: *[max_layers]u32) []const u32 {
    var n: usize = 0;
    for (m.plan.layers[0..m.w.config.layers], 0..) |l, i| if (l.attention == .dsa) {
        buf[n] = @intCast(i);
        n += 1;
    };
    return buf[0..n];
}

/// A DSA latent row's bytes: the normed latent and the rotated k_pe, bf16.
pub fn rowBytes(m: *const model.Model) u32 {
    return (m.w.config.mla.kv_lora + m.w.config.mla.rope) * 2;
}

/// The folder's identity as a memory file records it.
pub fn ident(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Ident {
    var id: Ident = .{ .config = try hashIn(a, io, dir, "config.json"), .index = @splat(0), .checkpoint = @splat(0) };
    id.index = hashIn(a, io, dir, "model.safetensors.index.json") catch |e| switch (e) {
        error.FileNotFound => @splat(0),
        else => return e,
    };
    if (profile.lookup("TENSORFOLD_CHECKPOINT_SHA256")) |given| {
        const digest = std.mem.trim(u8, given, " \t\r\n");
        if (digest.len != 64) return error.BadCheckpointDigest;
        _ = std.fmt.hexToBytes(&id.checkpoint, digest) catch return error.BadCheckpointDigest;
    }
    return id;
}

fn hashIn(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![32]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    return hashFile(a, io, path);
}

fn hashFile(a: std.mem.Allocator, io: std.Io, path: []const u8) ![32]u8 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_file));
    defer a.free(bytes);
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

/// A path setting's text, or null when unset or blank; a malformed one is logged and refused.
pub fn setting(name: [:0]const u8) !?[]const u8 {
    const env = @import("sys").environment;
    return env.path(name, env.rawText(name)) catch |e| {
        std.log.err("{s}: expected {s}", .{ name, env.rule(name).forms });
        return e;
    };
}

/// The branch's settings from the process (`on`: a memory is loaded; else any of them set is refused).
pub fn settings(on: bool) !Settings {
    const env = @import("sys").environment;
    return parseSettings(on, .{
        .alpha = env.rawText(alpha_env),
        .layers = env.rawText(layers_env),
        .offset = env.rawText(offset_env),
        .merge = env.rawText(merge_env),
    });
}

const Raw = struct {
    alpha: ?[]const u8 = null,
    layers: ?[]const u8 = null,
    offset: ?[]const u8 = null,
    merge: ?[]const u8 = null,
};

fn parseSettings(on: bool, raw: Raw) !Settings {
    const env = @import("sys").environment;
    var set: Settings = .{};
    set.alpha = try env.value(f32, alpha_env, raw.alpha, set.alpha);
    set.offset = try env.value(?u32, offset_env, raw.offset, null);
    set.merge = @fromBackingInt(@intCast(try env.value(u8, merge_env, raw.merge, @backingInt(set.merge))));
    // the setting's words are the release's DSA layers: bit i of its value names words[i]'s layer
    if (try env.value(?u64, layers_env, raw.layers, null)) |picked| {
        const words = env.rule(layers_env).words;
        var bits: u64 = 0;
        for (words, 0..) |w, i| if ((picked >> @intCast(i)) & 1 != 0) {
            bits |= @as(u64, 1) << try std.fmt.parseInt(u6, w, 10);
        };
        set.layers = bits;
    }
    if (!on and (raw.alpha != null or raw.offset != null or set.layers != null or raw.merge != null)) {
        if (!@import("builtin").is_test) std.log.err("{s}, {s}, {s} and {s} need {s}", .{ alpha_env, layers_env, offset_env, merge_env, load_env });
        return error.InvalidEnvironment;
    }
    return set;
}

/// The settings' sha256 with the file's: what both ranks must share (tp.Identity.memory).
pub fn digestWith(bytes: []const u8, set: Settings) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(bytes);
    const layers: u64 = set.layers orelse 0;
    const offset: u32 = set.offset orelse std.math.maxInt(u32);
    h.update(std.mem.asBytes(&set.alpha));
    h.update(std.mem.asBytes(&layers));
    h.update(std.mem.asBytes(&offset));
    h.update(&.{@backingInt(set.merge)});
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Number of fp32 maxima or masses for two independently chunked lists on this rank.
pub fn partialCount(rows: usize, heads: usize, list: usize, count: usize) usize {
    return rows * heads * (attention.chunks(list) + attention.chunks(count));
}

/// Validate the memory against this model and allocate its rows and scratch on the device.
pub fn load(a: std.mem.Allocator, m: *model.Model, bytes: []const u8, id: Ident, set: Settings) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const x = arena.allocator();
    const f = try decode(x, bytes);
    var buf: [max_layers]u32 = undefined;
    const dsa = dsaLayers(m, &buf);
    try check(&f, dsa, rowBytes(m), id);
    var all: u64 = 0;
    for (dsa) |l| all |= @as(u64, 1) << @intCast(l);
    const on = set.layers orelse all;
    if (on == 0 or on & ~all != 0) return error.MemoryLayers;
    const offset = set.offset orelse f.count;
    const positions: usize = m.store.positions;
    if (@as(u64, positions) + offset > std.math.maxInt(i32)) return error.MemoryOffset;
    const c = &m.w.config;
    const heads: usize = if (set.merge == .share and m.split) c.mla.heads / 2 else c.mla.heads;
    var mem: Memory = .{ .ptr = try m.remember(f.rows), .count = f.count, .layers = @intCast(f.layers.len), .digest = undefined, .alpha = set.alpha, .on = on, .offset = offset, .tok = 0, .cnt = 0, .pos = 0, .qm = 0, .om = 0 };
    std.crypto.hash.sha2.Sha256.hash(bytes, &mem.digest, .{});
    const tok = try x.alloc(i32, f.count);
    for (tok, 0..) |*v, i| v.* = @intCast(i);
    mem.tok = try m.put(std.mem.sliceAsBytes(tok));
    const cnt = try x.alloc(i32, m.rows);
    @memset(cnt, @intCast(f.count));
    mem.cnt = try m.put(std.mem.sliceAsBytes(cnt));
    if (offset != 0) {
        const pv = try x.alloc(i32, positions);
        for (pv, 0..) |*v, p| v.* = @intCast(p + offset);
        mem.pos = try m.put(std.mem.sliceAsBytes(pv));
        mem.qm = try m.buf(m.rows * heads * (rowBytes(m) / 2) * 2);
    }
    switch (set.merge) {
        .add => mem.om = try m.buf(m.rows * heads * @as(usize, c.mla.value) * 2),
        .share => {
            const entries = partialCount(m.rows, heads, attention.list, f.count);
            mem.shared = .{
                .po = try m.buf(entries * c.mla.kv_lora * @sizeOf(f32)),
                .pm = try m.buf(entries * @sizeOf(f32)),
                .pl = try m.buf(entries * @sizeOf(f32)),
            };
        },
    }
    m.mem = mem;
}

/// Kept states from here on write their rows into `dir` (an existing folder).
pub fn dumping(a: std.mem.Allocator, io: std.Io, dir: []const u8, id: Ident) !Dump {
    const prog = try std.process.executablePathAlloc(io, a);
    defer a.free(prog);
    const program = try hashFile(a, io, prog);
    return .{ .io = io, .dir = try a.dupe(u8, dir), .ident = id, .program = program };
}

/// With `m.dump`, a kept state of at most `max_rows` positions into its folder: rank 0 writes s<sid>.mem (with the
/// prompt's `tokens`) and s<sid>.r0.rows, rank 1 s<sid>.r1.rows (the rows alone: the ranks' copies compare as bytes).
/// A failure is logged; the request it came from goes on.
pub fn dump(a: std.mem.Allocator, m: *const model.Model, st: *const model.Stream, k: *const snap.Saved, sid: u64, rank: u32, tokens: ?[]const u32) void {
    const d = m.dump orelse return;
    write(a, m, st, k, d, sid, rank, tokens) catch |e| std.log.err("ernie5_5: memory dump s{d} on rank {d}: {s}", .{ sid, rank, @errorName(e) });
}

/// `dump`'s files into `d.dir`, or its error (nothing written past `max_rows` positions).
pub fn write(a: std.mem.Allocator, m: *const model.Model, st: *const model.Stream, k: *const snap.Saved, d: Dump, sid: u64, rank: u32, tokens: ?[]const u32) !void {
    if (k.at > max_rows) {
        std.log.info("ernie5_5: memory dump s{d}: {d} positions, past {d}: not written", .{ sid, k.at, max_rows });
        return;
    }
    var buf: [max_layers]u32 = undefined;
    const layers = dsaLayers(m, &buf);
    const rows = try a.alloc(u8, layers.len * k.at * rowBytes(m));
    defer a.free(rows);
    try snap.latent(a, m, st, k, rows);
    var name: [48]u8 = undefined;
    try put(a, d, try std.fmt.bufPrint(&name, "s{d}.r{d}.rows", .{ sid, rank }), rows);
    if (tokens) |t| {
        if (t.len < k.at) return error.MemoryShape;
        const file = try encode(a, .{ .count = @intCast(k.at), .layers = layers, .row_bytes = rowBytes(m), .ident = d.ident, .program = d.program, .tokens = t[0..k.at], .rows = rows });
        defer a.free(file);
        try put(a, d, try std.fmt.bufPrint(&name, "s{d}.mem", .{sid}), file);
    }
    std.log.info("ernie5_5: memory dump s{d}: {d} rows in {d} DSA layers on rank {d}", .{ sid, k.at, layers.len, rank });
}

fn put(a: std.mem.Allocator, d: Dump, name: []const u8, bytes: []const u8) !void {
    const path = try std.fs.path.join(a, &.{ d.dir, name });
    defer a.free(path);
    try std.Io.Dir.cwd().writeFile(d.io, .{ .sub_path = path, .data = bytes });
}

const test_rows = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
const test_file: File = .{
    .count = 3,
    .layers = &.{ 7, 14 },
    .row_bytes = 2,
    .ident = .{ .config = @splat(1), .index = @splat(2), .checkpoint = @splat(3) },
    .program = @splat(4),
    .tokens = &.{ 10, 11, 12 },
    .rows = &test_rows,
};

test "memory merge defaults to add and accepts only add or share with a memory" {
    const t = std.testing;
    try t.expectEqual(Merge.add, (try parseSettings(true, .{})).merge);
    try t.expectEqual(Merge.add, (try parseSettings(true, .{ .merge = "add" })).merge);
    const shared = try parseSettings(true, .{ .merge = "share" });
    try t.expectEqual(Merge.share, shared.merge);
    try t.expectEqual(@as(f32, 1), shared.alpha);
    try t.expectEqual(@as(f32, 0.5), (try parseSettings(true, .{ .merge = "share", .alpha = "0.5" })).alpha);
    for ([_][]const u8{ "both", "", " ", "SHARE", "Add" }) |raw| {
        try t.expectError(error.InvalidEnvironment, parseSettings(true, .{ .merge = raw }));
    }
    try t.expectEqual(Merge.add, (try parseSettings(false, .{})).merge);
    for ([_][]const u8{ "add", "share" }) |raw| {
        try t.expectError(error.InvalidEnvironment, parseSettings(false, .{ .merge = raw }));
    }
}

test "shared partials round each list independently and use local heads" {
    const t = std.testing;
    for ([_]usize{ 1, 512, 513, 1024, 1025, 1536, 1537, 2048 }, [_]usize{ 1, 1, 2, 2, 3, 3, 4, 4 }) |count, extra| {
        try t.expectEqual(3 * 64 * (5 + extra), partialCount(3, 64, 2176, count));
        try t.expectEqual(3 * 32 * (5 + extra), partialCount(3, 32, 2176, count));
    }
    try t.expectEqual(@as(usize, 2), partialCount(1, 1, 1, 1));
}

test "memory rank digest includes the merge mode" {
    const add = digestWith(&test_rows, .{});
    const share = digestWith(&test_rows, .{ .merge = .share });
    try std.testing.expect(!std.mem.eql(u8, &add, &share));
}

test "a memory file reads back as it was written" {
    const a = std.testing.allocator;
    const bytes = try encode(a, test_file);
    defer a.free(bytes);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const f = try decode(arena.allocator(), bytes);
    try std.testing.expectEqual(test_file.count, f.count);
    try std.testing.expectEqualSlices(u32, test_file.layers, f.layers);
    try std.testing.expectEqual(test_file.row_bytes, f.row_bytes);
    try std.testing.expectEqual(test_file.ident, f.ident);
    try std.testing.expectEqual(test_file.program, f.program);
    try std.testing.expectEqualSlices(u32, test_file.tokens, f.tokens);
    try std.testing.expectEqualSlices(u8, test_file.rows, f.rows);
    try check(&f, &.{ 7, 14 }, 2, test_file.ident);
}

test "a memory file of another shape, model or folder is refused" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const x = arena.allocator();
    const bytes = try encode(a, test_file);
    defer a.free(bytes);
    // planted: a foreign head, a cut file, a byte past the end, no rows and more rows than a branch reads
    try std.testing.expectError(error.MemoryMagic, decode(x, try std.mem.concat(x, u8, &.{ "MERNIEM2", bytes[8..] })));
    try std.testing.expectError(error.MemoryMagic, decode(x, bytes[0..10]));
    try std.testing.expectError(error.MemoryShape, decode(x, bytes[0 .. bytes.len - 1]));
    const longer = try std.mem.concat(x, u8, &.{ bytes, &.{0} });
    try std.testing.expectError(error.MemoryShape, decode(x, longer));
    for ([_]u32{ 0, max_rows + 1 }) |n| {
        const edited = try x.dupe(u8, bytes);
        std.mem.writeInt(u32, edited[8..12], n, .little);
        try std.testing.expectError(error.MemoryRows, decode(x, edited));
    }
    // tokens other than the rows' count
    const tokens = try x.dupe(u8, bytes);
    std.mem.writeInt(u32, tokens[20..24], 2, .little);
    try std.testing.expectError(error.MemoryShape, decode(x, tokens));
    var f = test_file;
    f.count = max_rows + 1;
    try std.testing.expectError(error.MemoryShape, encode(a, f));
    f = test_file;
    f.tokens = &.{ 10, 11 };
    try std.testing.expectError(error.MemoryShape, encode(a, f));
    // a model's other layers or rows, another folder, another checkpoint
    const ok = try decode(x, bytes);
    try std.testing.expectError(error.MemoryLayers, check(&ok, &.{ 7, 21 }, 2, test_file.ident));
    try std.testing.expectError(error.MemoryLayers, check(&ok, &.{7}, 2, test_file.ident));
    try std.testing.expectError(error.MemoryRowBytes, check(&ok, &.{ 7, 14 }, 4, test_file.ident));
    var id = test_file.ident;
    id.config[0] = 9;
    try std.testing.expectError(error.MemoryFolder, check(&ok, &.{ 7, 14 }, 2, id));
    id = test_file.ident;
    id.index[31] = 9;
    try std.testing.expectError(error.MemoryFolder, check(&ok, &.{ 7, 14 }, 2, id));
    id = test_file.ident;
    id.checkpoint = @splat(0);
    try std.testing.expectError(error.MemoryCheckpoint, check(&ok, &.{ 7, 14 }, 2, id));
}
