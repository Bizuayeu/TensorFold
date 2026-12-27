//! `glm-twin-check A B`: two checkpoints of the same values in two formats, one GPU: how far their logits stand apart.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;

/// Prompts: dense, past the indexer's 2,048 keys, past a chunk, long; an odd one's windows gather picks alone.
const lengths = [_]usize{ 500, 2020, 2331, 5000, 7001 };
const windows = 16;
const rows = 4;

/// What one checkpoint gives: each prompt's first token and two drafts, then every verify row's bf16 logits.
pub const Run = struct { heads: [lengths.len][3]u32, logits: []u16, vocab: usize };

/// `rows`: the latent rows' form, over what the environment sets.
pub fn one(gpu: Gpu, a: std.mem.Allocator, lib: *const cuda.nccl.Library, checkpoint: []const u8, rows4: struct { kv4: bool = false, kv4_round: bool = false, embed_file: bool = false, kv_ranks: bool = false, loop_apart: bool = false, kvt: bool = false, step: usize = rows }) !Run {
    const glm = @import("glm_cuda");
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, lib, 0, 1, "");
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    set.kv4 = rows4.kv4;
    set.kvt = rows4.kvt;
    set.kv4_round = rows4.kv4_round;
    set.embed_file = rows4.embed_file;
    set.kv_ranks = rows4.kv_ranks;
    set.kv_ranks_poison = rows4.kv_ranks;
    set.loop_apart = rows4.loop_apart;
    const capacity = 8256;
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, lib, comm, 0, 1, .{ .capacity = capacity, .mtp = true, .settings = set });
    defer e.deinit();
    var link = try glm.follow.Link.init(gpu.gpa, gpu.d, lib, comm, e.stream, capacity);
    defer link.deinit();
    const x: glm.follow.Leader = .{ .e = e, .link = &link };
    defer x.end() catch {};
    const V = e.share.vocab.len();
    var out: Run = .{ .heads = undefined, .logits = try a.alloc(u16, lengths.len * windows * rows * V), .vocab = V };
    for (lengths, 0..) |len, i| {
        const ids = try a.alloc(u32, len);
        for (ids, 0..) |*u, n| u.* = @intCast(100 + (n * 7919 + i * 31) % 5000);
        try x.bind(@intCast(i));
        try x.begin(null);
        const first = try x.prefill(ids, null, null, null);
        var drafts: [glm.engine.max_drafts]u32 = undefined;
        try x.draft(true, &.{first}, 2, &drafts, null);
        out.heads[i] = .{ first, drafts[0], drafts[1] };
        for (0..windows) |w| { // the same ids for both checkpoints, whatever they picked
            var win: [rows]u32 = undefined;
            for (&win, 0..) |*u, r| u.* = @intCast(100 + (w * 1009 + r * 13 + i * 7) % 5000);
            var picks: [rows]u32 = undefined;
            const at = (i * windows + w) * rows * V;
            var r: usize = 0;
            while (r < rows) : (r += rows4.step) { // each window's rows kept, so the next reads them
                try x.verify(win[r..][0..rows4.step], picks[r..][0..rows4.step], 0);
                try cuda.memory.download(gpu.d, e.bd.logits, std.mem.sliceAsBytes(out.logits[at + r * V ..][0 .. rows4.step * V]));
                try x.keep(rows4.step);
            }
        }
    }
    if (e.bd.kv_ranks) |*room| if (room.picks) |*picks| try check.expect(picks.runs > 0, "no exchange brought several layers' rows", .{});
    return out;
}

fn wide(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

pub fn run(gpu: Gpu, first: []const u8, second: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    _ = try compare("twin", try one(gpu, a, &lib, first, .{}), try one(gpu, a, &lib, second, .{}));
}

/// How far two runs' logits stand apart, a line a prompt length; their mean.
pub fn compare(what: []const u8, p: Run, q: Run) !f64 {
    try check.expect(p.vocab == q.vocab, "vocabularies {d} and {d}", .{ p.vocab, q.vocab });
    const V = p.vocab;
    var mean_apart: f64 = 0;
    for (lengths, 0..) |len, i| {
        var same: usize = 0;
        var worst: f64 = 0;
        var sum: f64 = 0;
        for (0..windows * rows) |r| {
            const at = (i * windows * rows + r) * V;
            const x = p.logits[at..][0..V];
            const y = q.logits[at..][0..V];
            var mean: f64 = 0;
            for (x) |v| mean += wide(v) / @as(f64, @floatFromInt(V));
            var diff: f64 = 0;
            var spread: f64 = 0;
            var top: [2]usize = .{ 0, 0 };
            for (x, y, 0..) |u, v, t| {
                if (!std.math.isFinite(wide(u)) or !std.math.isFinite(wide(v))) return error.NonFiniteLogits;
                diff += (wide(u) - wide(v)) * (wide(u) - wide(v));
                spread += (wide(u) - mean) * (wide(u) - mean);
                if (wide(u) > wide(x[top[0]])) top[0] = t;
                if (wide(v) > wide(y[top[1]])) top[1] = t;
            }
            const apart = @sqrt(diff / spread);
            same += @intFromBool(top[0] == top[1]);
            worst = @max(worst, apart);
            sum += apart;
        }
        mean_apart += sum / (lengths.len * windows * rows);
        std.debug.print("{s}: prompt {d}: logits apart {e:.3} of their spread on average, {e:.3} at worst; top token the same on {d} of {d} rows; first token and drafts {any} / {any}\n", .{ what, len, sum / (windows * rows), worst, same, windows * rows, p.heads[i], q.heads[i] });
    }
    std.debug.print("{s}: done, {d} rows of {d} logits, {e:.3} apart on average\n", .{ what, lengths.len * windows * rows, V, mean_apart });
    return mean_apart;
}
