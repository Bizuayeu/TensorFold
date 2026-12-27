//! ERNIE 5.5's served prompt-cache rules (cuda_host_store's storeRules at TP=2): which prompts keep a state, and where.
const std = @import("std");
const api = @import("engine_api");
const ernie = @import("ernie5_5_cuda").native;
const snaps = @import("cuda_snaps.zig");
const pc = api.prompt_cache;
const t = std.testing;

/// A family whose states cost `per + at` bytes and hold nothing: the rules, not the rows, are under test.
const Stub = struct {
    per: u64,
    live: usize = 0,
    fn of(ptr: *anyopaque) *Stub {
        return @ptrCast(@alignCast(ptr));
    }
    fn bytes(ptr: *anyopaque, at: u32) u64 {
        return of(ptr).per + at;
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
        of(ptr).live += 1;
        return ptr;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    fn drop(ptr: *anyopaque, _: pc.Saved) void {
        of(ptr).live -= 1;
    }
    const vtable: pc.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };
    fn copies(s: *Stub) pc.Snapshots {
        return .{ .ptr = s, .vtable = &vtable };
    }
};

/// The served rules; `tail` as TF_ERNIE55_SNAP_TAIL=1 sets it at startup.
fn served(tail: bool) pc.Rules {
    var rules = snaps.storeRules(ernie, 2, ernie.prompt_rows);
    rules.tail = tail;
    return rules;
}

const Got = struct { from: u32, marks: []const u32 };

/// One request: begin, then keep at each mark its pass reaches.
fn request(store: *pc.Store, a: std.mem.Allocator, prompt: []const u32, history_len: u32) !Got {
    const p = try store.begin(a, prompt, history_len, &.{}, &.{}, null, &.{});
    for (p.marks) |m| _ = store.keep(prompt, m, null, &.{}, &.{});
    return .{ .from = p.from, .marks = p.marks };
}

fn tokens(a: std.mem.Allocator, first: u32, n: usize) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*x, i| x.* = first + @as(u32, @intCast(i % 40000));
    return out;
}

fn join(a: std.mem.Allocator, x: []const u32, y: []const u32) ![]u32 {
    return std.mem.concat(a, u32, &.{ x, y });
}

test "ernie cache rules: the served rules keep any row, one token on, at any length, and no raw tail unless asked" {
    const r = served(false);
    try t.expect(!r.planned and r.min_prompt == 0 and r.lookahead == 1 and r.min_gap == 256);
    try t.expect(!r.tail and r.repeat_min == 0 and !r.fork);
    try t.expect(!snaps.cacheRules(ernie).tail); // TF_ERNIE55_SNAP_TAIL unset: off
}

test "ernie cache rules: a raw prompt names no history and keeps nothing, however long" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .per = 1 << 20 };
    var store = pc.Store.init(t.allocator, stub.copies(), served(false), 1 << 40);
    defer store.deinit();
    const p = try tokens(a, 7, 8251);
    for (0..3) |_| {
        const g = try request(&store, a, p, 0);
        try t.expectEqual(@as(u32, 0), g.from);
        try t.expectEqual(@as(usize, 0), g.marks.len);
    }
    try t.expectEqual(@as(usize, 0), store.entries.items.len);
}

test "ernie cache rules: a chat prompt keeps its history's end and the same prompt resumes there" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .per = 1 << 20 };
    var store = pc.Store.init(t.allocator, stub.copies(), served(false), 1 << 40);
    defer store.deinit();
    const p = try tokens(a, 7, 8260);
    const history: u32 = 8255; // the generation prompt's 5 tokens after it
    const first = try request(&store, a, p, history);
    try t.expectEqual(@as(u32, 0), first.from);
    try t.expectEqualSlices(u32, &.{history}, first.marks);
    const again = try request(&store, a, p, history);
    try t.expectEqual(history, again.from);
    try t.expectEqual(@as(usize, 0), again.marks.len);
    try t.expectEqual(@as(usize, 1), store.entries.items.len);
}

test "ernie cache rules: with the raw tail a prefix's warm keeps one before its end and each question resumes there" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var stub: Stub = .{ .per = 1 << 20 };
    const state = stub.per + 8622; // a state at the prefix's end
    var store = pc.Store.init(t.allocator, stub.copies(), served(true), state + state / 2); // room for one
    defer store.deinit();
    const prefix = try tokens(a, 7, 8622);
    const warm = try request(&store, a, prefix, 0);
    try t.expectEqual(@as(u32, 0), warm.from);
    try t.expectEqualSlices(u32, &.{8621}, warm.marks);
    for ([_]u32{ 100, 200, 300 }) |q| { // three questions, each also asked once more with a token of its answer
        const asked = try join(a, prefix, try tokens(a, q, 40));
        for ([_][]const u32{ asked, try join(a, asked, &.{q}) }) |prompt| {
            const g = try request(&store, a, prompt, 0);
            try t.expectEqual(@as(u32, 8621), g.from); // under min_gap from it, the question keeps none of its own
            try t.expectEqual(@as(usize, 0), g.marks.len);
        }
    }
    try t.expectEqual(@as(usize, 1), store.entries.items.len);
    // the next group's prefix: its warm evicts the last one and keeps, within the budget's one state
    const next = try tokens(a, 9, 8622);
    const w2 = try request(&store, a, next, 0);
    try t.expectEqual(@as(u32, 0), w2.from);
    try t.expectEqualSlices(u32, &.{8621}, w2.marks);
    try t.expectEqual(@as(usize, 1), store.entries.items.len);
    try t.expectEqual(@as(u64, 1), store.counts.evicted);
    try t.expectEqual(@as(u32, 8621), (try request(&store, a, try join(a, next, &.{5}), 0)).from);
    // a prefix under min_gap (the floor group's 12 tokens) keeps none: its questions start cold
    const short = try tokens(a, 11, 12);
    try t.expectEqual(@as(usize, 0), (try request(&store, a, short, 0)).marks.len);
    try t.expectEqual(@as(u32, 0), (try request(&store, a, try join(a, short, &.{5}), 0)).from);
    try t.expectEqual(store.entries.items.len, stub.live);
}
