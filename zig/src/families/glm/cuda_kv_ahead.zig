//! TF_GLM_KV_AHEAD=1: a prompt chunk's gather of divided latent rows for the next layer run, behind this one.
//! Runs take two banks by turns. While the main stream attends one, the side stream brings the next run's rows into the
//! other: the first turns from the main stream's last gather of a run on, the rest behind the routed experts.
const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");
const fw = @import("cuda_forward.zig");
const kv_ranks = @import("cuda_kv_ranks.zig");
const prof = @import("cuda_prof.zig");

/// A prompt buffer's second bank, and what lies in the one the next run reads.
pub const Room = struct {
    bank: cuda.DeviceBuffer,
    quiet: cuda.Event, // the main stream's last gather of a run is behind it
    second: bool = false, // this run reads `bank`, not the first
    sent: ?struct { lc: u64, at: usize } = null, // whose rows the side stream brought for the next run

    pub fn init(d: *const cuda.Driver, bytes: usize) !Room {
        var bank = try cuda.DeviceBuffer.alloc(d, bytes);
        errdefer bank.free();
        return .{ .bank = bank, .quiet = try cuda.Event.init(d, false) };
    }

    pub fn free(r: *Room) void {
        r.quiet.deinit();
        r.bank.free();
    }

    pub fn now(r: *const Room, first: cuda.DeviceBuffer) cuda.DeviceBuffer {
        return if (r.second) r.bank else first;
    }

    fn other(r: *const Room, first: cuda.DeviceBuffer) cuda.DeviceBuffer {
        return if (r.second) first else r.bank;
    }

    /// Whether this run's rows, of the cache at `lc` up to position `at`, came ahead of it.
    pub fn took(r: *Room, lc: u64, at: usize) bool {
        const x = r.sent orelse return false;
        r.sent = null;
        return x.lc == lc and x.at == at;
    }
};

/// The next layer run's gather on one rank.
pub const Ahead = struct {
    use: kv_ranks.Use, // the next run's
    lc: u64,
    side: cuda.Stream,
    prof: ?*prof.Prof = null,

    fn half(a: *const Ahead) usize {
        return (a.use.turns().n + 1) / 2;
    }

    fn send(a: *const Ahead, from: usize, until: usize) !void {
        const room = &a.use.room.ahead.?;
        const to, _ = kv_ranks.beside(room.other(a.use.room.bank).ptr, a.lc, a.use.row);
        const stamp = prof.span(a.prof, a.side, .all_gather);
        defer stamp.end();
        try a.use.pieces(a.side, a.lc, to, a.use.turns().rows, from, until);
    }

    /// Once `main` has made this run's last gather, the first half goes: nothing reads the other bank any more.
    pub fn front(a: *const Ahead, main: cuda.Stream) !void {
        const room = &a.use.room.ahead.?;
        if (a.use.turns().n == 0) return;
        try room.quiet.record(main);
        try a.side.wait(room.quiet);
        switch (a.use.from) {
            .nccl => |x| if (x.collective) |c| tp.group.handOver(c, a.side),
            .local => {},
        }
        if (a.use.poison) {
            const bank = room.other(a.use.room.bank);
            try a.side.d.check(a.side.d.api.cuMemsetD8Async(bank.ptr, 0xff, bank.len, a.side.handle), "cuMemsetD8Async");
        }
        try a.send(0, a.half());
        room.sent = .{ .lc = a.lc, .at = a.use.at };
    }

    /// Behind the mixer's exchange: the rest, if the first half went.
    fn back(a: *const Ahead) !void {
        if (a.use.room.ahead.?.sent != null) try a.send(a.half(), std.math.maxInt(usize));
    }
};

/// A prompt chunk's walk over its layer runs.
pub const Pass = struct {
    f: *const fw.Forward,
    side: cuda.Stream,
    on: bool,
    next: [kv_ranks.most_ranks]Ahead = undefined,
    more: bool = false, // another run follows

    pub fn begin(f: *const fw.Forward, side: cuda.Stream) Pass {
        var on = f.ranks.len <= kv_ranks.most_ranks;
        for (f.ranks) |r| on = on and r.b.prefill and r.b.kv_ranks != null and r.b.kv_ranks.?.ahead != null;
        return .{ .f = f, .side = side, .on = on };
    }

    /// Run `i` starts, its walk's gathers on the main stream again: the exchange before it is in. `j`: the next run's layer.
    pub fn run(p: *Pass, i: usize, j: ?usize) !void {
        if (!p.on) return;
        p.more = j != null;
        for (p.f.ranks, 0..) |r, k| {
            r.b.kv_ranks.?.ahead.?.second = i % 2 == 1;
            if (j) |x| p.next[k] = .{ .use = (try kv_ranks.of(p.f, r, x)).?, .lc = r.st.caches[x].lc, .side = p.side, .prof = p.f.prof };
        }
        p.turn(p.f.stream);
    }

    pub fn of(p: *const Pass, k: usize) ?*const Ahead {
        return if (p.on and p.more) &p.next[k] else null;
    }

    pub fn back(p: *const Pass) !void {
        if (p.on and p.more) for (p.next[0..p.f.ranks.len]) |*a| try a.back();
    }

    pub fn end(p: *Pass) void {
        if (!p.on) return;
        for (p.f.ranks) |r| {
            const room = &r.b.kv_ranks.?.ahead.?;
            room.second = false;
            room.sent = null;
        }
        p.turn(null);
    }

    fn turn(p: *const Pass, s: ?cuda.Stream) void {
        switch (p.f.exchange) {
            .nccl => |x| if (x.collective) |c| tp.group.handOver(c, s),
            .local => {},
        }
    }
};

const t = std.testing;

/// Every call the walk makes, in the order it makes them.
const Log = struct {
    const Call = struct { kind: enum { gather, record, wait, launch }, s: cuda.abi.Stream, from: u64 = 0, to: u64 = 0, bytes: usize = 0 };
    var calls: [512]Call = undefined;
    var n: usize = 0;

    fn add(c: Call) c_int {
        calls[n] = c;
        n += 1;
        return 0;
    }
    fn gather(from: u64, to: u64, count: usize, _: cuda.nccl.DataType, _: cuda.nccl.Comm, s: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        return add(.{ .kind = .gather, .s = s, .from = from, .to = to, .bytes = count * 4 });
    }
    fn record(_: cuda.abi.Event, s: cuda.abi.Stream) callconv(.c) c_int {
        return add(.{ .kind = .record, .s = s });
    }
    fn wait(s: cuda.abi.Stream, _: cuda.abi.Event, _: c_uint) callconv(.c) c_int {
        return add(.{ .kind = .wait, .s = s });
    }
    fn copy(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, s: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        return add(.{ .kind = .launch, .s = s });
    }
};

const row = 360;
const main_s: cuda.abi.Stream = @ptrFromInt(0x10);
const side_s: cuda.abi.Stream = @ptrFromInt(0x20);

/// Four layer runs at position `at`: each exchanges its own rows, gathers, attends, and hands the side stream the next.
/// `early` plants the fault: the next run's gather goes before this run's exchange.
fn walk(at: usize, cap: usize, on: bool, early: bool) !void {
    Log.n = 0;
    var d: cuda.Driver = undefined;
    d.api.cuEventRecord = Log.record;
    d.api.cuStreamWaitEvent = Log.wait;
    d.api.cuMemcpyDtoDAsync_v2 = Log.copy;
    d.api.cuLaunchKernel = Log.launch;
    d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(Log.launch);
    var lib: cuda.nccl.Library = undefined;
    lib.api.ncclAllGather = Log.gather;
    var group: tp.group.Backend = .{ .d = &d, .lib = &lib, .comm = null, .rank = 1, .world = 3 };
    const c = group.collective();
    const main: cuda.Stream = .{ .d = &d, .handle = main_s };
    const side: cuda.Stream = .{ .d = &d, .handle = side_s };
    var k: kv_ranks.Kernels = undefined;
    k.map = .{ .d = &d, .handle = @ptrFromInt(1) };
    const bytes = 1 << 24;
    var room: kv_ranks.Room = .{
        .buf = undefined,
        .bank = .{ .d = &d, .ptr = 0x1000_0000, .len = bytes, .borrowed = true },
        .mapped = 0x100,
        .win = 0x200,
        .rows = 2048,
        .ahead = if (on) .{ .bank = .{ .d = &d, .ptr = 0x2000_0000, .len = bytes, .borrowed = true }, .quiet = .{ .d = &d, .handle = @ptrFromInt(2) } } else null,
    };
    const use: kv_ranks.Use = .{ .k = &k, .room = &room, .rank = 1, .world = 3, .row = row, .at = at, .win = 0x200, .list = 0, .layer = 0, .slot = 0, .run = 1, .looped = false, .cap = cap, .from = .{ .nccl = .{ .lib = &lib, .comm = null, .collective = c } } };
    for (0..4) |i| {
        const lc = cache(i);
        if (room.ahead) |*x| x.second = i % 2 == 1;
        if (on) tp.group.handOver(c, main);
        const next: Ahead = .{ .use = use, .lc = cache(i + 1), .side = side };
        var u = use;
        u.next = if (on and i < 3) &next else null;
        if (early) if (u.next) |x| try x.front(main);
        c.allGather(0x40, 0x80, 4, .f32, main.handle) catch |e| return tp.group.underlying(c, e); // a chunk's own rows
        try u.gather(main, lc, 0x300, 0x400, 2048, 2048, false);
        if (u.next) |x| try x.back();
    }
}

fn cache(i: usize) u64 {
    return 0x8000_0000 + i * 0x1000_0000;
}

/// The run whose cache a gather reads, or null for a chunk's own rows.
fn runOf(x: Log.Call) ?usize {
    return if (x.from < cache(0)) null else (x.from - cache(0)) / 0x1000_0000;
}

test "GLM KV thirds: ahead, the next run's rows go once each to the bank this run does not read, by turns with the main stream" {
    for ([_]usize{ 2048, 2050, 4096, 9000 }) |at| for ([_]usize{ 0, 720, 720 * 100, 1 << 20 }) |cap| {
        try walk(at, cap, false, false);
        var plain: [4]usize = @splat(0);
        for (Log.calls[0..Log.n]) |x| if (x.kind == .gather) if (runOf(x)) |i| {
            try t.expect(x.s == main_s);
            plain[i] += x.bytes;
        };
        if (at > 9000 or cap == 720 and at > 4096) continue; // the log's room
        try walk(at, cap, true, false);
        var brought: [4]usize = @splat(0);
        var next_from: [4]u64 = undefined;
        for (0..4) |i| next_from[i] = cache(i) + kv_ranks.head * row;
        var mapped: usize = 0; // runs whose lists are mapped: from then on the run's attention reads its bank
        var held = false; // the side stream waits for the main one before it touches a bank
        for (Log.calls[0..Log.n]) |x| switch (x.kind) {
            .wait => held = x.s == side_s,
            .record => try t.expect(x.s == main_s),
            .launch => mapped += 1,
            .gather => if (runOf(x)) |i| {
                try t.expectEqual(next_from[i], x.from);
                next_from[i] += x.bytes;
                brought[i] += x.bytes;
                try t.expect((x.to >= 0x2000_0000) == (i % 2 == 1)); // its own bank
                if (i == 0) try t.expect(x.s == main_s) else {
                    try t.expect(x.s == side_s and held and mapped == i); // behind run i - 1, whose bank is the other
                }
            } else {
                try t.expect(x.s == main_s);
                held = false;
            },
        };
        try t.expectEqual(plain, brought);
        try t.expectEqual(@as(usize, 4), mapped);
    };
}

test "GLM KV thirds: ahead, a gather sent before the main stream's last one is refused, not run" {
    try t.expectError(error.GatherOutOfTurn, walk(9000, 1 << 20, true, true));
}
