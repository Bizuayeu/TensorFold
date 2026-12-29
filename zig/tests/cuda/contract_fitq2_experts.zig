//! FITQ 2.0 routed experts under the contract on CUDA: grouped products, output steps, and prompts against decode.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_fitq2_ref.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const ex = cuda.exl3_experts;
const tiles = cuda.exl3.fitq2_tiles;

const experts = 4;
const slots = 2;
const Side = enum { gate_up, down };

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}
fn noSums(_: c.Shape) usize {
    return 0;
}

/// Blocks of the split axis expert `e` holds of `all`: every other expert one fewer, as an uneven rank's.
fn held(all: usize, e: usize) usize {
    return if (all > 1 and e % 2 == 1) all - 1 else all;
}

fn picks(rng: std.Random, out: []i32) void {
    for (0..out.len / slots) |r| {
        const first = rng.uintLessThan(usize, experts);
        for (0..slots) |i| out[r * slots + i] = @intCast((first + i) % experts);
    }
}

/// One projection of every expert as Experts.run launches it: gate with up (n split), or down (k split).
pub const Grouped = struct {
    rig: rig_.Rig,
    mod: cuda.Module,
    halves: u32,
    side: Side,
    fault: enum { none, unpaired, short } = .none,
    shape: c.Shape = undefined,
    sk: usize = 1,
    used: usize = 0,
    pick: []i32 = &.{},
    x: []u16 = &.{}, // fp16 [mats][pairs][k]
    mats: [2][experts]ref.Matrix = @splat(@splat(.{})),
    in: [9]u64 = undefined,
    out: u64 = 0,

    const vt = g.hooks(Grouped);
    const gate_served = [_]c.Shape{ sh(3, 256, 512), sh(1, 1024, 2048), sh(17, 384, 256) };
    const down_served = [_]c.Shape{ sh(3, 512, 256), sh(1, 2048, 1024), sh(17, 256, 384) };

    fn depth(s: c.Shape) usize {
        return s.k / 16 + 16 + 4;
    }

    pub fn kernel(self: *Grouped) g.Kernel {
        const name = switch (self.fault) {
            .unpaired => "control: FITQ 2.0 expert tiles left in their stored word order",
            .short => "control: FITQ 2.0 expert width table a block short",
            .none => if (self.side == .down) (if (self.halves == ref.fitq + 5) "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_5 (down)" else "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_8 (down)") else if (self.halves == ref.fitq + 4) "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_4 (gate and up)" else "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_8 (gate and up)",
        };
        return .{ .spec = .{ .name = name, .accum = .f32, .depth = depth, .out = .f32, .tiles = .{ .{ .size = 16 }, .{}, .{} }, .served = if (self.side == .down) &down_served else &gate_served }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }

    fn count_(self: *const Grouped) usize {
        return if (self.side == .gate_up) 2 else 1;
    }

    fn drop(self: *Grouped) void {
        const a = self.rig.gpu.gpa;
        for (&self.mats) |*side| for (side) |*m| m.deinit(a);
        a.free(self.pick);
        a.free(self.x);
        self.pick = &.{};
        self.x = &.{};
    }

    pub fn deinit(self: *Grouped) void {
        self.drop();
        self.rig.deinit();
    }

    /// stress: rows of multiples of 256, whose products with half steps sum exactly in fp32 and overflow fp16.
    pub fn prepare(self: *Grouped, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n % 128 != 0 or s.k % 128 != 0 or (self.side == .gate_up and s.k % 256 != 0)) return false;
        const a = self.rig.gpu.gpa;
        self.drop();
        self.rig.reset();
        self.shape = s;
        self.sk = try ex.plan(s.k, s.n, self.side == .gate_up);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const pairs = s.rows * slots;
        self.pick = try a.alloc(i32, pairs);
        picks(rng, self.pick);
        self.x = try a.alloc(u16, self.count_() * pairs * s.k);
        for (self.x) |*v| v.* = if (fill == .stress) ref.bitsOf(@floatFromInt(256 * (1 + rng.uintLessThan(u32, 32)))) else ref.bitsOf(rng.float(f32) * 4 - 2);
        if (fill == .nonfinite and pairs > 3) {
            self.x[s.k + 3] = 0x7e00;
            self.x[2 * s.k + 5] = 0x7c00;
            self.x[3 * s.k - 1] = 0xfc00;
        }
        const blocks = (if (self.side == .down) s.k else s.n) / 128;
        var tp: [2][experts]u64 = undefined;
        for (0..self.count_()) |m| for (0..experts) |e| {
            const own = 128 * held(blocks, e);
            self.mats[m][e] = try ref.Matrix.random(a, rng, self.halves, if (self.side == .down) own else s.k, if (self.side == .down) s.n else own, self.fault != .unpaired);
            tp[m][e] = try self.rig.input(std.mem.sliceAsBytes(self.mats[m][e].words));
        };
        var table: [experts]i32 = undefined;
        for (&table, 0..) |*v, e| v.* = tiles.entry(self.halves, held(blocks, e) - @as(usize, if (self.fault == .short and held(blocks, e) > 1) 1 else 0));
        var ids: [experts]i32 = undefined;
        const members = try a.alloc(i32, experts * s.rows);
        defer a.free(members);
        @memset(members, -1);
        self.used = 0;
        for (0..experts) |e| {
            var m: usize = 0;
            for (self.pick, 0..) |pe, p| if (pe == e) {
                members[self.used * s.rows + m] = @intCast(p / slots * 32 + p % slots);
                m += 1;
            };
            if (m == 0) continue;
            ids[self.used] = @intCast(e);
            self.used += 1;
        }
        const x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const t0 = try self.rig.input(std.mem.sliceAsBytes(&tp[0]));
        const two = self.side == .gate_up;
        const w = try self.rig.input(std.mem.sliceAsBytes(&table));
        self.in = .{ x, if (two) x + pairs * s.k * 2 else x, t0, if (two) try self.rig.input(std.mem.sliceAsBytes(&tp[1])) else t0, w, w, try self.rig.input(std.mem.sliceAsBytes(ids[0..self.used])), try self.rig.input(std.mem.asBytes(&@as(i32, @intCast(self.used)))), try self.rig.input(std.mem.sliceAsBytes(members)) };
        self.out = try self.rig.output(self.count() * 4);
        return true;
    }

    /// The columns an uneven expert does not hold stay as they were: zero here, as the reference has them.
    pub fn run(self: *Grouped) !void {
        const s = self.shape;
        try self.rig.zero(self.out, self.count() * 4);
        var args: cuda.Args = .{};
        for (self.in) |p| args.add(p);
        args.add(self.out);
        for ([_]usize{ s.k, s.n, s.rows * slots, self.sk, s.rows, slots, experts, self.count_(), 0, 0 }) |v| args.add(@as(i32, @intCast(v)));
        args.add(@as(i32, -1));
        const f = try self.mod.function(switch (self.halves - ref.fitq) {
            4 => "tf_exl3_grouped_fitq_4",
            5 => "tf_exl3_grouped_fitq_5",
            else => "tf_exl3_grouped_fitq_8",
        });
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.used), .y = @intCast(s.n / 128), .z = @intCast(self.count_() * self.sk * ((s.rows + 15) / 16)) }, .block = .{ .x = 128 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Grouped) usize {
        return self.count_() * self.sk * self.shape.rows * slots * self.shape.n;
    }

    fn outputs(self: *Grouped, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const s = self.shape;
        const pairs = s.rows * slots;
        const t = try a.alloc(f64, s.k / self.sk);
        defer a.free(t);
        for (0..self.count_()) |m| for (0..self.sk) |q| for (0..pairs) |p| {
            const w = &self.mats[m][@intCast(self.pick[p])];
            const n = if (self.side == .down) s.n else w.w.len / s.k;
            const per = w.w.len / n / self.sk;
            for (0..s.n) |j| {
                const o = ((m * self.sk + q) * pairs + p) * s.n + j;
                want[o] = 0;
                if (mag) |v| v[o] = 0;
                if (j >= n) continue;
                var abs: f64 = 0;
                var sum: f64 = 0;
                for (t[0..per], q * per..) |*v, i| {
                    v.* = ref.f16Of(self.x[(m * pairs + p) * s.k + i]) * w.w[i * n + j];
                    sum += v.*;
                    abs += @abs(v.*);
                }
                want[o] = if (acc) |ac| contract.rows.sumIn(ac, order, t[0..per]) else sum;
                if (mag) |v| v[o] = abs;
            }
        };
    }

    pub fn reference(self: *Grouped, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }
    pub fn simulate(self: *Grouped, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

/// The two output steps on random partial sums: gate and up through the SwiGLU, or down with its slots' weighted sum.
pub const Step = struct {
    rig: rig_.Rig,
    mod: cuda.Module,
    side: Side,
    unsigned: bool = false, // the control: the outputs' signs left out
    shape: c.Shape = undefined,
    sk: usize = 1,
    pick: []i32 = &.{},
    z: []f32 = &.{},
    s: [2][]f32 = @splat(&.{}), // [experts][n]
    suh: []u16 = &.{},
    wts: []f32 = &.{},
    in: [6]u64 = undefined,
    y: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(Step);
    const down_vt = blk: {
        var v = g.hooks(Step);
        v.bounds = null; // plain fp32 sums: the spec's own bound
        break :blk v;
    };
    const served = [_]c.Shape{ sh(3, 256, 512), sh(1, 1024, 2048), sh(17, 128, 256) };

    fn depth(_: c.Shape) usize {
        return 4 + 7 + slots + 2;
    }

    pub fn kernel(self: *Step) g.Kernel {
        const up = self.side == .gate_up;
        return .{
            .spec = .{
                .name = if (self.unsigned) (if (up) "control: tf_exl3_gateup_fitq without the outputs' signs" else "control: tf_exl3_down_fitq without the outputs' signs") else if (up) "cuda FITQ 2.0 output step tf_exl3_gateup_fitq" else "cuda FITQ 2.0 output step tf_exl3_down_fitq",
                .accum = .f32,
                .depth = depth,
                .ops = 4,
                .out = if (up) .f16 else .f32,
                .served = &served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "partial sums past fp16's range: gate 4 proves fp16's overflow alone" },
            },
            .ctx = self,
            .vt = if (up) &vt else &down_vt,
            .control = if (self.unsigned) .shapes else null,
        };
    }

    fn mats(self: *const Step) usize {
        return if (self.side == .gate_up) 2 else 1;
    }

    fn drop(self: *Step) void {
        const a = self.rig.gpu.gpa;
        a.free(self.pick);
        a.free(self.z);
        for (&self.s) |*v| {
            a.free(v.*);
            v.* = &.{};
        }
        a.free(self.suh);
        a.free(self.wts);
        self.pick = &.{};
        self.z = &.{};
        self.suh = &.{};
        self.wts = &.{};
    }

    pub fn deinit(self: *Step) void {
        self.drop();
        self.rig.deinit();
    }

    pub fn prepare(self: *Step, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n % 128 != 0 or s.k % 256 != 0) return false;
        const a = self.rig.gpu.gpa;
        self.drop();
        self.rig.reset();
        self.shape = s;
        self.sk = if (self.side == .gate_up) try ex.plan(s.k, s.n, true) else 2;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const pairs = s.rows * slots;
        self.pick = try a.alloc(i32, pairs);
        picks(rng, self.pick);
        self.z = try a.alloc(f32, self.mats() * self.sk * pairs * s.n);
        for (self.z) |*v| v.* = if (fill == .stress) 60000 else rng.float(f32) * 8 - 4;
        if (fill == .nonfinite and pairs > 3) {
            self.z[s.n + 3] = std.math.nan(f32);
            self.z[2 * s.n + 5] = std.math.inf(f32);
            self.z[3 * s.n + 9] = -std.math.inf(f32);
        }
        for (self.s[0..self.mats()]) |*v| {
            v.* = try a.alloc(f32, experts * s.n);
            ref.scales(rng, v.*);
            if (fill == .stress) for (v.*) |*x| {
                x.* *= 0x1p-19; // the splits' sums, past fp16's range, back to the size of 1
            };
        }
        self.suh = try a.alloc(u16, experts * s.n);
        ref.signs(rng, self.suh);
        self.wts = try a.alloc(f32, pairs);
        for (self.wts) |*v| v.* = 0.25 + rng.float(f32) / 2;
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.z));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.pick));
        for (self.s[0..self.mats()], 2..) |v, i| {
            const sent = try a.dupe(f32, v);
            defer a.free(sent);
            if (self.unsigned) for (sent) |*x| {
                x.* = @abs(x.*);
            };
            self.in[i] = try self.rig.input(std.mem.sliceAsBytes(sent));
        }
        self.in[4] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
        self.in[5] = try self.rig.input(std.mem.sliceAsBytes(self.wts));
        self.y = try self.rig.scratch(pairs * s.n * 4);
        self.out = try self.rig.output(self.count() * @as(usize, if (self.side == .gate_up) 2 else 4));
        return true;
    }

    pub fn run(self: *Step) !void {
        const s = self.shape;
        const pairs: i32 = @intCast(s.rows * slots);
        const n: i32 = @intCast(s.n);
        const sk: i32 = @intCast(self.sk);
        var args: cuda.Args = .{};
        if (self.side == .gate_up) {
            inline for (.{ self.in[0], self.in[1], self.in[2], self.in[3], self.in[4], self.out, pairs, n, sk, @as(i32, experts), @as(f32, 0), @as(i32, 0) }) |v| args.add(v);
            try cuda.launch.launch(try self.mod.function("tf_exl3_gateup_fitq"), .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(s.n / 128) }, .block = .{ .x = 32 } }, self.rig.s, &args);
        } else {
            inline for (.{ self.in[0], self.in[1], self.in[2], self.y, self.in[5], self.out, pairs, n, sk, @as(i32, experts), @as(i32, slots) }) |v| args.add(v);
            try cuda.launch.launch(try self.mod.function("tf_exl3_down_fitq"), .{ .grid = .{ .x = @intCast(s.rows), .y = @intCast(s.n / 128) }, .block = .{ .x = 32 * slots } }, self.rig.s, &args);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Step) usize {
        return self.shape.rows * self.shape.n * @as(usize, if (self.side == .gate_up) slots else 1);
    }

    /// Pair p's split sums of matrix m, rotated and scaled; `mag`: the size of the terms behind each.
    fn half(self: *Step, m: usize, p: usize, out: []f64, mag: []f64, acc: ?c.Accum, order: g.Order) !void {
        const s = self.shape;
        const pairs = s.rows * slots;
        var t: [4]f64 = undefined;
        for (out, mag, 0..) |*o, *b, j| {
            var sum: f64 = 0;
            b.* = 0;
            for (t[0..self.sk], 0..) |*v, q| {
                v.* = self.z[((m * self.sk + q) * pairs + p) * s.n + j];
                sum += v.*;
                b.* += @abs(v.*);
            }
            o.* = if (acc) |ac| contract.rows.sumIn(ac, order, t[0..self.sk]) else sum;
        }
        ref.finish(out, mag, self.s[m][@as(usize, @intCast(self.pick[p])) * s.n ..][0..s.n]);
    }

    /// The step in float64, and with `err` the most its bf16 and fp32 roundings can move each output.
    fn outputs(self: *Step, want: []f64, mag: ?[]f64, err: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const s = self.shape;
        const buf = try a.alloc(f64, 5 * s.n);
        defer a.free(buf);
        const gv, const gm = .{ buf[0..s.n], buf[s.n .. 2 * s.n] };
        const uv, const um = .{ buf[2 * s.n .. 3 * s.n], buf[3 * s.n .. 4 * s.n] };
        const moved = buf[4 * s.n ..];
        if (self.side == .down) {
            @memset(want, 0);
            if (mag) |v| @memset(v, 0);
        }
        for (self.pick, 0..) |e, p| {
            try self.half(0, p, gv, gm, acc, order);
            if (self.side == .down) {
                for (gv, gm, 0..) |v, b, j| {
                    want[p / slots * s.n + j] += self.wts[p] * v;
                    if (mag) |x| x[p / slots * s.n + j] += self.wts[p] * b;
                }
                continue;
            }
            try self.half(1, p, uv, um, acc, order);
            const act = want[p * s.n ..][0..s.n];
            const u = 0x1p-8; // a bf16 rounding
            const f = contract.spec.gamma(@floatFromInt(depth(s)), 0x1p-24);
            for (act, moved, gv, gm, uv, um, self.suh[@as(usize, @intCast(e)) * s.n ..][0..s.n]) |*o, *d, x, xm, y, ym, sign| {
                const silu = x / (1 + @exp(-x));
                o.* = silu * y * ref.f16Of(sign);
                const dx = u * @abs(x) + f * xm; // silu's slope is under 1.1
                d.* = 1.05 * (@abs(y) * (1.1 * dx + u * @abs(silu)) + @abs(silu) * (u * @abs(y) + f * ym) + u * @abs(silu * y));
            }
            ref.rotate(act, 1, s.n, 1);
            ref.spread(moved);
            if (err) |v| for (v[p * s.n ..][0..s.n], moved, act) |*o, d, w| {
                o.* = d * (1 + 0x1p-10) + 0x1p-11 * @abs(w) + 0x1p-24;
            };
            if (mag) |v| @memcpy(v[p * s.n ..][0..s.n], moved);
        }
    }

    pub fn reference(self: *Step, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, null, .sequential);
    }
    pub fn bounds(self: *Step, want: []const f64, _: []const f64, allow: []f64) !void {
        const a = self.rig.gpu.gpa;
        const again = try a.alloc(f64, want.len);
        defer a.free(again);
        try self.outputs(again, null, allow, null, .sequential);
        for (allow) |*v| if (!std.math.isFinite(v.*)) {
            v.* = 0;
        };
    }
    pub fn simulate(self: *Step, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, null, acc, order);
    }
};

/// A whole layer's prompt kernels (rotation, gate with up, down) against its decode kernels, uneven shares and all.
pub const Prompt = struct {
    rig: rig_.Rig,
    e: *const ex.Experts,
    k: ex.prompt.Kernels,
    router: cuda.grouped.Router,
    swapped: bool = false, // the control: gate and up exchange their scales
    shape: c.Shape = undefined,
    l: ex.Layer = undefined,
    x: u64 = 0,
    pick: u64 = 0,
    decode: ex.Scratch = undefined,
    sc: ex.prompt.Scratch = undefined,
    plan: cuda.grouped.Plan = undefined,
    out: u64 = 0,
    msg: [120]u8 = undefined,

    const vt = g.hooks(Prompt);
    /// rows, the model's width, an expert's.
    const served = [_]c.Shape{ sh(4, 512, 256), sh(1, 256, 128), sh(17, 512, 384), sh(70, 256, 256) };

    pub fn kernel(self: *Prompt) g.Kernel {
        return .{ .spec = .{
            .name = if (self.swapped) "control: FITQ 2.0 prompt experts with gate and up's scales exchanged" else "cuda FITQ 2.0 prompt experts tf_exl3_prompt_rotate_fitq / _gu_fitq / _down_fitq",
            .accum = .none,
            .depth = noSums,
            .out = .f32,
            .replaces = "tf_exl3_grouped_fitq_4 / _5 with tf_exl3_gateup_fitq and tf_exl3_down_fitq",
            .nan = .{ .stated = "the decode kernels' own bytes: a NaN and both infinities in x reach the outputs as theirs do" },
            .served = &served,
        }, .ctx = self, .vt = &vt, .control = if (self.swapped) .shapes else null };
    }

    pub fn deinit(self: *Prompt) void {
        self.rig.deinit();
    }

    pub fn prepare(self: *Prompt, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        const a = self.rig.gpu.gpa;
        self.rig.reset();
        self.shape = s;
        const dims = s.n;
        const width = s.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const h = ref.fitq;
        self.l = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = experts, .dims = dims, .width = width, .codebook = .mul1, .uniform_k2_gu = h + 4, .uniform_k2_d = h + 5, .shared_input = true };
        inline for (.{ "gate", "up", "down" }, .{ "gate_k2", "up_k2", "down_k2" }, .{ "svh_g", "svh_u", "svh_d" }, 0..) |tp, k2, svh, i| {
            const code = h + @as(u32, if (i == 2) 5 else 4);
            const n = if (i == 2) dims else width;
            const all = try a.alloc(f32, experts * n);
            defer a.free(all);
            ref.scales(rng, all);
            for (all) |*v| v.* /= 32; // products of half steps up to 22.5: an activation near 1
            var ptrs: [experts]u64 = undefined;
            var table: [experts]i32 = undefined;
            for (&ptrs, &table, 0..) |*p, *t, e| {
                const blocks = held(width / 128, e);
                const own = 128 * blocks;
                var m = try ref.Matrix.random(a, rng, code, if (i == 2) own else dims, if (i == 2) dims else own, true);
                defer m.deinit(a);
                p.* = try self.rig.input(std.mem.sliceAsBytes(m.words));
                t.* = tiles.entry(code, blocks);
                if (i < 2) @memset(all[e * n + own .. (e + 1) * n], 0); // past its share an expert's scales are zero
            }
            @field(self.l, tp) = try self.rig.input(std.mem.sliceAsBytes(&ptrs));
            @field(self.l, k2) = try self.rig.input(std.mem.sliceAsBytes(&table));
            @field(self.l, svh) = try self.rig.input(std.mem.sliceAsBytes(all));
        }
        const suh = try a.alloc(u16, experts * @max(dims, width));
        defer a.free(suh);
        ref.signs(rng, suh);
        for (1..experts) |e| @memcpy(suh[e * dims ..][0..dims], suh[0..dims]); // one rotation for every gate and up
        self.l.suh_g = try self.rig.input(std.mem.sliceAsBytes(suh[0 .. experts * dims]));
        self.l.suh_u = self.l.suh_g;
        ref.signs(rng, suh);
        self.l.suh_d = try self.rig.input(std.mem.sliceAsBytes(suh[0 .. experts * width]));
        const x = try a.alloc(u16, s.rows * dims);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
        if (fill == .nonfinite and s.rows > 2) {
            x[dims + 3] = 0x7fc0;
            x[2 * dims + 5] = 0x7f80;
            x[2 * dims + 200] = 0xff80;
        }
        const pairs = s.rows * slots;
        const pick = try a.alloc(i32, pairs);
        defer a.free(pick);
        picks(rng, pick);
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.pick = try self.rig.input(std.mem.sliceAsBytes(pick));
        self.decode = try ex.scratch(try self.rig.scratch(try ex.scratchBytes(self.l, s.rows, slots)), self.l, s.rows, slots);
        self.sc = try ex.prompt.scratch(try self.rig.scratch(try ex.prompt.bytes(self.l, s.rows, slots)), self.l, s.rows, slots);
        self.plan = .{
            .members = try self.rig.scratch(pairs * 4),
            .items = try self.rig.scratch(cuda.grouped.maxItems(pairs, experts, ex.prompt.mul1_tile) * 12),
            .counts = try self.rig.scratch(8),
            .rank = try self.rig.scratch(4),
            .hist = try self.rig.scratch(4),
        };
        self.out = try self.rig.output(self.count() * 4);
        return true;
    }

    pub fn run(self: *Prompt) !void {
        var l = self.l;
        if (self.swapped) std.mem.swap(u64, &l.svh_g, &l.svh_u);
        try self.k.run(self.e, self.router, self.rig.s, l, self.x, l.dims, self.pick, self.shape.rows, self.sc, self.plan, self.out, null);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Prompt) ![]const u8 {
        try self.e.runSlots(self.rig.s, self.l, self.x, self.l.dims, .bf16, self.pick, self.shape.rows, self.decode);
        return self.rig.bytes(self.decode.y, self.count() * 4);
    }

    pub fn check(self: *Prompt, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, got, try self.replaced())) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from decode's", .{ at, got.len });
        for (0..self.count()) |i| if (!std.math.isFinite(c.read(.f32, got, i))) return null;
        return "no output is non-finite: the planted values prove nothing";
    }

    pub fn count(self: *Prompt) usize {
        return self.shape.rows * slots * self.shape.n;
    }

    pub fn reference(_: *Prompt, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    e: ex.Experts,
    routes: cuda.Module,
    grouped: [6]Grouped,
    steps: [4]Step,
    prompts: [2]Prompt,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.e = try ex.Experts.load(gpu.d);
        errdefer self.e.unload();
        self.routes = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.routes.unload();
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        const mod = self.e.mod;
        const h = ref.fitq;
        self.grouped = .{
            .{ .rig = rig, .mod = mod, .halves = h + 4, .side = .gate_up },
            .{ .rig = rig, .mod = mod, .halves = h + 5, .side = .down },
            .{ .rig = rig, .mod = mod, .halves = h + 8, .side = .gate_up },
            .{ .rig = rig, .mod = mod, .halves = h + 8, .side = .down },
            .{ .rig = rig, .mod = mod, .halves = h + 5, .side = .down, .fault = .unpaired },
            .{ .rig = rig, .mod = mod, .halves = h + 4, .side = .gate_up, .fault = .short },
        };
        for (&self.steps, 0..) |*k, i| k.* = .{ .rig = rig, .mod = mod, .side = if (i % 2 == 0) .gate_up else .down, .unsigned = i >= 2 };
        const router = try cuda.grouped.Router.resolve(self.routes);
        for (&self.prompts, 0..) |*k, i| k.* = .{ .rig = rig, .e = &self.e, .k = try ex.prompt.Kernels.resolve(mod), .router = router, .swapped = i == 1 };
        for (&self.grouped) |*k| try kernels.append(a, k.kernel());
        for (&self.steps) |*k| try kernels.append(a, k.kernel());
        for (&self.prompts) |*k| try kernels.append(a, k.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.grouped) |*k| k.deinit();
        for (&self.steps) |*k| k.deinit();
        for (&self.prompts) |*k| k.deinit();
        self.routes.unload();
        self.e.unload();
        self.a.destroy(self);
    }
};
