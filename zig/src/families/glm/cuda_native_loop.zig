//! The glm_loop model type (GLM-5.4, text) on the GLM CUDA engine: full GLM-5.3's adapter with the loop's settings.
const std = @import("std");
const cuda = @import("cuda");
const native = @import("cuda_native.zig");
const env = @import("sys").env;

pub const model_type = @import("config_loop.zig").model_type;
pub const formats = @import("cuda_native_dsa.zig").formats;
pub const default_context = native.default_context;
pub const ceiling_switch = native.ceiling_switch;
pub const raisedCeiling = native.raisedCeiling;
pub const max_segments = native.max_segments;
pub const prompt_rows = native.prompt_rows;
pub const snap_grid = native.snap_grid;
pub const explains_open = native.explains_open;
pub const Room = native.Room;
pub const Options = native.Options;
pub const takes_drafter = true;
pub const Peer = native.Peer;
pub const LoneRun = native.LoneRun;
pub const Loaded = native.Loaded;
pub const benchmark = native.benchmark;
pub const attach = native.attach;
pub const share_states = native.share_states;
pub const priceWindows = native.priceWindows;
pub const fits = native.fits;
pub const refuse = native.refuse;
pub const kvPool = native.kvPool;
pub const Place = native.Place;
pub const place = native.place;
pub const weightShare = native.weightShare;
pub const capacity = native.capacity;
pub const window_rows = native.window_rows;
pub const snap_bytes = native.snap_bytes;
pub const snap_min_bytes = native.snap_min_bytes;
pub const snap_ready = native.snap_ready;
pub const snap_link = native.snap_link;
pub const snap_charged = native.snap_charged;
pub const snap_spare = native.snap_spare;
pub const snap_reuses = native.snap_reuses;
pub const snap_save = native.snap_save;
pub const snap_restore = native.snap_restore;
pub const share_pool = native.share_pool;
pub const share_attach = native.share_attach;
pub const share_kept_ppm = native.share_kept_ppm;
pub const share_salted = native.share_salted;
pub const snap_drop = native.snap_drop;
pub const startup_phase = native.startup_phase;
pub const explain = native.explain;

/// Defaults that carry a second key set; a value the operator set stands, and the loop refuses it by name.
const defaults = [_][2][:0]const u8{
    .{ "TF_KV_PAGES", "off" },
    .{ "TF_GLM_PROMPT_PAIR", "0" },
    .{ "TF_GLM_MULTI_FILL", "0" }, // a pass over two prompts has one stream's second keys
    .{ "TF_GLM_SHARED", "0" }, // nor has a round's pass over several streams
};

/// Every rank's open: a window a stream, and prompts one at a time.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    for (defaults) |d| _ = env.setenv(d[0], d[1], 0);
    const shared = std.mem.span(std.c.getenv("TF_GLM_SHARED") orelse "0");
    if (!std.mem.eql(u8, shared, "0")) return error.LoopSetting; // nothing later refuses it before a round fails
    return native.open(gpa, io, ctx, dir, kernels, o);
}
