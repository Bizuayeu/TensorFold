//! Valid-value rows for ERNIE 5.5's switches, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_ERNIE55_BATCH_FFN", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_BATCH_FFN", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_CONFIDENCE", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_CONFIDENCE", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_L2PF", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_L2PF", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_PDL", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_PDL", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_HEAD_HALVES", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_HEAD_HALVES", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_DRAFT_HALVES", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_DRAFT_HALVES", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_SNAP_TAIL", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_SNAP_TAIL", .raw = "1", .n = 1 },
        .{ .name = "TF_ERNIE55_MEMORY", .raw = "memory/s1.mem", .n = 0 },
        .{ .name = "TF_ERNIE55_MEMORY_DUMP", .raw = "memory", .n = 0 },
        .{ .name = "TF_ERNIE55_MEMORY_ALPHA", .raw = "0.5", .n = 4602678819172646912 },
        .{ .name = "TF_ERNIE55_MEMORY_MERGE", .raw = "add", .n = 0 },
        .{ .name = "TF_ERNIE55_MEMORY_MERGE", .raw = "share", .n = 1 },
        .{ .name = "TF_ERNIE55_MEMORY_LAYERS", .raw = "7,14", .n = 3 },
        .{ .name = "TF_ERNIE55_MEMORY_LAYERS", .raw = "42", .n = 32 },
        .{ .name = "TF_ERNIE55_MEMORY_OFFSET", .raw = "0", .n = 0 },
        .{ .name = "TF_ERNIE55_MEMORY_OFFSET", .raw = "420", .n = 420 },
    };
}
