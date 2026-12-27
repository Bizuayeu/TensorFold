//! ERNIE 5.5's TF_ERNIE55_* registry rows, split from environment.zig's stock table to keep it under the 600-line cap.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_ERNIE55_BATCH_FFN", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1, 0 disables shared DSpark verification at two ranks)" },
    .{ .name = "TF_ERNIE55_CONFIDENCE", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1; 0 skips the DSpark draft's confidence head and leaves greedy verify rows to the depth rule's own rates, with the same tokens)" },
    .{ .name = "TF_ERNIE55_L2PF", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1 on sm_121, 0 elsewhere; 1 prefetches a rank's next weights during short calls with a peer)" },
    .{ .name = "TF_ERNIE55_PDL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 launches ERNIE 5.5's decode qmmf linears plain, not dependent)" },
    .{ .name = "TF_ERNIE55_HEAD_HALVES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs ERNIE 5.5's greedy verify windows at two ranks through the whole head on both, with the same tokens)" },
    .{ .name = "TF_ERNIE55_DRAFT_HALVES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs a DSpark block's head and Markov picks whole on rank 0 at two ranks, not on each rank's half of the vocabulary, with the same drafts)" },
    .{ .name = "TF_ERNIE55_SNAP_TAIL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 keeps a raw prompt's state one token before its end, for a later prompt extending it)" },
    .{ .name = "TF_ERNIE55_MEMORY", .scope = .cuda, .kind = .path, .forms = "a path without control characters to a memory file TF_ERNIE55_MEMORY_DUMP wrote for this folder (unset: no memory)" },
    .{ .name = "TF_ERNIE55_MEMORY_ALPHA", .scope = .cuda, .kind = .real, .forms = "a finite weight of at least 0 (default 1): add scales the added output, share multiplies memory row weights (0 skips the memory read in share)" },
    .{ .name = "TF_ERNIE55_MEMORY_MERGE", .scope = .cuda, .kind = .word, .words = &.{ "add", "share" }, .blank_default = false, .forms = "add or share (default add)" },
    .{ .name = "TF_ERNIE55_MEMORY_LAYERS", .scope = .cuda, .kind = .word_set, .words = &.{ "7", "14", "21", "28", "35", "42" }, .split = ",", .trim = " \t", .forms = "comma-separated DSA layers of the release that run the memory's branch, from 7, 14, 21, 28, 35 and 42 (default: every DSA layer)" },
    .{ .name = "TF_ERNIE55_MEMORY_OFFSET", .scope = .cuda, .kind = .u32, .forms = "a whole number of positions the branch's q stands after its row's (default: the memory's rows; 0: the row's own)" },
    .{ .name = "TF_ERNIE55_MEMORY_DUMP", .scope = .cuda, .kind = .path, .forms = "a path without control characters to an existing folder each kept state of at most 2048 positions writes its DSA rows to (unset: none)" },
};
