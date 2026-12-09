#!/usr/bin/env python3
"""
Build one master FPP .fseq in which every mini tree plays its own random
series of segments cut from a pool of per-tree sequences.

FPP can only play one sequence at a time on a controller, so to get trees that
are *not* synchronized we pre-render the whole show: for each tree we pick a
random sequence from the matching pool (large or small), play a random
SEGMENT_MIN_S..SEGMENT_MAX_S seconds of it, then pick another, until the show
length is filled.  Each segment's channels are moved from where the source
sequence was rendered (SOURCE_START) to that tree's channels on its SRx1, and
all trees are merged into one sparse v2 fseq.

Usage:
    build_master_fseq.py [--srx1 N] [--minutes M] [--seed S] [-o master.fseq]
                         [--large-dir DIR] [--small-dir DIR]

Reading xLights output needs the zstandard module (pip3 install zstandard).
Without it, only uncompressed / zlib input works and the output is zlib.
"""

import argparse
import glob
import heapq
import io
import json
import math
import os
import random
import struct
import sys
import time
import zlib

try:
    import zstandard
except ImportError:  # pragma: no cover - depends on the machine
    zstandard = None

# --------------------------------------------------------------------------
# Configuration.  Channel numbers are 1-based, as shown in xLights and the
# FPP UI (FPP's JSON stores startChannel 0-based, i.e. one less).
# --------------------------------------------------------------------------

FIRST_SRX1_START = 10000          # first channel of SRx1 #1
SRX1_STRIDE = 20000               # SRx1 #2 starts at 30000, #3 at 50000, ...
TREES_PER_SRX1 = ["large", "small", "small", "small"]   # order on the SRx1
TREE_CHANNELS = {"large": 3000, "small": 2500}           # channels reserved per tree

# Where the individual tree sequences were rendered in xLights.
SOURCE_START = {"large": 10000, "small": 13000}

DEFAULT_LARGE_DIR = "sequences/large"
DEFAULT_SMALL_DIR = "sequences/small"
DEFAULT_OUTPUT = "master.fseq"
DEFAULT_MINUTES = 15.0
DEFAULT_SRX1_COUNT = 1

SEGMENT_MIN_S = 60.0
SEGMENT_MAX_S = 90.0
# False: every segment starts at the beginning of its source sequence.
# True: start at a random point that still leaves room for the segment.
RANDOM_SEGMENT_OFFSET = False
# Don't reuse a sequence on the same tree until this many others have played
# (capped by pool size).
RECENT_HISTORY = 5

ZSTD_LEVEL = 10
ZLIB_LEVEL = 6
FIRST_BLOCK_FRAMES = 10           # small first block so FPP starts quickly
MAX_BLOCKS = 255                  # fits every v2 reader

COMPRESSION_NONE, COMPRESSION_ZSTD, COMPRESSION_ZLIB = 0, 1, 2


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

class Tree:
    def __init__(self, name, kind, start):
        self.name = name
        self.kind = kind
        self.start = start                    # 1-based first channel
        self.channels = TREE_CHANNELS[kind]

    @property
    def start0(self):
        return self.start - 1


def build_layout(srx1_count):
    trees = []
    for s in range(srx1_count):
        chan = FIRST_SRX1_START + s * SRX1_STRIDE
        smalls = 0
        for kind in TREES_PER_SRX1:
            if kind == "large":
                name = "srx1-%d-large" % (s + 1)
            else:
                smalls += 1
                name = "srx1-%d-small%d" % (s + 1, smalls)
            trees.append(Tree(name, kind, chan))
            chan += TREE_CHANNELS[kind]
        if chan - (FIRST_SRX1_START + s * SRX1_STRIDE) > SRX1_STRIDE:
            sys.exit("Trees on one SRx1 need more than SRX1_STRIDE channels")
    return trees


# --------------------------------------------------------------------------
# FSEQ reading
# --------------------------------------------------------------------------

def _u24(b, o):
    return b[o] | (b[o + 1] << 8) | (b[o + 2] << 16)


class FseqFile:
    """Header and block index of a v1 or v2 fseq.  Frame data is read lazily."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(32)
            if len(head) < 28 or head[:4] not in (b"PSEQ", b"FSEQ"):
                raise ValueError("%s: not an fseq file" % path)
            self.data_offset = struct.unpack_from("<H", head, 4)[0]
            self.minor, self.major = head[6], head[7]
            self.frame_size = struct.unpack_from("<I", head, 10)[0]
            self.num_frames = struct.unpack_from("<I", head, 14)[0]
            self.step_ms = head[18]
            f.seek(0)
            header = f.read(self.data_offset)
            f.seek(0, os.SEEK_END)
            file_size = f.tell()

        self.compression = COMPRESSION_NONE
        self.blocks = []   # (first_frame, file_offset, length)
        # (absolute 0-based channel, count, offset within a frame)
        self.ranges = [(0, self.frame_size, 0)]

        if self.major == 1:
            return
        if self.major != 2:
            raise ValueError("%s: unsupported fseq version %d.%d" % (path, self.major, self.minor))

        self.compression = header[20] & 0x0F
        if self.compression not in (COMPRESSION_NONE, COMPRESSION_ZSTD, COMPRESSION_ZLIB):
            raise ValueError("%s: unknown compression type %d" % (path, self.compression))
        if self.compression == COMPRESSION_ZSTD and zstandard is None:
            raise SystemExit("%s is zstd compressed; install it with: pip3 install zstandard" % path)
        num_blocks = ((header[20] & 0xF0) << 4) | header[21]
        num_ranges = header[22]
        pos = 32
        offset = self.data_offset
        for _ in range(num_blocks):
            first, length = struct.unpack_from("<II", header, pos)
            pos += 8
            if length:
                self.blocks.append((first, offset, length))
                offset += length
        if num_ranges:
            self.ranges = []
            in_frame = 0
            for _ in range(num_ranges):
                start, count = _u24(header, pos), _u24(header, pos + 3)
                pos += 6
                self.ranges.append((start, count, in_frame))
                in_frame += count
        if self.compression != COMPRESSION_NONE and not self.blocks:
            # Corrupt or odd file; treat all channel data as one block.
            self.blocks.append((0, self.data_offset, file_size - self.data_offset))

    @property
    def duration_s(self):
        return self.num_frames * self.step_ms / 1000.0

    def copy_plan(self, src_start0, count):
        """Slices (frame_offset, dest_offset, length) that pull channels
        src_start0..src_start0+count-1 out of a frame of this file."""
        plan = []
        lo, hi = src_start0, src_start0 + count
        for start, n, in_frame in self.ranges:
            a, b = max(lo, start), min(hi, start + n)
            if a < b:
                plan.append((in_frame + a - start, a - lo, b - a))
        return plan


class FrameCursor:
    """Reads frames from one FseqFile, caching the current compressed block."""

    def __init__(self, fseq):
        self.fseq = fseq
        self.fh = open(fseq.path, "rb")
        self.block_idx = None
        self.block_first = 0
        self.block_data = b""

    def close(self):
        self.fh.close()

    def frame(self, n):
        fs = self.fseq
        size = fs.frame_size
        if fs.compression == COMPRESSION_NONE:
            self.fh.seek(fs.data_offset + n * size)
            return self.fh.read(size)
        idx = self._block_for(n)
        if idx != self.block_idx:
            first, off, length = fs.blocks[idx]
            self.fh.seek(off)
            raw = self.fh.read(length)
            if fs.compression == COMPRESSION_ZSTD:
                reader = zstandard.ZstdDecompressor().stream_reader(
                    io.BytesIO(raw), read_across_frames=True)
                self.block_data = reader.read()
            else:
                self.block_data = zlib.decompress(raw)
            self.block_idx, self.block_first = idx, first
        o = (n - self.block_first) * size
        return self.block_data[o:o + size]

    def _block_for(self, n):
        blocks = self.fseq.blocks
        if self.block_idx is not None:
            # Usual case: same block or the next one.
            for idx in (self.block_idx, self.block_idx + 1):
                if idx < len(blocks) and blocks[idx][0] <= n and (
                        idx + 1 == len(blocks) or blocks[idx + 1][0] > n):
                    return idx
        lo, hi = 0, len(blocks) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if blocks[mid][0] <= n:
                lo = mid
            else:
                hi = mid - 1
        return lo


# --------------------------------------------------------------------------
# Show planning
# --------------------------------------------------------------------------

class Segment:
    def __init__(self, tree, seq, src_frame, out_frame, frames):
        self.tree, self.seq = tree, seq
        self.src_frame, self.out_frame, self.frames = src_frame, out_frame, frames


def plan_show(trees, pools, total_frames, step_ms, rng):
    """Pick segments for every tree.  Trees are filled in time order so we can
    avoid the same source sequence playing on two trees at the same moment."""
    min_f = max(1, int(round(SEGMENT_MIN_S * 1000 / step_ms)))
    max_f = max(min_f, int(round(SEGMENT_MAX_S * 1000 / step_ms)))
    playing = {}                            # seq path -> frame its last use ends
    recent = {t.name: [] for t in trees}
    plan = {t.name: [] for t in trees}
    heap = [(0, i) for i in range(len(trees))]
    while heap:
        now, i = heapq.heappop(heap)
        if now >= total_frames:
            continue
        tree = trees[i]
        pool = pools[tree.kind]
        hist = recent[tree.name][-min(RECENT_HISTORY, len(pool) - 1):] if len(pool) > 1 else []
        busy = {p for p, end in playing.items() if end > now}
        choices = ([s for s in pool if s.path not in busy and s.path not in hist]
                   or [s for s in pool if s.path not in hist]
                   or pool)
        seq = rng.choice(choices)
        want = rng.randint(min_f, max_f)
        frames = min(want, seq.num_frames, total_frames - now)
        src = 0
        if RANDOM_SEGMENT_OFFSET and seq.num_frames > frames:
            src = rng.randint(0, seq.num_frames - frames)
        plan[tree.name].append(Segment(tree, seq, src, now, frames))
        recent[tree.name].append(seq.path)
        playing[seq.path] = max(playing.get(seq.path, 0), now + frames)
        heapq.heappush(heap, (now + frames, i))
    return plan


# --------------------------------------------------------------------------
# FSEQ writing
# --------------------------------------------------------------------------

def _p24(v):
    return struct.pack("<I", v)[:3]


def write_fseq(path, trees, plan, total_frames, step_ms, compression, progress=True):
    ranges = [(t.start0, t.channels) for t in trees]
    frame_size = sum(n for _, n in ranges)
    dest = {}
    o = 0
    for t in trees:
        dest[t.name] = o
        o += t.channels

    if compression == COMPRESSION_NONE:
        block_starts = []
    else:
        rest = max(0, total_frames - FIRST_BLOCK_FRAMES)
        per_block = max(FIRST_BLOCK_FRAMES, math.ceil(rest / (MAX_BLOCKS - 1))) if rest else 1
        block_starts = [0] + list(range(min(FIRST_BLOCK_FRAMES, total_frames), total_frames, per_block))
        block_starts = sorted(set(b for b in block_starts if b < total_frames))
    nblocks = len(block_starts)

    vheaders = b""
    for code, text in (("sp", "build_master_fseq.py"),):
        data = text.encode() + b"\0"
        vheaders += struct.pack("<H", len(data) + 4) + code.encode() + data
    header_len = 32 + nblocks * 8 + len(ranges) * 6
    data_offset = (header_len + len(vheaders) + 3) & ~3

    header = bytearray(data_offset)
    header[0:4] = b"PSEQ"
    struct.pack_into("<H", header, 4, data_offset)
    header[6], header[7] = 2, 2
    struct.pack_into("<H", header, 8, header_len)
    struct.pack_into("<I", header, 10, frame_size)
    struct.pack_into("<I", header, 14, total_frames)
    header[18] = step_ms
    header[20] = ((nblocks >> 4) & 0xF0) | compression
    header[21] = nblocks & 0xFF
    header[22] = len(ranges)
    struct.pack_into("<Q", header, 24, int(time.time() * 1000000))
    pos = 32 + nblocks * 8
    for start, n in ranges:
        header[pos:pos + 6] = _p24(start) + _p24(n)
        pos += 6
    header[pos:pos + len(vheaders)] = vheaders

    # Per tree: iterator over its segments, with a cursor on the current file.
    state = {}
    for t in trees:
        segs = plan[t.name]
        state[t.name] = {"segs": segs, "i": -1, "end": 0, "cursor": None, "copies": None}

    cursors = {}

    def frame_bytes(f):
        buf = bytearray(frame_size)
        for t in trees:
            st = state[t.name]
            while f >= st["end"]:
                st["i"] += 1
                seg = st["segs"][st["i"]]
                st["seg"], st["end"] = seg, seg.out_frame + seg.frames
                key = (t.name, seg.seq.path)
                if key not in cursors:
                    cursors[key] = FrameCursor(seg.seq)
                st["cursor"] = cursors[key]
                st["copies"] = seg.seq.copy_plan(SOURCE_START[t.kind] - 1, t.channels)
            seg = st["seg"]
            src = st["cursor"].frame(seg.src_frame + f - seg.out_frame)
            base = dest[t.name]
            for so, do, n in st["copies"]:
                buf[base + do:base + do + n] = src[so:so + n]
        return buf

    table = []
    with open(path, "wb") as out:
        out.write(header)
        if compression == COMPRESSION_NONE:
            for f in range(total_frames):
                out.write(frame_bytes(f))
                if progress and f % 500 == 0:
                    _progress(f, total_frames)
        else:
            bounds = block_starts + [total_frames]
            cctx = zstandard.ZstdCompressor(level=ZSTD_LEVEL) if compression == COMPRESSION_ZSTD else None
            for b in range(nblocks):
                raw = bytearray()
                for f in range(bounds[b], bounds[b + 1]):
                    raw += frame_bytes(f)
                comp = cctx.compress(bytes(raw)) if cctx else zlib.compress(bytes(raw), ZLIB_LEVEL)
                out.write(comp)
                table.append((bounds[b], len(comp)))
                if progress:
                    _progress(bounds[b + 1], total_frames)
            out.seek(32)
            for first, length in table:
                out.write(struct.pack("<II", first, length))
    for c in cursors.values():
        c.close()
    if progress:
        sys.stderr.write("\n")
    return frame_size


def _progress(done, total):
    sys.stderr.write("\r  rendering %5.1f%%" % (100.0 * done / max(1, total)))
    sys.stderr.flush()


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def load_pool(directory, kind):
    paths = sorted(glob.glob(os.path.join(directory, "*.fseq")))
    if not paths:
        sys.exit("No .fseq files in %s (the %s tree sequences)" % (directory, kind))
    pool = []
    src0 = SOURCE_START[kind] - 1
    for p in paths:
        fs = FseqFile(p)
        covered = sum(n for _, _, n in fs.copy_plan(src0, TREE_CHANNELS[kind]))
        if covered == 0:
            sys.exit("%s has no channels in %d-%d; was it rendered with the %s tree at channel %d?"
                     % (p, SOURCE_START[kind], SOURCE_START[kind] + TREE_CHANNELS[kind] - 1,
                        kind, SOURCE_START[kind]))
        pool.append(fs)
    return pool


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--srx1", type=int, default=DEFAULT_SRX1_COUNT,
                    help="number of SRx1 receivers (4 trees each), default %(default)s")
    ap.add_argument("--minutes", type=float, default=DEFAULT_MINUTES,
                    help="show length in minutes, default %(default)s")
    ap.add_argument("--large-dir", default=DEFAULT_LARGE_DIR,
                    help="folder of large tree .fseq files, default %(default)s")
    ap.add_argument("--small-dir", default=DEFAULT_SMALL_DIR,
                    help="folder of small tree .fseq files, default %(default)s")
    ap.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="default %(default)s")
    ap.add_argument("--seed", type=int, help="random seed, to rebuild the same show")
    ap.add_argument("--compression", choices=["zstd", "zlib", "none"],
                    default="zstd" if zstandard else "zlib")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    ap.add_argument("--quiet", action="store_true", help="don't print the plan or progress")
    args = ap.parse_args(argv)

    if args.compression == "zstd" and zstandard is None:
        sys.exit("zstd output needs: pip3 install zstandard  (or use --compression zlib)")
    compression = {"zstd": COMPRESSION_ZSTD, "zlib": COMPRESSION_ZLIB, "none": COMPRESSION_NONE}[args.compression]

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(seed)

    pools = {"large": load_pool(args.large_dir, "large"),
             "small": load_pool(args.small_dir, "small")}
    steps = {fs.step_ms for pool in pools.values() for fs in pool}
    if len(steps) != 1:
        detail = ", ".join("%s=%dms" % (os.path.basename(fs.path), fs.step_ms)
                           for pool in pools.values() for fs in pool)
        sys.exit("All tree sequences must use the same frame time: " + detail)
    step_ms = steps.pop()
    total_frames = int(round(args.minutes * 60 * 1000 / step_ms))

    trees = build_layout(args.srx1)
    plan = plan_show(trees, pools, total_frames, step_ms, rng)

    say = (lambda *a: None) if args.quiet else print
    say("Seed %d, %d trees, %d large + %d small sequences, %d ms frames, %d frames (%.1f min)"
          % (seed, len(trees), len(pools["large"]), len(pools["small"]), step_ms,
             total_frames, total_frames * step_ms / 60000.0))
    for t in trees:
        segs = plan[t.name]
        say("  %-16s ch %5d-%5d  %d segments: %s" % (
            t.name, t.start, t.start + t.channels - 1, len(segs),
            ", ".join("%s(%ds)" % (os.path.splitext(os.path.basename(s.seq.path))[0],
                                   round(s.frames * step_ms / 1000)) for s in segs)))
    if args.dry_run:
        return 0

    write_fseq(args.output, trees, plan, total_frames, step_ms, compression, not args.quiet)

    log = {
        "seed": seed, "step_ms": step_ms, "frames": total_frames, "srx1": args.srx1,
        "trees": [{
            "name": t.name, "kind": t.kind, "start_channel": t.start, "channels": t.channels,
            "segments": [{"sequence": os.path.basename(s.seq.path),
                          "start_s": s.out_frame * step_ms / 1000.0,
                          "length_s": s.frames * step_ms / 1000.0,
                          "source_offset_s": s.src_frame * step_ms / 1000.0}
                         for s in plan[t.name]]} for t in trees]}
    with open(os.path.splitext(args.output)[0] + ".plan.json", "w") as f:
        json.dump(log, f, indent=1)
    say("Wrote %s (%.1f MB) and its .plan.json" % (args.output, os.path.getsize(args.output) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
