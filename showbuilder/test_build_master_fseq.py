#!/usr/bin/env python3
"""Self-test: make fake per-tree sequences, build a master, read it back and
check every tree's channels against the plan.  Run: python3 test_build_master_fseq.py"""

import json
import os
import struct
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_master_fseq as bm  # noqa: E402


def value(file_id, frame, chan):
    return (file_id * 37 + frame * 3 + chan) % 251


def make_fseq(path, file_id, ranges, frames, step_ms, compression, per_block=7):
    """ranges: list of (start0, count); writes v2 with those sparse ranges
    (or full channel space if ranges has one range starting at 0)."""
    sparse = not (len(ranges) == 1 and ranges[0][0] == 0)
    frame_size = sum(n for _, n in ranges)

    def frame(f):
        out = bytearray()
        for s, n in ranges:
            out += bytes(value(file_id, f, s + i) for i in range(n))
        return out

    starts = list(range(0, frames, per_block)) if compression else []
    hdr_len = 32 + len(starts) * 8 + (len(ranges) * 6 if sparse else 0)
    off = (hdr_len + 3) & ~3
    h = bytearray(off)
    h[0:4] = b"PSEQ"
    struct.pack_into("<H", h, 4, off)
    h[6], h[7] = 0, 2
    struct.pack_into("<H", h, 8, hdr_len)
    struct.pack_into("<I", h, 10, frame_size)
    struct.pack_into("<I", h, 14, frames)
    h[18] = step_ms
    h[20] = compression
    h[21] = len(starts)
    h[22] = len(ranges) if sparse else 0
    p = 32 + len(starts) * 8
    if sparse:
        for s, n in ranges:
            h[p:p + 6] = struct.pack("<I", s)[:3] + struct.pack("<I", n)[:3]
            p += 6
    with open(path, "wb") as f:
        f.write(h)
        if not compression:
            for i in range(frames):
                f.write(frame(i))
            return
        table = []
        for b, s in enumerate(starts):
            raw = b"".join(frame(i) for i in range(s, min(frames, s + per_block)))
            if compression == bm.COMPRESSION_ZSTD:
                # streamed like xLights: no content size in the frame header
                cobj = bm.zstandard.ZstdCompressor(write_content_size=False).compressobj()
                comp = cobj.compress(raw) + cobj.flush()
            else:
                comp = zlib.compress(raw)
            f.write(comp)
            table.append((s, len(comp)))
        f.seek(32)
        for s, n in table:
            f.write(struct.pack("<II", s, n))


def main():
    # Shorten everything so the test is quick: 1 s segments, 10 s show.
    bm.SEGMENT_MIN_S, bm.SEGMENT_MAX_S = 1.0, 1.5
    step = 50
    tmp = tempfile.mkdtemp()
    ld, sd = os.path.join(tmp, "large"), os.path.join(tmp, "small")
    os.makedirs(ld)
    os.makedirs(sd)
    files = {}
    fid = 0
    first = bm.COMPRESSION_ZSTD if bm.zstandard else bm.COMPRESSION_ZLIB
    kinds = [first, bm.COMPRESSION_ZLIB, bm.COMPRESSION_NONE]
    for i in range(4):
        fid += 1
        p = os.path.join(ld, "L%d.fseq" % i)
        # large: some full-range files, some sparse covering only the model (2736 ch)
        ranges = [(0, 13000)] if i % 2 == 0 else [(9999, 2736)]
        make_fseq(p, fid, ranges, 40 + i * 5, step, kinds[i % 3])
        files[os.path.basename(p)] = (fid, ranges)
    for i in range(5):
        fid += 1
        p = os.path.join(sd, "S%d.fseq" % i)
        ranges = [(0, 15500)] if i % 2 == 0 else [(12999, 1872), (20000, 10)]
        make_fseq(p, fid, ranges, 35 + i * 4, step, kinds[i % 3])
        files[os.path.basename(p)] = (fid, ranges)

    for srx1, comp in ((1, "zstd" if bm.zstandard else "zlib"), (2, "zlib"), (4, "none")):
        out = os.path.join(tmp, "master_%d_%s.fseq" % (srx1, comp))
        rc = bm.main(["--srx1", str(srx1), "--minutes", str(10 / 60.0), "--large-dir", ld,
                      "--small-dir", sd, "-o", out, "--seed", "7", "--compression", comp, "--quiet"])
        assert rc == 0
        plan = json.load(open(os.path.splitext(out)[0] + ".plan.json"))
        m = bm.FseqFile(out)
        assert m.num_frames == 200 and m.step_ms == step, (m.num_frames, m.step_ms)
        assert len(m.ranges) == 4 * srx1
        cur = bm.FrameCursor(m)
        checked = 0
        for t in plan["trees"]:
            src0 = bm.SOURCE_START[t["kind"]] - 1
            dst = [r for r in m.ranges if r[0] == t["start_channel"] - 1][0]
            assert dst[1] == t["channels"]
            covered = 0
            for seg in t["segments"]:
                fid, ranges = files[seg["sequence"]]
                o0 = round(seg["start_s"] * 1000 / step)
                n = round(seg["length_s"] * 1000 / step)
                s0 = round(seg["source_offset_s"] * 1000 / step)
                for k in range(n):
                    fr = cur.frame(o0 + k)
                    for c in range(0, t["channels"], 7):
                        a = src0 + c
                        inside = any(s <= a < s + cnt for s, cnt in ranges)
                        want = value(fid, s0 + k, a) if inside else 0
                        got = fr[dst[2] + c]
                        assert got == want, (t["name"], seg, k, c, got, want)
                        checked += 1
                covered += n
            assert covered == 200, (t["name"], covered)
        cur.close()
        print("OK srx1=%d %s: %d channel samples checked" % (srx1, comp, checked))
    print("all tests passed")


if __name__ == "__main__":
    main()
