#!/usr/bin/env python3
"""
Generate FPP channel-output configs for the mini pixel tree setup.

Physical setup
--------------
Each controller differential connector drives one Falcon SRx1 smart receiver.
Each SRx1 has three trees, one per receiver port:
    port 1: LARGE  tree, 24 strands x 38 pixels
    port 2: MEDIUM tree, 20 strands x 26 pixels
    port 3: SMALL  tree, 16 strands x 18 pixels
    port 4: unused

Every tree is vertical strands of seed pixels wired zigzag:
    strand 1 goes up, strand 2 comes down, strand 3 goes up, ...
with TOP_NULLS between an up strand and the next down strand, BOTTOM_NULLS
between a down strand and the next up strand, and LEAD_NULLS before the
first strand.

In xLights each strand is modeled bottom-to-top with no nulls, so the
sequence data for a tree is simply strand 1 (bottom..top), strand 2
(bottom..top), ...  FPP undoes the zigzag: every strand is one virtual
string, down strands are "reverse", and the nulls are nullNodes/endNulls.

Channel layout (1-based, as shown in xLights / the FPP UI)
--------------------------------------------------------
    SRx1 n (0-based) starts at FIRST_CHANNEL + n * SRX1_STRIDE
    trees within an SRx1 are packed: LARGE (3000), MEDIUM (2500), SMALL (2500)
    => SRx1 #1: 10000 large, 13000 medium, 15500 small
       SRx1 #2: 30000 large, 33000 medium, 35500 small, ...

FPP's JSON stores virtual-string startChannel 0-based, so channel 10000 is
written as 9999.

Usage
-----
    gen_tree_channels.py k64 [num_srx1]     (default 4)
    gen_tree_channels.py k8  [num_srx1]     (default 1, max 3)

Writes, next to this script:
    <board>-tree-channels-backup.json   FPP backup format (restore via
                                        Content Setup > File Manager / Backup,
                                        "Channel Outputs")
    <board>-co-pixelStrings.json  (k8)  raw file for /home/fpp/media/config
    <board>-co-bbbStrings.json    (k64)
"""

import copy
import json
import os
import sys

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

# Tree geometry. pixels = active pixels per strand (as modeled in xLights).
# channels = channels reserved for the tree in the SRx1's block.
TREE_TYPES = {
    "large":  dict(strands=24, pixels=38, top_nulls=2, bottom_nulls=6,
                   lead_nulls=2, channels=3000),
    # the former "small" tree, cut from 24 to 20 strands
    "medium": dict(strands=20, pixels=26, top_nulls=2, bottom_nulls=4,
                   lead_nulls=3, channels=2500),
    # TODO: nulls are a guess (copied from medium); set them once the
    # small tree is built.
    "small":  dict(strands=16, pixels=18, top_nulls=2, bottom_nulls=4,
                   lead_nulls=3, channels=2500),
}

# Trees on each SRx1, in receiver-port order (and channel order).
SRX1_TREES = ["large", "medium", "small"]
TREE_LETTER = {"large": "L", "medium": "M", "small": "S"}

FIRST_CHANNEL = 10000      # 1-based channel of SRx1 #1's first tree
SRX1_STRIDE = 20000        # channel spacing between SRx1s

CHANNELS_PER_PIXEL = 3
COLOR_ORDER = "RGB"
BRIGHTNESS = 10            # seed pixels; matches the current K8 tree config
GAMMA = "1.0"

# FPP differentialType for ports driving an SRx1.
#   0 = standard, 1-3 = Smart v1 (x1..x3), 4-9 = Smart v2 (x1..x6),
#   10-15 = Falcon v5 (x1..x6), 16+ = Falcon v4 send-only (x1..)
# The SRx1s are v4 boards, but with one receiver per port (no chaining)
# "Standard" has lower overhead and works on both the K8 and the K64.
K64_DIFF_TYPE = 0
K8_DIFF_TYPE = 0

SMART_RECEIVER_KEYS = ["virtualStringsB", "virtualStringsC", "virtualStringsD",
                       "virtualStringsE", "virtualStringsF"]

HERE = os.path.dirname(os.path.abspath(__file__))

BOARDS = {
    "k64": dict(
        template=os.path.join(HERE, "k64_channelOutputs-orig.json"),
        section="bbb_strings",
        raw_name="co-bbbStrings.json",
        # 0-based port where each SRx1's receiver ports start
        # (differential connector k = ports 4k..4k+3)
        srx1_ports=[0, 4, 8, 12],
        diff_type=K64_DIFF_TYPE,
        default_srx1=4,
        native_test_strings=[],
    ),
    "k8": dict(
        template=os.path.join(HERE, "fpp-k8pi-original-tree-channels.json"),
        section="pixel_strings",
        raw_name="co-pixelStrings.json",
        # differential connectors are ports 9-12, 13-16, 17-20 (0-based 8,12,16)
        srx1_ports=[8, 12, 16],
        diff_type=K8_DIFF_TYPE,
        default_srx1=1,
        # Native (local) pixel ports for testing, as plain strings:
        # (0-based port, 1-based start channel, pixel count).
        # Ports 4-8 are packed after port 3; ports 7-8 overlap the start of
        # SRx1 #1's large tree (10000), which is harmless for test strings.
        native_test_strings=[
            (0, 1, 999), (1, 3000, 999), (2, 6000, 999),
            (3, 9000, 100), (4, 9300, 100), (5, 9600, 100),
            (6, 9900, 100), (7, 10200, 100),
        ],
    ),
}

# ---------------------------------------------------------------------------


def vstring(description, start0, pixels, reverse=0, null_nodes=0, end_nulls=0):
    return {
        "description": description,
        "startChannel": start0,
        "pixelCount": pixels,
        "groupCount": 1,
        "reverse": reverse,
        "colorOrder": COLOR_ORDER,
        "nullNodes": null_nodes,
        "endNulls": end_nulls,
        "zigZag": 0,
        "brightness": BRIGHTNESS,
        "gamma": GAMMA,
    }


def empty_vstring():
    return vstring("", 0, 0)


def tree_vstrings(name, kind, first_channel):
    """Virtual strings for one zigzag tree whose first channel (1-based) is
    first_channel."""
    t = TREE_TYPES[kind]
    used = t["strands"] * t["pixels"] * CHANNELS_PER_PIXEL
    assert used <= t["channels"], f"{kind} tree needs {used} > {t['channels']} channels"
    out = []
    for s in range(t["strands"]):
        start0 = first_channel - 1 + s * t["pixels"] * CHANNELS_PER_PIXEL
        if s % 2 == 0:  # up strand: nulls below it, top nulls after it
            lead = t["lead_nulls"] if s == 0 else t["bottom_nulls"]
            # no trailing nulls if the tree ends on an up strand
            top = t["top_nulls"] if s < t["strands"] - 1 else 0
            out.append(vstring(f"{name} s{s + 1:02d} up", start0, t["pixels"],
                               reverse=0, null_nodes=lead, end_nulls=top))
        else:           # down strand
            out.append(vstring(f"{name} s{s + 1:02d} dn", start0, t["pixels"],
                               reverse=1))
    return out


def srx1_layout(n):
    """[(name, kind, first_channel)] for SRx1 n (0-based)."""
    ch = FIRST_CHANNEL + n * SRX1_STRIDE
    trees = []
    for kind in SRX1_TREES:
        name = f"R{n + 1}{TREE_LETTER[kind]}"
        trees.append((name, kind, ch))
        ch += TREE_TYPES[kind]["channels"]
    end = ch - 1
    if FIRST_CHANNEL + (n + 1) * SRX1_STRIDE <= end:
        raise SystemExit(f"SRx1 #{n + 1} ends at {end}, overlaps the next SRx1; "
                         f"increase SRX1_STRIDE")
    return trees


def build(board, num_srx1):
    cfg = BOARDS[board]
    if not 1 <= num_srx1 <= len(cfg["srx1_ports"]):
        raise SystemExit(f"{board}: num_srx1 must be 1..{len(cfg['srx1_ports'])}")

    with open(cfg["template"]) as f:
        backup = json.load(f)
    section = backup["channelOutputs"][cfg["section"]][0]
    strings = section["channelOutputs"][0]
    ports = strings["outputs"]

    # Start from blank ports, keeping per-port keys like protocol/expansionType.
    for p in ports:
        p["virtualStrings"] = [empty_vstring()]
        for k in SMART_RECEIVER_KEYS:
            p.pop(k, None)
        if "differentialType" in p:
            p["differentialType"] = 0

    by_num = {p["portNumber"]: p for p in ports}
    summary = []

    for n in range(num_srx1):
        base = cfg["srx1_ports"][n]
        for i, (name, kind, ch) in enumerate(srx1_layout(n)):
            p = by_num[base + i]
            p["virtualStrings"] = tree_vstrings(name, kind, ch)
            p["differentialType"] = cfg["diff_type"]
            if cfg["diff_type"]:
                for k in SMART_RECEIVER_KEYS:
                    p[k] = []
            summary.append(f"  port {base + i + 1:2d}  SRx1 #{n + 1} {name:6s} "
                           f"{kind:6s}  ch {ch}-{ch + TREE_TYPES[kind]['channels'] - 1}")

    for port0, ch, pixels in cfg["native_test_strings"]:
        by_num[port0]["virtualStrings"] = [vstring(f"test {port0 + 1}", ch - 1, pixels)]
        summary.append(f"  port {port0 + 1:2d}  native test {pixels:4d} px  "
                       f"ch {ch}-{ch + pixels * CHANNELS_PER_PIXEL - 1}")

    backup["backup_comment"] = f"Generated by gen_tree_channels.py {board} {num_srx1}"
    return backup, section, summary


def main(argv):
    if len(argv) < 2 or argv[1] not in BOARDS:
        raise SystemExit(__doc__)
    board = argv[1]
    num = int(argv[2]) if len(argv) > 2 else BOARDS[board]["default_srx1"]
    backup, section, summary = build(board, num)

    out_backup = os.path.join(HERE, f"{board}-tree-channels-backup.json")
    out_raw = os.path.join(HERE, f"{board}-{BOARDS[board]['raw_name']}")
    with open(out_backup, "w") as f:
        json.dump(backup, f, indent=2)
    with open(out_raw, "w") as f:
        json.dump(section, f, indent=2)
    print(f"{board}, {num} SRx1:")
    print("\n".join(summary))
    print(f"wrote {out_backup}\nwrote {out_raw}")


if __name__ == "__main__":
    main(sys.argv)
