#!/usr/bin/env python3
import argparse
import re
import sys
from itertools import cycle

def build_mapping(max_input: int, strand: int, top: int, bottom: int) -> dict[int, int]:
    """
    Build a map from 1..max_input to new output indices, such that:
      - You include 'strand' inputs, mapping them to consecutive output indices.
      - Then skip 'top' outputs, then include 'strand' inputs,
      - Then skip 'bottom' outputs, alternating thereafter.
    """
    mapping = {}
    out_idx = 1
    skip_cycle = cycle([top, bottom])
    inp = 1

    while inp <= max_input:
        # include one strand of inputs
        for _ in range(strand):
            if inp > max_input:
                break
            mapping[inp] = out_idx
            inp += 1
            out_idx += 1

        # skip the next block in the output numbering
        skip = next(skip_cycle)
        out_idx += skip

    return mapping

def remap_file(input_path: str, output_path: str,
               strand: int, top: int, bottom: int):
    # First, scan input to find the maximum integer we'll need
    max_input = 0
    int_re = re.compile(r'\d+')
    with open(input_path, 'r') as f:
        for line in f:
            for m in int_re.finditer(line):
                val = int(m.group(0))
                if val > max_input:
                    max_input = val

    mapping = build_mapping(max_input, strand, top, bottom)

    # Regex to find numbers with separators on both sides
    sep = r',:\-='
    num_with_seps = re.compile(rf'(?<=[{sep}])(\d+)(?=[{sep}])')

    with open(input_path, 'r') as fin, open(output_path, 'w') as fout:
        preamble_done = False
        marker = 'CustomModel='

        for line in fin:
            if not preamble_done:
                idx = line.find(marker)
                if idx == -1:
                    # Still in preamble
                    fout.write(line)
                else:
                    # Write through the marker
                    end = idx + len(marker)
                    fout.write(line[:end])
                    # Process the rest of this line as body
                    suffix = line[end:]
                    new_suffix = num_with_seps.sub(
                        lambda m: str(mapping[int(m.group(1))]), suffix
                    )
                    fout.write(new_suffix)
                    preamble_done = True
            else:
                # Body: replace any number with separators on both sides
                new_line = num_with_seps.sub(
                    lambda m: str(mapping[int(m.group(1))]), line
                )
                fout.write(new_line)

def test_build_mapping():
    """
    Confirm that for strand=3, top=2, bottom=5, and max_input=9 we get:
      1→1, 2→2, 3→3,
      4→6, 5→7, 6→8,
      7→14,8→15,9→16
    """
    strand, top, bottom = 3, 2, 5
    mapping = build_mapping(9, strand, top, bottom)
    expected = {
        1: 1, 2: 2, 3: 3,
        4: 6, 5: 7, 6: 8,
        7: 14, 8: 15, 9: 16
    }
    assert mapping == expected, f"Got {mapping}, expected {expected}"
    print("✔ test_build_mapping passed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Remap integers in a file with alternating include/skip blocks."
    )
    parser.add_argument('--test', action='store_true',
                        help="Run the build_mapping self-test and exit")
    parser.add_argument('input_file', nargs='?',
                        help="Path to input file")
    parser.add_argument('output_file', nargs='?',
                        help="Path to write output")
    parser.add_argument('--strand', type=int,
                        help="Number of consecutive inputs to include")
    parser.add_argument('--top', type=int,
                        help="Number of output indices to skip after 1st, 3rd, … blocks")
    parser.add_argument('--bottom', type=int,
                        help="Number of output indices to skip after 2nd, 4th, … blocks")

    args = parser.parse_args()

    if args.test:
        test_build_mapping()
        sys.exit(0)

    # Ensure all parameters are provided
    if not all([args.input_file, args.output_file,
                args.strand is not None, args.top is not None, args.bottom is not None]):
        parser.error("Must specify input_file, output_file, --strand, --top, and --bottom (or use --test)")

    remap_file(args.input_file, args.output_file,
               args.strand, args.top, args.bottom)
