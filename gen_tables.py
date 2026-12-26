#!/usr/bin/env python3
"""Regenerate tables.txt: additive pattern-database tables for main.py.

Three 5-tile group shapes are stored:

  shape A tiles (1, 2, 3, 5, 6)
  shape B tiles (4, 7, 8, 11, 12)
  shape C tiles (11, 12, 13, 14, 15)

Every group used by main.py is a board-symmetry (D4) image of one of
these shapes, so three tables serve all four partitions.

For a group, the abstract state is the positions of its 5 tiles plus
the blank.  Sliding a group tile costs 1; sliding any other tile
costs 0, so the blank moves for free inside its connected component
of non-group cells.  The table value is therefore computed by plain
BFS over canonical states (tile positions + blank component), from
the goal states (group tiles home, blank anywhere).  This is the
exact minimum number of group-tile slides needed to bring the group
home, which is what makes the summed heuristic admissible.

Storage: each entry is half the excess of the table value over the
group's Manhattan distance (the excess is always even: every group
slide flips the parity of the group's Manhattan sum), capped at 3
(capping only lowers the heuristic, so it stays admissible, and it
lets each entry fit in 2 bits).  Entries are indexed by base-16
digits -- blank first (fastest), then the five tile positions in
group order, each cell mapped through PERM -- four entries per byte,
the three tables concatenated, lzma-compressed together and
base64-encoded into tables.txt.

Pure Python, standard library only.  Deterministic: rerunning this
script reproduces tables.txt byte for byte.
"""
import base64
import lzma
import os
from collections import deque

SHAPES = [(1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (11, 12, 13, 14, 15)]

# Cell permutation applied to every index digit: Hilbert-curve order
# of the 4x4 board, so neighbouring cells get neighbouring codes and
# the table compresses well.  Must match main.py.
PERM = [0, 1, 14, 15, 3, 2, 13, 12, 4, 7, 8, 11, 5, 6, 9, 10]

NEIGH = []
for _c in range(16):
    _r, _col = divmod(_c, 4)
    _ns = []
    if _r > 0:
        _ns.append(_c - 4)
    if _r < 3:
        _ns.append(_c + 4)
    if _col > 0:
        _ns.append(_c - 1)
    if _col < 3:
        _ns.append(_c + 1)
    NEIGH.append(tuple(_ns))


def blank_component(blank, occupied):
    """Bitmask of free cells reachable by the blank without sliding
    a group tile (zero-cost region)."""
    free = 0xFFFF & ~occupied
    mask = 1 << blank
    while True:
        grown = (mask | ((mask & 0x7777) << 1) | ((mask & 0xEEEE) >> 1)
                 | (mask << 4) | (mask >> 4)) & free
        if grown == mask:
            return mask
        mask = grown


def build_distances(group):
    """BFS over canonical abstract states.

    Returns dict mapping (poscode << 16 | blank_component) -> exact
    minimum number of group-tile slides to bring the group home.
    poscode packs the five tile positions as base-16 digits.
    """
    homes = tuple(t - 1 for t in group)
    occupied = sum(1 << p for p in homes)
    poscode = sum(p << (4 * i) for i, p in enumerate(homes))
    dist = {}
    queue = deque()
    seen_components = set()
    for blank in range(16):
        if occupied >> blank & 1:
            continue
        comp = blank_component(blank, occupied)
        if comp in seen_components:
            continue
        seen_components.add(comp)
        dist[(poscode << 16) | comp] = 0
        queue.append((homes, comp, occupied, poscode, 0))
    strides = [1 << (4 * i) for i in range(5)]
    while queue:
        pos, comp, occ, pc, d = queue.popleft()
        nd = d + 1
        for i, x in enumerate(pos):
            for y in NEIGH[x]:
                if not (comp >> y) & 1:
                    continue
                # Slide group tile i from x into the blank region at y;
                # the blank ends at x.
                npos = list(pos)
                npos[i] = y
                npos = tuple(npos)
                nocc = occ - (1 << x) + (1 << y)
                ncomp = blank_component(x, nocc)
                npc = pc + (y - x) * strides[i]
                key = (npc << 16) | ncomp
                if key not in dist:
                    dist[key] = nd
                    queue.append((npos, ncomp, nocc, npc, nd))
    return dist


def pack_table(group, dist):
    """Capped half-excess entries in a 16**6 byte array, 2-bit packed."""
    md = [[abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4)
           for c in range(16)] for t in group]
    table = bytearray(1 << 24)
    for key, d in dist.items():
        pc = key >> 16
        comp = key & 0xFFFF
        pos = [(pc >> (4 * i)) & 15 for i in range(5)]
        excess = d - sum(md[i][pos[i]] for i in range(5))
        assert excess >= 0 and excess % 2 == 0
        half = min(excess // 2, 3)
        base = 0
        for i in range(5):
            base |= PERM[pos[i]] << (4 + 4 * i)
        m = comp
        while m:
            lsb = m & -m
            blank = lsb.bit_length() - 1
            m ^= lsb
            table[base | PERM[blank]] = half
    # 2-bit pack: entry 4k+j in bits 2j of byte k.
    parts = [bytes(table[j::4]) for j in range(4)]
    return bytes(a | (b << 2) | (c << 4) | (d << 6)
                 for a, b, c, d in zip(*parts))


def main():
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "tables.txt")
    packed_tables = []
    for group in SHAPES:
        dist = build_distances(group)
        packed = pack_table(group, dist)
        packed_tables.append(packed)
        print(group, "states", len(dist), "packed", len(packed))
    blob = lzma.compress(b"".join(packed_tables),
                         preset=9 | lzma.PRESET_EXTREME)
    text = base64.b64encode(blob).decode("ascii")
    print("joint lzma", len(blob), "base64", len(text))
    with open(out_path, "w") as fh:
        for i in range(0, len(text), 120):
            fh.write(text[i:i + 120] + "\n")
    print("wrote", out_path, os.path.getsize(out_path), "bytes")


if __name__ == "__main__":
    main()
