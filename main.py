#!/usr/bin/env python3
"""Exact solver for the sliding 15-puzzle: minimum number of tile slides.

Version 3: A* search guided by additive (disjoint) pattern databases
over four tile partitions.

The 15 tiles are split into disjoint 5-tile groups.  For each group a
precomputed table (tables.txt, built offline by gen_tables.py) gives,
for every placement of the group's tiles and the blank, the fewest
slides of that group's tiles that bring them home (slides of other
tiles cost 0).  Every real move slides a tile from exactly one group
of a partition, so the group values of a partition add up to a lower
bound on the true distance; the heuristic is the maximum over four
partitions.  It never overestimates, and A* only stops when the goal
is popped, so every answer is proven optimal.

Only three group shapes are stored -- A = (1,2,3,5,6),
B = (4,7,8,11,12), C = (11,12,13,14,15).  Every group used is a
board-symmetry (D4) image of A, B or C, looked up in the same table
through the inverse symmetry.  The four partitions (tile sets) are:

  {1,2,3,5,6}   {4,7,8,11,12}   {9,10,13,14,15}
  {1,2,5,6,9}   {10,11,13,14,15} {3,4,7,8,12}
  {2,3,4,7,8}   {1,5,6,9,10}    {11,12,13,14,15}
  {5,9,10,13,14} {1,2,3,6,7}    {4,8,11,12,15}

Table entries are half the excess over the group's Manhattan
distance (the excess is always even), capped at 3 -- capping only
lowers the heuristic, so it stays admissible -- indexed by base-16
digits (blank first, then the five tile positions, cells in
Hilbert-curve order), four entries per byte, the three tables
lzma-compressed together and base64-encoded as text.  The heuristic
is Manhattan distance + 2 * max(partition excess sums).  Indices and
Manhattan distance are updated incrementally per move with
precomputed delta tables.

I/O: grader reads /input/<id>.in and writes /output/<id>.out.
argv[1]/argv[2] override the paths for local testing; otherwise
stdin/stdout.  Input is boards back to back, each 4 lines of 4
integers (0 = blank); output is one minimum-move count per board.
"""
import base64
import heapq
import lzma
import os
import sys

# Neighbour cells of each cell (row-major 0..15).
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

# MD[tile][cell]: Manhattan distance of tile (1..15) at cell from home.
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _hr, _hc = divmod(_t - 1, 4)
    for _c in range(16):
        _r, _col = divmod(_c, 4)
        MD[_t][_c] = abs(_r - _hr) + abs(_col - _hc)

GOAL = 0
for _c in range(15):
    GOAL |= (_c + 1) << (4 * _c)

# Hilbert-curve order of cells; must match gen_tables.py.
PERM = [0, 1, 14, 15, 3, 2, 13, 12, 4, 7, 8, 11, 5, 6, 9, 10]

SHAPES = [(1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (11, 12, 13, 14, 15)]


def _sym(swap, flip_r, flip_c):
    """Board symmetry as a cell map: optionally transpose, then
    optionally flip rows / columns."""
    out = []
    for cell in range(16):
        r, c = divmod(cell, 4)
        if swap:
            r, c = c, r
        if flip_r:
            r = 3 - r
        if flip_c:
            c = 3 - c
        out.append(r * 4 + c)
    return out


# (shape index, symmetry mapping shape-frame cells to board cells),
# partition by partition, three groups each.  Stored-table pattern:
# A B A / A B A / A B C / A B C.
_GROUPS = [
    (0, _sym(False, False, False)), (1, _sym(False, False, False)),
    (0, _sym(False, True, False)),
    (0, _sym(True, False, False)), (1, _sym(True, False, False)),
    (0, _sym(True, False, True)),
    (0, _sym(False, False, True)), (1, _sym(False, False, True)),
    (2, _sym(False, False, False)),
    (0, _sym(True, True, False)), (1, _sym(True, True, False)),
    (2, _sym(True, False, False)),
]

# Per group: digit[cell] = index digit for a tile/blank at that cell,
# and {tile: stride} for the group's tiles.
_GROUP_DIGIT = []
_GROUP_STRIDE = []
for _shape_idx, _sig in _GROUPS:
    _inv = [0] * 16
    for _cell in range(16):
        _inv[_sig[_cell]] = _cell
    _GROUP_DIGIT.append([PERM[_inv[c]] for c in range(16)])
    _GROUP_STRIDE.append({(_sig[t - 1] + 1): 16 ** (1 + i)
                          for i, t in enumerate(SHAPES[_shape_idx])})

# DELTA[tile][blank*16 + from_cell]: when `tile` slides from from_cell
# into the blank at blank, the twelve table indices change by the
# first twelve entries and the Manhattan distance by the thirteenth.
DELTA = [[None] * 256 for _ in range(16)]
for _t in range(1, 16):
    for _b in range(16):
        for _q in NEIGH[_b]:
            _ds = [(_GROUP_DIGIT[k][_q] - _GROUP_DIGIT[k][_b])
                   * (1 - _GROUP_STRIDE[k].get(_t, 0)) for k in range(12)]
            _ds.append(MD[_t][_b] - MD[_t][_q])
            DELTA[_t][_b * 16 + _q] = tuple(_ds)

_TABLES = None
# 2-bit unpacking translations: entry j of each packed byte.
_UNPACK = [bytes((i >> (2 * j)) & 3 for i in range(256)) for j in range(4)]
_PACKED_SIZE = (16 ** 6) // 4


def load_tables():
    """Unpack tables.txt once: three byte tables of 16**6 entries."""
    global _TABLES
    if _TABLES is not None:
        return _TABLES
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tables.txt")
    with open(path, "rb") as fh:
        text = b"".join(fh.read().split())
    packed = lzma.decompress(base64.b64decode(text))
    tables = []
    for i in range(3):
        chunk = packed[i * _PACKED_SIZE:(i + 1) * _PACKED_SIZE]
        table = bytearray(_PACKED_SIZE * 4)
        table[0::4] = chunk.translate(_UNPACK[0])
        table[1::4] = chunk.translate(_UNPACK[1])
        table[2::4] = chunk.translate(_UNPACK[2])
        table[3::4] = chunk.translate(_UNPACK[3])
        tables.append(table)
    _TABLES = tables
    return tables


def solve(board_cells):
    """A* exact search; returns the proven minimum number of moves."""
    t_a, t_b, t_c = load_tables()
    board = 0
    pos = [0] * 16
    md = 0
    for cell, t in enumerate(board_cells):
        board |= t << (4 * cell)
        pos[t] = cell
        if t:
            md += MD[t][cell]
    if board == GOAL:
        return 0
    blank = pos[0]
    idx = []
    for digit, strides in zip(_GROUP_DIGIT, _GROUP_STRIDE):
        value = digit[blank]
        for tile, stride in strides.items():
            value += stride * digit[pos[tile]]
        idx.append(value)
    i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11 = idx
    excess = t_a[i0] + t_b[i1] + t_a[i2]
    e2 = t_a[i3] + t_b[i4] + t_a[i5]
    if e2 > excess:
        excess = e2
    e2 = t_a[i6] + t_b[i7] + t_c[i8]
    if e2 > excess:
        excess = e2
    e2 = t_a[i9] + t_b[i10] + t_c[i11]
    if e2 > excess:
        excess = e2
    # Heap key packs (f, -g): deeper nodes first among equal f.
    # Entry: (key, board, blank, prev_blank, md, i0..i11).
    heap = [(((md + 2 * excess) << 8) + 255, board, blank, -1, md,
             i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11)]
    best_g = {board: 0}
    push = heapq.heappush
    pop = heapq.heappop
    while heap:
        key, cur, b, prev, cur_md, i0, i1, i2, i3, i4, i5, \
            i6, i7, i8, i9, i10, i11 = pop(heap)
        g = 255 - (key & 255)
        if g != best_g.get(cur):
            continue
        if cur == GOAL:
            return g
        ng = g + 1
        for q in NEIGH[b]:
            if q == prev:
                continue
            tile = (cur >> (4 * q)) & 15
            child = cur ^ (tile << (4 * q)) ^ (tile << (4 * b))
            if ng >= best_g.get(child, 99):
                continue
            best_g[child] = ng
            d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, dm = \
                DELTA[tile][b * 16 + q]
            j0 = i0 + d0
            j1 = i1 + d1
            j2 = i2 + d2
            j3 = i3 + d3
            j4 = i4 + d4
            j5 = i5 + d5
            j6 = i6 + d6
            j7 = i7 + d7
            j8 = i8 + d8
            j9 = i9 + d9
            j10 = i10 + d10
            j11 = i11 + d11
            nmd = cur_md + dm
            excess = t_a[j0] + t_b[j1] + t_a[j2]
            e2 = t_a[j3] + t_b[j4] + t_a[j5]
            if e2 > excess:
                excess = e2
            e2 = t_a[j6] + t_b[j7] + t_c[j8]
            if e2 > excess:
                excess = e2
            e2 = t_a[j9] + t_b[j10] + t_c[j11]
            if e2 > excess:
                excess = e2
            push(heap, (((ng + nmd + 2 * excess) << 8) + (255 - ng),
                        child, q, b, nmd,
                        j0, j1, j2, j3, j4, j5, j6, j7, j8, j9, j10, j11))
    raise ValueError("unsolvable board")


def parse(text):
    nums = [int(x) for x in text.split()]
    return [nums[i:i + 16] for i in range(0, len(nums) - 15, 16)]


def run(text):
    return "\n".join(str(solve(b)) for b in parse(text)) + "\n"


def main(argv):
    if len(argv) > 2:
        with open(argv[1]) as fh:
            out = run(fh.read())
        with open(argv[2], "w") as fh:
            fh.write(out)
    elif len(argv) > 1:
        with open(argv[1]) as fh:
            sys.stdout.write(run(fh.read()))
    elif os.path.isdir("/input") and any(
            name.endswith(".in") for name in os.listdir("/input")):
        for name in sorted(os.listdir("/input")):
            if name.endswith(".in"):
                with open(os.path.join("/input", name)) as fh:
                    out = run(fh.read())
                os.makedirs("/output", exist_ok=True)
                with open(os.path.join("/output", name[:-3] + ".out"),
                          "w") as fh:
                    fh.write(out)
    else:
        sys.stdout.write(run(sys.stdin.read()))


if __name__ == "__main__":
    main(sys.argv)
