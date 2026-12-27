#!/usr/bin/env python3
"""Exact fastest solver for the 4x4 sliding 15-puzzle.

Method: A* search with an admissible heuristic that is the maximum of
three additive (disjoint) pattern-database sums.  Each partition splits
the 15 tiles into three groups of five; for a group, a precomputed table
gives, for every placement of its five tiles plus the blank, the fewest
moves of those five tiles needed to bring them home (moves of other
tiles cost 0 in that group's count, so the three group counts of a
partition add up to a lower bound on the solution length).  The nine
groups of the three partitions are board-symmetry images of just three
stored groups, so only three tables ship in tables.txt.

A stored table holds, per abstract state, half of the excess of the
group count over the group's Manhattan distance (the excess is always
even), indexed by Hilbert codes of the blank and tile cells, packed
two values to a byte, deflated with lzma and written as base64 text.
The heuristic of a board is
therefore  MD + 2 * max(partition sums of table values),  which never
overshoots the true optimum, so the first time A* reaches the goal the
number of moves is proven minimal.

Reads /input/<id>.in and writes /output/<id>.out when run by the
grader; with two arguments it reads/writes those paths instead, and
with no arguments and no /input it uses stdin/stdout.
"""
import heapq
import lzma
import os
import sys
from base64 import b64decode

# Hilbert code of each cell (row-major cells 0..15).
HC = (0, 1, 14, 15, 3, 2, 13, 12, 4, 7, 8, 11, 5, 6, 9, 10)

# Nine group evaluations, three per partition.  Each entry is
# (stored table index, tiles in stored-group order, inverse symmetry
# mapping a board cell to the stored group's frame).
EVALS = (
    (0, (1, 2, 3, 5, 6), (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)),
    (1, (4, 7, 8, 11, 12), (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)),
    (0, (13, 14, 15, 9, 10), (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3)),
    (0, (1, 5, 9, 2, 6), (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)),
    (0, (4, 8, 12, 3, 7), (12, 8, 4, 0, 13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3)),
    (1, (13, 10, 14, 11, 15), (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)),
    (1, (1, 6, 5, 10, 9), (3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)),
    (0, (4, 3, 2, 8, 7), (3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)),
    (2, (11, 12, 13, 14, 15), (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)),
)

ADJ = []
for _p in range(16):
    _r, _c = _p // 4, _p % 4
    _a = []
    if _r > 0:
        _a.append(_p - 4)
    if _r < 3:
        _a.append(_p + 4)
    if _c > 0:
        _a.append(_p - 1)
    if _c < 3:
        _a.append(_p + 1)
    ADJ.append(tuple(_a))
ADJ = tuple(ADJ)

GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))
TABLE_SIZE = 16 ** 6 // 2  # two 4-bit values per byte


def _load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        text = b"".join(fh.read().split())
    raw = lzma.decompress(b64decode(text))
    return [raw[i * TABLE_SIZE:(i + 1) * TABLE_SIZE] for i in range(3)]


TABLES = _load_tables()
ET = [TABLES[ti] for ti, _, _ in EVALS]          # table per evaluation
BC = []                                          # packed blank offset per eval/cell
SH = []                                          # nibble shift per eval/cell
TILE_EVALS = [[] for _ in range(16)]             # tile -> [(eval, delta table)]
for _ei, (_ti, _corr, _inv) in enumerate(EVALS):
    _code = [HC[_inv[cell]] for cell in range(16)]
    BC.append([c >> 1 for c in _code])
    SH.append([(c & 1) << 2 for c in _code])
    for _i, _t in enumerate(_corr):
        _shift = 4 * (_i + 1) - 1  # packed index: half the unpacked index
        _dt = [0] * 256
        for _np in range(16):
            _base = _np * 16
            _from = _code[_np]
            for _blank in range(16):
                _dt[_base + _blank] = (_code[_blank] - _from) << _shift
        TILE_EVALS[_t].append((_ei, _dt))
TILE_EVALS = [tuple(x) for x in TILE_EVALS]

# Manhattan-distance change when tile t slides from cell np into blank.
SIGN = []
for _t in range(16):
    _md = [0] * 16
    if _t:
        for _p in range(16):
            _md[_p] = abs(_p // 4 - (_t - 1) // 4) + abs(_p % 4 - (_t - 1) % 4)
    SIGN.append(tuple(_md[blank] - _md[np] for np in range(16) for blank in range(16)))
MD_TILE = []
for _t in range(16):
    MD_TILE.append(tuple(
        abs(p // 4 - (_t - 1) // 4) + abs(p % 4 - (_t - 1) % 4) if _t else 0
        for p in range(16)))


def solve(board):
    """Fewest slides solving one board (list of 16 ints, 0 = blank)."""
    pos = [0] * 16
    state = 0
    md = 0
    for p, t in enumerate(board):
        pos[t] = p
        state |= t << (4 * p)
        md += MD_TILE[t][p]
    bases = [0] * 9
    for ei, (_ti, corr, inv) in enumerate(EVALS):
        v = 0
        for i, t in enumerate(corr):
            v |= HC[inv[pos[t]]] << (4 * (i + 1) - 1)
        bases[ei] = v
    T0, T1, T2, T3, T4, T5, T6, T7, T8 = ET
    B0, B1, B2, B3, B4, B5, B6, B7, B8 = BC
    H0, H1, H2, H3, H4, H5, H6, H7, H8 = SH
    blank = pos[0]
    s0 = ((T0[bases[0] + B0[blank]] >> H0[blank]) & 15) + ((T1[bases[1] + B1[blank]] >> H1[blank]) & 15) + ((T2[bases[2] + B2[blank]] >> H2[blank]) & 15)
    s1 = ((T3[bases[3] + B3[blank]] >> H3[blank]) & 15) + ((T4[bases[4] + B4[blank]] >> H4[blank]) & 15) + ((T5[bases[5] + B5[blank]] >> H5[blank]) & 15)
    s2 = ((T6[bases[6] + B6[blank]] >> H6[blank]) & 15) + ((T7[bases[7] + B7[blank]] >> H7[blank]) & 15) + ((T8[bases[8] + B8[blank]] >> H8[blank]) & 15)
    h = md + 2 * max(s0, s1, s2)
    heap = [(h, 0, state, blank, md, bases)]
    best = {state: 0}
    best_get = best.get
    ADJ_local = ADJ
    TILE_EVALS_local = TILE_EVALS
    SIGN_local = SIGN
    push = heapq.heappush
    pop = heapq.heappop
    while heap:
        _f, neg_g, state, blank, md, bases = pop(heap)
        g = -neg_g
        if best_get(state, 999) < g:
            continue
        if state == GOAL:
            return g
        ng = g + 1
        bshift = blank * 4
        for np in ADJ_local[blank]:
            nshift = np * 4
            t = (state >> nshift) & 15
            ns = state + (t << bshift) - (t << nshift)
            if best_get(ns, 999) <= ng:
                continue
            nb = bases.copy()
            key = (np << 4) | blank
            for ei, dt in TILE_EVALS_local[t]:
                nb[ei] += dt[key]
            s0 = ((T0[nb[0] + B0[np]] >> H0[np]) & 15) + ((T1[nb[1] + B1[np]] >> H1[np]) & 15) + ((T2[nb[2] + B2[np]] >> H2[np]) & 15)
            s1 = ((T3[nb[3] + B3[np]] >> H3[np]) & 15) + ((T4[nb[4] + B4[np]] >> H4[np]) & 15) + ((T5[nb[5] + B5[np]] >> H5[np]) & 15)
            s2 = ((T6[nb[6] + B6[np]] >> H6[np]) & 15) + ((T7[nb[7] + B7[np]] >> H7[np]) & 15) + ((T8[nb[8] + B8[np]] >> H8[np]) & 15)
            nmd = md + SIGN_local[t][key]
            nh = nmd + 2 * max(s0, s1, s2)
            best[ns] = ng
            push(heap, (ng + nh, -ng, ns, np, nmd, nb))
    raise ValueError("unsolvable board")


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "rb") as fh:
            data = fh.read()
        out_path = argv[2]
    elif os.path.isdir("/input"):
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
        if not names:
            return 0
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
        out_path = None
    nums = list(map(int, data.split()))
    answers = [str(solve(nums[i:i + 16])) for i in range(0, len(nums) - 15, 16)]
    text = "\n".join(answers)
    if text:
        text += "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
