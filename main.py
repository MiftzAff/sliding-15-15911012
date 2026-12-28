"""Exact fastest solver for the 4x4 sliding puzzle (15-puzzle).

Method
------
Additive (disjoint) pattern databases: the fifteen tiles are split into
three groups of five,

    [7, 2, 3, 4, 8]   [6, 1, 5, 9, 13]   [11, 12, 10, 14, 15]

(a partition chosen by hill climbing on the average heuristic value).
For each group a table holds, for every placement of its five tiles, the
fewest moves of those tiles that bring them home with the blank also
ending home, minimised over the blank's starting cell.  In that abstract
problem the blank slides through non-group tiles for free and a move is
counted only when a group tile slides, so the three table values sum to
an admissible heuristic: every real move slides a tile of exactly one
group.

The same three tables are read a second way through the board's
transpose (the one symmetry that keeps the blank's home cell fixed):
tiles are relabelled by transposing their home cells and positions are
transposed, which is the additive heuristic of the transposed partition.
The search heuristic is the larger of the two readings.

Search is bucket A* (Dial's algorithm) over the integer f = g + h.
States are packed into integers (four bits per cell, four bits per tile
position in each reading), the heuristic of a child is updated from the
single group the moved tile belongs to in each reading, and a dict of
best-known g per board prevents re-expansion.  The first goal board
popped from the lowest bucket has the fewest possible moves, because
the heuristic never overestimates: the answer is proven optimal by the
search itself.

Tables ship in tables.txt as zlib-compressed, base64-encoded text and
are unpacked once per run.  gen_tables.py rebuilds them from scratch.
"""

import os
import sys

GROUPS = ((7, 2, 3, 4, 8), (6, 1, 5, 9, 13), (11, 12, 10, 14, 15))
ORDER = tuple(t for g in GROUPS for t in g)
POSIN = {t: i for i, t in enumerate(ORDER)}
SIG = tuple((i % 4) * 4 + i // 4 for i in range(16))          # transpose of a cell
RELAB = (0,) + tuple(SIG[t - 1] + 1 for t in range(1, 16))    # tile relabelled by transpose
EXTR = (4, 24, 44)                                            # group offsets in a packed position word

GRP = [0] * 16
for _gi, _g in enumerate(GROUPS):
    for _t in _g:
        GRP[_t] = _gi
# Per tile: (group, shift, extract) for each of the two readings.
TILE = [None] + [
    (
        GRP[t], 4 * (POSIN[t] + 1), EXTR[GRP[t]],
        GRP[RELAB[t]], 4 * (POSIN[RELAB[t]] + 1), EXTR[GRP[RELAB[t]]],
    )
    for t in range(1, 16)
]
# Per blank cell: (neighbour cell, board-word coefficient, position delta, transposed delta).
MOVES = []
for _blank in range(16):
    _r, _c = divmod(_blank, 4)
    _ms = []
    for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _rr, _cc = _r + _dr, _c + _dc
        if 0 <= _rr < 4 and 0 <= _cc < 4:
            _q = _rr * 4 + _cc
            _ms.append((_q, (1 << (4 * _blank)) - (1 << (4 * _q)), _blank - _q, SIG[_blank] - SIG[_q]))
    MOVES.append(tuple(_ms))
MOVES = tuple(MOVES)

TAB = None


def load_tables():
    global TAB
    if TAB is not None:
        return TAB
    import base64
    import zlib

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as fh:
        lines = fh.read().split()
    TAB = tuple(zlib.decompress(base64.b64decode(line)) for line in lines)
    return TAB


def solve(board, tab):
    """Fewest moves for one board (list of 16 tiles, 0 = blank)."""
    pos = [0] * 16
    cp = 0
    for cell, t in enumerate(board):
        pos[t] = cell
        cp |= t << (4 * cell)
    blank = pos[0]
    pp0 = 0
    pp1 = 0
    for t in range(1, 16):
        info = TILE[t]
        pp0 |= pos[t] << info[1]
        pp1 |= SIG[pos[t]] << info[4]
    gv = [tab[i][(pp0 >> EXTR[i]) & 0xFFFFF] for i in range(3)]
    gv += [tab[i][(pp1 >> EXTR[i]) & 0xFFFFF] for i in range(3)]
    s0 = gv[0] + gv[1] + gv[2]
    s1 = gv[3] + gv[4] + gv[5]
    h = s0 if s0 > s1 else s1
    if h == 0:
        return 0
    buckets = [[] for _ in range(128)]
    buckets[h].append((cp, blank, -1, pp0, pp1, s0, s1))
    seen = {cp: 0}
    seen_get = seen.get
    moves = MOVES
    tile = TILE
    tab0, tab1, tab2 = tab
    tabs = (tab0, tab1, tab2)
    cur = h
    while cur < 128:
        lst = buckets[cur]
        if not lst:
            cur += 1
            continue
        cp, blank, prev, pp0, pp1, s0, s1 = lst.pop()
        h = s0 if s0 > s1 else s1
        g = cur - h
        if seen_get(cp, 999) < g:
            continue
        if s0 == 0:
            return g
        ng = g + 1
        for q, coef, db, ds in moves[blank]:
            if q == prev:
                continue
            t = (cp >> (4 * q)) & 15
            ncp = cp + t * coef
            sg = seen_get(ncp)
            if sg is not None and sg <= ng:
                continue
            gr0, sh0, ex0, gr1, sh1, ex1 = tile[t]
            npp0 = pp0 + (db << sh0)
            nv0 = tabs[gr0][(npp0 >> ex0) & 0xFFFFF]
            ov0 = tabs[gr0][(pp0 >> ex0) & 0xFFFFF]
            ns0 = s0 + nv0 - ov0
            npp1 = pp1 + (ds << sh1)
            nv1 = tabs[gr1][(npp1 >> ex1) & 0xFFFFF]
            ov1 = tabs[gr1][(pp1 >> ex1) & 0xFFFFF]
            ns1 = s1 + nv1 - ov1
            nh = ns0 if ns0 > ns1 else ns1
            seen[ncp] = ng
            f = ng + nh
            buckets[f].append((ncp, q, blank, npp0, npp1, ns0, ns1))
            if f < cur:
                cur = f
    raise AssertionError("unsolvable board")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in sorted(os.listdir(in_dir)):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    boards = [nums[i:i + 16] for i in range(0, len(nums) - 15, 16)]
    tab = load_tables()
    answers = [str(solve(board, tab)) for board in boards]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
