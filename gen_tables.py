"""Rebuild tables.txt: the three additive pattern-database tables.

For each group of five tiles, a 0-1 BFS over the abstract state
(positions of the five group tiles plus the blank) computes the fewest
group-tile moves that bring the group home with the blank ending home.
Sliding the blank past a non-group tile costs 0; sliding a group tile
costs 1.  The shipped table is minimised over the blank's starting
cell and indexed directly by the five tile positions (four bits each),
so a lookup is one shift, one mask and one index.  Tables are stored
zlib-compressed and base64-encoded, one per line, as plain text.

This script is provenance only; the entry itself just reads tables.txt.
Running it takes a few minutes in pure Python.
"""

import base64
import os
import zlib
from collections import deque

GROUPS = ((7, 2, 3, 4, 8), (6, 1, 5, 9, 13), (11, 12, 10, 14, 15))
NEI = []
for _b in range(16):
    _r, _c = divmod(_b, 4)
    NEI.append(tuple(
        (_r + dr) * 4 + (_c + dc)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= _r + dr < 4 and 0 <= _c + dc < 4
    ))


def build(group):
    goals = [t - 1 for t in group]
    dist = bytearray(b"\xff") * (1 << 24)
    base = 0
    for i, cell in enumerate(goals):
        base |= cell << (4 * i)
    start = base | (15 << 20)  # group home, blank home
    dist[start] = 0
    dq = deque([start])
    while dq:
        s = dq.popleft()
        d = dist[s]
        blank = s >> 20
        pos = [(s >> (4 * i)) & 15 for i in range(5)]
        for q in NEI[blank]:
            if q in pos:
                ti = pos.index(q)
                ns = (s & ~(15 << (4 * ti)) & ~(15 << 20)) | (blank << (4 * ti)) | (q << 20)
                nd = d + 1
                if nd < dist[ns]:
                    dist[ns] = nd
                    dq.append(ns)
            else:
                ns = (s & ~(15 << 20)) | (q << 20)
                if d < dist[ns]:
                    dist[ns] = d
                    dq.appendleft(ns)
    # Minimise over the blank's starting cell; unreachable (overlapping)
    # placements are never queried and are stored as 0.
    table = bytearray(1 << 20)
    for idx in range(1 << 20):
        best = 255
        for b in range(16):
            v = dist[idx | (b << 20)]
            if v < best:
                best = v
        table[idx] = 0 if best == 255 else best
    return bytes(table)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    lines = []
    for group in GROUPS:
        table = build(group)
        lines.append(base64.b64encode(zlib.compress(table, 9)).decode())
        print(group, "max", max(table), "encoded", len(lines[-1]))
    with open(os.path.join(here, "tables.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
