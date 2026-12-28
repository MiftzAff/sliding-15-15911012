# Sliding 15-Puzzle Blitz: Fastest Solver

[![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/MiftzAff/sliding-15-15911012/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/MiftzAff/sliding-15-15911012/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Exact solver for the 4x4 sliding puzzle: for each board in the input
file it writes the fewest possible moves, proven optimal by its own
search, as fast as it can.

## Method

- **Additive pattern databases.** The fifteen tiles are split into three
  groups of five — `[7, 2, 3, 4, 8]`, `[6, 1, 5, 9, 13]`,
  `[11, 12, 10, 14, 15]` — a partition chosen by hill climbing on the
  average heuristic value over practice and random boards. Each group's
  table (`tables.txt`, zlib-compressed base64 text) holds, for every
  placement of its five tiles, the fewest moves of those tiles that
  bring them home with the blank also ending home, minimised over the
  blank's starting cell. Sliding the blank past a non-group tile is
  free in the abstract problem, so the three values sum to an
  admissible heuristic.
- **Two readings.** The same tables are read through the board's
  transpose (tiles relabelled by transposing their home cells), giving
  the additive heuristic of the transposed partition for free. The
  search heuristic is the larger of the two readings.
- **Bucket A\*.** States are packed into integers (four bits per cell,
  four bits per tile position in each reading); a child's heuristic is
  updated from the single group its moved tile belongs to in each
  reading; a best-known-g dict prevents re-expansion. The first goal
  board popped from the lowest f bucket is optimal.

`gen_tables.py` rebuilds `tables.txt` from scratch (0-1 BFS per group);
the entry itself only reads the tables, once per run.

## Run

`main.py` reads the single `.in` file in `$MAKEFUN_INPUT_DIR` (default
`/input`) — boards of four lines of four numbers, back to back — and
writes one answer per line to the matching `.out` file in
`$MAKEFUN_OUTPUT_DIR` (default `/output`). Python 3 standard library
only, no network.
