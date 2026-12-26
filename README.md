# Sliding 15-Puzzle Blitz — Fastest Solver

[![make.fun bounty](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/MiftzAff/sliding-15-15911012/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/MiftzAff/sliding-15-15911012/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Exact solver for the 4×4 sliding 15-puzzle: for each board in the input
file it writes the proven minimum number of tile slides.

## Method

- **Exact A\* search** over board states (64-bit nibble board, closed-set
  with best-g, deeper-node tie-breaking). The search only ends when the
  goal is popped, so every answer is proven optimal — no guessing, no
  early stopping.
- **Admissible heuristic: additive (disjoint) pattern databases.**
  The 15 tiles are split into disjoint 5-tile groups. For each group a
  precomputed table (`tables.txt`, generated offline by `gen_tables.py`)
  gives, for every placement of the group's tiles and the blank, the
  fewest slides of that group's tiles needed to bring them home
  (slides of other tiles cost 0). Because every real move slides a tile
  from exactly one group, the group values of a partition add up to a
  lower bound on the true distance. The heuristic is the maximum over
  four partitions; only three group shapes are stored, and every group
  used is a board-symmetry image of one of them, looked up through the
  inverse symmetry.
- Tables store half the excess over the group's Manhattan distance
  (the excess is always even), capped at 3 (capping only lowers the
  bound, so it stays admissible), indexed by base-16 digits of the
  blank and tile positions in Hilbert-curve order, 2 bits per entry,
  lzma-compressed and base64-encoded as text. They are unpacked once
  per run, however many boards the file holds.
- Table indices are updated incrementally per move with precomputed
  delta tables, so each node expansion is a handful of table lookups.

## Files

- `main.py` — the solver (Python 3, standard library only).
  Grader I/O: reads `/input/<id>.in`, writes `/output/<id>.out`;
  `argv[1]`/`argv[2]` override paths for local tests, stdin/stdout
  fallback otherwise.
- `tables.txt` — precomputed pattern-database tables (base64 text).
- `gen_tables.py` — regenerates `tables.txt` from scratch
  (0-1 BFS over abstract group states, quotiented by the blank's
  free-cell component). Not run during grading.
- `LICENSE` — MIT.

## Input / output

Input: one or more boards back to back, each 4 lines of 4 integers
(0 = blank, 1–15 tiles), no separators or count. Output: one
minimum-move count per board, one per line, same order.
