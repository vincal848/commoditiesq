# Contributing to CommoditiesQ

The project is in planning. Start with [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md). The
design and milestones there are what we are deciding now.
Open an issue to claim a piece or to argue with the plan.

## Working rules (once code lands)

1. **NumPy first.** Every model starts as a readable NumPy implementation,
   and that version moves to `tests/reference/` as the test oracle.
2. **C++ only for hot loops**, after profiling shows they're slow: simulation,
   calibration loops, market clearing, LSMC.
3. **C++ must match the NumPy reference** on the same inputs (pre-drawn random
   numbers), bit for bit on every platform. FMA contraction is off
   (`-ffp-contract=off`) so the same seed gives the same paths everywhere.
4. **Tests must be able to catch a wrong model.** Check independent
   identities, not just "it runs". Break your code on purpose before opening
   a PR to confirm the test fails.
5. **Benchmark against the naive model** for any forecast or calibration.
6. **Cite the source** (paper and equation numbers) in the docstring.

## Workflow

- Branch off `main`, open a PR, and get one review before merging.
- While the repo is private on a free plan, GitHub doesn't enforce branch
  protection. These rules are a team agreement, so please don't push to
  `main` directly.
