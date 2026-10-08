# Contributing to CommoditiesQ

## The rules

1. **NumPy first.** Every model starts as a readable NumPy implementation.
   That version is the reference, and it stays in the codebase.
2. **C only for hot loops.** Path simulation, likelihood loops, merit-order
   clearing, LSMC. Port something only after profiling shows it is slow. The
   C function takes plain arrays and doubles, and the binding goes in
   `commoditiesq/_native.py` (ctypes, no compiled-extension tooling).
3. **The C version must match the NumPy reference.** Same inputs (pre-drawn
   random numbers), and agreement to `rtol=1e-12`. See
   `test_c_kernel_matches_numpy_reference`.
4. **Every model gets a test that could catch it being wrong.** That means an
   independent identity, not "it runs". For example: under the risk-neutral
   measure, the mean simulated spot must reprice the closed-form futures
   curve. Before you open the PR, break your code on purpose and check that
   the test fails.
5. **Benchmark against the naive model.** Any forecasting or calibration
   result gets compared with a random walk or flat-curve baseline.
6. **Cite the paper.** Model docstrings name the source and the equations.

## Workflow

- Branch off `main`, open a PR, and get one review before merging.
- CI (`.github/workflows/tests.yml`) must be green.
- While the repo is private on a free plan, GitHub does not enforce branch
  protection. These rules are a team agreement, so please don't push to
  `main` directly.

## Build and test

```bash
make test            # Linux, macOS, WSL
mingw32-make test    # Windows with WinLibs GCC
```

## C style

C11, `-Wall -Wextra -Werror`. Public functions are prefixed `cq_` and
declared in `src/cq.h` with `CQ_API`. No allocation inside kernels: the
caller passes output buffers.
