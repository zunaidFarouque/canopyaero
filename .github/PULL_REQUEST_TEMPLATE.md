## Summary

<!-- Briefly describe what this PR changes and why. -->

## Checklist

- [ ] Tests added/updated in `tests/` using synthetic fixtures (no license-encumbered municipal data).
- [ ] `ruff check .` and `ruff format --check .` pass locally.
- [ ] `mypy src tests` passes with zero errors.
- [ ] `pytest` passes (including `CANOPYAERO_DISABLE_NUMBA=1` when touching `geometry/`).
- [ ] Clean-room compliance verified (zero GPL-3.0 UMEP source code inspected or copied).
