# Contributing to `canopyaero`

Thank you for your interest in contributing to `canopyaero`! We welcome bug reports, documentation improvements, and clean-room scientific contributions.

## Local Development Setup

`canopyaero` targets Python 3.11–3.15 and uses `uv` (or standard `pip`) for environment management.

### Using `uv` (Recommended)

```bash
git clone https://github.com/zunaidFarouque/canopyaero.git
cd canopyaero
uv venv
# Activate the virtual environment, then:
uv pip install -e ".[dev]"
```

### Using `pip`

```bash
git clone https://github.com/zunaidFarouque/canopyaero.git
cd canopyaero
python -m venv .venv
# Activate the virtual environment, then:
pip install -e ".[dev]"
```

## Quality Gates

Every pull request must pass all three local checks before merge:

```bash
ruff check .
ruff format --check .
mypy src tests
pytest
```

To verify the pure-NumPy fallback path (without Numba JIT compilation):

```bash
# Linux / macOS
CANOPYAERO_DISABLE_NUMBA=1 pytest

# Windows PowerShell
$env:CANOPYAERO_DISABLE_NUMBA="1"; pytest
```

## Test-Driven Development (TDD) Workflow

`canopyaero` is built sequentially across its four decoupled modules (`io_validate` -> `geometry` -> `roughness` -> `export`) using strict TDD:

1. Write failing deterministic unit tests in `tests/` using **programmatically generated synthetic scenes** (axis-aligned/rotated cuboids, staggered porous arrays, crane-spike injectors, CRS/datum/overlap edge cases).
2. Implement the minimal, well-typed code in `src/canopyaero/` to pass the tests.
3. Verify numerical parity (`rtol=1e-5`, `atol=1e-6`) between Numba (`@optional_njit`) and pure-NumPy (`CANOPYAERO_DISABLE_NUMBA=1`) paths for any geometry kernel.
4. Ensure `ruff`, `mypy --strict`, and `pytest` all exit with code `0`.

## Strict Clean-Room & Licensing Policy

To preserve `canopyaero`'s MIT license and scientific independence:

1. **Do NOT copy, translate, or inspect GPL-3.0 UMEP source code.** All algorithms must be implemented directly from peer-reviewed meteorological and computational geometry literature.
2. **Do NOT commit license-encumbered municipal datasets.** Never commit UMEP Gothenburg rasters, Ordnance Survey MasterMap London rasters, or proprietary LiDAR/DSM tiles into this repository. All CI tests must run on synthetic, programmatically generated data.

## Code of Conduct

All participants are expected to uphold our [Code of Conduct](CODE_OF_CONDUCT.md).
