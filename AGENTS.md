# Repository Guidelines

## Project Structure & Module Organization

ASP-Guard is a Python 3.10+ package using a `src` layout. Core runtime code lives in `src/asp_guard/`: `guard.py` orchestrates decisions, `policy/` contains typed predicates and payload detection, and `agents/`, `harness/`, `benchmarks/`, and `baselines/` isolate integrations. Add unit and integration coverage under `tests/` as `test_<feature>.py`. Research entry points belong in `experiments/`; authored benchmark inputs live in `data/benign/`. Paper sources and figures are under `docs/`, while notebooks provide demonstrations. Treat `logs/`, `results/`, and their GPU variants as reproducibility artifacts, not application source.

## Build, Test, and Development Commands

Create an isolated editable environment for routine development:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

`pytest tests/test_policy.py -v` runs a focused module; `pytest --cov=asp_guard` reports coverage (no numeric threshold is enforced). Run `python experiments/offline_smoke.py` for a no-API end-to-end check. Browser work requires `pip install -e ".[dev,vm]"` and `playwright install chromium`; detector, data, and GPU workflows use the corresponding `detect`, `data`, or `surrogate` extras documented in `pyproject.toml` and `README.md`.

## Coding Style & Naming Conventions

Follow the existing PEP 8 style: four-space indentation, `snake_case` functions and modules, `PascalCase` classes, and uppercase constants. Prefer explicit type hints, dataclasses for trace records, and short module docstrings. Keep policy decisions auditable: preserve structured reasons and provenance rather than hiding behavior in helpers. No formatter or linter is configured, so match nearby code and keep imports grouped standard-library, third-party, then local.

## Testing Guidelines

Tests use pytest and must remain offline unless clearly separated as an experiment. Name tests for observable behavior, for example `test_untrusted_region_influences_sink_blocks`. Cover both permissive and blocking paths, including trace/provenance fields and boundary values. Run the full suite before submitting changes; add regression tests for every policy or ranking bug.

## Commit & Pull Request Guidelines

History favors concise, scoped subjects such as `docs: ...`, `feat: ...`, `interp: ...`, and `eval+docs: ...`. Use an imperative summary and combine scopes only when a commit genuinely spans them. Pull requests should explain the behavior or research claim changed, list verification commands, link relevant issues, and identify API/GPU requirements. Include updated result artifacts or figure screenshots when outputs change, but never commit `.env`, credentials, auth headers, or unreviewed large datasets.
