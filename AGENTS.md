# AGENTS.md — foldfence

Project-local instructions for FoldFence (public project under `openbenchwork/foldfence`).
Parent context: `~/workspaces/AGENTS.md` (workspace map and boundaries) and
`~/.config/opencode/AGENTS.md` (host/safety).

## What this is

Python library/CLI for detecting validation-label leakage into out-of-fold training
features using real scikit-learn and Category Encoders target encoders, held-out-label
intervention, independent row-dependency oracle, attribution/minimization, and
verified fold-local nested repair.

## Environment and commands

- Python 3.12.13 via `uv`; pinned in `pyproject.toml` / `uv.lock`. CPU-only; synthetic
  data only; no model weights/APIs.
- `uv sync --all-extras` — install pinned dev environment.
- `uv run python experiments/run_all.py` — regenerate all checked-in reports
  deterministically (~75 s).
- `uv run python experiments/check_gate.py` — evaluate pre-registered gate and write
  `reports/gate.json`.
- `uv run pytest -q` — full test suite (66 tests).
- `uv run pytest -q tests/global_oof` — S2 live repro across both encoder libraries.
- `uv run ruff check .` — lint.
- `uv build` — build wheel and sdist.
- `make reports|gate|test|lint|build|check` — convenience wrappers.

## Layout

- `GATE.md` — verbatim pre-registered gate from `proposals/batch-09-selected.md` plus
  exact local checks/operational definitions. **Do not weaken or edit criteria to make
  the gate pass.**
- `src/foldfence/` — library modules and CLI.
- `experiments/` — evidence generation and gate check.
- `tests/` — unit/live/gate/report tests; S2 directory is `tests/global_oof/`.
- `reports/` — checked-in generated evidence; never hand-edit report numbers.
- `docs/methodology.md` — formulas, oracle, fixtures, limitations.
- `.runtime/` — ignored scratch/timings; no binaries or secrets committed.

## State and rules

- Gate status: PASS locally (`reports/gate.json`, all S1–S5 true, K1–K3 untriggered);
  release `v0.1.0` only after CI is green.
- Keep changes consistent with existing modules/patterns. Do not change the pinned
  encoder versions or weaken split/row-ID contract checks.
- If reports change, regenerate via `experiments/run_all.py` then rerun
  `experiments/check_gate.py` and `pytest`; commit updated reports + manifest + gate.
- Do not touch workspace-level files, sibling projects, services, ports, or secrets.
- Keep artifacts bounded: datasets 100–2,000 rows, CPU-only, deterministic seeds.
