# segdx

Diagnoses why a 3D cell-segmentation model's cell *count* is wrong, and
quantifies how much CLAHE/dark preprocessing actually helps. Successor to
`segdiag` (kept read-only for reference) -- see `segdx_spec.md` for the
full design rationale; that document is the single source of truth.

Status: stage 1 (config + IO) and stage 2 (volume distribution) are
implemented per the spec's stop-and-report checkpoint (§9). Parity layer,
topology/count-reconciliation, and factorial analysis are not yet built.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Usage

```bash
# Fill in [dataset].base_dir in segdx.toml first.
segdx check --config segdx.toml     # stage 1: validate config + dataset, data_integrity.csv
segdx volumes --config segdx.toml   # stage 2: volume distribution tables + figures
```

## Tests

```bash
pytest
```

Tests run against a small synthetic dataset (`tests/fixtures/synth.py`)
matching the real dataset's directory layout, since the real dataset
isn't checked into this repo.
