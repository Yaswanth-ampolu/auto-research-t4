# autoresearch

This workspace runs a local autoresearch loop on a single NVIDIA GPU.

## Scope

- `prepare.py` is read-only during experiments.
- `train.py` is the only file the experiment loop edits.
- `results.tsv` is the experiment log and stays uncommitted.

## Setup

1. Ensure shared storage is active through `env.shared.sh`.
2. Ensure the environment is synced with `uv sync`.
3. Ensure data and tokenizer assets exist. If they do not, run `uv run prepare.py --num-shards 0`.
4. Ensure `results.tsv` exists with this header:

```text
commit	val_bpb	memory_gb	status	description
```

5. Ensure the local git branch for the run exists as `autoresearch/<tag>`.

## Experiment loop

Each experiment runs `uv run train.py` and uses the fixed time budget already defined in `prepare.py`.

Rules:

- modify only `train.py`
- keep `prepare.py` unchanged
- do not add dependencies
- measure success with `val_bpb`
- treat lower `val_bpb` as better
- allow modest VRAM growth only when the gain is worth it
- prefer simpler code when results are similar

Loop:

1. Read the current repo state and recent experiment history.
2. Propose one coherent change to `train.py`.
3. Commit the candidate change.
4. Run training and capture `run.log`.
5. Read `val_bpb` and `peak_vram_mb`.
6. Append a row to `results.tsv`.
7. Keep the commit only if the result improves.
8. If the result is equal, worse, or crashes, reset back to the starting commit.

## Crash handling

- syntax error or malformed code: discard immediately
- runtime crash: log `crash`, reset, continue
- timeout beyond the expected training window: treat as crash

## Goal

Keep running experiments autonomously and advance the branch only when `train.py` gets better by the benchmark or materially simpler without regression.
