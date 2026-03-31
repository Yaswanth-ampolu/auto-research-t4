# Local Autoresearch T4 Workspace

This workspace is maintained as a self-contained local project in this environment. The local setup, T4 adjustments, shared-storage layout, notebook flow, and provider loop are managed directly here.

Files in active use:

- `prepare.py` prepares data, tokenizer assets, dataloaders, and evaluation.
- `train.py` is the editable training file.
- `provider_loop.py` runs the provider-backed edit loop.
- `t4-colab-loop.ipynb` is the main notebook for running the git-backed T4 experiment loop.
- `collab-kagg.ipynb` is an older notebook retained only as a local reference.
- `agent.md` is the local operating note for the agent loop.

Shared storage layout:

```text
/home/jovyan/shared/autoresearch-t4-support/
  cache/
    data/
    tokenizer/
  venv/
```

Environment defaults:

- `AUTORESEARCH_SHARED_ROOT=/home/jovyan/shared/autoresearch-t4-support`
- `AUTORESEARCH_CACHE_DIR=/home/jovyan/shared/autoresearch-t4-support/cache`
- `UV_PROJECT_ENVIRONMENT=/home/jovyan/shared/autoresearch-t4-support/venv`

Typical run:

```bash
source env.shared.sh
uv sync
uv run prepare.py --num-shards 0
uv run train.py
```

Notebook flow:

- open `t4-colab-loop.ipynb`
- the notebook asks for a provider, model, timeout, and run tag
- if the provider needs a key, it prompts with `getpass()` and does not write the key into repo files
- it checks the shared environment and shared dataset/tokenizer cache under `/home/jovyan/shared/autoresearch-t4-support`
- it creates or reuses a local git branch for the run
- it records a baseline run in `results.tsv` if one does not exist yet
- the AI proposes one safe hyperparameter change at a time for `train.py`
- each candidate change is committed, trained for the fixed 5-minute budget, and either kept or reverted by restoring only `train.py`
- experiment logs are written to `results.tsv`
- `progress.png` can be generated from the recorded results

Current target:

- keep the workflow local
- keep storage in `/home/jovyan/shared`
- validate small smoke runs first
- expand data or runtime only after the loop is stable
