# Local Autoresearch T4 Workspace

This workspace is maintained as a self-contained local project in this environment. The local setup, T4 adjustments, shared-storage layout, notebook flow, and provider loop are managed directly here.

Files in active use:

- `prepare.py` prepares data, tokenizer assets, dataloaders, and evaluation.
- `train.py` is the editable training file.
- `provider_loop.py` runs the provider-backed edit loop.
- `analysis.ipynb` is the analysis notebook.
- `collab-kagg.ipynb` is the working notebook for local testing.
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

- open `collab-kagg.ipynb` for provider-selected git-backed experiments
- use `analysis.ipynb` to inspect results
- experiment logs are written to `results.tsv`

Current target:

- keep the workflow local
- keep storage in `/home/jovyan/shared`
- validate small smoke runs first
- expand data or runtime only after the loop is stable
