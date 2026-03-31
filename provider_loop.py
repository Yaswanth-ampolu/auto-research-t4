from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

OPENAI_COMPATIBLE = {"openai", "openrouter", "together", "groq", "fireworks", "vllm"}
SUPPORTED_PROVIDERS = OPENAI_COMPATIBLE | {"ollama", "anthropic", "gemini"}

PROVIDER_DISPLAY_NAMES = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "openrouter": "OpenRouter",
    "anthropic": "Anthropic Claude",
    "groq": "Groq",
    "together": "Together AI",
    "fireworks": "Fireworks AI",
    "ollama": "Ollama",
    "vllm": "vLLM",
}

DEFAULTS: dict[str, dict[str, str]] = {
    "ollama": {"model": "qwen3.5:9b", "base_url": "http://127.0.0.1:11434"},
    "openai": {"model": "gpt-5.2", "base_url": "https://api.openai.com/v1"},
    "openrouter": {"model": "openai/gpt-4.1-mini", "base_url": "https://openrouter.ai/api/v1"},
    "together": {
        "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        "base_url": "https://api.together.xyz/v1",
    },
    "groq": {"model": "llama-3.3-70b-versatile", "base_url": "https://api.groq.com/openai/v1"},
    "fireworks": {
        "model": "accounts/fireworks/models/llama-v3p1-8b-instruct",
        "base_url": "https://api.fireworks.ai/inference/v1",
    },
    "anthropic": {
        "model": "claude-3-5-sonnet-latest",
        "base_url": "https://api.anthropic.com/v1/messages",
    },
    "gemini": {
        "model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/models",
    },
    "vllm": {"model": "Qwen/Qwen2.5-7B-Instruct", "base_url": "http://127.0.0.1:8000/v1"},
}

ENV_KEY_NAMES = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "together": "TOGETHER_API_KEY",
    "groq": "GROQ_API_KEY",
    "fireworks": "FIREWORKS_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "vllm": "VLLM_API_KEY",
}

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "new_train_py": {"type": "string"},
    },
    "required": ["description", "new_train_py"],
}

PARAM_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "param": {"type": "string"},
        "new_value": {"type": "string"},
    },
    "required": ["description", "param", "new_value"],
}

SUMMARY_RE = re.compile(r"^(val_bpb|peak_vram_mb):\s+(.+)$")
PARAM_LINE_RE = re.compile(r"^(?P<name>[A-Z_]+)\s*=\s*(?P<value>.+?)\s*$", flags=re.M)
EDITABLE_PARAM_NAMES = [
    "TOTAL_BATCH_SIZE",
    "EMBEDDING_LR",
    "UNEMBEDDING_LR",
    "MATRIX_LR",
    "SCALAR_LR",
    "WEIGHT_DECAY",
    "ADAM_BETAS",
    "WARMUP_RATIO",
    "WARMDOWN_RATIO",
    "FINAL_LR_FRAC",
    "DEPTH",
    "DEVICE_BATCH_SIZE",
]
NUMERIC_BOUNDED_PARAMS = {
    "EMBEDDING_LR": (1e-5, 1.0),
    "UNEMBEDDING_LR": (1e-5, 0.1),
    "MATRIX_LR": (1e-5, 0.2),
    "SCALAR_LR": (1e-5, 1.0),
    "WEIGHT_DECAY": (0.0, 1.0),
    "WARMUP_RATIO": (0.0, 0.5),
    "WARMDOWN_RATIO": (0.0, 1.0),
    "FINAL_LR_FRAC": (0.0, 1.0),
}
INTEGER_BOUNDED_PARAMS = {
    "TOTAL_BATCH_SIZE": (2**10, 2**18),
    "DEPTH": (2, 8),
    "DEVICE_BATCH_SIZE": (1, 64),
}


@dataclass
class ProviderConfig:
    provider: str
    model: str
    base_url: str
    api_key: str | None = None
    timeout: int = 180

    def sanitized(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "provider_name": PROVIDER_DISPLAY_NAMES[self.provider],
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "api_key_set": bool(self.api_key),
        }


def list_provider_choices() -> list[tuple[str, str]]:
    order = ["gemini", "openai", "openrouter", "anthropic", "groq", "together", "fireworks", "ollama", "vllm"]
    return [(key, PROVIDER_DISPLAY_NAMES[key]) for key in order]


def make_provider_config(
    provider: str = "gemini",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: int = 180,
) -> ProviderConfig:
    provider = provider.lower().strip()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider}")
    defaults = DEFAULTS[provider]
    model = model or defaults["model"]
    base_url = (base_url or defaults["base_url"]).rstrip("/")
    if provider != "ollama" and not api_key:
        api_key = os.environ.get(ENV_KEY_NAMES[provider])
    return ProviderConfig(provider=provider, model=model, base_url=base_url, api_key=api_key, timeout=timeout)


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _extract_text_from_gemini(data: dict[str, Any]) -> str:
    candidate = data["candidates"][0]
    parts = candidate["content"]["parts"]
    texts = [part.get("text", "") for part in parts if "text" in part]
    return "\n".join(texts).strip()


def get_llm_response(
    messages: list[dict[str, str]],
    config: ProviderConfig,
    retries: int = 3,
    response_schema: dict[str, Any] | None = None,
) -> str:
    for attempt in range(retries):
        try:
            provider = config.provider
            if provider == "ollama":
                data = _post_json(
                    f"{config.base_url}/api/chat",
                    {"Content-Type": "application/json"},
                    {"model": config.model, "messages": messages, "stream": False},
                    timeout=config.timeout,
                )
                return data["message"]["content"].strip()

            if provider in OPENAI_COMPATIBLE:
                headers = {
                    "Authorization": f"Bearer {config.api_key or 'dummy'}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": config.model,
                    "messages": messages,
                    "max_tokens": 12000,
                    "temperature": 0.2,
                }
                data = _post_json(f"{config.base_url}/chat/completions", headers, payload, timeout=config.timeout)
                return data["choices"][0]["message"]["content"].strip()

            if provider == "anthropic":
                headers = {
                    "x-api-key": config.api_key or "",
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": config.model,
                    "max_tokens": 12000,
                    "messages": [
                        {"role": m["role"], "content": m["content"]}
                        for m in messages
                        if m["role"] != "system"
                    ],
                }
                data = _post_json(config.base_url, headers, payload, timeout=config.timeout)
                texts = [part.get("text", "") for part in data.get("content", []) if part.get("type") == "text"]
                return "\n".join(texts).strip()

            if provider == "gemini":
                headers = {
                    "x-goog-api-key": config.api_key or "",
                    "Content-Type": "application/json",
                }
                prompt_text = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
                payload = {
                    "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
                    "generationConfig": {
                        "temperature": 0.2,
                        "responseMimeType": "application/json",
                        "responseSchema": response_schema or REWRITE_SCHEMA,
                    },
                }
                url = f"{config.base_url}/{config.model}:generateContent"
                data = _post_json(url, headers, payload, timeout=config.timeout)
                return _extract_text_from_gemini(data)

            raise ValueError(f"Unhandled provider: {provider}")
        except Exception:
            if attempt == retries - 1:
                raise
    raise RuntimeError("Unreachable retry loop")


def extract_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:].strip()
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        raise ValueError(f"Could not find JSON object in response: {text[:200]!r}")
    return json.loads(match.group(0))


def get_editable_params(train_text: str) -> dict[str, str]:
    params: dict[str, str] = {}
    for match in PARAM_LINE_RE.finditer(train_text):
        name = match.group("name")
        if name in EDITABLE_PARAM_NAMES:
            params[name] = match.group("value").strip()
    return params


def get_hyperparameter_block(train_text: str) -> str:
    params = get_editable_params(train_text)
    if not params:
        raise ValueError("Could not locate editable train.py hyperparameters")
    lines = [f"{name} = {params[name]}" for name in EDITABLE_PARAM_NAMES if name in params]
    return "\n".join(lines)


def read_text(path: str | Path) -> str:
    return Path(path).read_text()


def read_results_tail(repo_root: str | Path, limit: int = 20) -> str:
    path = Path(repo_root) / "results.tsv"
    if not path.exists():
        return "No results yet."
    lines = path.read_text().splitlines()
    if len(lines) <= 1:
        return "No results yet."
    return "\n".join(lines[-limit:])


def build_rewrite_messages(
    train_text: str,
    prepare_text: str,
    readme_text: str,
    agent_text: str,
    history_str: str,
    best_bpb: float,
    branch: str,
    current_commit: str,
) -> list[dict[str, str]]:
    content = f"""You are running an autonomous LLM-training experiment loop.

Repository facts:
- Branch: {branch}
- Starting commit: {current_commit}
- Best val_bpb so far: {best_bpb:.6f}
- The training run uses the fixed time budget already defined in prepare.py.
- You may modify train.py only.
- You must not modify prepare.py or change the benchmark logic.
- Prefer one coherent experimental idea.
- Simpler is better when results are similar.
- Return JSON only.

Return exactly this JSON object:
{{
  "description": "short plain-English summary of the single experiment",
  "new_train_py": "the full updated contents of train.py"
}}

Do not use markdown fences.
Do not omit imports.
Do not truncate the file.

README.md:
{readme_text}

agent.md:
{agent_text}

prepare.py:
{prepare_text}

Current train.py:
{train_text}

Recent results.tsv entries:
{history_str}
"""
    return [{"role": "user", "content": content}]


def build_param_messages(
    train_text: str,
    prepare_text: str,
    history_str: str,
    best_bpb: float,
    branch: str,
    current_commit: str,
) -> list[dict[str, str]]:
    block = get_hyperparameter_block(train_text)
    allowed = ", ".join(EDITABLE_PARAM_NAMES)
    content = f"""You are running an autonomous LLM-training experiment loop on a small T4-oriented setup.

Repository facts:
- Branch: {branch}
- Starting commit: {current_commit}
- Best val_bpb so far: {best_bpb:.6f}
- The training run uses the fixed time budget already defined in prepare.py.
- You may change exactly one existing hyperparameter assignment in train.py.
- You must not modify prepare.py or the benchmark logic.
- Avoid repeating failed ideas.
- Prefer stability first: reduce NaNs, avoid syntax errors, avoid large disruptive changes.
- Return JSON only.

Return exactly this JSON object:
{{
  "description": "short plain-English summary of the single experiment",
  "param": "EXACT_PARAM_NAME",
  "new_value": "valid Python expression for that assignment"
}}

Allowed parameter names:
{allowed}

Current editable block from train.py:
{block}

Relevant prepare.py context:
{prepare_text}

Recent results.tsv entries:
{history_str}
"""
    return [{"role": "user", "content": content}]


def validate_train_source(source: str) -> None:
    if not source.strip():
        raise ValueError("new_train_py is empty")
    ast.parse(source, filename="train.py")
    for marker in ["from prepare import", "uv run train.py"]:
        if marker == "uv run train.py":
            continue
    if "from prepare import" not in source:
        raise ValueError("new_train_py no longer imports prepare.py runtime helpers")


def _validate_param_value(param: str, new_value: str) -> None:
    try:
        value = ast.literal_eval(new_value)
    except Exception as exc:
        raise ValueError(f"Invalid Python literal for {param}: {new_value!r}") from exc

    if param in NUMERIC_BOUNDED_PARAMS:
        if not isinstance(value, (int, float)):
            raise ValueError(f"{param} must be numeric")
        low, high = NUMERIC_BOUNDED_PARAMS[param]
        numeric = float(value)
        if not (low <= numeric <= high):
            raise ValueError(f"{param} out of range: {numeric}")
        return

    if param in INTEGER_BOUNDED_PARAMS:
        if not isinstance(value, int):
            raise ValueError(f"{param} must be an integer literal")
        low, high = INTEGER_BOUNDED_PARAMS[param]
        if not (low <= value <= high):
            raise ValueError(f"{param} out of range: {value}")
        if param == "TOTAL_BATCH_SIZE" and value & (value - 1) != 0:
            raise ValueError("TOTAL_BATCH_SIZE must stay a power of two")
        return

    if param == "ADAM_BETAS":
        if not (isinstance(value, tuple) and len(value) == 2 and all(isinstance(x, (int, float)) for x in value)):
            raise ValueError("ADAM_BETAS must be a tuple of two numbers")
        beta1, beta2 = float(value[0]), float(value[1])
        if not (0.0 < beta1 < 1.0 and 0.0 < beta2 < 1.0):
            raise ValueError("ADAM_BETAS values must be between 0 and 1")
        return

    raise ValueError(f"Unhandled parameter validation for {param}")


def apply_param_change(train_text: str, param: str, new_value: str) -> tuple[str, str]:
    if param not in EDITABLE_PARAM_NAMES:
        raise ValueError(f"Parameter {param!r} is not editable")
    _validate_param_value(param, new_value)
    pattern = re.compile(rf"^(?P<prefix>{re.escape(param)}\s*=\s*)(?P<value>.+?)\s*$", flags=re.M)
    match = pattern.search(train_text)
    if not match:
        raise ValueError(f"Could not locate assignment line for {param}")
    old_line = match.group(0)
    new_line = f"{match.group('prefix')}{new_value}"
    return pattern.sub(new_line, train_text, count=1), old_line


def propose_train_rewrite(
    repo_root: str | Path,
    history_str: str,
    best_bpb: float,
    config: ProviderConfig,
) -> tuple[str, dict[str, Any]]:
    repo_root = Path(repo_root)
    train_text = read_text(repo_root / "train.py")
    prepare_text = read_text(repo_root / "prepare.py")
    readme_text = read_text(repo_root / "README.md")
    agent_text = read_text(repo_root / "agent.md")
    branch = current_branch(repo_root)
    commit = current_commit(repo_root)
    messages = build_rewrite_messages(
        train_text=train_text,
        prepare_text=prepare_text,
        readme_text=readme_text,
        agent_text=agent_text,
        history_str=history_str,
        best_bpb=best_bpb,
        branch=branch,
        current_commit=commit,
    )
    response_text = get_llm_response(messages, config, response_schema=REWRITE_SCHEMA)
    response_json = extract_json_object(response_text)
    missing = {"description", "new_train_py"} - set(response_json)
    if missing:
        raise ValueError(f"Missing response keys: {sorted(missing)}")
    new_train = str(response_json["new_train_py"])
    validate_train_source(new_train)
    if new_train == train_text:
        raise ValueError("Provider returned train.py unchanged")
    response_json["raw_response"] = response_text
    return new_train, response_json


def propose_param_change(
    repo_root: str | Path,
    history_str: str,
    best_bpb: float,
    config: ProviderConfig,
) -> tuple[str, dict[str, Any]]:
    repo_root = Path(repo_root)
    train_text = read_text(repo_root / "train.py")
    prepare_text = read_text(repo_root / "prepare.py")
    branch = current_branch(repo_root)
    commit = current_commit(repo_root)
    messages = build_param_messages(
        train_text=train_text,
        prepare_text=prepare_text,
        history_str=history_str,
        best_bpb=best_bpb,
        branch=branch,
        current_commit=commit,
    )
    response_text = get_llm_response(messages, config, response_schema=PARAM_SCHEMA)
    response_json = extract_json_object(response_text)
    missing = {"description", "param", "new_value"} - set(response_json)
    if missing:
        raise ValueError(f"Missing response keys: {sorted(missing)}")
    param = str(response_json["param"]).strip()
    new_value = str(response_json["new_value"]).strip()
    new_train, old_line = apply_param_change(train_text, param, new_value)
    response_json["old_line"] = old_line
    response_json["raw_response"] = response_text
    return new_train, response_json


def run_training_once(repo_root: str | Path, timeout_seconds: int = 660) -> tuple[int, float | None, float | None, str]:
    repo_root = Path(repo_root)
    env = os.environ.copy()
    try:
        result = subprocess.run(
            ["uv", "run", "train.py"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_seconds,
        )
        combined = result.stdout + result.stderr
        returncode = result.returncode
    except subprocess.TimeoutExpired as exc:
        combined = (exc.stdout or "") + (exc.stderr or "") + "\nTIMEOUT\n"
        returncode = 124
    (repo_root / "run.log").write_text(combined)

    val_bpb = None
    peak_vram = None
    for line in combined.splitlines():
        match = SUMMARY_RE.match(line)
        if not match:
            continue
        key, value = match.groups()
        if key == "val_bpb":
            val_bpb = float(value)
        elif key == "peak_vram_mb":
            peak_vram = float(value)
    return returncode, val_bpb, peak_vram, combined


def read_log_tail(repo_root: str | Path, lines: int = 40) -> str:
    path = Path(repo_root) / "run.log"
    if not path.exists():
        return "no log"
    content = path.read_text().splitlines()
    return "\n".join(content[-lines:])


def ensure_results_file(repo_root: str | Path) -> Path:
    path = Path(repo_root) / "results.tsv"
    if not path.exists():
        path.write_text("commit\tval_bpb\tmemory_gb\tstatus\tdescription\n")
    return path


def append_result(
    repo_root: str | Path,
    commit_hash: str,
    val_bpb: float | None,
    peak_vram_mb: float | None,
    status: str,
    description: str,
) -> None:
    path = ensure_results_file(repo_root)
    memory_gb = round((peak_vram_mb or 0.0) / 1024, 2)
    bpb_str = f"{val_bpb:.6f}" if val_bpb is not None else "0.000000"
    with path.open("a") as handle:
        handle.write(f"{commit_hash}\t{bpb_str}\t{memory_gb:.2f}\t{status}\t{description}\n")


def load_results(repo_root: str | Path) -> list[dict[str, str]]:
    path = ensure_results_file(repo_root)
    lines = path.read_text().splitlines()
    if len(lines) <= 1:
        return []
    rows = []
    for line in lines[1:]:
        parts = line.split("\t", 4)
        if len(parts) != 5:
            continue
        rows.append(
            {
                "commit": parts[0],
                "val_bpb": parts[1],
                "memory_gb": parts[2],
                "status": parts[3],
                "description": parts[4],
            }
        )
    return rows


def best_keep_bpb(repo_root: str | Path) -> float | None:
    values = []
    for row in load_results(repo_root):
        if row["status"] != "keep":
            continue
        try:
            values.append(float(row["val_bpb"]))
        except ValueError:
            continue
    return min(values) if values else None


def history_lines(repo_root: str | Path, limit: int = 12) -> str:
    rows = load_results(repo_root)
    if not rows:
        return "No results yet."
    lines = [f'{row["status"].upper()} | commit={row["commit"]} | bpb={row["val_bpb"]} | {row["description"]}' for row in rows[-limit:]]
    return "\n".join(lines)


def _git(repo_root: str | Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=check,
        capture_output=True,
        text=True,
    )


def _ensure_git_identity(repo_root: str | Path) -> None:
    name = _git(repo_root, ["config", "--get", "user.name"], check=False).stdout.strip()
    email = _git(repo_root, ["config", "--get", "user.email"], check=False).stdout.strip()
    if not name:
        _git(repo_root, ["config", "user.name", "Yaswanth-ampolu"])
    if not email:
        _git(repo_root, ["config", "user.email", "ampoluyaswanth2002@gmail.com"])


def ensure_local_git_repo(repo_root: str | Path) -> None:
    repo_root = Path(repo_root)
    if not (repo_root / ".git").exists():
        _git(repo_root, ["init", "-b", "main"])
    _ensure_git_identity(repo_root)
    try:
        _git(repo_root, ["rev-parse", "--verify", "HEAD"])
    except subprocess.CalledProcessError:
        _git(repo_root, ["add", "."])
        _git(repo_root, ["commit", "-m", "baseline"])


def ensure_branch(repo_root: str | Path, tag: str) -> str:
    repo_root = Path(repo_root)
    branch = f"autoresearch/{tag}"
    existing = _git(repo_root, ["branch", "--list", branch]).stdout.strip()
    if existing:
        _git(repo_root, ["checkout", branch])
    else:
        _git(repo_root, ["checkout", "-b", branch])
    return branch


def current_commit(repo_root: str | Path) -> str:
    return _git(repo_root, ["rev-parse", "--short", "HEAD"]).stdout.strip()


def current_branch(repo_root: str | Path) -> str:
    return _git(repo_root, ["branch", "--show-current"]).stdout.strip()


def commit_train_change(repo_root: str | Path, message: str) -> str:
    repo_root = Path(repo_root)
    _git(repo_root, ["add", "train.py"])
    _git(repo_root, ["commit", "-m", message])
    return current_commit(repo_root)


def reset_to_commit(repo_root: str | Path, commit_hash: str) -> None:
    _git(repo_root, ["reset", "--hard", commit_hash])


def restore_train_file_from_commit(repo_root: str | Path, commit_hash: str) -> None:
    repo_root = Path(repo_root)
    result = _git(repo_root, ["show", f"{commit_hash}:train.py"])
    (repo_root / "train.py").write_text(result.stdout)


def write_train_file(repo_root: str | Path, source: str) -> None:
    validate_train_source(source)
    (Path(repo_root) / "train.py").write_text(source)


def save_progress_plot(repo_root: str | Path, output_name: str = "progress.png") -> Path:
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import pandas as pd

    repo_root = Path(repo_root)
    results_path = ensure_results_file(repo_root)
    df = pd.read_csv(results_path, sep="\t")
    if df.empty:
        raise ValueError("results.tsv is empty")

    df["val_bpb"] = pd.to_numeric(df["val_bpb"], errors="coerce")
    df_plot = df[df["status"] != "crash"].copy()
    df_plot = df_plot[df_plot["val_bpb"].notna()].reset_index(drop=True)
    if df_plot.empty:
        raise ValueError("No non-crash experiments to plot")

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#2ca02c" if status == "keep" else "#d62728" for status in df_plot["status"]]
    ax.scatter(range(len(df_plot)), df_plot["val_bpb"], c=colors, s=60, zorder=5)
    ax.plot(range(len(df_plot)), df_plot["val_bpb"], color="#888888", linewidth=1, alpha=0.5, zorder=4)
    ax.plot(range(len(df_plot)), df_plot["val_bpb"].cummin(), color="#2ca02c", linewidth=2, zorder=6, label="best so far")
    ax.set_xlabel("experiment")
    ax.set_ylabel("val_bpb")
    ax.set_title("t4 autoresearch progress")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    output_path = repo_root / output_name
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
