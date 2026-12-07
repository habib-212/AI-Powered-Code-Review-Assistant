"""Prepare structured code-review training & validation datasets from curated examples, local git history, and HuggingFace."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path
from typing import Dict, List

REVIEW_SYSTEM_PROMPT = (
    "You are CodeLens AI, a senior staff software engineer and security auditor. "
    "Given cross-file repository context and a unified git diff, output ONLY valid JSON "
    "with keys `summary` (string) and `findings` (list of objects with `severity`, "
    "`category`, `file_path`, `line`, `title`, `rationale`, `cross_file_impact`, "
    "`suggested_fix`, `cwe_id`). Focus on architecture, security, concurrency, and cross-file contracts."
)

# High-signal seed dataset spanning security, architecture, performance, and cross-file contracts
_CURATED_EXAMPLES: List[Dict] = [
    {
        "context": "File `auth/session.py` line 12: `def verify_csrf(token: str) -> bool` uses `hmac.compare_digest`.",
        "diff": (
            "diff --git a/api/users.py b/api/users.py\n"
            "+++ b/api/users.py\n"
            "@@ -14,3 +14,6 @@\n"
            "+def get_user_by_email(conn, email: str):\n"
            "+    query = f\"SELECT id, role FROM users WHERE email = '{email}'\"\n"
            "+    return conn.execute(query).fetchone()\n"
        ),
        "output": {
            "summary": "Critical SQL injection vulnerability introduced in user lookup.",
            "findings": [
                {
                    "severity": "critical",
                    "category": "security",
                    "file_path": "api/users.py",
                    "line": 15,
                    "title": "SQL Injection via f-string query construction",
                    "rationale": "Interpolating `email` directly into SQL lets an attacker bypass authentication or dump arbitrary rows.",
                    "cross_file_impact": "Exposed to callers in HTTP handlers expecting sanitized user records.",
                    "suggested_fix": 'return conn.execute("SELECT id, role FROM users WHERE email = ?", (email,)).fetchone()',
                    "cwe_id": "CWE-89",
                }
            ],
        },
    },
    {
        "context": "File `workers/pool.py` line 8: `async def process_batch(urls: list[str])` runs inside FastAPI uvicorn event loop.",
        "diff": (
            "diff --git a/services/fetcher.py b/services/fetcher.py\n"
            "+++ b/services/fetcher.py\n"
            "@@ -20,2 +20,6 @@\n"
            "+async def fetch_metadata(url: str) -> dict:\n"
            "+    resp = requests.get(url, timeout=10, verify=False)\n"
            "+    return resp.json()\n"
        ),
        "output": {
            "summary": "Two issues: blocking synchronous HTTP inside async coroutine and disabled TLS verification.",
            "findings": [
                {
                    "severity": "high",
                    "category": "performance",
                    "file_path": "services/fetcher.py",
                    "line": 21,
                    "title": "Blocking `requests.get()` inside `async def fetch_metadata`",
                    "rationale": "Synchronous socket I/O stalls the event loop for `process_batch` callers.",
                    "cross_file_impact": "Degrades concurrency for `workers/pool.py` batch tasks.",
                    "suggested_fix": "async with httpx.AsyncClient(timeout=10.0) as client:\n    resp = await client.get(url)",
                    "cwe_id": None,
                },
                {
                    "severity": "high",
                    "category": "security",
                    "file_path": "services/fetcher.py",
                    "line": 21,
                    "title": "TLS verification disabled (`verify=False`)",
                    "rationale": "Allows MitM interception of outbound metadata requests.",
                    "cross_file_impact": "Upstream batch pipeline trusts spoofed responses.",
                    "suggested_fix": "Remove `verify=False` so default CA verification remains active.",
                    "cwe_id": "CWE-295",
                },
            ],
        },
    },
    {
        "context": "File `orders/repository.py` defines `OrderRepository.save(order: Order)` with connection pooling.",
        "diff": (
            "diff --git a/orders/service.py b/orders/service.py\n"
            "+++ b/orders/service.py\n"
            "@@ -1,4 +1,9 @@\n"
            "+from orders.api import serialize_order\n"
            "+def fulfill_orders(ids: list[int], repo):\n"
            "+    results = []\n"
            "+    for oid in ids:\n"
            "+        results.append(repo.get_by_id(oid))\n"
            "+    return [serialize_order(r) for r in results]\n"
        ),
        "output": {
            "summary": "Architectural layer inversion (circular import risk) and N+1 database query loop.",
            "findings": [
                {
                    "severity": "medium",
                    "category": "architecture",
                    "file_path": "orders/service.py",
                    "line": 1,
                    "title": "Service layer imports presentation serializer (`orders.api`)",
                    "rationale": "Importing API layer modules from domain service code creates bidirectional coupling and circular import risk.",
                    "cross_file_impact": "`orders/api.py` typically imports `orders/service.py`; move DTOs or serializers to `orders/schemas.py`.",
                    "suggested_fix": "Return domain models from `fulfill_orders` and invoke `serialize_order` in `orders/api.py`.",
                    "cwe_id": None,
                },
                {
                    "severity": "medium",
                    "category": "performance",
                    "file_path": "orders/service.py",
                    "line": 4,
                    "title": "N+1 database query pattern inside loop",
                    "rationale": "Calling `repo.get_by_id(oid)` per item issues N sequential queries instead of one batch fetch.",
                    "cross_file_impact": "Increases connection pool contention on `OrderRepository`.",
                    "suggested_fix": "Add `repo.get_by_ids(ids)` using `WHERE id IN (...)` and call it once.",
                    "cwe_id": None,
                },
            ],
        },
    },
    {
        "context": "File `runners/sandbox.py` executes user-configured build plugins.",
        "diff": (
            "diff --git a/runners/exec_task.py b/runners/exec_task.py\n"
            "+++ b/runners/exec_task.py\n"
            "@@ -8,2 +8,5 @@\n"
            "+def run_user_tool(tool_name: str, target_path: str):\n"
            "+    cmd = f\"{tool_name} --input {target_path}\"\n"
            "+    return subprocess.run(cmd, shell=True, capture_output=True)\n"
        ),
        "output": {
            "summary": "Critical OS command injection due to `shell=True` with unescaped path.",
            "findings": [
                {
                    "severity": "critical",
                    "category": "security",
                    "file_path": "runners/exec_task.py",
                    "line": 10,
                    "title": "Command injection via `subprocess.run(..., shell=True)`",
                    "rationale": "Shell metacharacters in `tool_name` or `target_path` execute arbitrary commands.",
                    "cross_file_impact": "Breaks isolation guarantees expected by `runners/sandbox.py`.",
                    "suggested_fix": "subprocess.run([tool_name, '--input', target_path], shell=False, capture_output=True, check=True)",
                    "cwe_id": "CWE-78",
                }
            ],
        },
    },
    {
        "context": "File `cache/store.py` shares a Redis client across worker threads.",
        "diff": (
            "diff --git a/cache/serializer.py b/cache/serializer.py\n"
            "+++ b/cache/serializer.py\n"
            "@@ -5,2 +5,5 @@\n"
            "+import pickle\n"
            "+def decode_cached_session(raw_bytes: bytes):\n"
            "+    return pickle.loads(raw_bytes)\n"
        ),
        "output": {
            "summary": "Unsafe pickle deserialization permits remote code execution if cache is tampered.",
            "findings": [
                {
                    "severity": "high",
                    "category": "security",
                    "file_path": "cache/serializer.py",
                    "line": 7,
                    "title": "Unsafe deserialization with `pickle.loads()`",
                    "rationale": "`pickle` executes arbitrary `__reduce__` callables during deserialization.",
                    "cross_file_impact": "Shared Redis cache compromise escalates to full code execution on all workers.",
                    "suggested_fix": "return json.loads(raw_bytes.decode('utf-8'))",
                    "cwe_id": "CWE-502",
                }
            ],
        },
    },
    {
        "context": "File `billing/invoices.py` expects immutable line item lists per invoice.",
        "diff": (
            "diff --git a/billing/calculator.py b/billing/calculator.py\n"
            "+++ b/billing/calculator.py\n"
            "@@ -10,2 +10,5 @@\n"
            "+def append_tax_line(items=[], rate=0.08):\n"
            "+    items.append({'type': 'tax', 'rate': rate})\n"
            "+    return items\n"
        ),
        "output": {
            "summary": "Mutable default argument leaks tax entries across distinct invoice calls.",
            "findings": [
                {
                    "severity": "medium",
                    "category": "correctness",
                    "file_path": "billing/calculator.py",
                    "line": 10,
                    "title": "Mutable default list `items=[]` shared across invocations",
                    "rationale": "Python evaluates default arguments once at function definition time, causing cross-request state corruption.",
                    "cross_file_impact": "`billing/invoices.py` accumulates duplicate tax entries across unrelated customers.",
                    "suggested_fix": "def append_tax_line(items: list | None = None, rate: float = 0.08):\n    out = list(items) if items is not None else []",
                    "cwe_id": None,
                }
            ],
        },
    },
    {
        "context": "File `auth/tokens.py` verifies signed JWTs using `HS256`.",
        "diff": (
            "diff --git a/config/secrets.py b/config/secrets.py\n"
            "+++ b/config/secrets.py\n"
            "@@ -1,2 +1,4 @@\n"
            "+JWT_SECRET_KEY = \"prod-super-secret-signing-key-984321\"\n"
            "+def get_signing_key():\n"
            "+    return JWT_SECRET_KEY\n"
        ),
        "output": {
            "summary": "Hardcoded JWT signing secret committed to source control.",
            "findings": [
                {
                    "severity": "critical",
                    "category": "security",
                    "file_path": "config/secrets.py",
                    "line": 1,
                    "title": "Hardcoded cryptographic secret `JWT_SECRET_KEY`",
                    "rationale": "Anyone with repository read access can forge valid authentication tokens.",
                    "cross_file_impact": "Compromises token verification in `auth/tokens.py` across all environments.",
                    "suggested_fix": "JWT_SECRET_KEY = os.environ['JWT_SECRET_KEY']",
                    "cwe_id": "CWE-798",
                }
            ],
        },
    },
    {
        "context": "File `storage/uploads.py` validates uploaded filenames before saving to `UPLOAD_ROOT`.",
        "diff": (
            "diff --git a/storage/download.py b/storage/download.py\n"
            "+++ b/storage/download.py\n"
            "@@ -7,2 +7,4 @@\n"
            "+def read_user_file(base_dir: str, filename: str) -> bytes:\n"
            "+    return open(os.path.join(base_dir, filename), 'rb').read()\n"
        ),
        "output": {
            "summary": "Path traversal and unclosed file descriptor in file download helper.",
            "findings": [
                {
                    "severity": "critical",
                    "category": "security",
                    "file_path": "storage/download.py",
                    "line": 8,
                    "title": "Path traversal via unvalidated `os.path.join(base_dir, filename)`",
                    "rationale": "Inputs like `../../etc/passwd` or absolute paths bypass `base_dir` and read arbitrary host files.",
                    "cross_file_impact": "Bypasses restrictions enforced in `storage/uploads.py`.",
                    "suggested_fix": "target = (Path(base_dir).resolve() / Path(filename).name).resolve()\nassert target.is_relative_to(Path(base_dir).resolve())",
                    "cwe_id": "CWE-22",
                }
            ],
        },
    },
]


def _format_training_record(context: str, diff_text: str, output_obj: dict) -> dict:
    user_msg = (
        f"### Cross-File Repository Context\n{context}\n\n"
        f"### Unified Git Diff\n```diff\n{diff_text.strip()}\n```\n\n"
        "Return strict JSON code review findings."
    )
    return {
        "messages": [
            {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": json.dumps(output_obj, ensure_ascii=False)},
        ]
    }


def _augment_curated_samples(multiplier: int = 8) -> List[dict]:
    """Expand curated examples with realistic repository/branch/parameter variations."""
    prefixes = ["src/", "backend/", "app/", "services/core/", "packages/api/"]
    records: List[dict] = []
    for _ in range(multiplier):
        for ex in _CURATED_EXAMPLES:
            prefix = random.choice(prefixes)
            diff_mod = ex["diff"].replace("a/", f"a/{prefix}").replace("b/", f"b/{prefix}")
            out_copy = json.loads(json.dumps(ex["output"]))
            for f in out_copy["findings"]:
                f["file_path"] = f"{prefix}{f['file_path']}"
            records.append(_format_training_record(ex["context"], diff_mod, out_copy))
    return records


def mine_local_git_repo(repo_path: Path, max_commits: int = 40) -> List[dict]:
    """Mine commit diffs & messages from a local git repository into review training examples."""
    if not (repo_path / ".git").exists():
        return []

    log_proc = subprocess.run(
        ["git", "-C", str(repo_path), "log", f"-n{max_commits}", "--pretty=format:%H||%s"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if log_proc.returncode != 0:
        return []

    records: List[dict] = []
    for line in log_proc.stdout.splitlines():
        if "||" not in line:
            continue
        sha, subject = line.split("||", 1)
        subj_lower = subject.lower()
        category = (
            "security" if any(k in subj_lower for k in ("sec", "auth", "vuln", "inject", "xss", "csrf"))
            else "architecture" if any(k in subj_lower for k in ("refactor", "arch", "decouple", "clean"))
            else "correctness"
        )
        diff_proc = subprocess.run(
            ["git", "-C", str(repo_path), "show", "--unified=3", "--format=", sha],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        diff_text = diff_proc.stdout.strip()
        if not diff_text or len(diff_text) > 3500:
            continue

        # Extract first changed filename
        file_path = "unknown"
        for dl in diff_text.splitlines():
            if dl.startswith("+++ b/"):
                file_path = dl[6:].strip()
                break

        records.append(
            _format_training_record(
                context=f"Repository commit mined from {repo_path.name} ({sha[:8]}).",
                diff_text=diff_text,
                output_obj={
                    "summary": f"Review aligned with repository change: {subject}",
                    "findings": [
                        {
                            "severity": "medium",
                            "category": category,
                            "file_path": file_path,
                            "line": 1,
                            "title": subject[:90],
                            "rationale": f"Change addresses `{subject}` across `{file_path}`.",
                            "cross_file_impact": "Verify downstream callers match updated behavior.",
                            "suggested_fix": "Ensure unit tests cover this modified path.",
                            "cwe_id": None,
                        }
                    ],
                },
            )
        )
    return records


def try_fetch_hf_codereview(limit: int = 200) -> List[dict]:
    """Optionally pull public code review examples from HuggingFace Datasets if online."""
    try:
        from datasets import load_dataset

        ds = load_dataset("ronantakizawa/github-codereview", split=f"train[:{limit}]")
        out: List[dict] = []
        for row in ds:
            patch = str(row.get("patch") or row.get("diff") or "")[:2400]
            comment = str(row.get("comment") or row.get("review") or "").strip()
            if len(patch) < 30 or len(comment) < 15:
                continue
            out.append(
                _format_training_record(
                    context="Public GitHub Pull Request review benchmark sample.",
                    diff_text=patch,
                    output_obj={
                        "summary": comment[:220],
                        "findings": [
                            {
                                "severity": "medium",
                                "category": "maintainability",
                                "file_path": str(row.get("path") or "changed_file"),
                                "line": 1,
                                "title": comment.splitlines()[0][:90],
                                "rationale": comment[:500],
                                "cross_file_impact": "",
                                "suggested_fix": "",
                                "cwe_id": None,
                            }
                        ],
                    },
                )
            )
        return out
    except Exception:
        return []


def prepare_datasets(
    output_dir: Path,
    mine_repos: List[Path] | None = None,
    hf_limit: int = 160,
    val_ratio: float = 0.15,
) -> tuple[Path, Path, int, int]:
    """Build train.jsonl and val.jsonl for QLoRA fine-tuning."""
    random.seed(42)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _augment_curated_samples(multiplier=10)
    for repo in mine_repos or []:
        records.extend(mine_local_git_repo(repo))

    if hf_limit > 0:
        records.extend(try_fetch_hf_codereview(limit=hf_limit))

    random.shuffle(records)
    split_idx = max(1, int(len(records) * (1.0 - val_ratio)))
    train_rows = records[:split_idx]
    val_rows = records[split_idx:] or records[:4]

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows), encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows), encoding="utf-8")
    return train_path, val_path, len(train_rows), len(val_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CodeLens QLoRA dataset")
    parser.add_argument("--out", default="./data/datasets")
    parser.add_argument("--hf-limit", type=int, default=160)
    parser.add_argument("--mine-repo", action="append", default=[])
    args = parser.parse_args()

    repos = [Path(r) for r in args.mine_repo]
    train_p, val_p, n_tr, n_val = prepare_datasets(Path(args.out), repos, hf_limit=args.hf_limit)
    print(f"Prepared {n_tr} train samples -> {train_p}")
    print(f"Prepared {n_val} val samples   -> {val_p}")


if __name__ == "__main__":
    main()
