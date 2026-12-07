"""Local Git diff extractor for reviewing staged changes, branches, or commits."""

from __future__ import annotations

import subprocess
from pathlib import Path


def get_local_git_diff(repo_path: str | Path, target: str = "HEAD") -> str:
    """Return unified diff for staged changes or a git revision range."""
    root = Path(repo_path).resolve()
    if target == "staged":
        cmd = ["git", "-C", str(root), "diff", "--cached", "--unified=3"]
    elif ".." in target:
        cmd = ["git", "-C", str(root), "diff", "--unified=3", target]
    else:
        cmd = ["git", "-C", str(root), "diff", "--unified=3", target]

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git diff failed")

    # If comparing HEAD yielded empty (e.g. uncommitted staged changes), fallback to staged+working
    if not proc.stdout.strip() and target == "HEAD":
        staged = subprocess.run(
            ["git", "-C", str(root), "diff", "--cached", "--unified=3"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return staged.stdout
    return proc.stdout
