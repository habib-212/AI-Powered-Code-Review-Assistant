"""Deterministic AST, security taint, and architectural anti-pattern analyzer."""

from __future__ import annotations

import ast
import re
from typing import List, Sequence

from codelens.context_graph import CodebaseContextGraph
from codelens.diff_parser import FileDiff
from codelens.models import ReviewFinding

_SECRET_RE = re.compile(
    r"""(?i)(api_key|secret_key|password|token|private_key|aws_secret)\s*=\s*['"][A-Za-z0-9_\-\/+]{12,}['"]"""
)
_SQL_INTERP_RE = re.compile(
    r"""\.execute\(\s*(?:f['"]|['"].*%s.*['"]\s*%|['"].*['"]\s*\+|\s*f['"].*\{)"""
)
_SHELL_TRUE_RE = re.compile(r"""subprocess\.(?:run|Popen|call|check_output)\(.*shell\s*=\s*True""")
_WEAK_HASH_RE = re.compile(r"""hashlib\.(?:md5|sha1)\(""")
_VERIFY_FALSE_RE = re.compile(r"""verify\s*=\s*False""")
_EVAL_EXEC_RE = re.compile(r"""\b(?:eval|exec)\s*\(""")
_PICKLE_RE = re.compile(r"""pickle\.loads?\(""")
_YAML_UNSAFE_RE = re.compile(r"""yaml\.load\((?!.*SafeLoader)""")


def analyze_diffs_deterministic(
    file_diffs: Sequence[FileDiff],
    graph: CodebaseContextGraph | None = None,
) -> List[ReviewFinding]:
    """Scan added diff lines + cross-file dependency graph for security & architectural defects."""
    findings: List[ReviewFinding] = []

    for fd in file_diffs:
        added_code_lines: List[str] = []
        for hunk in fd.hunks:
            for item in hunk.added_lines:
                line = item.content
                added_code_lines.append(line)

                if _SQL_INTERP_RE.search(line):
                    findings.append(
                        ReviewFinding(
                            severity="critical",
                            category="security",
                            file_path=fd.file_path,
                            line=item.line_no,
                            title="Potential SQL Injection via string interpolation",
                            rationale="Dynamic SQL string formatting or concatenation inside `.execute()` allows attacker-controlled input to alter query structure.",
                            suggested_fix='cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))',
                            cwe_id="CWE-89",
                            confidence=0.95,
                        )
                    )

                if _SHELL_TRUE_RE.search(line) or "os.system(" in line:
                    findings.append(
                        ReviewFinding(
                            severity="critical",
                            category="security",
                            file_path=fd.file_path,
                            line=item.line_no,
                            title="OS Command Injection risk (`shell=True` / `os.system`)",
                            rationale="Invoking a shell with interpolated arguments enables arbitrary command execution.",
                            suggested_fix="subprocess.run(['cmd', arg1, arg2], shell=False, check=True)",
                            cwe_id="CWE-78",
                            confidence=0.94,
                        )
                    )

                if _SECRET_RE.search(line):
                    findings.append(
                        ReviewFinding(
                            severity="high",
                            category="security",
                            file_path=fd.file_path,
                            line=item.line_no,
                            title="Hardcoded credential or API secret in source code",
                            rationale="Secrets committed to version control persist in git history and leak across clones.",
                            suggested_fix='secret = os.environ["APP_SECRET"]',
                            cwe_id="CWE-798",
                            confidence=0.92,
                        )
                    )

                if _EVAL_EXEC_RE.search(line):
                    findings.append(
                        ReviewFinding(
                            severity="high",
                            category="security",
                            file_path=fd.file_path,
                            line=item.line_no,
                            title="Unsafe dynamic code execution (`eval`/`exec`)",
                            rationale="Evaluating untrusted strings allows arbitrary code execution inside the application process.",
                            suggested_fix="Use `ast.literal_eval(...)` for data literals or an explicit dispatch table.",
                            cwe_id="CWE-95",
                            confidence=0.9,
                        )
                    )

                if _PICKLE_RE.search(line) or _YAML_UNSAFE_RE.search(line):
                    findings.append(
                        ReviewFinding(
                            severity="high",
                            category="security",
                            file_path=fd.file_path,
                            line=item.line_no,
                            title="Unsafe deserialization (`pickle` / `yaml.load`)",
                            rationale="Deserializing untrusted payloads with `pickle` or default `yaml.load` can trigger remote code execution.",
                            suggested_fix="Use `json.loads(...)` or `yaml.safe_load(...)`.",
                            cwe_id="CWE-502",
                            confidence=0.91,
                        )
                    )

                if _VERIFY_FALSE_RE.search(line):
                    findings.append(
                        ReviewFinding(
                            severity="high",
                            category="security",
                            file_path=fd.file_path,
                            line=item.line_no,
                            title="TLS certificate verification disabled (`verify=False`)",
                            rationale="Disabling certificate verification exposes outbound requests to Man-in-the-Middle attacks.",
                            suggested_fix="Remove `verify=False` and configure a valid CA bundle path if using internal certs.",
                            cwe_id="CWE-295",
                            confidence=0.95,
                        )
                    )

                if _WEAK_HASH_RE.search(line):
                    findings.append(
                        ReviewFinding(
                            severity="medium",
                            category="security",
                            file_path=fd.file_path,
                            line=item.line_no,
                            title="Weak cryptographic hash (`MD5` / `SHA-1`)",
                            rationale="MD5 and SHA-1 are vulnerable to collision attacks and unsuitable for integrity or credential hashing.",
                            suggested_fix="Use `hashlib.sha256(...)` for digests or `argon2`/`bcrypt` for passwords.",
                            cwe_id="CWE-328",
                            confidence=0.84,
                        )
                    )

        # Python AST checks on added block
        if fd.file_path.endswith(".py") and added_code_lines:
            _analyze_python_ast_block(fd.file_path, "\n".join(added_code_lines), findings)

    # Cross-file architectural cycle detection
    if graph is not None:
        cycles = graph.detect_circular_dependencies([fd.file_path for fd in file_diffs])
        for file_a, file_b in cycles:
            findings.append(
                ReviewFinding(
                    severity="medium",
                    category="architecture",
                    file_path=file_a,
                    line=1,
                    title=f"Circular import dependency between `{file_a}` and `{file_b}`",
                    rationale="Mutual imports create tight coupling, initialization-order bugs, and harder unit testing.",
                    cross_file_impact=f"Both `{file_a}` and `{file_b}` import each other directly.",
                    suggested_fix="Extract shared types/interfaces into a dedicated `models.py` or `contracts.py` module.",
                    confidence=0.88,
                )
            )

    return findings


def _analyze_python_ast_block(file_path: str, code: str, findings: List[ReviewFinding]) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                    if isinstance(child.func.value, ast.Name) and child.func.value.id in {"requests", "time"}:
                        if child.func.attr in {"get", "post", "put", "delete", "sleep"}:
                            findings.append(
                                ReviewFinding(
                                    severity="high",
                                    category="performance",
                                    file_path=file_path,
                                    line=getattr(child, "lineno", 1),
                                    title=f"Blocking `{child.func.value.id}.{child.func.attr}()` inside `async def {node.name}`",
                                    rationale="Blocking calls inside an async coroutine freeze the entire event loop for all concurrent requests.",
                                    suggested_fix="Use `httpx.AsyncClient` for HTTP or `await asyncio.sleep(...)` for delays.",
                                    confidence=0.92,
                                )
                            )

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    findings.append(
                        ReviewFinding(
                            severity="medium",
                            category="correctness",
                            file_path=file_path,
                            line=node.lineno,
                            title=f"Mutable default argument in `{node.name}()`",
                            rationale="Mutable defaults are shared across every call to the function, causing subtle state leakage bugs.",
                            suggested_fix="Default to `None` and initialize `arg = [] if arg is None else arg` inside the function.",
                            confidence=0.95,
                        )
                    )

        if isinstance(node, ast.ExceptHandler) and node.type is None:
            findings.append(
                ReviewFinding(
                    severity="low",
                    category="maintainability",
                    file_path=file_path,
                    line=node.lineno,
                    title="Bare `except:` clause catches system-exiting exceptions",
                    rationale="Bare `except:` swallows `KeyboardInterrupt`, `SystemExit`, and hides unexpected bugs.",
                    suggested_fix="Catch a specific exception type (e.g., `except ValueError as exc:`) and log context.",
                    confidence=0.9,
                )
            )
