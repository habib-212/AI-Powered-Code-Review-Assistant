"""Cross-file AST symbol & dependency graph for large-codebase contextual code review."""

from __future__ import annotations

import ast
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from codelens.diff_parser import FileDiff
from codelens.models import ContextReference

_IGNORE_DIRS = frozenset(
    {
        ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
        "dist", "build", ".next", ".mypy_cache", "data", "target",
    }
)
_SUPPORTED_EXTS = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java"})
_MAX_FILE_BYTES = 250_000

_JS_IMPORT_RE = re.compile(r"""import\s+.*?\s+from\s+['"]([^'"]+)['"]""")
_JS_DEF_RE = re.compile(
    r"""(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)"""
)
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


@dataclass
class SymbolDef:
    name: str
    kind: str  # function | class | method | interface
    file_path: str
    line: int
    end_line: int
    signature: str
    snippet: str
    calls: Set[str] = field(default_factory=set)


@dataclass
class FileIndexEntry:
    rel_path: str
    imports: Set[str] = field(default_factory=set)
    symbols: List[SymbolDef] = field(default_factory=list)


def _extract_python_file(rel_path: str, source: str) -> FileIndexEntry:
    entry = FileIndexEntry(rel_path=rel_path)
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return entry

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                entry.imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            entry.imports.add(node.module)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end_line = getattr(node, "end_lineno", node.lineno + 15)
            snippet_lines = lines[node.lineno - 1 : min(end_line, node.lineno + 18)]
            calls = {
                c.func.id if isinstance(c.func, ast.Name) else (c.func.attr if isinstance(c.func, ast.Attribute) else "")
                for c in ast.walk(node)
                if isinstance(c, ast.Call)
            }
            calls.discard("")
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            entry.symbols.append(
                SymbolDef(
                    name=node.name,
                    kind=kind,
                    file_path=rel_path,
                    line=node.lineno,
                    end_line=end_line,
                    signature=lines[node.lineno - 1].strip() if node.lineno - 1 < len(lines) else node.name,
                    snippet="\n".join(snippet_lines),
                    calls=calls,
                )
            )
    return entry


def _extract_generic_file(rel_path: str, source: str) -> FileIndexEntry:
    entry = FileIndexEntry(rel_path=rel_path)
    lines = source.splitlines()
    for imp in _JS_IMPORT_RE.findall(source):
        entry.imports.add(imp)

    for idx, line in enumerate(lines, start=1):
        match = _JS_DEF_RE.search(line)
        if match:
            sym_name = match.group(1)
            snippet = "\n".join(lines[idx - 1 : min(len(lines), idx + 14)])
            entry.symbols.append(
                SymbolDef(
                    name=sym_name,
                    kind="symbol",
                    file_path=rel_path,
                    line=idx,
                    end_line=min(len(lines), idx + 14),
                    signature=line.strip(),
                    snippet=snippet,
                )
            )
    return entry


def _index_single_path(repo_root: Path, path: Path) -> Optional[FileIndexEntry]:
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return None
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    rel_path = path.relative_to(repo_root).as_posix()
    if path.suffix.lower() == ".py":
        return _extract_python_file(rel_path, source)
    return _extract_generic_file(rel_path, source)


class CodebaseContextGraph:
    """Multi-file AST symbol graph + dependency edges + lexical BM25 retriever."""

    def __init__(self) -> None:
        self.files: Dict[str, FileIndexEntry] = {}
        self.symbol_map: Dict[str, List[SymbolDef]] = defaultdict(list)
        self.reverse_dependents: Dict[str, Set[str]] = defaultdict(set)
        self.all_symbols: List[SymbolDef] = []

    @classmethod
    def from_directory(cls, repo_root: Path, max_files: int = 2500) -> "CodebaseContextGraph":
        graph = cls()
        root = repo_root.resolve()
        if not root.exists():
            return graph

        candidates: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _IGNORE_DIRS]
            for fn in filenames:
                p = Path(dirpath) / fn
                if p.suffix.lower() in _SUPPORTED_EXTS:
                    candidates.append(p)
                    if len(candidates) >= max_files:
                        break
            if len(candidates) >= max_files:
                break

        workers = max(2, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            entries = list(pool.map(lambda p: _index_single_path(root, p), candidates))

        for entry in entries:
            if entry is not None:
                graph.add_file_entry(entry)
        return graph

    @classmethod
    def from_in_memory_files(cls, files: Dict[str, str]) -> "CodebaseContextGraph":
        graph = cls()
        for rel_path, content in files.items():
            if rel_path.endswith(".py"):
                entry = _extract_python_file(rel_path, content)
            else:
                entry = _extract_generic_file(rel_path, content)
            graph.add_file_entry(entry)
        return graph

    def add_file_entry(self, entry: FileIndexEntry) -> None:
        self.files[entry.rel_path] = entry
        for sym in entry.symbols:
            self.symbol_map[sym.name].append(sym)
            self.all_symbols.append(sym)
        for imp in entry.imports:
            mod_tail = imp.split(".")[-1].split("/")[-1]
            self.reverse_dependents[mod_tail].add(entry.rel_path)

    def detect_circular_dependencies(self, changed_files: Sequence[str]) -> List[Tuple[str, str]]:
        """Detect direct A <-> B mutual import cycles involving changed files."""
        cycles: List[Tuple[str, str]] = []
        for fpath in changed_files:
            entry = self.files.get(fpath)
            if not entry:
                continue
            stem = Path(fpath).stem
            for imp in entry.imports:
                imp_tail = imp.split(".")[-1].split("/")[-1]
                for other_path, other_entry in self.files.items():
                    if other_path == fpath:
                        continue
                    if Path(other_path).stem == imp_tail:
                        if any(o_imp.split(".")[-1].split("/")[-1] == stem for o_imp in other_entry.imports):
                            pair = tuple(sorted((fpath, other_path)))
                            if pair not in cycles:
                                cycles.append(pair)  # type: ignore[arg-type]
        return cycles

    def retrieve_context_for_diffs(
        self, file_diffs: Sequence[FileDiff], max_refs: int = 12
    ) -> List[ContextReference]:
        """Pull cross-file callers, callees, imported symbols, and BM25 matches."""
        if not self.all_symbols:
            return []

        changed_paths = {fd.file_path for fd in file_diffs}
        query_idents: Set[str] = set()
        for fd in file_diffs:
            query_idents.update(fd.referenced_identifiers)

        refs: List[ContextReference] = []
        seen_keys: Set[Tuple[str, str, int]] = set()

        def _push(sym: SymbolDef, relation: str) -> None:
            key = (sym.file_path, sym.name, sym.line)
            if key in seen_keys or sym.file_path in changed_paths:
                return
            seen_keys.add(key)
            refs.append(
                ContextReference(
                    file_path=sym.file_path,
                    symbol_name=sym.name,
                    relation=relation,  # type: ignore[arg-type]
                    line=sym.line,
                    snippet=sym.snippet[:650],
                )
            )

        # 1. Direct symbol definitions referenced inside the diff (callees / interfaces)
        for ident in sorted(query_idents):
            for sym in self.symbol_map.get(ident, []):
                _push(sym, "defines")
                if len(refs) >= max_refs:
                    return refs

        # 2. Cross-file callers referencing changed file stems or symbols
        changed_stems = {Path(p).stem for p in changed_paths}
        for stem in changed_stems:
            for dep_path in self.reverse_dependents.get(stem, set()):
                dep_entry = self.files.get(dep_path)
                if not dep_entry:
                    continue
                for sym in dep_entry.symbols:
                    if sym.calls & query_idents or stem in dep_entry.imports:
                        _push(sym, "caller")
                        if len(refs) >= max_refs:
                            return refs

        # 3. Lexical BM25 similarity fallback for remaining budget
        remaining = max_refs - len(refs)
        if remaining > 0 and query_idents:
            scored = _bm25_rank_symbols(self.all_symbols, query_idents)
            for sym in scored:
                _push(sym, "similar")
                if len(refs) >= max_refs:
                    break

        return refs


def _bm25_rank_symbols(symbols: Sequence[SymbolDef], query_tokens: Set[str]) -> List[SymbolDef]:
    corpus = [_TOKEN_RE.findall(f"{s.name} {s.signature} {s.snippet}") for s in symbols]
    n = len(corpus)
    if n == 0:
        return []
    df: Counter[str] = Counter()
    for doc in corpus:
        for tok in set(doc):
            df[tok] += 1
    avgdl = sum(len(d) for d in corpus) / n or 1.0
    q_lower = {t.lower() for t in query_tokens}

    ranked: List[Tuple[float, SymbolDef]] = []
    for sym, doc in zip(symbols, corpus):
        tf = Counter(t.lower() for t in doc)
        score = 0.0
        norm = 1.5 * (0.25 + 0.75 * (len(doc) / avgdl))
        for qt in q_lower:
            freq = tf.get(qt, 0)
            if freq:
                idf = math.log(1.0 + (n - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                score += idf * (freq * 2.5) / (freq + norm)
        if score > 0:
            ranked.append((score, sym))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in ranked]
