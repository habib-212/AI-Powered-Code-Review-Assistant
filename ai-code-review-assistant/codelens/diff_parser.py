"""Unified diff parser tracking file paths, hunks, added line numbers, and changed identifiers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set

_DIFF_HEADER_RE = re.compile(r"^\+\+\+ b/(.+)$")
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@(.*)$")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


@dataclass
class AddedLine:
    line_no: int
    content: str


@dataclass
class DiffHunk:
    start_line: int
    header_context: str
    raw_lines: List[str] = field(default_factory=list)
    added_lines: List[AddedLine] = field(default_factory=list)


@dataclass
class FileDiff:
    file_path: str
    hunks: List[DiffHunk] = field(default_factory=list)
    lines_added: int = 0
    lines_removed: int = 0

    @property
    def referenced_identifiers(self) -> Set[str]:
        idents: Set[str] = set()
        for hunk in self.hunks:
            idents.update(_IDENT_RE.findall(hunk.header_context))
            for line in hunk.raw_lines:
                if line.startswith(("+", " ")):
                    idents.update(_IDENT_RE.findall(line[1:]))
        return idents


def parse_unified_diff(diff_text: str) -> List[FileDiff]:
    """Parse standard git unified diff output into structured FileDiff objects."""
    files: List[FileDiff] = []
    current_file: FileDiff | None = None
    current_hunk: DiffHunk | None = None
    new_line_cursor = 0

    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            current_hunk = None
            parts = raw.split(" b/", 1)
            path = parts[1].strip() if len(parts) == 2 else "unknown"
            current_file = FileDiff(file_path=path)
            files.append(current_file)
            continue

        header_match = _DIFF_HEADER_RE.match(raw)
        if header_match:
            path = header_match.group(1).strip()
            if current_file is None or current_file.file_path == "unknown":
                if current_file is None:
                    current_file = FileDiff(file_path=path)
                    files.append(current_file)
                else:
                    current_file.file_path = path
            continue

        if raw.startswith("--- "):
            continue

        hunk_match = _HUNK_HEADER_RE.match(raw)
        if hunk_match:
            if current_file is None:
                current_file = FileDiff(file_path="patch.diff")
                files.append(current_file)
            start_line = int(hunk_match.group(1))
            ctx = hunk_match.group(3).strip()
            new_line_cursor = start_line
            current_hunk = DiffHunk(start_line=start_line, header_context=ctx)
            current_file.hunks.append(current_hunk)
            continue

        if current_hunk is not None and current_file is not None:
            current_hunk.raw_lines.append(raw)
            if raw.startswith("+"):
                current_file.lines_added += 1
                current_hunk.added_lines.append(AddedLine(line_no=new_line_cursor, content=raw[1:]))
                new_line_cursor += 1
            elif raw.startswith("-"):
                current_file.lines_removed += 1
            elif raw.startswith(" ") or raw == "":
                new_line_cursor += 1

    # Handle raw snippet/diff pasted without git headers
    if not files and diff_text.strip():
        fd = FileDiff(file_path="submitted_snippet.py", lines_added=len(diff_text.splitlines()))
        hunk = DiffHunk(
            start_line=1,
            header_context="",
            raw_lines=[f"+{line}" for line in diff_text.splitlines()],
            added_lines=[
                AddedLine(line_no=i + 1, content=line)
                for i, line in enumerate(diff_text.splitlines())
            ],
        )
        fd.hunks.append(hunk)
        files.append(fd)

    return files
