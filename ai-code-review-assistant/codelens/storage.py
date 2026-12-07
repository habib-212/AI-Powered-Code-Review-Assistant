"""SQLite persistence for code review reports, quality metrics over time, and training runs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from codelens.config import settings
from codelens.models import DashboardSummary, QualityTrendPoint, ReviewReport


class ReviewStore:
    """Stores code review history and QLoRA training telemetry in SQLite."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or settings.data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "codelens.sqlite3"
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    review_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    repo_name TEXT NOT NULL,
                    pr_number INTEGER,
                    pr_title TEXT NOT NULL,
                    author TEXT NOT NULL,
                    vcs_provider TEXT NOT NULL,
                    quality_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    critical_count INTEGER NOT NULL,
                    high_count INTEGER NOT NULL,
                    security_count INTEGER NOT NULL,
                    architecture_count INTEGER NOT NULL,
                    total_findings INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS training_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def save_review(self, report: ReviewReport) -> None:
        crit = sum(1 for f in report.findings if f.severity == "critical")
        high = sum(1 for f in report.findings if f.severity == "high")
        sec = sum(1 for f in report.findings if f.category == "security")
        arch = sum(1 for f in report.findings if f.category == "architecture")

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO reviews (
                    review_id, created_at, repo_name, pr_number, pr_title, author,
                    vcs_provider, quality_score, risk_level, critical_count, high_count,
                    security_count, architecture_count, total_findings, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.review_id,
                    report.created_at,
                    report.repo_name,
                    report.pr_number,
                    report.pr_title,
                    report.author,
                    report.vcs_provider,
                    report.quality_score,
                    report.risk_level,
                    crit,
                    high,
                    sec,
                    arch,
                    len(report.findings),
                    report.model_dump_json(),
                ),
            )

    def record_training_run(self, summary: Dict[str, Any]) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO training_runs (run_id, created_at, payload_json) VALUES (?, ?, ?)",
                (summary["run_id"], summary["created_at"], json.dumps(summary)),
            )

    def list_reviews(self, limit: int = 50) -> List[ReviewReport]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT payload_json FROM reviews ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [ReviewReport.model_validate_json(r[0]) for r in rows]

    def list_training_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT payload_json FROM training_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get_dashboard_summary(self, repo_filter: str | None = None) -> DashboardSummary:
        with sqlite3.connect(self.db_path) as conn:
            if repo_filter:
                rows = conn.execute(
                    """
                    SELECT review_id, created_at, repo_name, pr_title, quality_score,
                           critical_count, high_count, security_count, architecture_count,
                           total_findings, payload_json
                    FROM reviews WHERE repo_name = ? ORDER BY created_at ASC
                    """,
                    (repo_filter,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT review_id, created_at, repo_name, pr_title, quality_score,
                           critical_count, high_count, security_count, architecture_count,
                           total_findings, payload_json
                    FROM reviews ORDER BY created_at ASC
                    """
                ).fetchall()

        trend: List[QualityTrendPoint] = []
        repos = set()
        total_findings = 0
        sec_findings = 0
        arch_findings = 0
        score_sum = 0.0
        recent: List[ReviewReport] = []

        for r in rows:
            repos.add(r[2])
            score_sum += float(r[4])
            sec_findings += int(r[7])
            arch_findings += int(r[8])
            total_findings += int(r[9])
            trend.append(
                QualityTrendPoint(
                    review_id=r[0],
                    created_at=r[1],
                    repo_name=r[2],
                    pr_title=r[3],
                    quality_score=float(r[4]),
                    critical_count=int(r[5]),
                    high_count=int(r[6]),
                    security_count=int(r[7]),
                    architecture_count=int(r[8]),
                )
            )
            recent.append(ReviewReport.model_validate_json(r[10]))

        recent.reverse()
        n = len(rows)
        return DashboardSummary(
            total_reviews=n,
            avg_quality_score=round(score_sum / n, 1) if n else 100.0,
            total_findings=total_findings,
            security_findings=sec_findings,
            architecture_findings=arch_findings,
            repos_tracked=len(repos),
            trend=trend[-40:],
            recent_reviews=recent[:20],
            training_runs=self.list_training_runs(),
        )
