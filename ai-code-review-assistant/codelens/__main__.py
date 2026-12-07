"""CLI entrypoint for CodeLens AI (`serve`, `review`, `train`, `eval`, `hardware`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from codelens.config import build_training_plan, settings
from codelens.models import DiffReviewRequest
from codelens.reviewer import run_code_review
from codelens.vcs.local_git import get_local_git_diff

console = Console()


async def _cli_review(repo_path: str, target: str, provider: str | None) -> None:
    diff_text = get_local_git_diff(repo_path, target)
    if not diff_text.strip():
        console.print("[yellow]No changes found for git target.[/yellow]")
        return

    report = await run_code_review(
        DiffReviewRequest(
            repo_name=Path(repo_path).resolve().name,
            pr_title=f"CLI Review ({target})",
            vcs_provider="local",
            repo_path=repo_path,
            diff_text=diff_text,
            provider_override=provider,
        )
    )

    console.print(
        Panel.fit(
            f"[bold cyan]CodeLens AI Review[/bold cyan] • Score: [bold green]{report.quality_score}/100[/bold green] "
            f"• Risk: [yellow]{report.risk_level.upper()}[/yellow] • Model: {report.model_used}"
        )
    )
    console.print(report.summary)

    if report.findings:
        table = Table(title=f"Actionable Findings ({len(report.findings)})")
        table.add_column("Sev", style="red", width=9)
        table.add_column("Category", style="cyan", width=13)
        table.add_column("Location", style="green")
        table.add_column("Finding & Suggested Fix", style="white")
        for f in report.findings:
            detail = f"[bold]{f.title}[/bold]\n{f.rationale}"
            if f.suggested_fix:
                detail += f"\n[dim]Fix: {f.suggested_fix}[/dim]"
            table.add_row(f.severity.upper(), f.category, f"{f.file_path}:{f.line}", detail)
        console.print(table)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="codelens", description="CodeLens AI Code Review Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start FastAPI Dashboard & Webhook Server")
    serve_p.add_argument("--host", default=settings.host)
    serve_p.add_argument("--port", type=int, default=settings.port)

    rev_p = sub.add_parser("review", help="Review local git repo changes")
    rev_p.add_argument("--repo", default=".")
    rev_p.add_argument("--target", default="HEAD")
    rev_p.add_argument("--provider", default=None)

    train_p = sub.add_parser("train", help="Run QLoRA fine-tuning using max GPU/CPU resources")
    train_p.add_argument("--profile", default=None)
    train_p.add_argument("--model", default=None)
    train_p.add_argument("--epochs", type=int, default=None)
    train_p.add_argument("--hf-limit", type=int, default=160)
    train_p.add_argument("--mine-repo", action="append", default=[])

    sub.add_parser("eval", help="Evaluate fine-tuned LoRA adapter")
    sub.add_parser("hardware", help="Show detected GPU/CPU specs and training plan")

    args = parser.parse_args(argv)

    if args.command == "serve":
        uvicorn.run("codelens.server:app", host=args.host, port=args.port, reload=False)
    elif args.command == "review":
        asyncio.run(_cli_review(args.repo, args.target, args.provider))
    elif args.command == "train":
        from training.train_lora import run_training

        run_training(
            profile_override=args.profile,
            model_override=args.model,
            epochs_override=args.epochs,
            hf_limit=args.hf_limit,
            mine_repos=[Path(p) for p in args.mine_repo],
        )
    elif args.command == "eval":
        from training.eval_reviewer import evaluate_adapter

        evaluate_adapter()
    elif args.command == "hardware":
        plan = build_training_plan()
        console.print(json.dumps(plan.__dict__, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
