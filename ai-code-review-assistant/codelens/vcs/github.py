"""GitHub Webhook & REST API integration."""

from __future__ import annotations

import hashlib
import hmac
from typing import Dict, Optional

import httpx

from codelens.config import settings
from codelens.models import ReviewReport
from codelens.vcs.base import VCSProvider, VCSPullRequestEvent, format_pr_markdown_summary


class GitHubProvider(VCSProvider):
    name = "github"

    def verify_webhook(self, payload: bytes, headers: Dict[str, str]) -> bool:
        secret = settings.github_webhook_secret
        if not secret:
            return True
        sig_header = headers.get("x-hub-signature-256", "")
        if not sig_header.startswith("sha256="):
            return False
        expected = "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig_header)

    def parse_pull_request_event(self, payload: dict, headers: Dict[str, str]) -> Optional[VCSPullRequestEvent]:
        event_type = headers.get("x-github-event", "pull_request")
        if event_type != "pull_request":
            return None
        action = payload.get("action", "")
        if action not in {"opened", "synchronize", "reopened"}:
            return None

        pr = payload.get("pull_request", {})
        repo = payload.get("repository", {}).get("full_name", "unknown/repo")
        return VCSPullRequestEvent(
            provider="github",
            repo_name=repo,
            pr_number=int(pr.get("number", payload.get("number", 0))),
            pr_title=pr.get("title", "Pull Request"),
            author=pr.get("user", {}).get("login", "unknown"),
            base_branch=pr.get("base", {}).get("ref", "main"),
            head_branch=pr.get("head", {}).get("ref", "feature"),
            diff_url=pr.get("diff_url", ""),
            api_base="https://api.github.com",
            head_sha=pr.get("head", {}).get("sha", ""),
            raw_diff=payload.get("diff_text", ""),
        )

    async def fetch_diff(self, event: VCSPullRequestEvent) -> str:
        if event.raw_diff:
            return event.raw_diff
        headers = {"Accept": "application/vnd.github.v3.diff", "User-Agent": "CodeLens-AI"}
        if settings.github_token:
            headers["Authorization"] = f"Bearer {settings.github_token}"

        url = f"https://api.github.com/repos/{event.repo_name}/pulls/{event.pr_number}"
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.text

    async def post_review_summary(self, event: VCSPullRequestEvent, report: ReviewReport) -> bool:
        if not settings.github_token or not settings.post_vcs_comments:
            return False
        url = f"https://api.github.com/repos/{event.repo_name}/issues/{event.pr_number}/comments"
        headers = {
            "Authorization": f"Bearer {settings.github_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "CodeLens-AI",
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, headers=headers, json={"body": format_pr_markdown_summary(report)})
            return resp.status_code in {200, 201}
