"""GitLab Merge Request Webhook & REST API integration."""

from __future__ import annotations

import hmac
from typing import Dict, Optional
from urllib.parse import quote

import httpx

from codelens.config import settings
from codelens.models import ReviewReport
from codelens.vcs.base import VCSProvider, VCSPullRequestEvent, format_pr_markdown_summary


class GitLabProvider(VCSProvider):
    name = "gitlab"

    def verify_webhook(self, payload: bytes, headers: Dict[str, str]) -> bool:
        secret = settings.gitlab_webhook_secret
        if not secret:
            return True
        token = headers.get("x-gitlab-token", "")
        return hmac.compare_digest(secret, token)

    def parse_pull_request_event(self, payload: dict, headers: Dict[str, str]) -> Optional[VCSPullRequestEvent]:
        if payload.get("object_kind") != "merge_request":
            return None
        attrs = payload.get("object_attributes", {})
        action = attrs.get("action", "open")
        if action not in {"open", "update", "reopen"}:
            return None

        repo = payload.get("project", {}).get("path_with_namespace", "unknown/project")
        return VCSPullRequestEvent(
            provider="gitlab",
            repo_name=repo,
            pr_number=int(attrs.get("iid", 0)),
            pr_title=attrs.get("title", "Merge Request"),
            author=payload.get("user", {}).get("username", "unknown"),
            base_branch=attrs.get("target_branch", "main"),
            head_branch=attrs.get("source_branch", "feature"),
            api_base=settings.gitlab_base_url.rstrip("/"),
            head_sha=attrs.get("last_commit", {}).get("id", ""),
            raw_diff=payload.get("diff_text", ""),
        )

    async def fetch_diff(self, event: VCSPullRequestEvent) -> str:
        if event.raw_diff:
            return event.raw_diff
        proj = quote(event.repo_name, safe="")
        url = f"{settings.gitlab_base_url.rstrip('/')}/api/v4/projects/{proj}/merge_requests/{event.pr_number}/changes"
        headers = {"PRIVATE-TOKEN": settings.gitlab_token} if settings.gitlab_token else {}
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            changes = resp.json().get("changes", [])
            chunks = []
            for ch in changes:
                path = ch.get("new_path") or ch.get("old_path") or "file"
                chunks.append(f"diff --git a/{path} b/{path}\n+++ b/{path}\n{ch.get('diff', '')}")
            return "\n".join(chunks)

    async def post_review_summary(self, event: VCSPullRequestEvent, report: ReviewReport) -> bool:
        if not settings.gitlab_token or not settings.post_vcs_comments:
            return False
        proj = quote(event.repo_name, safe="")
        url = f"{settings.gitlab_base_url.rstrip('/')}/api/v4/projects/{proj}/merge_requests/{event.pr_number}/notes"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                url,
                headers={"PRIVATE-TOKEN": settings.gitlab_token},
                json={"body": format_pr_markdown_summary(report)},
            )
            return resp.status_code in {200, 201}
