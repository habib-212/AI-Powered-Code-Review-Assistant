"""Bitbucket Cloud Pull Request Webhook & REST API integration."""

from __future__ import annotations

import hashlib
import hmac
from typing import Dict, Optional

import httpx

from codelens.config import settings
from codelens.models import ReviewReport
from codelens.vcs.base import VCSProvider, VCSPullRequestEvent, format_pr_markdown_summary


class BitbucketProvider(VCSProvider):
    name = "bitbucket"

    def verify_webhook(self, payload: bytes, headers: Dict[str, str]) -> bool:
        secret = settings.bitbucket_webhook_secret
        if not secret:
            return True
        sig = headers.get("x-hub-signature", "")
        if not sig.startswith("sha256="):
            return False
        expected = "sha256=" + hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig)

    def parse_pull_request_event(self, payload: dict, headers: Dict[str, str]) -> Optional[VCSPullRequestEvent]:
        event_key = headers.get("x-event-key", "pullrequest:created")
        if not event_key.startswith("pullrequest:"):
            return None
        pr = payload.get("pullrequest", {})
        repo = payload.get("repository", {}).get("full_name", "workspace/repo")
        return VCSPullRequestEvent(
            provider="bitbucket",
            repo_name=repo,
            pr_number=int(pr.get("id", 0)),
            pr_title=pr.get("title", "Bitbucket PR"),
            author=pr.get("author", {}).get("display_name", "unknown"),
            base_branch=pr.get("destination", {}).get("branch", {}).get("name", "main"),
            head_branch=pr.get("source", {}).get("branch", {}).get("name", "feature"),
            diff_url=pr.get("links", {}).get("diff", {}).get("href", ""),
            api_base="https://api.bitbucket.org/2.0",
            raw_diff=payload.get("diff_text", ""),
        )

    async def fetch_diff(self, event: VCSPullRequestEvent) -> str:
        if event.raw_diff:
            return event.raw_diff
        url = event.diff_url or f"https://api.bitbucket.org/2.0/repositories/{event.repo_name}/pullrequests/{event.pr_number}/diff"
        headers = {"Authorization": f"Bearer {settings.bitbucket_token}"} if settings.bitbucket_token else {}
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.text

    async def post_review_summary(self, event: VCSPullRequestEvent, report: ReviewReport) -> bool:
        if not settings.bitbucket_token or not settings.post_vcs_comments:
            return False
        url = f"https://api.bitbucket.org/2.0/repositories/{event.repo_name}/pullrequests/{event.pr_number}/comments"
        headers = {"Authorization": f"Bearer {settings.bitbucket_token}"}
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                url,
                headers=headers,
                json={"content": {"raw": format_pr_markdown_summary(report)}},
            )
            return resp.status_code in {200, 201}
