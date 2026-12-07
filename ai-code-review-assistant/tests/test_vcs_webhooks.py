import hashlib
import hmac
import unittest

from codelens.config import settings
from codelens.vcs.github import GitHubProvider
from codelens.vcs.gitlab import GitLabProvider


class TestVCSWebhooks(unittest.TestCase):
    def test_github_hmac_verification_and_parse(self):
        orig = settings.github_webhook_secret
        settings.github_webhook_secret = "topsecret"
        try:
            body = b'{"action":"opened","number":42,"repository":{"full_name":"org/repo"},"pull_request":{"number":42,"title":"Fix auth","user":{"login":"dev"},"base":{"ref":"main"},"head":{"ref":"fix","sha":"abc"}}}'
            sig = "sha256=" + hmac.new(b"topsecret", body, hashlib.sha256).hexdigest()
            gh = GitHubProvider()
            self.assertTrue(gh.verify_webhook(body, {"x-hub-signature-256": sig}))
            self.assertFalse(gh.verify_webhook(body, {"x-hub-signature-256": "sha256=bad"}))

            import json

            ev = gh.parse_pull_request_event(json.loads(body), {"x-github-event": "pull_request"})
            self.assertIsNotNone(ev)
            assert ev is not None
            self.assertEqual(ev.pr_number, 42)
            self.assertEqual(ev.repo_name, "org/repo")
        finally:
            settings.github_webhook_secret = orig

    def test_gitlab_token_and_parse(self):
        orig = settings.gitlab_webhook_secret
        settings.gitlab_webhook_secret = "glsecret"
        try:
            gl = GitLabProvider()
            self.assertTrue(gl.verify_webhook(b"{}", {"x-gitlab-token": "glsecret"}))
            self.assertFalse(gl.verify_webhook(b"{}", {"x-gitlab-token": "wrong"}))
            ev = gl.parse_pull_request_event(
                {
                    "object_kind": "merge_request",
                    "project": {"path_with_namespace": "team/svc"},
                    "user": {"username": "alice"},
                    "object_attributes": {"iid": 7, "title": "Refactor DB", "action": "open", "target_branch": "main", "source_branch": "feat"},
                },
                {},
            )
            self.assertIsNotNone(ev)
            assert ev is not None
            self.assertEqual(ev.pr_number, 7)
        finally:
            settings.gitlab_webhook_secret = orig


if __name__ == "__main__":
    unittest.main()
