import unittest

from codelens.diff_parser import parse_unified_diff
from codelens.static_analyzer import analyze_diffs_deterministic


class TestStaticAnalyzer(unittest.TestCase):
    def test_flags_sql_injection_and_async_blocking(self):
        diff = (
            "diff --git a/app/routes.py b/app/routes.py\n"
            "+++ b/app/routes.py\n"
            "@@ -1,2 +1,9 @@\n"
            "+def find_user(cur, email):\n"
            "+    return cur.execute(f\"SELECT * FROM users WHERE email = '{email}'\")\n"
            "+\n"
            "+async def fetch_external(url):\n"
            "+    return requests.get(url, verify=False)\n"
        )
        diffs = parse_unified_diff(diff)
        findings = analyze_diffs_deterministic(diffs)
        titles = " | ".join(f.title for f in findings)
        self.assertIn("SQL Injection", titles)
        self.assertIn("Blocking `requests.get()`", titles)
        self.assertIn("TLS certificate verification disabled", titles)
        self.assertTrue(all(f.suggested_fix for f in findings))


if __name__ == "__main__":
    unittest.main()
