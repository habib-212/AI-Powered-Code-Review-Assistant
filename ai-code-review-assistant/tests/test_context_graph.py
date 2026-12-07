import unittest

from codelens.context_graph import CodebaseContextGraph
from codelens.diff_parser import parse_unified_diff


class TestContextGraph(unittest.TestCase):
    def test_cross_file_caller_and_callee_retrieval(self):
        repo_files = {
            "auth/tokens.py": (
                "def verify_jwt(token: str) -> dict:\n"
                "    return {'user_id': 1}\n"
            ),
            "api/orders.py": (
                "from auth.tokens import verify_jwt\n"
                "def create_order(token: str, item_id: int):\n"
                "    user = verify_jwt(token)\n"
                "    return {'user': user, 'item': item_id}\n"
            ),
            "billing/charge.py": (
                "from api.orders import create_order\n"
                "def checkout(token: str):\n"
                "    return create_order(token, 99)\n"
            ),
        }
        graph = CodebaseContextGraph.from_in_memory_files(repo_files)
        diff = (
            "diff --git a/api/orders.py b/api/orders.py\n"
            "+++ b/api/orders.py\n"
            "@@ -2,3 +2,4 @@\n"
            " def create_order(token: str, item_id: int):\n"
            "+    user = verify_jwt(token)\n"
        )
        diffs = parse_unified_diff(diff)
        refs = graph.retrieve_context_for_diffs(diffs, max_refs=6)
        ref_files = {r.file_path for r in refs}
        self.assertIn("auth/tokens.py", ref_files)
        self.assertIn("billing/charge.py", ref_files)

    def test_detects_circular_imports(self):
        repo_files = {
            "a_mod.py": "from b_mod import helper_b\ndef helper_a(): return 1\n",
            "b_mod.py": "from a_mod import helper_a\ndef helper_b(): return 2\n",
        }
        graph = CodebaseContextGraph.from_in_memory_files(repo_files)
        cycles = graph.detect_circular_dependencies(["a_mod.py"])
        self.assertEqual(len(cycles), 1)


if __name__ == "__main__":
    unittest.main()
