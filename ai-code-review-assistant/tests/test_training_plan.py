import tempfile
import unittest
from pathlib import Path

from codelens.config import build_training_plan
from training.prepare_dataset import prepare_datasets


class TestTrainingPipeline(unittest.TestCase):
    def test_training_plan_builds_valid_config(self):
        plan = build_training_plan(profile_override="gtx1650_max")
        self.assertEqual(plan.profile_name, "gtx1650_max")
        self.assertEqual(plan.base_model, "Qwen/Qwen2.5-Coder-1.5B-Instruct")
        self.assertEqual(plan.lora_r, 32)
        self.assertGreaterEqual(plan.dataset_num_proc, 2)

    def test_dataset_preparation_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr, val, n_tr, n_val = prepare_datasets(Path(tmp), hf_limit=0)
            self.assertTrue(tr.exists())
            self.assertTrue(val.exists())
            self.assertGreater(n_tr, 20)
            self.assertGreater(n_val, 3)


if __name__ == "__main__":
    unittest.main()
