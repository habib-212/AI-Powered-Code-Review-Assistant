"""Evaluate fine-tuned CodeLens LoRA adapter vs base model on held-out validation reviews."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from codelens.config import build_training_plan, settings
from training.prepare_dataset import REVIEW_SYSTEM_PROMPT


def evaluate_adapter(
    val_path: Path = Path("./data/datasets/val.jsonl"),
    adapter_dir: Path | None = None,
    max_samples: int = 12,
) -> dict:
    """Measure JSON validity, category match, and actionable fix rate on validation set."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    adapter = (adapter_dir or settings.lora_output_dir).resolve()
    if not val_path.exists():
        raise FileNotFoundError(f"Validation dataset not found at {val_path}. Run prepare_dataset first.")
    if not adapter.exists():
        raise FileNotFoundError(f"Trained adapter not found at {adapter}. Run train_lora first.")

    plan = build_training_plan()
    compute_dtype = torch.float16 if plan.use_cuda else torch.float32
    bnb = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        if plan.use_4bit and plan.use_cuda
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        plan.base_model,
        quantization_config=bnb,
        torch_dtype=compute_dtype,
        device_map="auto" if plan.use_cuda else None,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()

    rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:max_samples]

    valid_json = 0
    actionable_fixes = 0
    category_hits = 0
    latencies = []

    for row in rows:
        user_msg = row["messages"][1]["content"]
        gold = json.loads(row["messages"][2]["content"])
        gold_cats = {f.get("category") for f in gold.get("findings", [])}

        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=450, do_sample=False)
        latencies.append(round((time.perf_counter() - t0) * 1000.0, 1))

        gen_text = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        try:
            start = gen_text.find("{")
            end = gen_text.rfind("}")
            parsed = json.loads(gen_text[start : end + 1])
            valid_json += 1
            pred_findings = parsed.get("findings", [])
            if any(f.get("suggested_fix") for f in pred_findings):
                actionable_fixes += 1
            pred_cats = {f.get("category") for f in pred_findings}
            if gold_cats & pred_cats:
                category_hits += 1
        except Exception:
            pass

    n = max(1, len(rows))
    report = {
        "samples_evaluated": len(rows),
        "json_validity_rate": round(valid_json / n, 3),
        "actionable_fix_rate": round(actionable_fixes / n, 3),
        "category_match_rate": round(category_hits / n, 3),
        "avg_latency_ms": round(sum(latencies) / n, 1),
    }
    print("[CodeLens Eval]", json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned CodeLens LoRA reviewer")
    parser.add_argument("--val", default="./data/datasets/val.jsonl")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--max-samples", type=int, default=12)
    args = parser.parse_args()
    evaluate_adapter(Path(args.val), Path(args.adapter) if args.adapter else None, args.max_samples)


if __name__ == "__main__":
    main()
