"""Resource-maximizing QLoRA fine-tuning script for code review LLMs."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from codelens.config import build_training_plan, settings
from codelens.storage import ReviewStore
from training.prepare_dataset import prepare_datasets


def run_training(
    profile_override: str | None = None,
    model_override: str | None = None,
    epochs_override: int | None = None,
    dataset_dir: Path = Path("./data/datasets"),
    output_dir: Path | None = None,
    hf_limit: int = 160,
    mine_repos: list[Path] | None = None,
) -> dict:
    """Execute QLoRA SFT fine-tuning using maximum safe GPU/CPU/RAM capacity."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    plan = build_training_plan(profile_override, model_override)
    epochs = epochs_override or plan.num_epochs
    adapter_dir = (output_dir or settings.lora_output_dir).resolve()
    adapter_dir.mkdir(parents=True, exist_ok=True)

    train_path = dataset_dir / "train.jsonl"
    val_path = dataset_dir / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        train_path, val_path, n_tr, n_val = prepare_datasets(
            dataset_dir, mine_repos=mine_repos, hf_limit=hf_limit
        )
    else:
        n_tr = sum(1 for _ in train_path.open("r", encoding="utf-8"))
        n_val = sum(1 for _ in val_path.open("r", encoding="utf-8"))

    print(
        f"[CodeLens QLoRA] Profile={plan.profile_name} | Base={plan.base_model} | "
        f"GPU={plan.gpu_name} ({plan.vram_total_mb} MB) | CPU workers={plan.dataset_num_proc} | "
        f"LoRA r={plan.lora_r} | Seq={plan.max_seq_length} | Samples={n_tr}/{n_val}"
    )

    compute_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[plan.compute_dtype]

    bnb_config = None
    if plan.use_4bit and plan.use_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(plan.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        plan.base_model,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto" if plan.use_cuda else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=plan.lora_r,
        lora_alpha=plan.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    raw_ds = load_dataset(
        "json",
        data_files={"train": str(train_path), "validation": str(val_path)},
    )

    def _to_text(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    formatted = raw_ds.map(_to_text, batched=True, num_proc=plan.dataset_num_proc)

    sft_args = SFTConfig(
        output_dir=str(adapter_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=plan.per_device_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=plan.gradient_accumulation_steps,
        learning_rate=plan.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,
        optim=plan.optim,
        fp16=(plan.compute_dtype == "float16" and plan.use_cuda),
        bf16=(plan.compute_dtype == "bfloat16" and plan.use_cuda),
        gradient_checkpointing=plan.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        dataloader_num_workers=plan.dataloader_num_workers,
        dataset_text_field="text",
        max_length=plan.max_seq_length,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=formatted["train"],
        eval_dataset=formatted["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    if plan.use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    duration_s = round(time.perf_counter() - t0, 2)

    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if plan.use_cuda
        else 0.0
    )

    summary = {
        "run_id": f"qlora_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": plan.profile_name,
        "base_model": plan.base_model,
        "gpu_name": plan.gpu_name or "CPU",
        "peak_vram_mb": peak_vram_mb,
        "lora_r": plan.lora_r,
        "max_seq_length": plan.max_seq_length,
        "train_samples": n_tr,
        "val_samples": n_val,
        "epochs": epochs,
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "duration_s": duration_s,
        "adapter_dir": str(adapter_dir),
    }

    (adapter_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    ReviewStore().record_training_run(summary)
    print("[CodeLens QLoRA] Training Complete:", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune CodeLens QLoRA Code Reviewer")
    parser.add_argument("--profile", default=None, help="auto | gtx1650_max | gtx1650_ultra | high_vram | cpu")
    parser.add_argument("--model", default=None, help="Override HuggingFace base coder model")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--hf-limit", type=int, default=160)
    parser.add_argument("--mine-repo", action="append", default=[])
    args = parser.parse_args()

    run_training(
        profile_override=args.profile,
        model_override=args.model,
        epochs_override=args.epochs,
        hf_limit=args.hf_limit,
        mine_repos=[Path(p) for p in args.mine_repo],
    )


if __name__ == "__main__":
    main()
