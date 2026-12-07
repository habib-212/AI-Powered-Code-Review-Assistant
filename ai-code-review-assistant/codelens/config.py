"""Configuration and hardware-aware training/inference profiles for CodeLens AI."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class TrainingHardwarePlan:
    """Hardware-tuned QLoRA hyperparameters maximizing available GPU/CPU/RAM."""

    profile_name: str
    base_model: str
    use_cuda: bool
    use_4bit: bool
    compute_dtype: str  # "float16" | "bfloat16" | "float32"
    max_seq_length: int
    per_device_batch_size: int
    gradient_accumulation_steps: int
    lora_r: int
    lora_alpha: int
    learning_rate: float
    num_epochs: int
    optim: str
    gradient_checkpointing: bool
    dataloader_num_workers: int
    dataset_num_proc: int
    gpu_name: Optional[str]
    vram_total_mb: Optional[float]


def detect_gpu_specs() -> tuple[Optional[str], Optional[float], Optional[str]]:
    """Return (gpu_name, total_vram_mb, compute_cap) via torch or nvidia-smi."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_mb = round(props.total_memory / (1024 * 1024), 1)
            cap = f"{props.major}.{props.minor}"
            return props.name, vram_mb, cap
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            name, vram = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            return name, float(vram), None
    except Exception:
        pass
    return None, None, None


def build_training_plan(profile_override: Optional[str] = None, model_override: Optional[str] = None) -> TrainingHardwarePlan:
    """Select the highest-capacity QLoRA training setup supported by the machine."""
    cores = max(2, os.cpu_count() or 4)
    gpu_name, vram_mb, cap = detect_gpu_specs()
    req_profile = (profile_override or os.getenv("TRAINING_PROFILE", "auto")).lower().strip()
    req_model = (model_override or os.getenv("BASE_CODER_MODEL", "auto")).strip()

    # Turing (e.g., GTX 1650 SM 7.5) accelerates FP16, while Ampere+ (SM >= 8.0) supports BF16
    supports_bf16 = False
    if cap:
        try:
            supports_bf16 = float(cap) >= 8.0
        except ValueError:
            supports_bf16 = False

    if req_profile == "cpu" or vram_mb is None:
        return TrainingHardwarePlan(
            profile_name="cpu",
            base_model="Qwen/Qwen2.5-Coder-0.5B-Instruct" if req_model == "auto" else req_model,
            use_cuda=False,
            use_4bit=False,
            compute_dtype="float32",
            max_seq_length=1024,
            per_device_batch_size=1,
            gradient_accumulation_steps=8,
            lora_r=16,
            lora_alpha=32,
            learning_rate=2e-4,
            num_epochs=3,
            optim="adamw_torch",
            gradient_checkpointing=True,
            dataloader_num_workers=max(1, cores // 2),
            dataset_num_proc=cores,
            gpu_name=gpu_name,
            vram_total_mb=vram_mb,
        )

    if req_profile == "high_vram" or (req_profile == "auto" and vram_mb >= 12000):
        default_model = "Qwen/Qwen2.5-Coder-7B-Instruct" if vram_mb < 22000 else "Qwen/Qwen2.5-Coder-14B-Instruct"
        return TrainingHardwarePlan(
            profile_name="high_vram",
            base_model=default_model if req_model == "auto" else req_model,
            use_cuda=True,
            use_4bit=True,
            compute_dtype="bfloat16" if supports_bf16 else "float16",
            max_seq_length=2048,
            per_device_batch_size=2,
            gradient_accumulation_steps=8,
            lora_r=64,
            lora_alpha=128,
            learning_rate=1.5e-4,
            num_epochs=3,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            dataloader_num_workers=min(8, cores),
            dataset_num_proc=cores,
            gpu_name=gpu_name,
            vram_total_mb=vram_mb,
        )

    if req_profile == "gtx1650_ultra" or (req_profile == "auto" and 5500 <= vram_mb < 12000):
        # Pushes 3B Qwen2.5-Coder at 4-bit NF4 + paged_adamw_8bit + gradient checkpointing
        return TrainingHardwarePlan(
            profile_name="gtx1650_ultra" if vram_mb < 5500 else "mid_vram",
            base_model="Qwen/Qwen2.5-Coder-3B-Instruct" if req_model == "auto" else req_model,
            use_cuda=True,
            use_4bit=True,
            compute_dtype="bfloat16" if supports_bf16 else "float16",
            max_seq_length=1280 if vram_mb < 5500 else 2048,
            per_device_batch_size=1,
            gradient_accumulation_steps=16,
            lora_r=32,
            lora_alpha=64,
            learning_rate=2e-4,
            num_epochs=3,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            dataloader_num_workers=min(4, cores),
            dataset_num_proc=cores,
            gpu_name=gpu_name,
            vram_total_mb=vram_mb,
        )

    # Default for 4 GB VRAM (GTX 1650): maximizes sequence length, LoRA rank=32, all linear layers, and 8 CPU workers
    return TrainingHardwarePlan(
        profile_name="gtx1650_max",
        base_model="Qwen/Qwen2.5-Coder-1.5B-Instruct" if req_model == "auto" else req_model,
        use_cuda=True,
        use_4bit=True,
        compute_dtype="float16",
        max_seq_length=1536,
        per_device_batch_size=1,
        gradient_accumulation_steps=16,
        lora_r=32,
        lora_alpha=64,
        learning_rate=2e-4,
        num_epochs=3,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        dataloader_num_workers=min(4, cores),
        dataset_num_proc=cores,
        gpu_name=gpu_name,
        vram_total_mb=vram_mb,
    )


@dataclass
class Settings:
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8001"))
    data_dir: Path = Path(os.getenv("DATA_DIR", "./data"))
    lora_output_dir: Path = Path(os.getenv("LORA_OUTPUT_DIR", "./data/adapters/codelens-qlora"))

    review_provider: str = os.getenv("REVIEW_PROVIDER", "auto")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")

    github_token: str = os.getenv("GITHUB_TOKEN", "")
    github_webhook_secret: str = os.getenv("GITHUB_WEBHOOK_SECRET", "")
    gitlab_token: str = os.getenv("GITLAB_TOKEN", "")
    gitlab_webhook_secret: str = os.getenv("GITLAB_WEBHOOK_SECRET", "")
    gitlab_base_url: str = os.getenv("GITLAB_BASE_URL", "https://gitlab.com")
    bitbucket_token: str = os.getenv("BITBUCKET_TOKEN", "")
    bitbucket_webhook_secret: str = os.getenv("BITBUCKET_WEBHOOK_SECRET", "")
    post_vcs_comments: bool = os.getenv("POST_VCS_COMMENTS", "false").lower() in {"1", "true", "yes"}


settings = Settings()
