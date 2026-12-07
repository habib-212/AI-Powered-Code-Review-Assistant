"""Core AI code review orchestrator combining cross-file context graph, static taint analysis, and fine-tuned/cloud LLMs."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

from codelens.config import build_training_plan, settings
from codelens.context_graph import CodebaseContextGraph
from codelens.diff_parser import FileDiff, parse_unified_diff
from codelens.models import ContextReference, DiffReviewRequest, ReviewFinding, ReviewReport
from codelens.static_analyzer import analyze_diffs_deterministic
from codelens.storage import ReviewStore

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are CodeLens AI, a staff software engineer and application security reviewer. "
    "Analyze the unified diff together with the cross-file repository context. "
    "Avoid trivial style/lint nitpicks. Focus ONLY on architectural issues, cross-file contract breaks, "
    "security vulnerabilities, concurrency bugs, and performance bottlenecks. "
    "Output ONLY valid JSON with keys `summary` (string) and `findings` (array of objects with: "
    "`severity` [critical|high|medium|low|info], `category` [security|architecture|performance|correctness|maintainability], "
    "`file_path`, `line` (int), `title`, `rationale`, `cross_file_impact`, `suggested_fix`, `cwe_id`)."
)


class LocalLoRAReviewer:
    """Lazy-loaded fine-tuned QLoRA adapter for local GPU code review inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._loaded_path: Optional[Path] = None

    def is_available(self) -> bool:
        adapter = settings.lora_output_dir.resolve()
        return (adapter / "adapter_config.json").exists()

    def _ensure_loaded(self):
        adapter = settings.lora_output_dir.resolve()
        with self._lock:
            if self._model is not None and self._loaded_path == adapter:
                return self._model, self._tokenizer

            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            plan = build_training_plan()
            dtype = torch.float16 if plan.use_cuda else torch.float32
            bnb = (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
                if plan.use_4bit and plan.use_cuda
                else None
            )
            self._tokenizer = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)
            base = AutoModelForCausalLM.from_pretrained(
                plan.base_model,
                quantization_config=bnb,
                torch_dtype=dtype,
                device_map="auto" if plan.use_cuda else None,
                trust_remote_code=True,
            )
            self._model = PeftModel.from_pretrained(base, str(adapter))
            self._model.eval()
            self._loaded_path = adapter
            return self._model, self._tokenizer

    def generate(self, prompt: str) -> str:
        import torch

        model, tokenizer = self._ensure_loaded()
        chat = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(chat, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=700, do_sample=False)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


lora_reviewer = LocalLoRAReviewer()


async def _is_ollama_up() -> bool:
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            r = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
            return r.status_code == 200
    except Exception:
        return False


async def _resolve_inference_provider(override: Optional[str]) -> str:
    req = (override or settings.review_provider or "auto").lower().strip()
    if req != "auto":
        return req
    if lora_reviewer.is_available():
        return "local_lora"
    if settings.gemini_api_key:
        return "gemini"
    if settings.anthropic_api_key:
        return "anthropic"
    if settings.openai_api_key:
        return "openai"
    if await _is_ollama_up():
        return "ollama"
    return "static_graph"


def _build_ai_prompt(diff_text: str, refs: List[ContextReference], static_findings: List[ReviewFinding]) -> str:
    ctx_block = (
        "\n".join(
            f"- [{r.relation}] `{r.file_path}:{r.line}` ({r.symbol_name}):\n```python\n{r.snippet}\n```"
            for r in refs
        )
        if refs
        else "No external cross-file symbol references matched."
    )
    static_hint = (
        "\n".join(f"- {f.file_path}:{f.line} [{f.severity}] {f.title}" for f in static_findings)
        if static_findings
        else "None"
    )
    trimmed_diff = diff_text[:10000]
    return (
        f"### Cross-File Repository Context\n{ctx_block}\n\n"
        f"### Pre-Scanned Static/AST Signals (verify & expand with deeper architectural insight)\n{static_hint}\n\n"
        f"### Unified Git Diff\n```diff\n{trimmed_diff}\n```\n\n"
        "Return strict JSON code review findings."
    )


async def _call_llm_review(provider: str, prompt: str) -> Tuple[str, str]:
    """Run the selected AI reviewer and return (raw_text, model_label)."""
    if provider == "local_lora":
        plan = build_training_plan()
        raw = lora_reviewer.generate(prompt)
        return raw, f"local_lora:{plan.base_model}"

    if provider == "gemini" and settings.gemini_api_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.gemini_api_key)
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                temperature=0.15,
            ),
        )
        return (resp.text or ""), f"gemini:{settings.gemini_model}"

    if provider == "openai" and settings.openai_api_key:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model=settings.openai_model,
            temperature=0.15,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or ""), f"openai:{settings.openai_model}"

    if provider == "anthropic" and settings.anthropic_api_key:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        msg = await client.messages.create(
            model=settings.anthropic_model,
            max_tokens=2048,
            temperature=0.15,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in msg.content if getattr(block, "text", None))
        return text, f"anthropic:{settings.anthropic_model}"

    if provider == "ollama":
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                json={
                    "model": settings.ollama_model,
                    "stream": False,
                    "options": {"temperature": 0.15},
                    "messages": [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content", ""), f"ollama:{settings.ollama_model}"

    return "", "ast+context-graph"


def _parse_ai_json(raw: str) -> Tuple[str, List[ReviewFinding]]:
    if not raw:
        return "", []
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        return "", []
    try:
        obj = json.loads(raw[start : end + 1])
        summary = str(obj.get("summary", "")).strip()
        findings: List[ReviewFinding] = []
        for item in obj.get("findings", []):
            try:
                findings.append(ReviewFinding.model_validate(item))
            except Exception:
                continue
        return summary, findings
    except Exception:
        return "", []


def compute_quality_score(findings: List[ReviewFinding], lines_changed: int) -> Tuple[float, str]:
    """Compute a 0-100 quality score and risk level from severity-weighted findings."""
    weights = {"critical": 24.0, "high": 14.0, "medium": 7.0, "low": 2.5, "info": 0.5}
    penalty = sum(weights.get(f.severity, 3.0) for f in findings)
    score = round(max(5.0, min(100.0, 100.0 - penalty)), 1)

    has_crit = any(f.severity == "critical" for f in findings)
    has_high = any(f.severity == "high" for f in findings)
    if has_crit or score < 50:
        risk = "critical"
    elif has_high or score < 72:
        risk = "high"
    elif score < 88:
        risk = "moderate"
    else:
        risk = "low"
    return score, risk


async def run_code_review(
    req: DiffReviewRequest,
    store: ReviewStore | None = None,
    in_memory_repo: Dict[str, str] | None = None,
) -> ReviewReport:
    """Execute full cross-file context + static taint + AI code review and persist metrics."""
    t0 = time.perf_counter()
    file_diffs: List[FileDiff] = parse_unified_diff(req.diff_text)

    if in_memory_repo:
        graph = CodebaseContextGraph.from_in_memory_files(in_memory_repo)
    elif req.repo_path:
        graph = CodebaseContextGraph.from_directory(Path(req.repo_path))
    else:
        graph = CodebaseContextGraph()

    context_refs = graph.retrieve_context_for_diffs(file_diffs, max_refs=10)
    static_findings = analyze_diffs_deterministic(file_diffs, graph=graph)

    provider = await _resolve_inference_provider(req.provider_override)
    model_used = "ast+context-graph"
    ai_summary = ""
    ai_findings: List[ReviewFinding] = []

    if provider != "static_graph":
        try:
            prompt = _build_ai_prompt(req.diff_text, context_refs, static_findings)
            raw_ai, model_used = await _call_llm_review(provider, prompt)
            ai_summary, ai_findings = _parse_ai_json(raw_ai)
        except Exception as exc:
            logger.warning("AI reviewer (%s) failed, using AST+context-graph results: %s", provider, exc)

    # Merge & deduplicate findings by (file_path, line, category)
    merged: List[ReviewFinding] = []
    seen_keys = set()
    for f in static_findings + ai_findings:
        key = (f.file_path, f.line, f.category, f.title[:32].lower())
        if key not in seen_keys:
            seen_keys.add(key)
            merged.append(f)

    sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    merged.sort(key=lambda item: (sev_order.get(item.severity, 5), item.file_path, item.line))

    added = sum(fd.lines_added for fd in file_diffs)
    removed = sum(fd.lines_removed for fd in file_diffs)
    quality_score, risk_level = compute_quality_score(merged, added + removed)

    if not ai_summary:
        if not merged:
            ai_summary = (
                f"Reviewed {len(file_diffs)} file(s) with {len(context_refs)} cross-file symbol reference(s). "
                "No security vulnerabilities or architectural defects detected."
            )
        else:
            ai_summary = (
                f"Detected {len(merged)} actionable issue(s) across {len(file_diffs)} file(s) "
                f"(using {len(context_refs)} cross-file context references)."
            )

    report = ReviewReport(
        review_id=f"rev_{uuid.uuid4().hex[:12]}",
        created_at=datetime.now(timezone.utc).isoformat(),
        repo_name=req.repo_name,
        pr_number=req.pr_number,
        pr_title=req.pr_title,
        author=req.author,
        vcs_provider=req.vcs_provider,
        quality_score=quality_score,
        risk_level=risk_level,  # type: ignore[arg-type]
        files_changed=len(file_diffs),
        lines_added=added,
        lines_removed=removed,
        summary=ai_summary,
        findings=merged,
        context_references=context_refs,
        model_used=model_used,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )

    (store or ReviewStore()).save_review(report)
    return report
