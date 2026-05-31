"""
Local distilled-router inference — loads the LoRA adapter on top of the base
model and classifies intent. Drop-in replacement for the API router call,
realising the "降本提速" goal (no API call in the agent loop).

Used by the A/B harness and (optionally) by the production router when
config.llm.router_backend == "local".
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

DEFAULT_ADAPTER = Path("checkpoints/router_lora/best")
INTENTS = {"simple", "complex", "out_of_scope", "clarify"}


class LocalRouterEngine:
    """Lazy-loading singleton-friendly local router."""

    def __init__(self, adapter_dir: Path | str | None = DEFAULT_ADAPTER,
                 base_model: str | None = None):
        # adapter_dir=None → load base model only (zero-SFT baseline for A/B)
        self.adapter_dir = Path(adapter_dir) if adapter_dir else None
        self.base_model = base_model or os.environ.get(
            "ROUTER_BASE", "/root/models/Qwen3-1.7B")
        self._model = None
        self._tok = None
        self._ready = False

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self._dev == "cuda" else torch.float32

        if self.adapter_dir is not None:
            # SFT mode: base + LoRA adapter
            if not self.adapter_dir.exists():
                raise RuntimeError(
                    f"Router LoRA adapter not found: {self.adapter_dir}\n"
                    "Train it with scripts/train_router_lora.py first."
                )
            from peft import PeftModel
            self._tok = AutoTokenizer.from_pretrained(str(self.adapter_dir),
                                                      trust_remote_code=True)
            base = AutoModelForCausalLM.from_pretrained(
                self.base_model, torch_dtype=dtype, trust_remote_code=True)
            self._model = PeftModel.from_pretrained(base, str(self.adapter_dir))
        else:
            # Base mode: untuned model (zero-SFT baseline)
            self._tok = AutoTokenizer.from_pretrained(self.base_model,
                                                      trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.base_model, torch_dtype=dtype, trust_remote_code=True)

        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._model = self._model.to(self._dev).eval()
        self._ready = True

    def classify(self, query: str, system_prompt: str) -> dict:
        """Return {intent, reason}. Greedy decode, short output."""
        if not self._ready:
            self._load()
        import torch

        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}]
        # enable_thinking=False: Qwen3 routes instantly (no thinking block);
        # ignored by Qwen2.5. max_new_tokens kept small since output is short JSON.
        try:
            prompt = self._tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            prompt = self._tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok(prompt, return_tensors="pt").to(self._dev)

        with torch.no_grad():
            out = self._model.generate(
                **inputs, max_new_tokens=64, do_sample=False,
                pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        text = self._tok.decode(gen, skip_special_tokens=True)
        return _parse_intent(text)

    @property
    def ready(self) -> bool:
        return self._ready


def _parse_intent(raw: str) -> dict:
    # Strip any Qwen3 thinking block before locating the JSON
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL)
    m = re.search(r'\{.*\}', raw, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group())
            if d.get("intent") in INTENTS:
                return {"intent": d["intent"], "reason": d.get("reason", "")}
        except Exception:
            pass
    # Fallback: bare keyword match
    for intent in INTENTS:
        if intent in raw:
            return {"intent": intent, "reason": "keyword-fallback"}
    return {"intent": "clarify", "reason": "parse-failed"}


_engine: LocalRouterEngine | None = None


def get_local_router(adapter_dir: Path | str = DEFAULT_ADAPTER) -> LocalRouterEngine:
    global _engine
    if _engine is None:
        _engine = LocalRouterEngine(adapter_dir)
    return _engine
