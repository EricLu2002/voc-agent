"""
Training-ready tracing utilities.

Every LLM call goes through llm_call() which records input/output/latency/tokens
in the AgentState trace. The trace is flushed to disk by the API layer.

Prompt assembly also lives here: stable prefix first, dynamic content last
(§3.6 context engineering rule, for prefix cache hits).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from voc_agent.orchestrator.state import AgentState, TraceEvent


# ── LLM client singleton ─────────────────────────────────────────────────────

_client: AsyncOpenAI | None = None
_enable_thinking: bool = True   # set from config on first init


def get_llm_client(config: dict | None = None) -> AsyncOpenAI:
    global _client, _enable_thinking
    if _client is None:
        import os
        from dotenv import load_dotenv
        load_dotenv(".env")
        cfg = config or {}
        llm_cfg = cfg.get("llm", {})
        api_key = os.environ.get(llm_cfg.get("api_key_env", "DASHSCOPE_API_KEY"), "")
        base_url = llm_cfg.get("api_base",
                               "https://dashscope.aliyuncs.com/compatible-mode/v1")
        _enable_thinking = llm_cfg.get("enable_thinking", True)
        _client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    return _client


def thinking_extra_body() -> dict:
    """Return extra_body to control DashScope thinking mode (empty if thinking on)."""
    return {} if _enable_thinking else {"enable_thinking": False}


# ── Core traced LLM call ─────────────────────────────────────────────────────

async def llm_call(
    state: AgentState,
    node: str,
    messages: list[dict],
    model: str,
    response_format: dict | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> str:
    """
    Make an LLM call and record a TraceEvent in state.trace.
    Returns the text content of the first choice.
    """
    client = get_llm_client()
    t0 = time.time()
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        kwargs["response_format"] = response_format
    extra = thinking_extra_body()
    if extra:
        kwargs["extra_body"] = extra

    resp: ChatCompletion = await client.chat.completions.create(**kwargs)
    latency_ms = (time.time() - t0) * 1000
    content = resp.choices[0].message.content or ""
    tokens = resp.usage.total_tokens if resp.usage else None

    state.add_trace(
        node=node,
        type="llm_call",
        model=model,
        input=messages,
        output=content,
        latency_ms=latency_ms,
        tokens=tokens,
    )
    return content


# ── Prompt building (stable prefix first) ───────────────────────────────────

def build_messages(
    system_prefix: str,        # stable — goes first, cached
    dynamic_user: str,         # dynamic — goes last
    turn_history: list | None = None,
    max_turns: int = 6,
) -> list[dict]:
    """
    Assemble messages with stable system prefix first and dynamic content last.
    Respects §3.6: stable_prefix → (optional history) → dynamic user message.
    """
    msgs: list[dict] = [{"role": "system", "content": system_prefix}]

    if turn_history:
        # Include only the last max_turns to control context length
        for turn in turn_history[-max_turns:]:
            msgs.append({"role": turn.role, "content": turn.content})

    msgs.append({"role": "user", "content": dynamic_user})
    return msgs


# ── Trace flush ──────────────────────────────────────────────────────────────

def flush_trace(state: AgentState, log_dir: str = "logs/traces") -> None:
    """Write trace to JSONL for training pipeline consumption."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    out_file = log_path / f"{state.conversation_id}.jsonl"
    with open(out_file, "a", encoding="utf-8") as f:
        for event in state.trace:
            record = {
                "conversation_id": state.conversation_id,
                "ts": event.ts,
                "node": event.node,
                "type": event.type,
                "model": event.model,
                "input": event.input,
                "output": event.output,
                "latency_ms": event.latency_ms,
                "tokens": event.tokens,
                "metadata": event.metadata,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    state.trace.clear()
