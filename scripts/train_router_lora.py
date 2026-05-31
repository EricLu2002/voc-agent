"""
L1 Router distillation — LoRA SFT on a small instruct model (server / 3090).

Distills the API router (deepseek-v4-flash) into a local small model so the
agent loop's per-query routing call costs ~0 and runs in <50ms locally.

Base model: Qwen3-1.7B (fits 3090 comfortably with LoRA).
Router needs NON-thinking output → chat template rendered with enable_thinking=False.
Trains on chat-SFT data from scripts/build_router_distill_data.py.

Server setup (NOTE: if vllm is in the same env, keep transformers <5 — do NOT
use `-U` which pulls transformers 5.x and breaks vllm. Qwen3 works on 4.51+):
    pip install "transformers>=4.56,<5" peft datasets accelerate wandb modelscope
    # (trl not required — script uses transformers' native Trainer)
    # Download base model (no HF access on server):
    python -c "from modelscope import snapshot_download; \
        snapshot_download('Qwen/Qwen3-1.7B', \
        local_dir='/root/models/Qwen3-1.7B')"
    wandb login
    export ROUTER_BASE=/root/models/Qwen3-1.7B
    python scripts/train_router_lora.py

    # resume / no wandb
    python scripts/train_router_lora.py --resume checkpoints/router_lora/checkpoint-XXX
    python scripts/train_router_lora.py --no-wandb
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

BASE_MODEL = os.environ.get("ROUTER_BASE", "/root/models/Qwen3-1.7B")
TRAIN_FILE = Path("data/router_distill_train.jsonl")
VAL_FILE   = Path("data/router_distill_val.jsonl")
OUT_DIR    = Path("checkpoints/router_lora")
MAX_LEN    = 1024     # truncation cap; dynamic padding keeps real seqlen ~ prompt len
EPOCHS     = 3
BATCH_SIZE = 2        # small: logits tensor [B×seq×vocab(151k)] is the OOM driver on 3090
GRAD_ACCUM = 8        # effective batch 16
LR         = 1e-4     # LoRA can use higher LR than full FT
SEED       = 42

# LoRA config
LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]


def train(resume: str | None = None, use_wandb: bool = True):
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    )

    print(f"Base model: {BASE_MODEL}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ── Data: render prompt (enable_thinking=False) + target, mask the prompt ──
    # Robust against Qwen3's non-thinking empty <think></think> block: we build
    # the prompt via the chat template, then tokenize prompt and target SEPARATELY
    # and concatenate ids — guarantees prompt is an exact prefix of input_ids.
    def _render_prompt(msgs_wo_last):
        # enable_thinking=False is used by Qwen3's template; harmlessly ignored by Qwen2.5
        try:
            return tok.apply_chat_template(
                msgs_wo_last, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(
                msgs_wo_last, tokenize=False, add_generation_prompt=True)

    def render(example):
        msgs = example["messages"]
        prompt = _render_prompt(msgs[:-1])
        target = msgs[-1]["content"]
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        input_ids = (prompt_ids + target_ids)[:MAX_LEN]
        labels = ([-100] * len(prompt_ids) + target_ids)[:MAX_LEN]
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": [1] * len(input_ids)}

    ds = load_dataset("json", data_files={
        "train": str(TRAIN_FILE), "validation": str(VAL_FILE)})
    ds = ds.map(render, remove_columns=ds["train"].column_names)
    print(f"train={len(ds['train'])}  val={len(ds['validation'])}")

    # ── Model + LoRA ────────────────────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True,
    )
    model.config.use_cache = False   # required with gradient checkpointing
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM", bias="none",
    )
    model = get_peft_model(model, lora)
    # PEFT + gradient checkpointing: inputs must require grad (Trainer enables GC itself
    # via TrainingArguments below — don't double-enable here).
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # ── Collator (pad dynamically) ──────────────────────────────────────────────
    def collate(features):
        maxlen = max(len(f["input_ids"]) for f in features)
        import torch as T
        input_ids, labels, attn = [], [], []
        for f in features:
            pad = maxlen - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [tok.pad_token_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
        return {"input_ids": T.tensor(input_ids), "labels": T.tensor(labels),
                "attention_mask": T.tensor(attn)}

    args = TrainingArguments(
        output_dir=str(OUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=50,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        seed=SEED,
        report_to=["wandb"] if use_wandb else [],
        run_name="router-lora-qwen3-1.7b",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", "voc-router-distill")

    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds["train"], eval_dataset=ds["validation"],
        data_collator=collate,
    )
    trainer.train(resume_from_checkpoint=resume)

    # Save adapter (small — just LoRA weights)
    best = OUT_DIR / "best"
    model.save_pretrained(best)
    tok.save_pretrained(best)
    print(f"\n✓ LoRA adapter 已保存: {best}")
    print(f"  回传本地: scp -P 52092 -r root@<ip>:{best} checkpoints/router_lora/best")
    print(f"  A/B 评估: python scripts/eval_router_ab.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    train(resume=args.resume, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()
