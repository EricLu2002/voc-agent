"""
Train ABSA multi-label classifier (RoBERTa) on server (3090 GPU).

Architecture: hfl/chinese-roberta-wwm-ext + linear head (8 × 3 classes)
Loss: Per-aspect CrossEntropy, ignoring "not_mentioned" in eval metrics
Eval: Per-aspect F1 (pos vs neg), macro-average

Usage (on server):
    pip install transformers torch accelerate scikit-learn wandb
    wandb login                        # 登录一次即可
    python scripts/train_absa.py
    python scripts/train_absa.py --resume checkpoints/absa/best
    python scripts/train_absa.py --no-wandb   # 不上报
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import wandb

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME   = os.environ.get(
    "ABSA_MODEL",
    "/root/models/chinese-roberta-wwm-ext"  # ModelScope 下载路径
    # 或设置环境变量: export ABSA_MODEL=hfl/chinese-roberta-wwm-ext
)
DATA_DIR     = Path("data")
CKPT_DIR     = Path("checkpoints/absa")
MAX_LEN      = 128        # covers P95 of review lengths
BATCH_SIZE   = 64         # fits 3090 24GB comfortably with RoBERTa-base
GRAD_ACCUM   = 1
LR           = 2e-5
EPOCHS       = 5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
SAVE_STEPS   = 1000
EVAL_STEPS   = 500
SEED         = 42

ASPECTS = ["卫生", "服务", "位置", "设施", "餐饮", "性价比", "噪音", "停车"]
NUM_ASPECTS = len(ASPECTS)
# label values: -1 → class 0, 0 → class 1 (not_mentioned), 1 → class 2
SENT_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_TO_SENT = {0: -1, 1: 0, 2: 1}


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    return records


class ABSADataset:
    def __init__(self, records: list[dict], tokenizer, max_len: int = MAX_LEN):
        self.records   = records
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        import torch
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["text"],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        vec = rec["label_vector"]  # list of 8 ints (-1/0/1)
        # clamp to valid range — guards against rare LLM output errors (e.g. -2)
        clamped = [max(-1, min(1, v)) for v in vec]
        labels = torch.tensor([SENT_TO_CLASS[v] for v in clamped], dtype=torch.long)
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc.get("token_type_ids", enc["input_ids"] * 0).squeeze(0),
            "labels":         labels,
        }


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(model_name: str):
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class ABSAModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)
            hidden = self.encoder.config.hidden_size  # 768 for RoBERTa-base
            # Separate classifier per aspect (weight sharing via shared encoder)
            self.classifiers = nn.ModuleList([
                nn.Linear(hidden, 3) for _ in range(NUM_ASPECTS)
            ])
            self.dropout = nn.Dropout(0.1)

        def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
            out = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            cls = self.dropout(out.last_hidden_state[:, 0, :])  # [CLS] token

            logits_list = [clf(cls) for clf in self.classifiers]  # list of [B, 3]
            logits = torch.stack(logits_list, dim=1)  # [B, 8, 3]

            loss = None
            if labels is not None:
                # Per-aspect cross-entropy; class 1 (not_mentioned) gets lower weight
                # to prevent model from always predicting "not mentioned"
                class_weights = torch.tensor([2.0, 0.3, 2.0], device=logits.device)
                criterion = nn.CrossEntropyLoss(weight=class_weights)
                # labels: [B, 8], logits: [B, 8, 3] → reshape
                loss = criterion(
                    logits.view(-1, 3),        # [B*8, 3]
                    labels.view(-1),           # [B*8]
                )

            return {"loss": loss, "logits": logits}

    return ABSAModel()


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(preds_classes, true_classes):
    """
    preds_classes, true_classes: np arrays [N, 8] of class ids (0/1/2)
    Returns per-aspect and macro F1 for pos (+1) and neg (-1) detection.
    """
    from sklearn.metrics import f1_score, classification_report

    results = {}
    pos_f1s, neg_f1s = [], []

    for i, asp in enumerate(ASPECTS):
        p = preds_classes[:, i]
        t = true_classes[:, i]

        # Only evaluate on samples where aspect is mentioned (t != 1)
        mentioned = t != 1
        if mentioned.sum() < 5:
            continue

        p_m = p[mentioned]
        t_m = t[mentioned]

        # Binary: class 2 (positive) vs class 0 (negative)
        pos_f1 = f1_score(t_m == 2, p_m == 2, zero_division=0)
        neg_f1 = f1_score(t_m == 0, p_m == 0, zero_division=0)
        results[asp] = {"pos_f1": round(pos_f1, 4), "neg_f1": round(neg_f1, 4),
                        "n_mentioned": int(mentioned.sum())}
        pos_f1s.append(pos_f1)
        neg_f1s.append(neg_f1)

    results["macro_pos_f1"] = round(float(np.mean(pos_f1s)), 4) if pos_f1s else 0.0
    results["macro_neg_f1"] = round(float(np.mean(neg_f1s)), 4) if neg_f1s else 0.0
    results["macro_avg_f1"] = round(
        (results["macro_pos_f1"] + results["macro_neg_f1"]) / 2, 4)
    return results


# ── Training loop ─────────────────────────────────────────────────────────────

def train(resume_from: str | None = None, use_wandb: bool = True):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from torch.optim import AdamW

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}  VRAM: "
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    torch.manual_seed(SEED)

    # Load tokenizer & data
    print(f"\n加载 tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("加载数据集...")
    train_recs = load_jsonl(DATA_DIR / "absa_train.jsonl")
    val_recs   = load_jsonl(DATA_DIR / "absa_val.jsonl")
    print(f"  train={len(train_recs):,}  val={len(val_recs):,}")

    train_ds = ABSADataset(train_recs, tokenizer)
    val_ds   = ABSADataset(val_recs,   tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE * 2, shuffle=False,
                              num_workers=4, pin_memory=True)

    # Model
    print(f"\n构建模型...")
    model = build_model(MODEL_NAME if not resume_from else resume_from)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练参数: {n_params/1e6:.1f}M")

    # Optimizer & scheduler
    total_steps = len(train_loader) * EPOCHS // GRAD_ACCUM
    warmup_steps = int(total_steps * WARMUP_RATIO)

    optimizer = AdamW(
        [{"params": model.encoder.parameters(), "lr": LR},
         {"params": model.classifiers.parameters(), "lr": LR * 5}],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ── wandb init ────────────────────────────────────────────────────────────
    if use_wandb:
        wandb.init(
            project="voc-absa",
            name=f"roberta-absa-bs{BATCH_SIZE}-lr{LR}",
            config={
                "model":        MODEL_NAME,
                "epochs":       EPOCHS,
                "batch_size":   BATCH_SIZE,
                "lr":           LR,
                "max_len":      MAX_LEN,
                "warmup_ratio": WARMUP_RATIO,
                "weight_decay": WEIGHT_DECAY,
                "train_size":   len(train_recs),
                "val_size":     len(val_recs),
                "aspects":      ASPECTS,
            },
        )
        wandb.watch(model, log="gradients", log_freq=200)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_f1 = 0.0
    global_step = 0

    print(f"\n开始训练: {EPOCHS} epochs, {total_steps} steps")
    print(f"  batch={BATCH_SIZE}  lr={LR}  warmup={warmup_steps}")

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out["loss"] / GRAD_ACCUM
            loss.backward()
            train_loss += loss.item() * GRAD_ACCUM

            if step % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            if global_step % 100 == 0:
                lr_now = scheduler.get_last_lr()[0]
                avg_loss = train_loss / step
                print(f"  step={global_step:>6}  loss={avg_loss:.4f}  lr={lr_now:.2e}",
                      flush=True)
                if use_wandb:
                    wandb.log({"train/loss": avg_loss, "train/lr": lr_now},
                              step=global_step)

            # ── Eval ──
            if global_step % EVAL_STEPS == 0:
                metrics = evaluate(model, val_loader, device)
                f1 = metrics["macro_avg_f1"]
                print(f"\n[Eval step={global_step}] macro_avg_f1={f1:.4f}  "
                      f"pos={metrics['macro_pos_f1']:.4f}  neg={metrics['macro_neg_f1']:.4f}")
                for asp, s in metrics.items():
                    if isinstance(s, dict):
                        print(f"  {asp:<8}: pos_f1={s['pos_f1']:.4f}  "
                              f"neg_f1={s['neg_f1']:.4f}  n={s['n_mentioned']:,}")
                print()

                if use_wandb:
                    log_dict = {
                        "eval/macro_avg_f1": f1,
                        "eval/macro_pos_f1": metrics["macro_pos_f1"],
                        "eval/macro_neg_f1": metrics["macro_neg_f1"],
                    }
                    for asp, s in metrics.items():
                        if isinstance(s, dict):
                            log_dict[f"eval/{asp}_pos_f1"] = s["pos_f1"]
                            log_dict[f"eval/{asp}_neg_f1"] = s["neg_f1"]
                    wandb.log(log_dict, step=global_step)

                if f1 > best_f1:
                    best_f1 = f1
                    save_path = CKPT_DIR / "best"
                    model.encoder.save_pretrained(save_path)
                    tokenizer.save_pretrained(save_path)
                    torch.save(model.classifiers.state_dict(),
                               save_path / "classifiers.pt")
                    with open(save_path / "metrics.json", "w") as fp:
                        json.dump({**metrics, "step": global_step, "epoch": epoch}, fp, indent=2)
                    print(f"  ✓ 保存最佳模型 → {save_path}  (f1={best_f1:.4f})\n")
                    if use_wandb:
                        wandb.run.summary["best_macro_avg_f1"] = best_f1
                        wandb.run.summary["best_step"] = global_step
                model.train()

        # Epoch-end summary
        epoch_loss = train_loss / len(train_loader)
        print(f"\nEpoch {epoch}/{EPOCHS} 结束  avg_loss={epoch_loss:.4f}")
        if use_wandb:
            wandb.log({"epoch/avg_loss": epoch_loss, "epoch/epoch": epoch},
                      step=global_step)

    if use_wandb:
        wandb.finish()

    print(f"\n训练完成  best_macro_avg_f1={best_f1:.4f}")
    print(f"最佳模型: {CKPT_DIR / 'best'}")


def evaluate(model, loader, device):
    import torch
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            logits = out["logits"]                   # [B, 8, 3]
            preds = logits.argmax(dim=-1).cpu().numpy()   # [B, 8]
            labels = batch["labels"].cpu().numpy()         # [B, 8]
            all_preds.append(preds)
            all_labels.append(labels)
    return compute_metrics(
        np.concatenate(all_preds),
        np.concatenate(all_labels),
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",   type=str, default=None,
                        help="Resume from checkpoint directory")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable wandb logging")
    args = parser.parse_args()
    train(resume_from=args.resume, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()
