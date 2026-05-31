"""
Shared evaluation metrics — used by all three eval layers and the RL reward.

Pure functions, no LLM calls. The composite scores produced here are reused
as the L3 Agentic RL reward function (PLAN.md §4, §5).
"""

from __future__ import annotations

from collections import defaultdict


def accuracy(y_true: list, y_pred: list) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


def per_class_prf(y_true: list, y_pred: list, labels: list | None = None) -> dict:
    """Per-class precision / recall / F1. Returns {label: {p, r, f1, support}}."""
    labels = labels or sorted(set(y_true) | set(y_pred))
    out: dict[str, dict] = {}
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[str(lab)] = {"precision": round(prec, 4), "recall": round(rec, 4),
                         "f1": round(f1, 4), "support": tp + fn}
    return out


def macro_f1(y_true: list, y_pred: list, labels: list | None = None) -> float:
    prf = per_class_prf(y_true, y_pred, labels)
    f1s = [v["f1"] for v in prf.values()]
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0


def confusion_matrix(y_true: list, y_pred: list, labels: list | None = None) -> dict:
    """Returns nested dict: {true_label: {pred_label: count}}."""
    labels = labels or sorted(set(y_true) | set(y_pred))
    cm: dict[str, dict] = {str(t): {str(p): 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        cm[str(t)][str(p)] += 1
    return cm


def set_prf(expected: set, predicted: set) -> dict:
    """Precision/recall/F1 for set-valued predictions (e.g. worker selection)."""
    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def faithfulness(conclusions: list[dict]) -> float:
    """
    Fraction of non-abstained conclusions that cite at least one real evidence.
    conclusions: list of {text, evidence: [...], abstained: bool}
    """
    scored = [c for c in conclusions if not c.get("abstained")]
    if not scored:
        return 1.0  # nothing claimed → trivially faithful
    grounded = sum(1 for c in scored if c.get("evidence"))
    return round(grounded / len(scored), 4)


def coverage(reference_points: list[str], report_text: str) -> float:
    """Fraction of reference key points mentioned in the report text."""
    if not reference_points:
        return 1.0
    hit = sum(1 for p in reference_points if p in report_text)
    return round(hit / len(reference_points), 4)


def abstention_scores(records: list[dict]) -> dict:
    """
    records: [{should_abstain: bool, did_abstain: bool}]
    Returns correct abstention rate + false-confidence rate.
    - false_confidence: should abstain but didn't (the dangerous case)
    - over_abstention: shouldn't abstain but did
    """
    n = len(records)
    if n == 0:
        return {"correct_rate": 0.0, "false_confidence_rate": 0.0, "over_abstention_rate": 0.0}
    correct = sum(1 for r in records if r["should_abstain"] == r["did_abstain"])
    should = [r for r in records if r["should_abstain"]]
    shouldnt = [r for r in records if not r["should_abstain"]]
    false_conf = sum(1 for r in should if not r["did_abstain"])
    over_abs   = sum(1 for r in shouldnt if r["did_abstain"])
    return {
        "correct_rate":          round(correct / n, 4),
        "false_confidence_rate": round(false_conf / len(should), 4) if should else 0.0,
        "over_abstention_rate":  round(over_abs / len(shouldnt), 4) if shouldnt else 0.0,
    }
