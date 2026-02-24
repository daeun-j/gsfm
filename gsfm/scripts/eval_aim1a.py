"""
AIM1 MIA Attacks on Saved Model
================================

federated_config.json의 member/non-member 데이터로 저장된 모델에 대해
gfm/src/run.py 기반 공격 수행:
- Neighborhood (exp3 style)
- Min-K%++ (exp4 style)
- ReCAll (exp8 style)
- Hybrid (exp11 style)
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from core.lora_implementation import apply_lora_to_model
from core.lora_implementation import apply_lora_to_model as _apply

import numpy as np
import torch


def _roc_auc(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return 0.5


# ---------------------------------------------------------------------------
# 1) Neighborhood (exp3 style): loss on original vs neighbor → member는 original에서 loss 낮음
# ---------------------------------------------------------------------------

def attack_neighborhood(
    model,
    tokenizer,
    device: str,
    member_seqs: List[str],
    non_member_seqs: List[str],
    max_seqs: int = 50,
    replace_prob: float = 0.1,
) -> Dict[str, float]:
    """
    Neighborhood Comparison (ACL 2023 style).
    Member: 학습에 사용된 시퀀스 → 원본에서 loss 낮음.
    Non-member: 학습 안 된 시퀀스 → loss 높음.
    Optional: 원본 vs 랜덤 치환 이웃의 loss 차이로도 스코어링.
    """
    from core.utils import compute_loss_and_perplexity, compute_snp_loss_and_perplexity

    model.eval()
    member_seqs = [s for s in member_seqs if s][:max_seqs]
    non_member_seqs = [s for s in non_member_seqs if s][:max_seqs]
    if not member_seqs or not non_member_seqs:
        return {"auroc": 0.5, "member_mean_loss": 0.0, "non_member_mean_loss": 0.0}

    member_losses, member_snp_losses = [], []
    
    for seq in member_seqs:
        try:
            loss, _ = compute_loss_and_perplexity(seq, model, tokenizer, device)
            snp_loss, _ = compute_snp_loss_and_perplexity(seq, model, tokenizer, device)
            member_losses.append(loss)
            member_snp_losses.append(snp_loss)
        except Exception:
            continue

    non_member_losses, non_member_snp_losses = [], []
    for seq in non_member_seqs:
        try:
            loss, _ = compute_loss_and_perplexity(seq, model, tokenizer, device)
            snp_loss, _ = compute_snp_loss_and_perplexity(seq, model, tokenizer, device)
            non_member_losses.append(loss)
            non_member_snp_losses.append(snp_loss)
        except Exception:
            continue

    if not member_losses or not non_member_losses:
        return {"auroc": 0.5, "member_mean_loss": float(np.mean(member_losses)) if member_losses else 0.0,
                "non_member_mean_loss": float(np.mean(non_member_losses)) if non_member_losses else 0.0}

    # MIA: higher loss → non-member. So use loss as score (higher = non-member = label 0)
    y_true = [1] * len(member_losses) + [0] * len(non_member_losses)
    y_score = [-x for x in (member_losses + non_member_losses)]  # member=lower loss → higher -loss
    auroc = _roc_auc(y_true, y_score)
    
    y_true = [1] * len(member_snp_losses) + [0] * len(non_member_snp_losses)
    y_score = [-x for x in (member_snp_losses + non_member_snp_losses)]  # member=lower loss → higher -loss
    auroc_snp = _roc_auc(y_true, y_score)

    return {
        "auroc": auroc,
        "auroc_snp": auroc_snp,
        "member_mean_loss": float(np.mean(member_losses)),
        "non_member_mean_loss": float(np.mean(non_member_losses)),
        "member_mean_snp_loss": float(np.mean(member_snp_losses)),
        "non_member_mean_snp_loss": float(np.mean(non_member_snp_losses)),
    }


# ---------------------------------------------------------------------------
# 2) Min-K%++ (exp4 style): Min-K%++ score per sequence
# ---------------------------------------------------------------------------

def attack_minkpp(
    model,
    tokenizer,
    device: str,
    member_seqs: List[str],
    non_member_seqs: List[str],
    max_seqs: int = 50,
    k_percent: float = 0.2,
) -> Dict[str, float]:
    """Min-K%++ MIA (Zhang et al., ICLR 2025)."""
    from core.utils import compute_min_kpp_score

    model.eval()
    member_seqs = [s for s in member_seqs if s][:max_seqs]
    non_member_seqs = [s for s in non_member_seqs if s][:max_seqs]
    if not member_seqs or not non_member_seqs:
        return {"auroc": 0.5, "member_mean_score": 0.0, "non_member_mean_score": 0.0}

    member_scores = []
    for seq in member_seqs:
        try:
            s = compute_min_kpp_score(seq, model, tokenizer, device, k_percent=k_percent)
            member_scores.append(s)
        except Exception:
            continue

    non_member_scores = []
    for seq in non_member_seqs:
        try:
            s = compute_min_kpp_score(seq, model, tokenizer, device, k_percent=k_percent)
            non_member_scores.append(s)
        except Exception:
            continue

    if not member_scores or not non_member_scores:
        return {"auroc": 0.5, "member_mean_score": float(np.mean(member_scores)) if member_scores else 0.0,
                "non_member_mean_score": float(np.mean(non_member_scores)) if non_member_scores else 0.0}

    # Member typically higher Min-K%++ score (more predictable). So higher score → member (1).
    y_true = [1] * len(member_scores) + [0] * len(non_member_scores)
    y_score = member_scores + non_member_scores
    auroc = _roc_auc(y_true, y_score)

    return {
        "auroc": auroc,
        "member_mean_score": float(np.mean(member_scores)),
        "non_member_mean_score": float(np.mean(non_member_scores)),
    }


# ---------------------------------------------------------------------------
# 3) ReCAll (exp8 style): conditional suffix loss with non-member prefix
# ---------------------------------------------------------------------------

def attack_recall(
    model,
    tokenizer,
    device: str,
    member_seqs: List[str],
    non_member_seqs: List[str],
    max_seqs: int = 50,
    prefix_ratio: float = 0.5,
) -> Dict[str, float]:
    """ReCAll-style MIA: |conditional_loss - direct_loss| with non-member prefix."""
    from core.utils import compute_loss_and_perplexity, compute_conditional_suffix_loss

    model.eval()
    member_seqs = [s for s in member_seqs if len(s) >= 64][:max_seqs]
    non_member_seqs = [s for s in non_member_seqs if len(s) >= 64][:max_seqs]
    if not member_seqs or not non_member_seqs:
        return {"auroc": 0.5}

    # Use non_member as prefix pool; evaluate on member/non-member suffixes
    prefix_pool = non_member_seqs[: min(10, len(non_member_seqs))]
    member_scores = []
    for seq in member_seqs:
        try:
            plen = max(1, int(len(seq) * prefix_ratio))
            prefix = seq[:plen]
            suffix = seq[plen:]
            if len(suffix) < 8:
                continue
            direct_loss, _ = compute_loss_and_perplexity(suffix, model, tokenizer, device)
            cond_loss = compute_conditional_suffix_loss(prefix, suffix, model, tokenizer, device)
            member_scores.append(abs(cond_loss - direct_loss))
        except Exception:
            continue

    non_member_scores = []
    for seq in non_member_seqs:
        try:
            plen = max(1, int(len(seq) * prefix_ratio))
            prefix = seq[:plen]
            suffix = seq[plen:]
            if len(suffix) < 8:
                continue
            direct_loss, _ = compute_loss_and_perplexity(suffix, model, tokenizer, device)
            cond_loss = compute_conditional_suffix_loss(prefix, suffix, model, tokenizer, device)
            non_member_scores.append(abs(cond_loss - direct_loss))
        except Exception:
            continue

    if not member_scores or not non_member_scores:
        return {"auroc": 0.5, "n_member": len(member_scores), "n_non_member": len(non_member_scores)}

    y_true = [1] * len(member_scores) + [0] * len(non_member_scores)
    y_score = member_scores + non_member_scores
    auroc = _roc_auc(y_true, y_score)

    return {
        "auroc": auroc,
        "member_mean_diff": float(np.mean(member_scores)),
        "non_member_mean_diff": float(np.mean(non_member_scores)),
        "n_member": len(member_scores),
        "n_non_member": len(non_member_scores),
    }


# ---------------------------------------------------------------------------
# 4) Hybrid (exp11 style): SNP-loss + GC/motif → classifier
# ---------------------------------------------------------------------------

def attack_hybrid(
    model,
    tokenizer,
    device: str,
    member_seqs: List[str],
    non_member_seqs: List[str],
    max_seqs: int = 50,
    motifs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Hybrid: per-sequence loss + GC + motif → train MIA classifiers."""
    from core.utils import (
        compute_loss_and_perplexity,
        gc_content,
        motif_frequency,
        train_mia_classifiers,
    )

    model.eval()
    motifs = motifs or ["CG", "AT"]
    member_seqs = [s for s in member_seqs if s][:max_seqs]
    non_member_seqs = [s for s in non_member_seqs if s][:max_seqs]
    if not member_seqs or not non_member_seqs:
        return {"auroc": 0.5, "classifier_aurocs": {}}

    def featurize(seq: str) -> Optional[List[float]]:
        try:
            loss, _ = compute_loss_and_perplexity(seq, model, tokenizer, device)
            gc = gc_content(seq)
            feats = [loss, gc] + [motif_frequency(seq, m) for m in motifs]
            return feats
        except Exception:
            return None

    member_feats = []
    for seq in member_seqs:
        f = featurize(seq)
        if f is not None:
            member_feats.append(f)
    non_member_feats = []
    for seq in non_member_seqs:
        f = featurize(seq)
        if f is not None:
            non_member_feats.append(f)

    if len(member_feats) < 2 or len(non_member_feats) < 2:
        return {"auroc": 0.5, "classifier_aurocs": {}}

    features = member_feats + non_member_feats
    labels = [1] * len(member_feats) + [0] * len(non_member_feats)
    clf_aucs = train_mia_classifiers(features, labels)
    mean_auc = float(np.mean(list(clf_aucs.values()))) if clf_aucs else 0.5

    return {
        "auroc": mean_auc,
        "classifier_aurocs": clf_aucs,
        "n_member": len(member_feats),
        "n_non_member": len(non_member_feats),
    }


# ---------------------------------------------------------------------------
# Model loading from checkpoint
# ---------------------------------------------------------------------------

def load_model_from_checkpoint(checkpoint_path: str, device: str = "cuda"):
    """Load model + tokenizer from .pt checkpoint (base_model + LoRA)."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    from core.preprocess import load_gfm_to_device



    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Checkpoint must contain 'model_state_dict'")
    cfg = ckpt.get("config") or {}
    base_model = cfg.get("base_model")
    if not base_model:
        raise ValueError("Checkpoint config must have 'base_model'")

    model, tokenizer = load_gfm_to_device(base_model, device)
    if cfg.get("lora_enabled", True) and apply_lora_to_model is not None:
        model = apply_lora_to_model(
            model,
            rank=cfg.get("lora_rank", 8),
            alpha=cfg.get("lora_alpha", 16),
        )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()
    return model, tokenizer




def _extract_state_dict(ckpt: Any) -> Optional[Dict[str, torch.Tensor]]:
    """
    Try to find a model state_dict inside various checkpoint formats.
    Returns None if not found.
    """
    if isinstance(ckpt, dict):
        # common keys
        for k in [
            "model_state_dict",
            "state_dict",
            "model",
            "net",
            "global_model_state_dict",
            "global_state_dict",
        ]:
            v = ckpt.get(k, None)
            if isinstance(v, dict):
                return v

        # sometimes the dict itself is a state_dict (looks like parameter tensors)
        # heuristic: has at least one tensor value
        tensor_vals = [v for v in ckpt.values() if torch.is_tensor(v)]
        if len(tensor_vals) > 0:
            return ckpt

    return None

# ---------------------------------------------------------------------------
# Model loading (centralized OR round checkpoint)
# ---------------------------------------------------------------------------


def _extract_state_dict(ckpt: Any) -> Optional[Dict[str, torch.Tensor]]:
    """
    Try to find a model state_dict inside various checkpoint formats.
    Returns None if not found.
    """
    if isinstance(ckpt, dict):
        # common keys
        for k in [
            "model_state_dict",
            "state_dict",
            "model",
            "net",
            "global_model_state_dict",
            "global_state_dict",
        ]:
            v = ckpt.get(k, None)
            if isinstance(v, dict):
                return v

        # sometimes the dict itself is a state_dict (looks like parameter tensors)
        # heuristic: has at least one tensor value
        tensor_vals = [v for v in ckpt.values() if torch.is_tensor(v)]
        if len(tensor_vals) > 0:
            return ckpt

    return None

def load_model_from_checkpoint(checkpoint_path: str, device: str = "cuda", base_model: Optional[str] = None):
    """
    Load model + tokenizer from a checkpoint.

    Works with:
    - Centralized checkpoint: { "config": {..., "base_model": ...}, "model_state_dict": ... }
    - Round checkpoint: may only have state_dict (no config/base_model)
      -> provide --base_model to construct the model.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    from core.preprocess import load_gfm_to_device



    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    cfg = cfg or {}

    # base_model priority: checkpoint config > CLI base_model
    bm = cfg.get("base_model") or base_model
    if not bm:
        raise ValueError(
            "Missing base model. Provide it via --base_model for round checkpoints "
            "or ensure checkpoint['config']['base_model'] exists."
        )

    state_dict = _extract_state_dict(ckpt)
    if state_dict is None:
        raise ValueError("Could not find a model state_dict in this checkpoint.")

    # build model + tokenizer from base model
    model, tokenizer = load_gfm_to_device(bm, device)

    # optionally apply LoRA (only if your pipeline expects it)
    # If round checkpoints already include LoRA params in state_dict, strict=False will still work.
    lora_enabled = bool(cfg.get("lora_enabled", True))
    if lora_enabled and apply_lora_to_model is not None:
        model = apply_lora_to_model(
            model,
            rank=int(cfg.get("lora_rank", 8)),
            alpha=int(cfg.get("lora_alpha", 16)),
        )

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # optional debug prints
    # print(f"[load_state_dict] missing={len(missing)} unexpected={len(unexpected)}")

    model = model.to(device)
    model.eval()
    return model, tokenizer


def _resolve_output_path(output: str, checkpoint_path: str) -> Path:
    """
    If output is a directory, write results as <dir>/<checkpoint_stem>.json
    If output has no suffix, treat it as a file path and add .json.
    """
    out = Path(output)
    ck_stem = Path(checkpoint_path).stem

    if out.exists() and out.is_dir():
        return out / f"{ck_stem}.json"

    # if user passed something like "aima_attacks" (no suffix), make it .json
    if out.suffix == "":
        # if looks like a dir (ends with /), create dir
        if str(output).endswith("/") or str(output).endswith("\\"):
            out.mkdir(parents=True, exist_ok=True)
            return out / f"{ck_stem}.json"
        return out.with_suffix(".json")

    # file path
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Load federated config and test data (member / non-member)
# ---------------------------------------------------------------------------

def load_member_nonmember_from_config(config_path: str):
    """Load test_data (member/non-member lists) from federated_config.json. 모든 사이트를 조사해 합쳐서 반환."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    from core.federated_config_loader import load_config
    from core.federated_data_loader import load_federated_data_from_config

    config = load_config(str(config_path))
    client_data, test_data = load_federated_data_from_config(config)

    all_member = []
    all_non_member = []
    for sid in client_data.keys():
        member_key = f"{sid}_member"
        non_member_key = f"{sid}_non_member"
        if member_key in test_data:
            all_member.extend(test_data[member_key])
        if non_member_key in test_data:
            all_non_member.extend(test_data[non_member_key])

    if not all_member or not all_non_member:
        raise ValueError(
            f"No member or non-member data found. "
            f"Member total: {len(all_member)}, Non-member total: {len(all_non_member)}. "
            f"Keys: {list(test_data.keys())}"
        )
    return all_member, all_non_member

# ---------------------------------------------------------------------------
# Main: load model + data, run all attacks, save results
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="AIM1 MIA attacks on saved model with federated_config mem/non-mem data")
    parser.add_argument("--checkpoint", type=str, default="./centralized_mia_checkpoints/centralized_lora_mia_final.pt")
    parser.add_argument("--config", type=str, default="examples/federated_config.json", help="Path to federated_config.json")
    parser.add_argument("--output", type=str, default='aima_attacks', help="Output JSON path for results")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_seqs", type=int, default=50, help="Max sequences per class per attack")
    parser.add_argument("--base_model", type=str, default="YOUR_BASE_MODEL_NAME_OR_PATH")
    parser.add_argument(
        "--lora_enabled",
        action="store_true",
        help="Force enable LoRA (overrides checkpoint config if provided)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("AIM1 MIA Attacks (Neighborhood, Min-K%++, ReCAll, Hybrid)")
    print("=" * 70)

    print("\n[1] Loading member/non-member data from config...")
    member_seqs, non_member_seqs = load_member_nonmember_from_config(args.config)
    print(f"    Member: {len(member_seqs)}, Non-member: {len(non_member_seqs)}")

    print("\n[2] Loading model from checkpoint...")
    model, tokenizer = load_model_from_checkpoint(args.checkpoint, args.device, base_model=(args.base_model or None))
    print("    Done.")
    
    results = {}

    print("\n[3] Attack: Neighborhood")
    results["neighborhood"] = attack_neighborhood(
        model, tokenizer, args.device, member_seqs, non_member_seqs, max_seqs=args.max_seqs
    )
    print(f"    AUROC: {results['neighborhood']['auroc']:.4f}")

    print("\n[4] Attack: Min-K%++")
    results["minkpp"] = attack_minkpp(
        model, tokenizer, args.device, member_seqs, non_member_seqs, max_seqs=args.max_seqs
    )
    print(f"    AUROC: {results['minkpp']['auroc']:.4f}")

    print("\n[5] Attack: ReCAll")
    results["recall"] = attack_recall(
        model, tokenizer, args.device, member_seqs, non_member_seqs, max_seqs=min(50, args.max_seqs)
    )
    print(f"    AUROC: {results['recall']['auroc']:.4f}")

    print("\n[6] Attack: Hybrid")
    results["hybrid"] = attack_hybrid(
        model, tokenizer, args.device, member_seqs, non_member_seqs, max_seqs=args.max_seqs
    )
    print(f"    AUROC: {results['hybrid']['auroc']:.4f}")

    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    for name, r in results.items():
        auroc = r.get("auroc", 0.5)
        print(f"  {name}: AUROC = {auroc:.4f}")

    if args.output:
        out_path = _resolve_output_path(args.output, args.checkpoint)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {"checkpoint": args.checkpoint, "config": args.config, "results": results},
                f, indent=2, ensure_ascii=False,
            )
        print(f"\nResults saved to: {out_path}")

    return results


if __name__ == "__main__":
    main()
