"""
Downstream Task Evaluation on Centralized LoRA MIA Checkpoint
==============================================================

centralized_mia_checkpoints/centralized_lora_mia_final.pt 같은 체크포인트를 로드한 뒤
fl_gfm_lora의 DownstreamTaskEvaluator로 ClinVar, NT Benchmark, Genomic Benchmarks, Gene Tasks 평가.
"""

from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# import os
# import sys
import json
import argparse
# from pathlib import Path
# from typing import Any, Dict, Optional

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    matthews_corrcoef,
    f1_score,
    r2_score,
    mean_squared_error,
)

# 프로젝트 util (사용 중인 함수 그대로)
# sys.path는 외부에서 맞춰두는 걸 권장하지만, 기존 구조 유지
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../../gfm/src'))
from core.utils import _tokenize_with_optional_offsets
from core.preprocess import load_gfm_to_device
from core.lora_implementation import apply_lora_to_model
from evaluation.downstream_evaluator import DownstreamTaskEvaluator

# -----------------------------
# Utility: output unwrapping
# -----------------------------
def _as_dict(out: Any) -> Dict[str, Any]:
    """
    다양한 output 타입을 dict-like로 통일.
    - HF ModelOutput: __dict__ 사용
    - custom Out: __dict__ 있으면 사용
    - dict: 그대로
    - tuple/list: {"tuple": out}
    """
    if out is None:
        return {}
    if isinstance(out, dict):
        return out
    if hasattr(out, "__dict__") and isinstance(out.__dict__, dict) and len(out.__dict__) > 0:
        return out.__dict__
    if isinstance(out, (tuple, list)):
        return {"tuple": out}
    return {"value": out}


def _extract_logits(out: Any) -> Optional[torch.Tensor]:
    """
    logits를 우선적으로 찾는다.
    반환: (B, C) 또는 (B,) 또는 (B,1)
    """
    d = _as_dict(out)

    if "logits" in d and isinstance(d["logits"], torch.Tensor):
        return d["logits"]

    # 흔한 키들
    for k in ("scores", "pred", "prediction_logits"):
        if k in d and isinstance(d[k], torch.Tensor):
            return d[k]

    # tuple fallback: (logits, ...) 또는 (last_hidden_state, ...)
    t = d.get("tuple", None)
    if isinstance(t, (tuple, list)) and len(t) > 0 and isinstance(t[0], torch.Tensor):
        # 관례상 첫 원소가 last_hidden_state일 때도 있어서 shape 보고 판단
        x = t[0]
        # (B, L, H)면 logits가 아니라 hidden일 확률 ↑
        if x.dim() == 2:  # (B, C) 같은 logits 가능
            return x
        if x.dim() == 1:  # (B,)
            return x
        # dim==3이면 hidden으로 취급 (logits 아님)
    return None


def _extract_hidden(out: Any) -> Optional[torch.Tensor]:
    """
    last_hidden_state를 찾는다. (B, L, H)
    """
    d = _as_dict(out)

    if "last_hidden_state" in d and isinstance(d["last_hidden_state"], torch.Tensor):
        return d["last_hidden_state"]

    for k in ("hidden_states", "encoder_last_hidden_state"):
        if k in d and isinstance(d[k], torch.Tensor):
            x = d[k]
            if x.dim() == 3:
                return x

    t = d.get("tuple", None)
    if isinstance(t, (tuple, list)) and len(t) > 0 and isinstance(t[0], torch.Tensor):
        x = t[0]
        if x.dim() == 3:
            return x

    return None


def _pool_hidden(hidden: torch.Tensor, mode: str = "cls") -> torch.Tensor:
    """
    hidden: (B, L, H)
    mode:
      - "cls": CLS token ([:,0,:])
      - "mean": mean pooling over L
    returns: (B, H)
    """
    if mode == "cls":
        return hidden[:, 0, :]
    elif mode == "mean":
        return hidden.mean(dim=1)
    else:
        raise ValueError(f"Unknown pooling mode: {mode}")


def _to_numpy(x: Union[torch.Tensor, np.ndarray, float, int]) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.array(x, dtype=np.float32)


# -----------------------------
# Dataset specs
# -----------------------------
@dataclass
class TaskSpec:
    name: str
    kind: str  # "binary", "multiclass", "regression"
    file_path: Path
    seq_col: str = "sequence"
    label_col: str = "label"   # for classification
    target_col: str = "target" # for regression
    pooling: str = "cls"       # used only if logits not available
    max_samples: Optional[int] = None

def _extract_state_dict(ckpt: Any) -> Optional[Dict[str, Any]]:
    """
    Try to locate a model state_dict inside various checkpoint formats.
    Returns None if not found.
    """
    import torch

    if isinstance(ckpt, dict):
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

        # Heuristic: dict itself might be a state_dict (values are tensors)
        if any(torch.is_tensor(v) for v in ckpt.values()):
            return ckpt

    return None


def _resolve_output_path(output: str, checkpoint_path: str) -> Path:
    """
    If output is a directory, save <dir>/<checkpoint_stem>.json
    If output has no suffix, treat it as file and add .json.
    """
    out = Path(output)
    ck_stem = Path(checkpoint_path).stem

    if out.exists() and out.is_dir():
        return out / f"downstream_{ck_stem}.json"

    if out.suffix == "":
        if str(output).endswith("/") or str(output).endswith("\\"):
            out.mkdir(parents=True, exist_ok=True)
            return out / f"downstream_{ck_stem}.json"
        return out.with_suffix(".json")

    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: str = "cuda",
    base_model: Optional[str] = None,
    lora_enabled: Optional[bool] = None,
    lora_rank: int = 8,
    lora_alpha: int = 16,
):
    """
    Load (model, tokenizer, meta) from checkpoint.

    meta contains:
      - base_model
      - lora_enabled
      - lora_rank
      - lora_alpha
      - missing_keys_count / unexpected_keys_count
    """
    import torch

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    apply_lora_to_model = None
    try:
        from core.lora_implementation import apply_lora_to_model as _apply
        apply_lora_to_model = _apply
    except Exception:
        apply_lora_to_model = None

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

    state = _extract_state_dict(ckpt)
    if state is None:
        raise ValueError("Could not find a model state_dict in this checkpoint.")

    # LoRA settings priority:
    # - if CLI explicitly sets lora_enabled, use that
    # - else fall back to checkpoint config (default True)
    le = lora_enabled if lora_enabled is not None else bool(cfg.get("lora_enabled", True))
    lr = int(cfg.get("lora_rank", lora_rank))
    la = int(cfg.get("lora_alpha", lora_alpha))

    # Load base model
    print("[1/3] Loading base model and tokenizer...")
    model, tokenizer = load_gfm_to_device(bm, device)

    # Apply LoRA if requested and available
    if le and apply_lora_to_model is not None:
        print(f"  Applying LoRA (rank={lr}, alpha={la})...")
        model = apply_lora_to_model(model, rank=lr, alpha=la)

    print("  Done.")

    print("[2/3] Loading checkpoint weights...")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [Warning] Missing keys: {len(missing)} (e.g. {list(missing)[:3]})")
    if unexpected:
        print(f"  [Warning] Unexpected keys: {len(unexpected)}")
    print("  Done.")

    model = model.to(device)
    model.eval()

    meta = {
        "checkpoint": str(checkpoint_path),
        "base_model": bm,
        "lora_enabled": le,
        "lora_rank": lr,
        "lora_alpha": la,
        "missing_keys_count": len(missing) if missing is not None else 0,
        "unexpected_keys_count": len(unexpected) if unexpected is not None else 0,
    }
    return model, tokenizer, meta


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run downstream task evaluation on centralized_lora_mia_final.pt"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .pt checkpoint (default: ./centralized_mia_checkpoints/centralized_lora_mia_final.pt)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./downstream_results",
        help="Directory to save evaluation results JSON",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (cuda/cpu)",
    )
    parser.add_argument(
        "--fl_gfm_lora_src",
        type=str,
        default=None,
        help="Path to fl_gfm_lora/src (if auto-detect fails)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Downstream data cache dir (default: ~/.fl_gfm/downstream_data)",
    )
    
    # ✅ For round checkpoints (no config)
    parser.add_argument(
        "--base_model",
        type=str,
        default="",
        help="Base model name/path (required for round checkpoints)",
    )

    # ✅ Optional LoRA overrides (useful if round ckpt has no config)
    parser.add_argument(
        "--lora_enabled",
        action="store_true",
        help="Force enable LoRA (overrides checkpoint config if provided)",
    )
    parser.add_argument(
        "--no_lora",
        action="store_true",
        help="Force disable LoRA (overrides checkpoint config if provided)",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=8,
        help="LoRA rank (used if checkpoint doesn't specify)",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="LoRA alpha (used if checkpoint doesn't specify)",
    )
    parser.add_argument(
        "--run_base",
        type=bool,
        default=False,
        help="LoRA alpha (used if checkpoint doesn't specify)",
    )

    args = parser.parse_args()

    import torch

    checkpoint_path = Path(args.checkpoint) 
    # if not checkpoint_path.is_file():
    #     print(f"[ERROR] Checkpoint not found: {checkpoint_path}")
    #     sys.exit(1)

    # Determine lora_enabled override
    lora_override = None
    if args.lora_enabled and args.no_lora:
        print("[ERROR] Cannot set both --lora_enabled and --no_lora")
        sys.exit(1)
    if args.lora_enabled:
        lora_override = True
    if args.no_lora:
        lora_override = False

    print("=" * 70)
    print("Downstream Task Evaluation on Saved Checkpoint")
    print("=" * 70)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {args.device}")
    print()

    # Load model
    # try:
    if args.run_base and args.no_lora:
        # print("[ERROR] --base_model must be provided when checkpoint is missing")
        # sys.exit(1)

        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        model = AutoModel.from_pretrained(args.base_model, trust_remote_code=True)
        model.to(args.device)
        meta = {"source": "base_model"}
    
    else:
        model, tokenizer, meta = load_model_from_checkpoint(
            str(checkpoint_path),
            device=args.device,
            base_model=(args.base_model or None),
            lora_enabled=lora_override,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
        )
    # except Exception as e:
    #     print(f"[ERROR] Failed to load model: {e}")
    #     sys.exit(1)

    # Evaluate
    print("[3/3] Running downstream tasks (DownstreamTaskEvaluator)...")
    evaluator = DownstreamTaskEvaluator(model, tokenizer, device=args.device, cache_dir=args.cache_dir)
    results = evaluator.evaluate_all_tasks()
    # print(json.dumps(results, indent=2))

    out_path = _resolve_output_path(args.output_dir, str(checkpoint_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # out_path = Path("results.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    # print(f"Saved: {out_path.resolve()}")
    evaluator = DownstreamTaskEvaluator(
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        cache_dir=args.cache_dir,
    )
    results = evaluator.evaluate_all_tasks()



    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": meta,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(f"Results saved to: {out_path}")
    print("Done.")

    # evaluator = DownstreamTaskEvaluator(model, tokenizer, device="cuda", cache_dir="/path/to/data", batch_size=8)
    # results = evaluator.evaluate_all_tasks()
    # print(json.dumps(results, indent=2))

    # pass







# def main():
#     # framework에서 preprocess, lora_implementation 로드 가능하도록


# if __name__ == "__main__":
#     main()

