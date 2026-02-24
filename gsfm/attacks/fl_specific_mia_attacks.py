"""
Federated Learning-Specific Membership Inference Attacks
=========================================================

Aim 3a: Training-time MIA attacks for federated genomic models
- Client-level gradient analysis (honest-but-curious server)
- Global model difference analysis (malicious client/observer)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_auc_score, roc_curve
from dataclasses import dataclass


def _embedding_vocab_size(model: nn.Module) -> Optional[int]:
    """실제 embedding 행 수 반환 (config.vocab_size보다 클 수 있음 → clamp 상한으로 사용)."""
    if not hasattr(model, "get_input_embeddings"):
        return getattr(model.config, "vocab_size", None)
    emb = model.get_input_embeddings()
    if emb is not None and getattr(emb, "weight", None) is not None:
        return int(emb.weight.shape[0])
    return getattr(model.config, "vocab_size", None)


# ============================================================================
# Attack 1: Gradient Alignment Attack (Honest-but-Curious Server)
# ============================================================================

class GradientAlignmentAttackFL:
    """
    Client-level gradient alignment attack
    
    Server가 client updates를 받을 때 특정 샘플의 gradient와
    client update의 directional alignment를 측정
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def compute_sample_gradient(
        self,
        sample: str,  # genomic sequence or gene expression
        data_type: str = "sequence",  # "sequence" or "expression"
    ) -> Dict[str, torch.Tensor]:
        """
        단일 샘플에 대한 gradient 계산
        
        Parameters
        ----------
        sample : str or np.ndarray
            Genomic sequence (for GSFM) or gene expression (for GEFM)
        data_type : str
            "sequence" for GSFM, "expression" for GEFM
        
        Returns
        -------
        gradients : Dict[str, torch.Tensor]
            Parameter별 gradient
        """
        self.model.eval()
        self.model.zero_grad()
        
        if data_type == "sequence":
            # NT(InstaDeep): 공식 방식으로 토크나이즈·clamp 후 forward (CUDA assert 방지)
            _nt = (
                hasattr(self.model, "config")
                and ("esm" in (getattr(self.model.config, "model_type", "") or "")
                     or "nucleotide" in (getattr(self.model.config, "_name_or_path", "") or "").lower()
                     or "instadeep" in (getattr(self.model.config, "_name_or_path", "") or "").lower())
            )
            if _nt:
                max_len = min(2048, getattr(self.tokenizer, "model_max_length", 1000))
                out = self.tokenizer.batch_encode_plus(
                    [sample],
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=max_len,
                )
                input_ids = out["input_ids"].clone()
                vs = _embedding_vocab_size(self.model)
                if vs is not None:
                    input_ids = torch.clamp(input_ids, 0, vs - 1)
                input_ids = input_ids.to(self.device)
                pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
                attention_mask = (input_ids != pad_id).long()
                enc = {"input_ids": input_ids, "attention_mask": attention_mask}
            else:
                enc = self.tokenizer(
                    sample,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                )
                input_ids = enc["input_ids"].clone()
                vs = _embedding_vocab_size(self.model)
                if vs is not None:
                    input_ids = torch.clamp(input_ids, 0, vs - 1)
                enc["input_ids"] = input_ids
                enc = {k: v.to(self.device) for k, v in enc.items()}
            labels = enc["input_ids"].clone()
            attn = enc.get("attention_mask", None)
            if attn is not None:
                labels[attn == 0] = -100
            else:
                pad_id = getattr(self.tokenizer, "pad_token_id", None)
                if pad_id is not None:
                    labels[labels == pad_id] = -100
            _model_name = self.model.__class__.__name__.lower()
            _is_mlm = _nt or "esm" in _model_name
            if "hyena" in _model_name:
                enc.pop("attention_mask", None)
            if not _is_mlm and ("hyena" in _model_name or "ssm" in _model_name):
                outputs = self.model(**enc, labels=enc["input_ids"])
                loss = outputs.loss
            else:
                forward_kw = dict(enc)
                if _nt and "attention_mask" in forward_kw:
                    forward_kw["encoder_attention_mask"] = forward_kw["attention_mask"]
                outputs = self.model(**forward_kw)
                logits = outputs.logits
                V = logits.size(-1)
                labels_safe = labels.clone()
                labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                if (labels_safe != -100).sum().item() == 0:
                    raise ValueError("GradientAlignmentAttackFL: all labels ignored (mask/vocab mismatch)")
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, V),
                    labels_safe.view(-1),
                    ignore_index=-100,
                )


            # # GSFM: tokenize sequence
            # enc = self.tokenizer(
            #     sample,
            #     return_tensors="pt",
            #     padding=True,
            #     truncation=True,
            #     max_length=2048,
            # )
            # enc = {k: v.to(self.device) for k, v in enc.items()}
            
            # # Remove attention_mask for HyenaDNA
            # if "hyena" in self.model.__class__.__name__.lower():
            #     enc.pop("attention_mask", None)
            
            # # Forward pass
            # outputs = self.model(**enc, labels=enc["input_ids"])
            
        elif data_type == "expression":
            # GEFM: gene expression vector
            if isinstance(sample, str):
                sample = np.array([float(x) for x in sample.split(",")])
            
            x = torch.FloatTensor(sample).unsqueeze(0).to(self.device)
            outputs = self.model(x)
            
            # Compute loss
            if isinstance(outputs, dict):
                # GEFM model
                loss = self.model.compute_loss(x, outputs)
            else:
                loss = outputs.loss
        else:
            raise ValueError(f"Unknown data_type: {data_type}")
        # loss는 위 분기에서 이미 설정됨. outputs.loss로 덮지 않음 (MLM 시 labels 미전달로 None일 수 있음)
        if loss is None:
            raise RuntimeError("GradientAlignmentAttackFL: loss was not set")
        # Backward to get gradients
        loss.backward()
        
        # Extract gradients
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                gradients[name] = param.grad.detach().cpu().clone()
        
        self.model.zero_grad()
        return gradients
    
    def compute_alignment_score(
        self,
        sample_gradient: Dict[str, torch.Tensor],
        client_update: Dict[str, torch.Tensor],
    ) -> float:
        """
        Gradient와 client update의 directional alignment 계산
        
        Cosine similarity 사용
        
        Parameters
        ----------
        sample_gradient : Dict[str, torch.Tensor]
            Target sample의 gradient
        client_update : Dict[str, torch.Tensor]
            Client의 parameter update (delta = new - old)
        
        Returns
        -------
        alignment_score : float
            Cosine similarity [-1, 1]
        """
        dot_product = 0.0
        grad_norm = 0.0
        update_norm = 0.0
        
        for name in sample_gradient.keys():
            if name in client_update:
                grad = sample_gradient[name].flatten()
                update = client_update[name].flatten()
                
                dot_product += torch.dot(grad, update).item()
                grad_norm += torch.sum(grad ** 2).item()
                update_norm += torch.sum(update ** 2).item()
        
        # Cosine similarity
        if grad_norm > 0 and update_norm > 0:
            alignment = dot_product / (np.sqrt(grad_norm) * np.sqrt(update_norm))
        else:
            alignment = 0.0
        
        return alignment
    
    def evaluate_membership(
        self,
        member_samples: List[str],
        non_member_samples: List[str],
        client_update: Dict[str, torch.Tensor],
        data_type: str = "sequence",
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Membership inference attack evaluation.
        verbose=False면 내부 print 없음 (라운드별 평균 메트릭만 상위에서 출력 시 사용).
        """
        member_scores = []
        non_member_scores = []
        for sample in member_samples:
            grad = self.compute_sample_gradient(sample, data_type)
            score = self.compute_alignment_score(grad, client_update)
            member_scores.append(score)
        for sample in non_member_samples:
            grad = self.compute_sample_gradient(sample, data_type)
            score = self.compute_alignment_score(grad, client_update)
            non_member_scores.append(score)
        y_true = [1] * len(member_scores) + [0] * len(non_member_scores)
        y_scores = member_scores + non_member_scores
        if len(set(y_true)) == 2:
            auroc = roc_auc_score(y_true, y_scores)
        else:
            auroc = 0.5
        if verbose:
            print(f"Gradient Alignment  Results:")
            print(f"    AUROC: {auroc:.4f}")
            print(f"    Member loss: {np.mean(member_scores):.4f}")
            print(f"    Non-member loss: {np.mean(non_member_scores):.4f}")
            print(f"    score gap: {np.mean(member_scores) - np.mean(non_member_scores):.4f}")
        return {
            "auroc": auroc,
            "member_mean": np.mean(member_scores),
            "member_std": np.std(member_scores),
            "non_member_mean": np.mean(non_member_scores),
            "non_member_std": np.std(non_member_scores),
            "score_gap": np.mean(member_scores) - np.mean(non_member_scores),
        }


# ============================================================================
# Attack 2: Global Model Difference Attack (Malicious Client/Observer)
# ============================================================================

class GlobalModelDifferenceAttackFL:
    """
    Global model difference attack
    
    Malicious client 또는 external observer가 successive global models을
    모니터링하여 membership inference
    """
    
    def __init__(
        self,
        device: str = "cuda",
    ):
        self.device = device
        self.model_history = []  # List of (round_idx, state_dict)
    
    def record_global_model(
        self,
        round_idx: int,
        model_state: Dict[str, torch.Tensor],
    ):
        """
        Global model 기록
        
        Parameters
        ----------
        round_idx : int
            FL round index
        model_state : Dict[str, torch.Tensor]
            Global model state dict
        """
        # Deep copy to avoid reference issues
        state_copy = {
            k: v.cpu().clone() for k, v in model_state.items()
        }
        self.model_history.append((round_idx, state_copy))
    
    def compute_gradient_difference(
        self,
        round_a: int,
        round_b: int,
    ) -> Dict[str, torch.Tensor]:
        """
        두 round 사이의 gradient difference 계산
        
        grad_diff ≈ (model_b - model_a) / learning_rate
        
        Parameters
        ----------
        round_a, round_b : int
            Round indices
        
        Returns
        -------
        grad_diff : Dict[str, torch.Tensor]
            Gradient difference
        """
        # Find models
        model_a = None
        model_b = None
        
        for r, state in self.model_history:
            if r == round_a:
                model_a = state
            if r == round_b:
                model_b = state
        
        if model_a is None or model_b is None:
            raise ValueError(f"Models for rounds {round_a}, {round_b} not found")
        
        # Compute difference
        grad_diff = {}
        for name in model_a.keys():
            if name in model_b:
                grad_diff[name] = model_b[name] - model_a[name]
        
        return grad_diff
    
    def compute_sample_influence(
        self,
        sample: str,
        model: nn.Module,
        tokenizer,
        data_type: str = "sequence",
    ) -> Dict[str, torch.Tensor]:
        """
        특정 샘플의 influence (gradient) 계산
        
        This is similar to GradientAlignmentAttack.compute_sample_gradient
        but can be used independently
        """
        model.eval()
        model.zero_grad()
        _nt = (
            hasattr(model, "config")
            and ("esm" in (getattr(model.config, "model_type", "") or "")
                 or "nucleotide" in (getattr(model.config, "_name_or_path", "") or "").lower()
                 or "instadeep" in (getattr(model.config, "_name_or_path", "") or "").lower())
        )

        if data_type == "sequence":
            if _nt:
                max_len = min(2048, getattr(tokenizer, "model_max_length", 1000))
                out = tokenizer.batch_encode_plus(
                    [sample],
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=max_len,
                )
                input_ids = out["input_ids"].clone()
                vs = _embedding_vocab_size(model)
                if vs is not None:
                    input_ids = torch.clamp(input_ids, 0, vs - 1)
                input_ids = input_ids.to(self.device)
                pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
                attention_mask = (input_ids != pad_id).long()
                enc = {"input_ids": input_ids, "attention_mask": attention_mask}
            else:
                enc = tokenizer(
                    sample,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                )
                input_ids = enc["input_ids"].clone()
                vs = _embedding_vocab_size(model)
                if vs is not None:
                    input_ids = torch.clamp(input_ids, 0, vs - 1)
                enc["input_ids"] = input_ids
                enc = {k: v.to(self.device) for k, v in enc.items()}
            _mn = model.__class__.__name__.lower()
            _is_mlm = _nt or "esm" in _mn
            if "hyena" in _mn:
                enc.pop("attention_mask", None)
            if not _is_mlm and ("hyena" in _mn or "ssm" in _mn):
                outputs = model(**enc, labels=enc["input_ids"])
                loss = outputs.loss
            else:
                forward_kw = dict(enc)
                if _nt and "attention_mask" in forward_kw:
                    forward_kw["encoder_attention_mask"] = forward_kw["attention_mask"]
                outputs = model(**forward_kw)
                logits = outputs.logits
                V = logits.size(-1)
                labels = enc["input_ids"].clone()
                if enc.get("attention_mask") is not None:
                    labels[enc["attention_mask"] == 0] = -100
                else:
                    pad_id = getattr(tokenizer, "pad_token_id", None)
                    if pad_id is not None:
                        labels[labels == pad_id] = -100
                labels_safe = labels.clone()
                labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                if (labels_safe != -100).sum().item() == 0:
                    raise ValueError("GlobalModelDifferenceAttackFL: all labels ignored (mask/vocab mismatch)")
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, V),
                    labels_safe.view(-1),
                    ignore_index=-100,
                )
        elif data_type == "expression":
            if isinstance(sample, str):
                sample = np.array([float(x) for x in sample.split(",")])
            
            x = torch.FloatTensor(sample).unsqueeze(0).to(self.device)
            outputs = model(x)
            loss = model.compute_loss(x, outputs) if hasattr(model, 'compute_loss') else getattr(outputs, 'loss', None)
        if loss is None:
            raise RuntimeError("GlobalModelDifferenceAttackFL: loss was not set")
        loss.backward()
        
        gradients = {}
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                gradients[name] = param.grad.detach().cpu().clone()
        
        model.zero_grad()
        return gradients
    
    def evaluate_membership_across_rounds(
        self,
        member_samples: List[str],
        non_member_samples: List[str],
        model: nn.Module,
        tokenizer,
        target_rounds: List[int],
        data_type: str = "sequence",
    ) -> Dict[str, float]:
        """
        여러 round에 걸쳐 membership inference
        
        각 round pair의 gradient difference와 sample influence를 비교
        
        Parameters
        ----------
        member_samples : List[str]
            Member samples
        non_member_samples : List[str]
            Non-member samples
        model : nn.Module
            Current model (for computing sample gradients)
        tokenizer : Tokenizer
            Tokenizer
        target_rounds : List[int]
            Rounds to analyze
        data_type : str
            "sequence" or "expression"
        
        Returns
        -------
        results : dict
            AUROC and statistics
        """
        member_scores = []
        non_member_scores = []
        
        # For each consecutive round pair
        for i in range(len(target_rounds) - 1):
            round_a = target_rounds[i]
            round_b = target_rounds[i + 1]
            
            # Compute gradient difference
            grad_diff = self.compute_gradient_difference(round_a, round_b)
            
            # Score members
            for sample in member_samples:
                sample_grad = self.compute_sample_influence(
                    sample, model, tokenizer, data_type
                )
                
                # Alignment with gradient difference
                score = self._compute_alignment(sample_grad, grad_diff)
                member_scores.append(score)
            
            # Score non-members
            for sample in non_member_samples:
                sample_grad = self.compute_sample_influence(
                    sample, model, tokenizer, data_type
                )
                score = self._compute_alignment(sample_grad, grad_diff)
                non_member_scores.append(score)
        
        # AUROC
        y_true = [1] * len(member_scores) + [0] * len(non_member_scores)
        y_scores = member_scores + non_member_scores
        
        if len(set(y_true)) == 2:
            auroc = roc_auc_score(y_true, y_scores)
        else:
            auroc = 0.5
            
        print(f"Global Difference  Results:")
        print(f"    AUROC: {auroc:.4f}")
        print(f"    Member score (alignment): {np.mean(member_scores):.4f}")
        print(f"    Non-member score (alignment): {np.mean(non_member_scores):.4f}")
        print(f"    score gap: {np.mean(member_scores) - np.mean(non_member_scores):.4f}")
        
        return {
            "auroc": auroc,
            "member_mean": np.mean(member_scores),
            "non_member_mean": np.mean(non_member_scores),
            "score_gap": np.mean(member_scores) - np.mean(non_member_scores),
            "n_round_pairs": len(target_rounds) - 1,
        }
    
    def _compute_alignment(
        self,
        grad_a: Dict[str, torch.Tensor],
        grad_b: Dict[str, torch.Tensor],
    ) -> float:
        """Cosine similarity between two gradients"""
        dot_product = 0.0
        norm_a = 0.0
        norm_b = 0.0
        
        for name in grad_a.keys():
            if name in grad_b:
                a = grad_a[name].flatten()
                b = grad_b[name].flatten()
                
                dot_product += torch.dot(a, b).item()
                norm_a += torch.sum(a ** 2).item()
                norm_b += torch.sum(b ** 2).item()
        
        if norm_a > 0 and norm_b > 0:
            return dot_product / (np.sqrt(norm_a) * np.sqrt(norm_b))
        return 0.0


# ============================================================================
# Attack 3: Update Dynamics Analysis
# ============================================================================

class UpdateDynamicsAnalyzer:
    """
    Analyze update dynamics for privacy leakage
    
    - Gradient sparsity
    - Directional alignment
    - Layer-wise concentration
    - Temporal persistence
    """
    
    def __init__(self):
        self.update_history = []  # (round, client_id, update)
    
    def record_update(
        self,
        round_idx: int,
        client_id: str,
        update: Dict[str, torch.Tensor],
    ):
        """Record client update"""
        update_copy = {k: v.cpu().clone() for k, v in update.items()}
        self.update_history.append((round_idx, client_id, update_copy))
    
    def compute_gradient_sparsity(
        self,
        update: Dict[str, torch.Tensor],
        threshold: float = 1e-5,
    ) -> float:
        """
        Gradient sparsity
        
        Sparse gradients → localized updates → membership signal
        
        Returns
        -------
        sparsity : float
            Fraction of near-zero gradients
        """
        total_params = 0
        sparse_params = 0
        
        for param in update.values():
            total_params += param.numel()
            sparse_params += (torch.abs(param) < threshold).sum().item()
        
        return sparse_params / total_params if total_params > 0 else 0.0
    
    def compute_layerwise_concentration(
        self,
        update: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """
        Layer-wise gradient concentration
        
        Certain layers may have stronger membership signals
        
        Returns
        -------
        concentration : dict
            Layer name → gradient norm
        """
        concentration = {}
        
        for name, param in update.items():
            concentration[name] = torch.norm(param).item()
        
        return concentration
    
    def compute_temporal_persistence(
        self,
        client_id: str,
        window: int = 5,
    ) -> float:
        """
        Temporal persistence of updates
        
        Persistent patterns → stronger membership signal
        
        Parameters
        ----------
        client_id : str
            Target client
        window : int
            Number of consecutive rounds to analyze
        
        Returns
        -------
        persistence : float
            Average cosine similarity across consecutive rounds
        """
        # Get updates for this client
        client_updates = [
            (r, u) for r, c, u in self.update_history if c == client_id
        ]
        
        if len(client_updates) < 2:
            return 0.0
        
        # Compute similarities
        similarities = []
        for i in range(min(window, len(client_updates) - 1)):
            _, update_a = client_updates[i]
            _, update_b = client_updates[i + 1]
            
            sim = self._cosine_similarity(update_a, update_b)
            similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _cosine_similarity(
        self,
        update_a: Dict[str, torch.Tensor],
        update_b: Dict[str, torch.Tensor],
    ) -> float:
        """Cosine similarity between updates"""
        dot_product = 0.0
        norm_a = 0.0
        norm_b = 0.0
        
        for name in update_a.keys():
            if name in update_b:
                a = update_a[name].flatten()
                b = update_b[name].flatten()
                
                dot_product += torch.dot(a, b).item()
                norm_a += torch.sum(a ** 2).item()
                norm_b += torch.sum(b ** 2).item()
        
        if norm_a > 0 and norm_b > 0:
            return dot_product / (np.sqrt(norm_a) * np.sqrt(norm_b))
        return 0.0
    
    def generate_report(self) -> Dict:
        """Generate comprehensive privacy leakage report"""
        report = {
            "total_updates": len(self.update_history),
            "clients": list(set(c for _, c, _ in self.update_history)),
            "rounds": list(set(r for r, _, _ in self.update_history)),
        }
        
        # Sparsity statistics
        sparsities = []
        for _, _, update in self.update_history:
            sp = self.compute_gradient_sparsity(update)
            sparsities.append(sp)
        
        report["sparsity"] = {
            "mean": np.mean(sparsities),
            "std": np.std(sparsities),
            "min": np.min(sparsities),
            "max": np.max(sparsities),
        }
        
        # Persistence statistics
        persistences = []
        for client in report["clients"]:
            pers = self.compute_temporal_persistence(client)
            persistences.append(pers)
        
        report["persistence"] = {
            "mean": np.mean(persistences),
            "std": np.std(persistences),
        }
        
        return report



# ============================================================================
# Attack 4: MaliciousObserverAttack
# ============================================================================

def _tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> float:
    """TPR at a fixed FPR threshold (e.g., 1%)."""
    try:
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y_true, y_score)
        # interpolate
        idx = np.searchsorted(fpr, target_fpr, side='right') - 1
        idx = max(0, min(idx, len(tpr) - 1))
        return float(tpr[idx])
    except Exception:
        return 0.0
    
class MaliciousObserverAttack:
    """
    Malicious Observer의 MIA 공격
    
    Malicious client가 global model을 관찰하여
    다른 client의 member 데이터를 추론
    """
    
    def __init__(
        self,
        malicious_client_id: str,
        model: nn.Module,
        tokenizer,
        device: str = "cuda",
    ):
        self.malicious_client_id = malicious_client_id
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # Global model history
        self.global_model_history = []  # (round, state_dict)
    
    def record_global_model(self, round_idx: int):
        """
        Global model 기록
        
        Malicious client가 매 라운드 global model 저장
        """
        state_dict = {
            name: param.cpu().clone()
            for name, param in self.model.named_parameters()
        }
        self.global_model_history.append((round_idx, state_dict))
    
    def attack_other_clients(
        self,
        target_client_id: str,
        suspected_member_seqs: List[str],
        suspected_non_member_seqs: List[str],
    ) -> Dict[str, float]:
        """
        다른 client의 member 데이터 추론
        
        Parameters
        ----------
        target_client_id : str
            공격 대상 client
        suspected_member_seqs : List[str]
            Member로 의심되는 시퀀스
        suspected_non_member_seqs : List[str]
            Non-member로 의심되는 시퀀스
        
        Returns
        -------
        results : dict
            MIA 결과
        """
        print(f"\n[Malicious Observer Attack]")
        print(f"  Attacker: {self.malicious_client_id}")
        print(f"  Target: {target_client_id}")
        
        # Current global model로 loss 계산
        self.model.eval()
        
        member_losses = []
        non_member_losses = []
        
        def _is_nt():
            if not hasattr(self.model, "config"):
                return False
            mt = getattr(self.model.config, "model_type", "") or ""
            name = (getattr(self.model.config, "_name_or_path", "") or "").lower()
            return "esm" in mt or "nucleotide" in name or "instadeep" in name

        with torch.no_grad():
            def _loss_one(seq):
                _nt = _is_nt()
                if _nt:
                    max_len = min(2048, getattr(self.tokenizer, "model_max_length", 1000))
                    out = self.tokenizer.batch_encode_plus(
                        [seq],
                        return_tensors="pt",
                        padding="max_length",
                        truncation=True,
                        max_length=max_len,
                    )
                    input_ids = out["input_ids"].clone()
                    vs = _embedding_vocab_size(self.model)
                    if vs is not None:
                        input_ids = torch.clamp(input_ids, 0, vs - 1)
                    input_ids = input_ids.to(self.device)
                    pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
                    attention_mask = (input_ids != pad_id).long()
                    enc = {"input_ids": input_ids, "attention_mask": attention_mask}
                else:
                    enc = self.tokenizer(
                        seq,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                    )
                    input_ids = enc["input_ids"].clone()
                    vs = _embedding_vocab_size(self.model)
                    if vs is not None:
                        input_ids = torch.clamp(input_ids, 0, vs - 1)
                    enc["input_ids"] = input_ids
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    if "hyena" in self.model.__class__.__name__.lower():
                        enc.pop("attention_mask", None)

                labels = enc["input_ids"].clone()
                if enc.get("attention_mask") is not None:
                    labels[enc["attention_mask"] == 0] = -100
                else:
                    pad_id = getattr(self.tokenizer, "pad_token_id", None)
                    if pad_id is not None:
                        labels[labels == pad_id] = -100

                mn = self.model.__class__.__name__.lower()
                if not _nt and ("hyena" in mn or "ssm" in mn):
                    outputs = self.model(**enc, labels=enc["input_ids"])
                    return outputs.loss.item()

                forward_kw = dict(enc)
                if _nt and "attention_mask" in forward_kw:
                    forward_kw["encoder_attention_mask"] = forward_kw["attention_mask"]
                outputs = self.model(**forward_kw)
                logits = outputs.logits
                V = logits.size(-1)
                labels_safe = labels.clone()
                labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                n_valid = (labels_safe != -100).sum().item()
                if n_valid == 0:
                    import warnings
                    warnings.warn(
                        "MaliciousObserverAttack: all labels ignored (mask/vocab mismatch?). "
                        "Check pad_token_id, attention_mask, and logits size vs tokenizer vocab."
                    )
                    return float("nan")
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, V),
                    labels_safe.view(-1),
                    ignore_index=-100,
                    reduction="mean",
                )
                return loss.item()

            for seq in suspected_member_seqs[:20]:
                try:
                    v = _loss_one(seq)
                    if not (isinstance(v, float) and np.isnan(v)):
                        member_losses.append(v)
                except Exception:
                    continue
            for seq in suspected_non_member_seqs[:20]:
                try:
                    v = _loss_one(seq)
                    if not (isinstance(v, float) and np.isnan(v)):
                        non_member_losses.append(v)
                except Exception:
                    continue

        if not member_losses or not non_member_losses:
            print("  ⚠ MaliciousObserverAttack: no valid losses (all ignored or exception). Check mask/vocab and tokenizer.")
        # 기본값 먼저 (예외가 나도 항상 정의됨)
        auroc = 0.5
        tpr1 = 0.5
        tpr5 = 0.5
        asr  = 0.5

        if len(member_losses) > 0 and len(non_member_losses) > 0:
            from sklearn.metrics import roc_auc_score

            member_losses_arr = np.array(member_losses, dtype=float)
            non_member_losses_arr = np.array(non_member_losses, dtype=float)

            y_true = np.array([1] * len(member_losses_arr) + [0] * len(non_member_losses_arr))
            y_scores = np.concatenate([-member_losses_arr, -non_member_losses_arr])

            try:
                # AUROC
                if np.unique(y_true).size >= 2:
                    auroc = float(roc_auc_score(y_true, y_scores))

                # TPR@FPR (labels/scores 말고 y_true/y_scores 사용!)
                tpr1 = float(_tpr_at_fpr(y_true, y_scores, 0.01))
                tpr5 = float(_tpr_at_fpr(y_true, y_scores, 0.05))

                # ASR
                threshold = float(np.median(non_member_losses_arr))
                asr = float(np.mean(np.concatenate([
                    member_losses_arr < threshold,
                    non_member_losses_arr >= threshold,
                ])))

            except Exception as e:
                print("MIA metric computation failed:", repr(e))
                # 기본값 유지
                pass
                
        member_mean = float(np.mean(member_losses)) if member_losses else float("nan")
        non_member_mean = float(np.mean(non_member_losses)) if non_member_losses else float("nan")
        results = {
            "auroc": auroc,
            "member_mean_loss": member_mean,
            "non_member_mean_loss": non_member_mean,
            "loss_gap": (non_member_mean - member_mean) if member_losses and non_member_losses else float("nan"),
            "tpr_at_1pct_fpr": tpr1,
            "tpr_at_5pct_fpr": tpr5,
            "attack_success_rate": asr,
        }
        
        print(f"Malicious  Results:")
        print(f"    AUROC: {results['auroc']:.4f}")
        print(f"    Member loss: {results['member_mean_loss']:.4f}")
        print(f"    Non-member loss: {results['non_member_mean_loss']:.4f}")
        print(f"    Loss gap: {results['loss_gap']:.4f}")
        print(f"    tpr_at_1pct_fpr: {results['tpr_at_1pct_fpr']:.4f}")
        print(f"    tpr_at_5pct_fpr: {results['tpr_at_5pct_fpr']:.4f}")
        print(f"    attack_success_rate: {results['attack_success_rate']:.4f}")
        
        return results


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("FL-specific MIA Attacks Example")
    print("="*70)
    
    # This would be integrated into the main FL training loop
    # See aim3a_federated_framework.py for integration
