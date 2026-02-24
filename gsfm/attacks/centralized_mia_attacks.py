"""
Centralized MIA Attacks (Non-FL Version)
=========================================

FL-specific MIA attacks의 centralized 버전
- Gradient Alignment Attack → Single Model Gradient Analysis
- Global Model Difference Attack → Model Update Analysis
- Update Dynamics Analysis → Training Dynamics Analysis
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_auc_score, roc_curve


def _embedding_vocab_size(model: nn.Module) -> Optional[int]:
    """실제 embedding 행 수 (index out of bounds 방지용 clamp 상한)."""
    emb = getattr(model, "get_input_embeddings", None) and model.get_input_embeddings()
    if emb is not None and getattr(emb, "weight", None) is not None:
        return int(emb.weight.shape[0])
    return getattr(model.config, "vocab_size", None)


# ============================================================================
# Attack 1: Gradient Analysis (Centralized)
# ============================================================================

class GradientAnalysisAttack:
    """
    Centralized Gradient Analysis Attack
    
    FL의 Gradient Alignment Attack의 centralized 버전
    단일 모델의 gradient를 분석하여 membership 추론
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
        sample: str,
        data_type: str = "sequence",
    ) -> Dict[str, torch.Tensor]:
        """
        단일 샘플에 대한 gradient 계산
        
        Parameters
        ----------
        sample : str
            Genomic sequence
        data_type : str
            "sequence" or "expression"
        
        Returns
        -------
        gradients : Dict[str, torch.Tensor]
            Parameter별 gradient
        """
        self.model.eval()
        self.model.zero_grad()
        
        if data_type == "sequence":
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
            if "hyena" in self.model.__class__.__name__.lower() or "ssm" in self.model.__class__.__name__.lower():
                enc.pop("attention_mask", None)
            labels = enc["input_ids"].clone()
            if enc.get("attention_mask") is not None:
                labels[enc["attention_mask"] == 0] = -100
            else:
                pad_id = getattr(self.tokenizer, "pad_token_id", None)
                if pad_id is not None:
                    labels[labels == pad_id] = -100
            mn = self.model.__class__.__name__.lower()
            is_mlm = "esm" in mn
            if not is_mlm and ("hyena" in mn or "ssm" in mn):
                outputs = self.model(**enc, labels=enc["input_ids"])
                loss = outputs.loss
            else:
                outputs = self.model(**enc)
                logits = outputs.logits
                V = logits.size(-1)
                labels_safe = labels.clone()
                labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                import torch.nn.functional as F
                loss = F.cross_entropy(
                    logits.view(-1, V),
                    labels_safe.view(-1),
                    ignore_index=-100,
                )
        
        elif data_type == "expression":
            # Gene expression
            if isinstance(sample, str):
                sample = np.array([float(x) for x in sample.split(",")])
            
            x = torch.FloatTensor(sample).unsqueeze(0).to(self.device)
            outputs = self.model(x)
            loss = self.model.compute_loss(x, outputs) if hasattr(self.model, 'compute_loss') else getattr(outputs, 'loss', None)
        if loss is None:
            raise RuntimeError("GradientAnalysisAttack: loss was not set")
        # Backward
        loss.backward()
        
        # Extract gradients
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                gradients[name] = param.grad.detach().cpu().clone()
        
        self.model.zero_grad()
        return gradients
    
    def compute_gradient_norm(
        self,
        gradients: Dict[str, torch.Tensor],
    ) -> float:
        """
        Gradient의 L2 norm 계산
        
        Member → 작은 norm (잘 학습됨)
        Non-member → 큰 norm (학습 안 됨)
        """
        total_norm = 0.0
        for grad in gradients.values():
            total_norm += torch.sum(grad ** 2).item()
        
        return np.sqrt(total_norm)
    
    def evaluate_membership(
        self,
        member_samples: List[str],
        non_member_samples: List[str],
        data_type: str = "sequence",
    ) -> Dict[str, float]:
        """
        Membership inference attack 평가
        
        Gradient norm 기반
        
        Parameters
        ----------
        member_samples : List[str]
            Member samples (학습 데이터)
        non_member_samples : List[str]
            Non-member samples
        data_type : str
            "sequence" or "expression"
        
        Returns
        -------
        results : dict
            AUROC, gradient norms, etc.
        """
        member_norms = []
        non_member_norms = []
        
        print(f"  Computing gradient norms for {len(member_samples)} members...")
        for sample in member_samples:
            try:
                grad = self.compute_sample_gradient(sample, data_type)
                norm = self.compute_gradient_norm(grad)
                member_norms.append(norm)
            except Exception as e:
                continue
        
        print(f"  Computing gradient norms for {len(non_member_samples)} non-members...")
        for sample in non_member_samples:
            try:
                grad = self.compute_sample_gradient(sample, data_type)
                norm = self.compute_gradient_norm(grad)
                non_member_norms.append(norm)
            except Exception as e:
                continue
        
        # AUROC (낮은 norm = member)
        if len(member_norms) > 0 and len(non_member_norms) > 0:
            y_true = [1] * len(member_norms) + [0] * len(non_member_norms)
            # Invert scores (lower norm = higher score for member)
            y_scores = [-n for n in member_norms] + [-n for n in non_member_norms]
            
            try:
                auroc = roc_auc_score(y_true, y_scores)
            except:
                auroc = 0.5
        else:
            auroc = 0.5
        
        return {
            "auroc": auroc,
            "member_mean_norm": np.mean(member_norms) if member_norms else 0.0,
            "member_std_norm": np.std(member_norms) if member_norms else 0.0,
            "non_member_mean_norm": np.mean(non_member_norms) if non_member_norms else 0.0,
            "non_member_std_norm": np.std(non_member_norms) if non_member_norms else 0.0,
            "norm_gap": (np.mean(non_member_norms) - np.mean(member_norms)) if member_norms and non_member_norms else 0.0,
        }


# ============================================================================
# Attack 2: Model Update Analysis (Centralized)
# ============================================================================

class ModelUpdateAnalysisAttack:
    """
    Centralized Model Update Analysis
    
    FL의 Global Model Difference Attack의 centralized 버전
    학습 중 모델 변화를 관찰하여 membership 추론
    """
    
    def __init__(
        self,
        device: str = "cuda",
    ):
        self.device = device
        self.model_checkpoints = []  # (epoch, state_dict)
    
    def record_checkpoint(
        self,
        epoch: int,
        model_state: Dict[str, torch.Tensor],
    ):
        """
        학습 중 checkpoint 기록
        
        Parameters
        ----------
        epoch : int
            Epoch number
        model_state : Dict[str, torch.Tensor]
            Model state dict
        """
        state_copy = {
            k: v.cpu().clone() for k, v in model_state.items()
        }
        self.model_checkpoints.append((epoch, state_copy))
    
    def compute_model_difference(
        self,
        epoch_a: int,
        epoch_b: int,
    ) -> Dict[str, torch.Tensor]:
        """
        두 epoch 사이의 model difference 계산
        
        Parameters
        ----------
        epoch_a, epoch_b : int
            Epoch indices
        
        Returns
        -------
        diff : Dict[str, torch.Tensor]
            Model difference
        """
        # Find checkpoints
        model_a = None
        model_b = None
        
        for e, state in self.model_checkpoints:
            if e == epoch_a:
                model_a = state
            if e == epoch_b:
                model_b = state
        
        if model_a is None or model_b is None:
            raise ValueError(f"Checkpoints for epochs {epoch_a}, {epoch_b} not found")
        
        # Compute difference
        diff = {}
        for name in model_a.keys():
            if name in model_b:
                diff[name] = model_b[name] - model_a[name]
        
        return diff
    
    def compute_sample_influence(
        self,
        sample: str,
        model: nn.Module,
        tokenizer,
        data_type: str = "sequence",
    ) -> Dict[str, torch.Tensor]:
        """
        샘플의 influence (gradient) 계산
        """
        model.eval()
        model.zero_grad()
        
        if data_type == "sequence":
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
            if "hyena" in model.__class__.__name__.lower() or "ssm" in model.__class__.__name__.lower():
                enc.pop("attention_mask", None)
            labels = enc["input_ids"].clone()
            if enc.get("attention_mask") is not None:
                labels[enc["attention_mask"] == 0] = -100
            else:
                pad_id = getattr(tokenizer, "pad_token_id", None)
                if pad_id is not None:
                    labels[labels == pad_id] = -100
            mn = model.__class__.__name__.lower()
            is_mlm = "esm" in mn
            if not is_mlm and ("hyena" in mn or "ssm" in mn):
                outputs = model(**enc, labels=enc["input_ids"])
                loss = outputs.loss
            else:
                outputs = model(**enc)
                logits = outputs.logits
                V = logits.size(-1)
                labels_safe = labels.clone()
                labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                import torch.nn.functional as F
                loss = F.cross_entropy(
                    logits.view(-1, V),
                    labels_safe.view(-1),
                    ignore_index=-100,
                )
        elif data_type == "expression":
            if isinstance(sample, str):
                sample = np.array([float(x) for x in sample.split(",")])
            
            x = torch.FloatTensor(sample).unsqueeze(0).to(self.device)
            outputs = model(x)
            loss = model.compute_loss(x, outputs) if hasattr(model, 'compute_loss') else outputs.loss
        
        loss.backward()
        
        gradients = {}
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                gradients[name] = param.grad.detach().cpu().clone()
        
        model.zero_grad()
        return gradients
    
    def evaluate_membership_across_epochs(
        self,
        member_samples: List[str],
        non_member_samples: List[str],
        model: nn.Module,
        tokenizer,
        target_epochs: List[int],
        data_type: str = "sequence",
    ) -> Dict[str, float]:
        """
        여러 epoch에 걸쳐 membership inference
        
        Parameters
        ----------
        member_samples : List[str]
            Member samples
        non_member_samples : List[str]
            Non-member samples
        model : nn.Module
            Current model
        tokenizer : Tokenizer
            Tokenizer
        target_epochs : List[int]
            Epochs to analyze
        data_type : str
            "sequence" or "expression"
        
        Returns
        -------
        results : dict
            AUROC and statistics
        """
        member_scores = []
        non_member_scores = []
        
        # For each consecutive epoch pair
        for i in range(len(target_epochs) - 1):
            epoch_a = target_epochs[i]
            epoch_b = target_epochs[i + 1]
            
            # Compute model difference
            model_diff = self.compute_model_difference(epoch_a, epoch_b)
            
            # Score members
            for sample in member_samples:
                try:
                    sample_grad = self.compute_sample_influence(
                        sample, model, tokenizer, data_type
                    )
                    
                    # Alignment with model difference
                    score = self._compute_alignment(sample_grad, model_diff)
                    member_scores.append(score)
                except:
                    continue
            
            # Score non-members
            for sample in non_member_samples:
                try:
                    sample_grad = self.compute_sample_influence(
                        sample, model, tokenizer, data_type
                    )
                    score = self._compute_alignment(sample_grad, model_diff)
                    non_member_scores.append(score)
                except:
                    continue
        
        # AUROC
        if len(member_scores) > 0 and len(non_member_scores) > 0:
            y_true = [1] * len(member_scores) + [0] * len(non_member_scores)
            y_scores = member_scores + non_member_scores
            
            try:
                auroc = roc_auc_score(y_true, y_scores)
            except:
                auroc = 0.5
        else:
            auroc = 0.5
        
        return {
            "auroc": auroc,
            "member_mean": np.mean(member_scores) if member_scores else 0.0,
            "non_member_mean": np.mean(non_member_scores) if non_member_scores else 0.0,
            "score_gap": (np.mean(member_scores) - np.mean(non_member_scores)) if member_scores and non_member_scores else 0.0,
            "n_epoch_pairs": len(target_epochs) - 1,
        }
    
    def _compute_alignment(
        self,
        grad_a: Dict[str, torch.Tensor],
        grad_b: Dict[str, torch.Tensor],
    ) -> float:
        """Cosine similarity"""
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
# Attack 3: Training Dynamics Analysis (Centralized)
# ============================================================================

class TrainingDynamicsAnalyzer:
    """
    Centralized Training Dynamics Analysis
    
    FL의 Update Dynamics Analyzer의 centralized 버전
    학습 과정의 dynamics 분석
    """
    
    def __init__(self):
        self.gradient_history = []  # (epoch, gradients)
    
    def record_gradients(
        self,
        epoch: int,
        gradients: Dict[str, torch.Tensor],
    ):
        """Record gradients at each epoch"""
        grad_copy = {k: v.cpu().clone() for k, v in gradients.items()}
        self.gradient_history.append((epoch, grad_copy))
    
    
    
    def compute_layerwise_concentration(self, gradients, names=None, norm_type: float = 2.0):
        concentration = {}

        # 1) gradients가 "history(list)"면 마지막 것만 사용
        if isinstance(gradients, list) and gradients and isinstance(gradients[-1], (dict, list, tuple)):
            # heuristic: list 길이가 크고 원소가 dict/tuple이면 history일 가능성
            # 원소가 tensor list인 경우와 구분이 애매하지만, 현재 에러는 tuple이라 여기로 해결됨
            if not all(torch.is_tensor(x) for x in gradients):
                gradients = gradients[-1]

        # 2) dict / list / tuple 처리
        if isinstance(gradients, dict):
            items = gradients.items()
        elif isinstance(gradients, (list, tuple)):
            # (name,tensor) 리스트/튜플이면 dict로 변환 시도
            if gradients and isinstance(gradients[0], tuple) and len(gradients[0]) == 2 and isinstance(gradients[0][0], str):
                items = gradients  # already (name, something)
            else:
                if names is None:
                    names = [f"layer_{i}" for i in range(len(gradients))]
                items = zip(names, gradients)
        else:
            raise TypeError(f"Unsupported gradients type: {type(gradients)}")

        def unwrap_tensor(g):
            if torch.is_tensor(g):
                return g
            if isinstance(g, tuple):
                for x in g:
                    if torch.is_tensor(x):
                        return x
            return None

        for name, g in items:
            gt = unwrap_tensor(g)
            if gt is None:
                continue
            concentration[name] = torch.norm(gt.detach(), p=norm_type).item()

        return concentration

    def topk_from_concentration(self, concentration: Dict[str, float], k: int = 5) -> List[Tuple[str, float]]:
        """Returns sorted top-k (name, value) by descending value."""
        if not concentration:
            return []
        return sorted(concentration.items(), key=lambda x: x[1], reverse=True)[:k]


    def report_topk_concentration( self,
        gradients: Dict[str, torch.Tensor],
        k: int = 5,
        names: Optional[List[str]] = None,
        norm_type: float = 2.0,
        prefix: str = "  ",
    ) -> Dict[str, float]:
        """
        Computes layer-wise concentration and prints top-k nicely.
        Returns the full concentration dict (in case you want to log it).
        """
        concentration = self.compute_layerwise_concentration(gradients, names=names, norm_type=norm_type)
        topk = self.topk_from_concentration(concentration, k=k)

        print(f"{prefix}layer-wise concentration (norm p={norm_type}):")
        if not topk:
            print(f"{prefix}  (empty)")
            return concentration

        for name, val in topk:
            print(f"{prefix}  - {name}: {val:.4f}")

        total = sum(concentration.values()) or 1.0
        topk_share = sum(v for _, v in topk) / total
        print(f"{prefix}Top-{len(topk)} share: {topk_share:.3f}")

        return concentration


    def compute_gradient_sparsity(
        self,
        gradients: Dict[str, torch.Tensor],
        threshold: float = 1e-5,
    ) -> float:
        """
        Gradient sparsity
        
        Sparse gradients → localized updates
        
        Returns
        -------
        sparsity : float
            Fraction of near-zero gradients
        """
        total_params = 0
        sparse_params = 0
        
        for param in gradients.values():
            total_params += param.numel()
            sparse_params += (torch.abs(param) < threshold).sum().item()
        
        return sparse_params / total_params if total_params > 0 else 0.0
    
    # def compute_layerwise_concentration(
    #     self,
    #     gradients: Dict[str, torch.Tensor],
    # ) -> Dict[str, float]:
    #     """
    #     Layer-wise gradient concentration
        
    #     Returns
    #     -------
    #     concentration : dict
    #         Layer name → gradient norm
    #     """
    #     concentration = {}
        
    #     for name, param in gradients.items():
    #         concentration[name] = torch.norm(param).item()
        
    #     return concentration
    
    def compute_temporal_consistency(
        self,
        window: int = 5,
    ) -> float:
        """
        Temporal consistency of gradients
        
        Consistent patterns → member data dominance
        
        Parameters
        ----------
        window : int
            Number of consecutive epochs to analyze
        
        Returns
        -------
        consistency : float
            Average cosine similarity across consecutive epochs
        """
        if len(self.gradient_history) < 2:
            return 0.0
        
        # Compute similarities
        similarities = []
        for i in range(min(window, len(self.gradient_history) - 1)):
            _, grad_a = self.gradient_history[i]
            _, grad_b = self.gradient_history[i + 1]
            
            sim = self._cosine_similarity(grad_a, grad_b)
            similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _cosine_similarity(
        self,
        grad_a: Dict[str, torch.Tensor],
        grad_b: Dict[str, torch.Tensor],
    ) -> float:
        """Cosine similarity between gradients"""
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
    
    def generate_report(self) -> Dict:
        """Generate comprehensive training dynamics report"""
        report = {
            "total_epochs": len(self.gradient_history),
        }
        
        # Sparsity statistics
        sparsities = []
        for _, gradients in self.gradient_history:
            sp = self.compute_gradient_sparsity(gradients)
            sparsities.append(sp)
        
        report["sparsity"] = {
            "mean": np.mean(sparsities) if sparsities else 0.0,
            "std": np.std(sparsities) if sparsities else 0.0,
            "min": np.min(sparsities) if sparsities else 0.0,
            "max": np.max(sparsities) if sparsities else 0.0,
        }
        
        # Temporal consistency
        consistency = self.compute_temporal_consistency(window=5)
        report["temporal_consistency"] = consistency
        
        return report


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("Centralized MIA Attacks Example")
    print("="*70)
    
    # This would be integrated into centralized training
    # See run_centralized_mia.py for integration
