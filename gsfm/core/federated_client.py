"""Federated Learning Client for Genomic Foundation Models

This module implements a federated learning client that:
- Performs local training on private genomic data
- Sends only model updates (not raw data) to server
- Supports LoRA/PEFT-based parameter-efficient training
- Optional local differential privacy
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from core.utils import fix_seed, compute_snp_loss_and_perplexity

def _get_snp_loss_sample(seq, model, tokenizer, device, step=30, max_pos=3000):
    """run.py 방식: SNP 위치에서만 loss. 위치 없으면 균등 간격 proxy 사용."""
    if compute_snp_loss_and_perplexity is None or not seq or not isinstance(seq, str):
        return None, None
    try:
        # proxy SNP positions (run.py는 diff_indices / snp_pos 사용)
        n = min(len(seq), max_pos)
        snp_positions = list(range(0, n, step))
        if not snp_positions:
            return None, None
        was_training = model.training
        model.eval()
        snp_loss, snp_ppl = compute_snp_loss_and_perplexity(seq, snp_positions, model, tokenizer, device)
        if was_training:
            model.train()
        return float(snp_loss), float(snp_ppl)
    except Exception as e:
        if not model.training:
            model.train()
        return None, None

class FederatedClient:
    """Federated Learning Client for genomic data."""
    
    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        tokenizer: Any,
        device: str,
        local_data: List[str],
    ):
        """Initialize federated client.
        
        Parameters
        ----------
        client_id : str
            Unique identifier for this client (e.g., "hospital_1")
        model : nn.Module
            Local copy of global model (typically PEFT/LoRA wrapped)
        tokenizer : Any
            Tokenizer for genomic sequences
        device : str
            Device for training ("cuda" or "cpu")
        local_data : List[str]
            Private genomic sequences for this client
        """
        self.client_id = client_id
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.local_data = local_data
        
        # Training history
        self.history = {
            "rounds": [],
            "losses": [],
            "SNP losses": [],
        }

    def set_global_parameters(self, global_params: Dict[str, torch.Tensor]) -> None:
        """Update local model with global parameters from server.
        
        Parameters
        ----------
        global_params : Dict[str, torch.Tensor]
            Global model parameters (typically only trainable params)
        """
        state_dict = self.model.state_dict()
        
        for name, param in global_params.items():
            if name in state_dict:
                state_dict[name] = param.to(self.device)
        
        self.model.load_state_dict(state_dict, strict=False)
    
    def get_trainable_parameters(self) -> Dict[str, torch.Tensor]:
        """Extract trainable parameters from local model.
        
        Returns only parameters with requires_grad=True.
        """
        return {
            name: param.detach().cpu().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    def _is_nucleotide_transformer(self) -> bool:
        """InstaDeep Nucleotide Transformer (ESM 계열) 여부."""
        if hasattr(self.model, "config"):
            mt = getattr(self.model.config, "model_type", "") or ""
            name = getattr(self.model.config, "_name_or_path", "") or ""
            if "esm" in mt or "nucleotide" in name.lower() or "instadeep" in name.lower():
                return True
        return False

    def _simple_batch_tokenize(
        self,
        texts: Sequence[str],
        max_length: int = 2048
    ) -> Dict[str, torch.Tensor]:
        """Tokenize a batch of sequences. NT는 InstaDeep 예제 방식(batch_encode_plus, padding='max_length', attention_mask = input_ids != pad_token_id)."""
        max_pos = getattr(self.model.config, "max_position_embeddings", 2048)
        use_nt_style = self._is_nucleotide_transformer()

        def _embed_size():
            emb = getattr(self.model, "get_input_embeddings", None) and self.model.get_input_embeddings()
            if emb is not None and getattr(emb, "weight", None) is not None:
                return int(emb.weight.shape[0])
            return getattr(self.model.config, "vocab_size", None)

        if use_nt_style:
            max_len = min(max_length, getattr(self.tokenizer, "model_max_length", 1000))
            out = self.tokenizer.batch_encode_plus(
                list(texts),
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_len,
            )
            input_ids = out["input_ids"].clone()
            vs = _embed_size()
            if vs is not None:
                input_ids = torch.clamp(input_ids, 0, vs - 1)
            input_ids = input_ids.to(self.device)
            pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
            attention_mask = (input_ids != pad_id).long()
            enc = {"input_ids": input_ids, "attention_mask": attention_mask}
        else:
            enc = self.tokenizer(
                list(texts),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=min(2048, max_pos),
            )
            input_ids = enc["input_ids"].clone()
            vs = _embed_size()
            if vs is not None:
                input_ids = torch.clamp(input_ids, 0, vs - 1)
            enc["input_ids"] = input_ids
            enc = {k: v.to(self.device) for k, v in enc.items()}
            if "attention_mask" in enc:
                model_name = self.model.__class__.__name__.lower()
                if "hyena" in model_name or "ssm" in model_name:
                    del enc["attention_mask"]
        return enc
    
    def local_train(
        self,
        global_params: Optional[Dict[str, torch.Tensor]] = None,
        local_epochs: int = 1,
        batch_size: int = 2,
        lr: float = 1e-4,
        max_length: int = 2048,
        grad_clip: float = 1.0,
        use_fedprox: bool = False,
        fedprox_mu: float = 0.01,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Perform local training on private genomic data.
        
        Parameters
        ----------
        global_params : Optional[Dict[str, torch.Tensor]]
            Global model parameters from server (if None, use current model state)
        local_epochs : int
            Number of local training epochs
        batch_size : int
            Batch size for local training
        lr : float
            Learning rate
        max_length : int
            Maximum sequence length
        grad_clip : float
            Gradient clipping threshold
        use_fedprox : bool
            Whether to use FedProx proximal term
        fedprox_mu : float
            FedProx regularization parameter
        verbose : bool
            Print training progress
        
        Returns
        -------
        Dict[str, Any]
            Dictionary with:
            - "parameters": updated model parameters
            - "num_samples": number of training samples
            - "loss": average training loss
        """

        # Update model with global parameters
        if global_params is not None:
            self.set_global_parameters(global_params)
        
        # Store initial global parameters for FedProx
        if use_fedprox:
            global_params_copy = copy.deepcopy(self.get_trainable_parameters())
            for name, param in global_params_copy.items():
                global_params_copy[name] = param.to(self.device)
        
        self.model.train()
        
        # Get trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        if not trainable_params:
            raise ValueError("No trainable parameters found in model")
        
        # Initialize optimizer
        optimizer = torch.optim.AdamW(trainable_params, lr=lr)
        
        # Training loop
        losses, snp_losses = [], []
        num_samples = len(self.local_data)
        
        if num_samples == 0:
            raise ValueError(f"Client {self.client_id} has no training data")
        
        for epoch in range(local_epochs):
            epoch_losses, epoch_snp_losses = [], []
            epoch_snp_loss = 0.0
            # Shuffle data
            indices = torch.randperm(num_samples).tolist()
            
            # Batch training
            for i in range(0, num_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_texts = [self.local_data[idx] for idx in batch_indices]
                
                # Tokenize
                enc = self._simple_batch_tokenize(batch_texts, max_length=max_length)
                input_ids = enc.get("input_ids")
                
                if input_ids is None:
                    continue
                
                # Forward pass
                input_ids = enc.get("input_ids")
                labels = input_ids.clone()
                if enc.get("attention_mask") is not None:
                    labels[enc["attention_mask"] == 0] = -100
                else:
                    pad_id = getattr(self.tokenizer, "pad_token_id", None)
                    if pad_id is not None:
                        labels[labels == pad_id] = -100

                model_name = self.model.__class__.__name__.lower()
                loss = None
                # ESM/NT는 MLM만 지원. labels 인자로 넘기면 안 됨 (index out of bounds 등)
                is_mlm = self._is_nucleotide_transformer() or "esm" in model_name
                if not is_mlm and ("hyena" in model_name or "ssm" in model_name):
                    # Causal LM only: pass labels for next-token loss
                    outputs = self.model(**enc, labels=input_ids)
                    loss = outputs.loss
                else:
                    # MLM (DNABERT-2, NT, ESM): encoder_attention_mask 전달, logits + labels_safe로 CE
                    forward_kw = dict(enc)
                    if self._is_nucleotide_transformer() and "attention_mask" in forward_kw:
                        forward_kw["encoder_attention_mask"] = forward_kw["attention_mask"]
                    outputs = self.model(**forward_kw)
                    logits = outputs.logits
                    V = logits.size(-1)
                    labels_safe = labels.clone()
                    labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                    loss = F.cross_entropy(
                        logits.view(-1, V),
                        labels_safe.view(-1),
                        ignore_index=-100,
                    )
                if loss is None:
                    raise RuntimeError("loss was not set in forward pass (model_name=%s)" % model_name)
                # Add FedProx proximal term
                if use_fedprox:
                    proximal_term = 0.0
                    for name, param in self.model.named_parameters():
                        if param.requires_grad and name in global_params_copy:
                            proximal_term += torch.sum(
                                (param - global_params_copy[name]) ** 2
                            )
                    loss = loss + (fedprox_mu / 2) * proximal_term
                
                # Backward pass
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                
                # Gradient clipping
                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                
                optimizer.step()

                snp_loss, _ = _get_snp_loss_sample(
                    self.local_data[0], self.model, self.tokenizer, self.device
                )
                epoch_losses.append(float(loss.detach().cpu()))
                epoch_snp_losses.append(snp_loss)
            
            avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
            avg_epoch_snp_loss = np.mean(epoch_snp_losses) if epoch_losses else 0.0
            losses.extend(epoch_losses)
            snp_losses.extend(epoch_snp_losses)
            
            if verbose:
                print(
                    f"[Client {self.client_id}] Epoch {epoch + 1}/{local_epochs}, "
                    f"Loss: {avg_epoch_loss:.4f}, SNP Loss: {avg_epoch_snp_loss:.4f}"
                )
        
        avg_loss = np.mean(losses) if losses else 0.0
        avg_snp_loss = np.mean(snp_losses) if losses else 0.0
        
        # Record history
        self.history["rounds"].append(len(self.history["rounds"]) + 1)
        self.history["losses"].append(avg_loss)
        self.history["SNP losses"].append(avg_snp_loss)
        
        # Return updated parameters
        return {
            "client_id": self.client_id,
            "parameters": self.get_trainable_parameters(),
            "num_samples": num_samples,
            "loss": avg_loss,
            "SNP loss": avg_snp_loss,
        }
    
    def local_train_dp(
        self,
        global_params: Optional[Dict[str, torch.Tensor]] = None,
        local_epochs: int = 1,
        batch_size: int = 2,
        lr: float = 1e-4,
        max_length: int = 2048,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Local training with differential privacy (Opacus).
        
        This provides local DP guarantees for each client's data.
        
        Parameters
        ----------
        global_params : Optional[Dict[str, torch.Tensor]]
            Global model parameters from server
        local_epochs : int
            Number of local epochs
        batch_size : int
            Batch size
        lr : float
            Learning rate
        max_length : int
            Maximum sequence length
        noise_multiplier : float
            DP noise multiplier
        max_grad_norm : float
            DP gradient clipping threshold
        verbose : bool
            Print progress
        
        Returns
        -------
        Dict[str, Any]
            Dictionary with updated parameters, num_samples, loss, and epsilon
        """
        try:
            from opacus import PrivacyEngine
        except ImportError as e:
            raise ImportError(
                "Opacus required for DP training. Install: pip install opacus"
            ) from e
        
        # Update with global parameters
        if global_params is not None:
            self.set_global_parameters(global_params)
        
        self.model.train()
        
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr)
        
        # Attach privacy engine
        privacy_engine = PrivacyEngine()
        self.model, optimizer, _ = privacy_engine.make_private(
            module=self.model,
            optimizer=optimizer,
            data_loader=None,  # Manual stepping
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
        )
        
        # Training loop (similar to local_train)
        losses = []
        num_samples = len(self.local_data)
        
        for epoch in range(local_epochs):
            epoch_losses = []
            indices = torch.randperm(num_samples).tolist()
            
            for i in range(0, num_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_texts = [self.local_data[idx] for idx in batch_indices]
                
                enc = self._simple_batch_tokenize(batch_texts, max_length=max_length)
                input_ids = enc.get("input_ids")
                
                if input_ids is None:
                    continue
                
                labels = enc["input_ids"].clone()
                if enc.get("attention_mask") is not None:
                    labels[enc["attention_mask"] == 0] = -100
                else:
                    pad_id = getattr(self.tokenizer, "pad_token_id", None)
                    if pad_id is not None:
                        labels[labels == pad_id] = -100
                model_name = self.model.__class__.__name__.lower()
                is_mlm = self._is_nucleotide_transformer() or "esm" in model_name
                if not is_mlm and ("hyena" in model_name or "ssm" in model_name):
                    outputs = self.model(**enc, labels=enc["input_ids"])
                    loss = outputs.loss
                else:
                    forward_kw = dict(enc)
                    if self._is_nucleotide_transformer() and "attention_mask" in forward_kw:
                        forward_kw["encoder_attention_mask"] = forward_kw["attention_mask"]
                    outputs = self.model(**forward_kw)
                    logits = outputs.logits
                    V = logits.size(-1)
                    labels_safe = labels.clone()
                    labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                    loss = F.cross_entropy(
                        logits.view(-1, V),
                        labels_safe.view(-1),
                        ignore_index=-100,
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                
                epoch_losses.append(float(loss.detach().cpu()))
            
            avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
            losses.extend(epoch_losses)
            
            if verbose:
                print(
                    f"[Client {self.client_id}] DP Epoch {epoch + 1}/{local_epochs}, "
                    f"Loss: {avg_epoch_loss:.4f}"
                )
        
        # Compute privacy budget
        try:
            epsilon = privacy_engine.get_epsilon(delta=1e-5)
        except Exception:
            epsilon = None
        
        avg_loss = np.mean(losses) if losses else 0.0
        
        return {
            "client_id": self.client_id,
            "parameters": self.get_trainable_parameters(),
            "num_samples": num_samples,
            "loss": avg_loss,
            "epsilon": epsilon,
            "delta": 1e-5,
        }
    
    def evaluate(
        self,
        test_sequences: List[str],
        max_length: int = 2048,
        batch_size: int = 4,
    ) -> Dict[str, float]:
        """Evaluate model on test sequences.
        
        Parameters
        ----------
        test_sequences : List[str]
            Test genomic sequences
        max_length : int
            Maximum sequence length
        batch_size : int
            Batch size for evaluation
        
        Returns
        -------
        Dict[str, float]
            Evaluation metrics (loss, perplexity)
        """
        self.model.eval()
        
        losses = []
        num_samples = len(test_sequences)
        
        with torch.no_grad():
            for i in range(0, num_samples, batch_size):
                batch = test_sequences[i:i + batch_size]
                enc = self._simple_batch_tokenize(batch, max_length=max_length)
                input_ids = enc.get("input_ids")
                
                if input_ids is None:
                    continue
                
                labels = enc["input_ids"].clone()
                if enc.get("attention_mask") is not None:
                    labels[enc["attention_mask"] == 0] = -100
                else:
                    pad_id = getattr(self.tokenizer, "pad_token_id", None)
                    if pad_id is not None:
                        labels[labels == pad_id] = -100
                model_name = self.model.__class__.__name__.lower()
                is_mlm = self._is_nucleotide_transformer() or "esm" in model_name
                if not is_mlm and ("hyena" in model_name or "ssm" in model_name):
                    outputs = self.model(**enc, labels=enc["input_ids"])
                    loss = outputs.loss
                else:
                    forward_kw = dict(enc)
                    if self._is_nucleotide_transformer() and "attention_mask" in forward_kw:
                        forward_kw["encoder_attention_mask"] = forward_kw["attention_mask"]
                    outputs = self.model(**forward_kw)
                    logits = outputs.logits
                    V = logits.size(-1)
                    labels_safe = labels.clone()
                    labels_safe[(labels_safe < 0) | (labels_safe >= V)] = -100
                    loss = F.cross_entropy(
                        logits.view(-1, V),
                        labels_safe.view(-1),
                        ignore_index=-100,
                    )
                losses.append(float(loss.cpu()))
        
        avg_loss = np.mean(losses) if losses else 0.0
        perplexity = np.exp(avg_loss)
        
        return {
            "loss": avg_loss,
            "perplexity": perplexity,
        }
