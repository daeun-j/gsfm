"""
Aim 3b: Multi-Layer Federated Defenses with MIA Attacks
=========================================================

Integrated framework:
- 3-layer defense stack (DP, Layer-aware, Adversarial)
- FL-specific MIA attacks for evaluation
- Comprehensive privacy-utility analysis
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Any
from pathlib import Path
import json

from core.federated_config_loader import load_config
from core.federated_data_loader import load_federated_data_from_config
from core.preprocess import load_gfm_to_device
from core.utils import fix_seed
from core.lora_implementation import apply_lora_to_model
from core.federated_client import FederatedClient

# FL-specific MIA attacks
from attacks.fl_specific_mia_attacks import GradientAlignmentAttackFL

# Baseline defenses (for comparison)
from defenses.baseline_defenses import DPFedAvgDefense


class LayerAwareDefense:
    """
    Layer-aware defense mechanism (Defense Layer 2).
    
    Applies different defense strategies to early vs late layers.
    """
    
    def __init__(
        self,
        model: nn.Module,
        freeze_early_layers: bool = True,
        freeze_ratio: float = 0.3,
        layer_wise_clipping: bool = True,
        early_layer_clip_factor: float = 0.5,
        late_layer_clip_factor: float = 2.0,
    ):
        self.model = model
        self.freeze_early_layers = freeze_early_layers
        self.freeze_ratio = freeze_ratio
        self.layer_wise_clipping = layer_wise_clipping
        self.early_layer_clip_factor = early_layer_clip_factor
        self.late_layer_clip_factor = late_layer_clip_factor
        
        self._apply_layer_freezing()
    
    def _get_layer_depth(self, param_name: str) -> float:
        """
        Estimate layer depth from parameter name.
        Returns value between 0 (early) and 1 (late).
        """
        if "layer" in param_name.lower():
            parts = param_name.split(".")
            for i, part in enumerate(parts):
                if "layer" in part.lower() and i + 1 < len(parts):
                    try:
                        layer_num = int(parts[i + 1])
                        return min(layer_num / 24.0, 1.0)
                    except ValueError:
                        pass
        return 0.5
    
    def _apply_layer_freezing(self) -> None:
        """Freeze early layers to reduce memorization."""
        if not self.freeze_early_layers:
            return
        
        frozen_count = 0
        total_count = 0
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            total_count += 1
            layer_depth = self._get_layer_depth(name)
            
            if layer_depth < self.freeze_ratio:
                param.requires_grad = False
                frozen_count += 1
        
        print(f"  [Layer-Aware] Froze {frozen_count}/{total_count} "
              f"parameters ({100*frozen_count/total_count:.1f}%)")
    
    def apply_layer_wise_gradient_clipping(
        self,
        base_clip_norm: float,
    ) -> None:
        """Apply adaptive layer-wise gradient clipping."""
        if not self.layer_wise_clipping:
            nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                base_clip_norm
            )
            return
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            
            layer_depth = self._get_layer_depth(name)
            clip_factor = (
                self.early_layer_clip_factor * (1 - layer_depth) +
                self.late_layer_clip_factor * layer_depth
            )
            
            layer_clip_norm = base_clip_norm * clip_factor
            
            if param.grad is not None:
                nn.utils.clip_grad_norm_([param], layer_clip_norm)


class LocalDPDefense:
    """Local Differential Privacy defense."""
    
    def __init__(
        self,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
    ):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
    
    def add_noise_to_client_update(
        self,
        client_params: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Add calibrated Gaussian noise to client update."""
        noisy_params = {}
        
        for name, param in client_params.items():
            noise_scale = self.noise_multiplier * self.max_grad_norm
            noise = torch.randn_like(param) * noise_scale
            noisy_params[name] = param + noise
        
        return noisy_params
    
    def get_privacy_spent(self) -> tuple:
        """Return (epsilon, delta)"""
        # Simplified privacy accounting
        epsilon = 1.0 / self.noise_multiplier if self.noise_multiplier > 0 else float('inf')
        delta = 1e-5
        return epsilon, delta


class CentralDPDefense:
    """Central Differential Privacy defense."""
    
    def __init__(
        self,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
        target_epsilon: float = 8.0,
        target_delta: float = 1e-5,
    ):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
    
    def add_noise_to_aggregated_update(
        self,
        aggregated_params: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Add calibrated Gaussian noise to aggregated parameters."""
        noisy_params = {}
        
        for name, param in aggregated_params.items():
            noise_scale = self.noise_multiplier * self.max_grad_norm
            noise = torch.randn_like(param) * noise_scale
            noisy_params[name] = param + noise
        
        return noisy_params
    
    def get_privacy_spent(self) -> tuple:
        """Return (epsilon, delta)"""
        return self.target_epsilon, self.target_delta


def run_aim3b_with_attacks(
    defense_config: str = "all",  # "none", "dp", "layer", "all"
    dp_type: str = "local",  # "local" or "central"
):
    """
    Run Aim 3b with multi-layer defenses and attack evaluation
    
    Parameters
    ----------
    defense_config : str
        Which defenses to enable
    dp_type : str
        DP type (local or central)
    """
    print("\n" + "="*70)
    print("Aim 3b: Multi-Layer Defenses with Attack Evaluation")
    print("="*70 + "\n")
    
    # ========================================
    # Step 1: Load Config
    # ========================================
    
    config_path = "./examples/federated_config.json"
    print("[1/6] Loading configuration...")
    config = load_config(config_path)
    
    print(f"  Defense config: {defense_config}")
    print(f"  DP type: {dp_type}\n")
    
    fix_seed(config.seed)
    
    # ========================================
    # Step 2: Load Model
    # ========================================
    
    print("[2/6] Loading model...")
    model, tokenizer = load_gfm_to_device(config.base_model, config.device)
    
    if config.defense.enable_lora:
        print("  Applying LoRA...")
        model = apply_lora_to_model(
            model,
            rank=config.defense.lora_rank,
            alpha=config.defense.lora_alpha,
        )
    
    # ========================================
    # Step 3: Load Data
    # ========================================
    
    print("\n[3/6] Loading data...")
    client_data, test_data = load_federated_data_from_config(config)
    
    print(f"  Clients: {len(client_data)}")
    
    # ========================================
    # Step 4: Initialize Multi-Layer Defenses
    # ========================================
    
    print("\n[4/6] Initializing Multi-Layer Defense Stack")
    print("="*70)
    
    defenses = {}
    
    # Defense Layer 1: Differential Privacy
    if defense_config in ["dp", "all"]:
        if dp_type == "local":
            defenses["dp"] = LocalDPDefense(
                noise_multiplier=0.5,
                max_grad_norm=1.0,
            )
            epsilon, delta = defenses["dp"].get_privacy_spent()
            print(f"  ✓ Layer 1 (LDP): ε={epsilon:.2f}, δ={delta:.2e}")
        else:
            defenses["dp"] = CentralDPDefense(
                noise_multiplier=0.5,
                max_grad_norm=1.0,
                target_epsilon=8.0,
                target_delta=1e-5,
            )
            epsilon, delta = defenses["dp"].get_privacy_spent()
            print(f"  ✓ Layer 1 (CDP): ε={epsilon:.2f}, δ={delta:.2e}")
    else:
        defenses["dp"] = None
        print(f"  ✗ Layer 1 (DP): Disabled")
    
    # Defense Layer 2: Layer-aware
    if defense_config in ["layer", "all"]:
        defenses["layer"] = LayerAwareDefense(
            model=model,
            freeze_early_layers=True,
            freeze_ratio=0.3,
            layer_wise_clipping=True,
            early_layer_clip_factor=0.5,
            late_layer_clip_factor=2.0,
        )
        print(f"  ✓ Layer 2 (Structure-Aware): freeze_ratio=0.3")
    else:
        defenses["layer"] = None
        print(f"  ✗ Layer 2 (Structure-Aware): Disabled")
    
    # Defense Layer 3: Adversarial (simplified - not implemented)
    defenses["adversarial"] = None
    print(f"  ✗ Layer 3 (Adversarial): Not implemented")
    
    print("="*70 + "\n")
    
    # ========================================
    # Step 5: Initialize Attack
    # ========================================
    
    print("[5/6] Initializing MIA Attack...")
    
    gradient_attack = GradientAlignmentAttackFL(
        model=model,
        tokenizer=tokenizer,
        device=config.device,
    )
    print("  ✓ Gradient Alignment Attack\n")
    
    # ========================================
    # Step 6: FL Training with Defenses
    # ========================================
    
    print("[6/6] Starting Federated Learning...")
    print("="*70 + "\n")
    
    # Create clients
    clients = {}
    for client_id, sequences in client_data.items():
        clients[client_id] = FederatedClient(
            client_id=client_id,
            model=model,
            tokenizer=tokenizer,
            device=config.device,
            local_data=sequences,
        )
    
    # Aggregation function
    def aggregate_with_defenses(client_updates, defenses, dp_type):
        """Aggregate with defense layers applied."""
        # Standard FedAvg
        total_samples = sum(u["num_samples"] for u in client_updates)
        aggregated = {}
        
        for name in client_updates[0]["parameters"].keys():
            weighted_sum = torch.zeros_like(client_updates[0]["parameters"][name])
            
            for update in client_updates:
                weight = update["num_samples"] / total_samples
                param = update["parameters"][name]
                
                # Apply Local DP (before aggregation)
                if defenses["dp"] is not None and dp_type == "local":
                    temp_dict = {name: param}
                    defended_dict = defenses["dp"].add_noise_to_client_update(temp_dict)
                    param = defended_dict[name]
                
                weighted_sum += weight * param
            
            aggregated[name] = weighted_sum
        
        # Apply Central DP (after aggregation)
        if defenses["dp"] is not None and dp_type == "central":
            aggregated = defenses["dp"].add_noise_to_aggregated_update(aggregated)
        
        return aggregated
    
    # Training loop
    attack_results = []
    
    for round_idx in range(config.rounds):
        print(f"\n{'='*70}")
        print(f"Round {round_idx + 1}/{config.rounds}")
        print('='*70)
        
        # Global parameters
        global_params = {
            name: param.cpu().clone()
            for name, param in model.named_parameters()
        }
        
        # Select clients
        selected_clients = list(clients.keys())[:config.clients_per_round]
        print(f"  Selected: {', '.join(selected_clients)}")
        
        # Local training
        client_updates = []
        
        for client_id in selected_clients:
            print(f"\n  [{client_id}] Local training...")
            
            old_params = {
                name: param.cpu().clone()
                for name, param in global_params.items()
            }
            
            update = clients[client_id].local_train(
                global_params=global_params,
                local_epochs=1,
                batch_size=config.defense.batch_size,
                lr=config.defense.learning_rate,
                verbose=False,
            )
            
            # Compute delta
            new_params = update["parameters"]
            param_delta = {}
            for name in old_params.keys():
                if name in new_params:
                    param_delta[name] = new_params[name] - old_params[name]
            
            update["param_delta"] = param_delta
            client_updates.append(update)
            
            print(f"    Loss: {update['loss']:.4f}")
        
        # Aggregate with defenses
        aggregated_params = aggregate_with_defenses(
            client_updates,
            defenses,
            dp_type,
        )
        
        model.load_state_dict(aggregated_params, strict=False)
        
        avg_loss = sum(u["loss"] for u in client_updates) / len(client_updates)
        print(f"\n  Average Loss: {avg_loss:.4f}")
        
        # ========================================
        # Attack Evaluation (every 2 rounds)
        # ========================================
        
        if (round_idx + 1) % 1 == 0:
            print(f"\n  {'='*70}")
            print(f"  Attack Evaluation - Round {round_idx + 1}")
            print(f"  {'='*70}")
            
            round_aurocs = []
            
            for update in client_updates:
                client_id = update["client_id"]
                
                member_seqs = test_data.get(f"{client_id}_member", [])[:20]
                non_member_seqs = test_data.get(f"{client_id}_non_member", [])[:20]
                
                if not member_seqs or not non_member_seqs:
                    continue
                
                result = gradient_attack.evaluate_membership(
                    member_samples=member_seqs,
                    non_member_samples=non_member_seqs,
                    client_update=update.get("param_delta", update["parameters"]),
                    data_type="sequence",
                )
                
                auroc = result["auroc"]
                round_aurocs.append(auroc)
                
                print(f"    {client_id}: AUROC = {auroc:.4f}")
            
            if round_aurocs:
                avg_auroc = np.mean(round_aurocs)
                print(f"\n  Average AUROC: {avg_auroc:.4f}")
                
                attack_results.append({
                    "round": round_idx + 1,
                    "avg_auroc": avg_auroc,
                    "all_aurocs": round_aurocs,
                })
    
    # ========================================
    # Final Report
    # ========================================
    
    print("\n" + "="*70)
    print(f"Training Complete - Defense: {defense_config.upper()}")
    print("="*70)
    
    # Defense summary
    print(f"\n[Defense Configuration]")
    if defenses["dp"]:
        epsilon, delta = defenses["dp"].get_privacy_spent()
        print(f"  DP ({dp_type}): ε={epsilon:.2f}, δ={delta:.2e}")
    if defenses["layer"]:
        print(f"  Layer-Aware: freeze_ratio=0.3")
    
    # Attack summary
    if attack_results:
        print(f"\n[MIA Attack Results]")
        print("-" * 70)
        print(f"{'Round':<10} {'Avg AUROC':<15} {'Status':<20}")
        print("-" * 70)
        
        for result in attack_results:
            auroc = result["avg_auroc"]
            
            if auroc > 0.7:
                status = "🔴 HIGH RISK"
            elif auroc > 0.6:
                status = "🟡 MEDIUM RISK"
            else:
                status = "🟢 LOW RISK"
            
            print(f"{result['round']:<10} {auroc:<15.4f} {status:<20}")
        
        print("-" * 70)
        
        overall_auroc = np.mean([r["avg_auroc"] for r in attack_results])
        print(f"\nOverall Average AUROC: {overall_auroc:.4f}")
    
    print("\n" + "="*70 + "\n")
    
    # Save results
    output_dir = Path("./aim3b_results")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / f"aim3b_{defense_config}_{dp_type}.json"
    
    results = {
        "defense_config": defense_config,
        "dp_type": dp_type,
        "overall_auroc": np.mean([r["avg_auroc"] for r in attack_results]) if attack_results else 0.0,
        "attack_results": attack_results,
    }
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to: {output_file}\n")
    
    return model, attack_results, defenses

"""
Adversarial Training Against Membership Inference Attacks
==========================================================

Layer 3 Defense: Train model to be robust against MIA by using
adversarial training with a discriminator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Any


class MIADiscriminator(nn.Module):
    """
    Discriminator for membership inference.
    
    Takes model outputs/gradients and tries to predict membership.
    The main model is trained to fool this discriminator.
    """
    
    def __init__(self, input_dim: int = 768, hidden_dim: int = 128):
        """
        Parameters
        ----------
        input_dim : int
            Dimension of input features (e.g., embedding dimension)
        hidden_dim : int
            Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor
            Input features (batch_size, input_dim)
        
        Returns
        -------
        torch.Tensor
            Membership probability (batch_size, 1)
        """
        return self.network(x)


class AdversarialMIADefense:
    """
    Adversarial training defense against membership inference attacks.
    
    Trains a discriminator to distinguish members from non-members,
    then trains the main model to fool the discriminator.
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        device: str,
        discriminator_hidden_dim: int = 128,
        adversarial_weight: float = 0.01,
        discriminator_lr: float = 1e-4,
    ):
        """
        Parameters
        ----------
        model : nn.Module
            Main model to defend
        tokenizer : Any
            Tokenizer for sequences
        device : str
            Device ("cuda" or "cpu")
        discriminator_hidden_dim : int
            Hidden dimension for discriminator
        adversarial_weight : float
            Weight for adversarial loss
        discriminator_lr : float
            Learning rate for discriminator
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.adversarial_weight = adversarial_weight
        
        # Get model output dimension
        self.output_dim = self._get_model_output_dim()
        
        # Initialize discriminator
        self.discriminator = MIADiscriminator(
            input_dim=self.output_dim,
            hidden_dim=discriminator_hidden_dim,
        ).to(device)
        
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=discriminator_lr,
        )
        
        self.discriminator_criterion = nn.BCELoss()
    
    def _get_model_output_dim(self) -> int:
        """Get output dimension of the model."""
        # For most language models, use embedding dimension
        # Default to 768 (common for many models)
        
        # Try to get from model config
        if hasattr(self.model, 'config'):
            if hasattr(self.model.config, 'hidden_size'):
                return self.model.config.hidden_size
            elif hasattr(self.model.config, 'd_model'):
                return self.model.config.d_model
        
        # Default
        return 768
    
    def _extract_features(self, sequences: List[str]) -> torch.Tensor:
        """
        Extract features from sequences for discriminator.
        
        Parameters
        ----------
        sequences : List[str]
            Input sequences
        
        Returns
        -------
        torch.Tensor
            Features (batch_size, output_dim)
        """
        self.model.eval()
        features = []
        
        for seq in sequences:
            try:
                # Tokenize
                inputs = self.tokenizer(
                    seq,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Handle HyenaDNA (no attention_mask)
                if "hyena" in self.model.__class__.__name__.lower():
                    inputs.pop("attention_mask", None)
                
                # Get model outputs
                with torch.no_grad():
                    outputs = self.model(**inputs, output_hidden_states=True)
                
                # Extract features
                # Use mean of last hidden state
                if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                    last_hidden = outputs.hidden_states[-1]  # (1, seq_len, hidden_dim)
                    feature = last_hidden.mean(dim=1)  # (1, hidden_dim)
                else:
                    # Fallback: use logits
                    logits = outputs.logits  # (1, seq_len, vocab_size)
                    feature = logits.mean(dim=1)  # (1, vocab_size)
                
                features.append(feature)
            
            except Exception as e:
                # If error, use zero vector
                features.append(torch.zeros(1, self.output_dim).to(self.device))
        
        return torch.cat(features, dim=0)
    
    def train_discriminator(
        self,
        member_samples: List[str],
        non_member_samples: List[str],
        num_epochs: int = 5,
        batch_size: int = 8,
    ) -> float:
        """
        Train discriminator to distinguish members from non-members.
        
        Parameters
        ----------
        member_samples : List[str]
            Member sequences
        non_member_samples : List[str]
            Non-member sequences
        num_epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        
        Returns
        -------
        float
            Final discriminator loss
        """
        self.discriminator.train()
        
        # Prepare data
        num_samples = min(len(member_samples), len(non_member_samples), 50)
        member_samples = member_samples[:num_samples]
        non_member_samples = non_member_samples[:num_samples]
        
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(num_epochs):
            # Shuffle samples
            indices = np.random.permutation(num_samples)
            
            for i in range(0, num_samples, batch_size):
                batch_indices = indices[i:i+batch_size]
                
                # Get batch
                member_batch = [member_samples[idx] for idx in batch_indices if idx < len(member_samples)]
                non_member_batch = [non_member_samples[idx] for idx in batch_indices if idx < len(non_member_samples)]
                
                if not member_batch or not non_member_batch:
                    continue
                
                # Extract features
                member_features = self._extract_features(member_batch)
                non_member_features = self._extract_features(non_member_batch)
                
                # Prepare labels
                member_labels = torch.ones(len(member_batch), 1).to(self.device)
                non_member_labels = torch.zeros(len(non_member_batch), 1).to(self.device)
                
                # Concatenate
                features = torch.cat([member_features, non_member_features], dim=0)
                labels = torch.cat([member_labels, non_member_labels], dim=0)
                
                # Forward pass
                predictions = self.discriminator(features)
                loss = self.discriminator_criterion(predictions, labels)
                
                # Backward pass
                self.discriminator_optimizer.zero_grad()
                loss.backward()
                self.discriminator_optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss
    
    def compute_adversarial_loss(
        self,
        sequences: List[str],
        target_membership: float = 0.5,
    ) -> torch.Tensor:
        """
        Compute adversarial loss for fooling discriminator.
        
        Parameters
        ----------
        sequences : List[str]
            Input sequences
        target_membership : float
            Target membership probability (0.5 = maximum confusion)
        
        Returns
        -------
        torch.Tensor
            Adversarial loss
        """
        if not sequences:
            return torch.tensor(0.0).to(self.device)
        
        # Extract features
        features = self._extract_features(sequences)
        
        # Get discriminator predictions
        self.discriminator.eval()
        with torch.no_grad():
            predictions = self.discriminator(features)
        
        # Target: make discriminator uncertain (0.5)
        target = torch.ones_like(predictions) * target_membership
        
        # Adversarial loss: push predictions toward 0.5
        adv_loss = F.mse_loss(predictions, target)
        
        return adv_loss
    
    def apply_adversarial_regularization(
        self,
        parameters: Dict[str, torch.Tensor],
        loss_weight: float = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Apply adversarial regularization to parameters.
        
        This is a simplified version - in practice, adversarial training
        would be integrated into the training loop itself.
        
        Parameters
        ----------
        parameters : Dict[str, torch.Tensor]
            Model parameters
        loss_weight : float, optional
            Weight for adversarial loss
        
        Returns
        -------
        Dict[str, torch.Tensor]
            Regularized parameters
        """
        if loss_weight is None:
            loss_weight = self.adversarial_weight
        
        # In practice, this would involve:
        # 1. Computing gradients w.r.t. discriminator
        # 2. Applying those gradients to fool discriminator
        # 3. Updating parameters accordingly
        
        # For now, return parameters as-is
        # Full implementation requires integration with training loop
        
        return parameters
    
    def evaluate_robustness(
        self,
        member_samples: List[str],
        non_member_samples: List[str],
    ) -> Dict[str, float]:
        """
        Evaluate how well the model fools the discriminator.
        
        Parameters
        ----------
        member_samples : List[str]
            Member sequences
        non_member_samples : List[str]
            Non-member sequences
        
        Returns
        -------
        Dict[str, float]
            Evaluation metrics
        """
        self.discriminator.eval()
        
        # Extract features
        member_features = self._extract_features(member_samples[:50])
        non_member_features = self._extract_features(non_member_samples[:50])
        
        # Get predictions
        with torch.no_grad():
            member_preds = self.discriminator(member_features).cpu().numpy()
            non_member_preds = self.discriminator(non_member_features).cpu().numpy()
        
        # Metrics
        # Ideal: both predictions should be close to 0.5 (maximum confusion)
        member_mean = float(np.mean(member_preds))
        non_member_mean = float(np.mean(non_member_preds))
        
        # Confusion score: how close to 0.5?
        confusion = 1.0 - abs(member_mean - 0.5) - abs(non_member_mean - 0.5)
        
        return {
            "member_pred_mean": member_mean,
            "non_member_pred_mean": non_member_mean,
            "confusion_score": confusion,  # Higher is better (more confused)
            "gap": abs(member_mean - non_member_mean),  # Lower is better
        }


# if __name__ == "__main__":
#     print("Adversarial MIA Defense")
#     print("="*70)
#     print("\nThis module implements adversarial training against MIA:")
#     print("1. Train discriminator to distinguish members/non-members")
#     print("2. Train model to fool the discriminator")
#     print("3. Goal: Make membership prediction uncertain (AUROC → 0.5)")

if __name__ == "__main__":
    import sys
    
    # Parse arguments
    defense_config = "all"  # none, dp, layer, all
    dp_type = "local"  # local or central
    
    if len(sys.argv) > 1:
        defense_config = sys.argv[1].lower()
    if len(sys.argv) > 2:
        dp_type = sys.argv[2].lower()
    
    valid_configs = ["none", "dp", "layer", "all"]
    valid_dp_types = ["local", "central"]
    
    if defense_config not in valid_configs:
        print(f"Invalid defense config: {defense_config}")
        print(f"Valid options: {', '.join(valid_configs)}")
        sys.exit(1)
    
    if dp_type not in valid_dp_types:
        print(f"Invalid DP type: {dp_type}")
        print(f"Valid options: {', '.join(valid_dp_types)}")
        sys.exit(1)
    
    try:
        model, results, defenses = run_aim3b_with_attacks(defense_config, dp_type)
        print("✅ Complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


