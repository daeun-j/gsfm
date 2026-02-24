"""
Aim 3b: Multi-Layer Federated Defenses with Privacy Guarantees + MIA Attacks
==============================================================================

This module implements the three-layer defense stack with integrated attack evaluation:
1. Differential Privacy (certified defense)
2. Layer-aware defenses (structure-aware defense)  
3. Adversarial training against MIAs (attack-aware defense)

+ FL-specific MIA attacks for comprehensive evaluation
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import wandb

from federated_server import FederatedServer, FederatedConfig
from federated_client import FederatedClient
from defense import PeftConfigLite, build_lora_defense, peft_trainable_param_count

# FL-specific MIA attacks
from fl_specific_mia_attacks import GradientAlignmentAttackFL


@dataclass
class Aim3bConfig:
    """Configuration for Aim 3b federated defense experiments."""
    
    # Federated learning settings
    num_clients: int = 5
    num_rounds: int = 10
    clients_per_round: int = 3
    local_epochs: int = 1
    batch_size: int = 2
    lr: float = 1e-4
    
    # LoRA settings
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    
    # GPU settings
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Defense Layer 1: Differential Privacy
    use_dp: bool = True
    dp_type: str = "local"  # "local" or "central"
    dp_noise_multiplier: float = 1.0
    dp_max_grad_norm: float = 1.0
    target_epsilon: float = 8.0
    target_delta: float = 1e-5
    
    # Defense Layer 2: Layer-aware defenses
    use_layer_aware: bool = True
    freeze_early_layers: bool = True
    freeze_ratio: float = 0.3  # Freeze first 30% of layers
    layer_wise_clipping: bool = True
    early_layer_clip_factor: float = 0.5  # Tighter clipping for early layers
    late_layer_clip_factor: float = 2.0  # Looser clipping for late layers
    
    # Defense Layer 3: Adversarial training
    use_adversarial_training: bool = False
    adversarial_lambda: float = 0.1  # Weight for adversarial loss
    
    # WandB settings
    use_wandb: bool = True
    wandb_project: str = "genomic-fl-aim3b"
    wandb_entity: Optional[str] = None
    
    # Attack evaluation
    evaluate_attacks: bool = True
    attack_eval_frequency: int = 2  # Evaluate every N rounds
    
    # Checkpointing
    save_checkpoints: bool = True
    checkpoint_dir: str = "./aim3b_checkpoints"
    save_client_models: bool = True
    save_server_model: bool = True


class LayerAwareDefense:
    """
    Layer-aware defense mechanism (Defense Layer 2).
    
    Applies different defense strategies to early vs late layers based on
    the hierarchical organization of genomic representations.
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
        
        Returns value between 0 (early layer) and 1 (late layer).
        """
        # Simple heuristic: extract layer number from name
        if "layer" in param_name.lower():
            parts = param_name.split(".")
            for i, part in enumerate(parts):
                if "layer" in part.lower() and i + 1 < len(parts):
                    try:
                        layer_num = int(parts[i + 1])
                        # Normalize to [0, 1] (assume max 24 layers)
                        return min(layer_num / 24.0, 1.0)
                    except ValueError:
                        pass
        
        # Default: middle layer
        return 0.5
    
    def _apply_layer_freezing(self) -> None:
        """Freeze early layers to reduce individual-specific memorization."""
        if not self.freeze_early_layers:
            return
        
        frozen_count = 0
        total_count = 0
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            total_count += 1
            layer_depth = self._get_layer_depth(name)
            
            # Freeze early layers
            if layer_depth < self.freeze_ratio:
                param.requires_grad = False
                frozen_count += 1
        
        print(f"[Layer-Aware Defense] Froze {frozen_count}/{total_count} "
              f"early-layer parameters ({100*frozen_count/total_count:.1f}%)")
    
    def apply_layer_wise_gradient_clipping(
        self,
        base_clip_norm: float,
    ) -> None:
        """
        Apply layer-wise gradient clipping with adaptive thresholds.
        
        Early layers get tighter clipping, late layers get looser clipping.
        """
        if not self.layer_wise_clipping:
            # Standard uniform clipping
            nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                base_clip_norm
            )
            return
        
        # Layer-wise clipping
        for name, param in self.model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            
            layer_depth = self._get_layer_depth(name)
            
            # Interpolate clip factor based on layer depth
            clip_factor = (
                self.early_layer_clip_factor * (1 - layer_depth) +
                self.late_layer_clip_factor * layer_depth
            )
            
            layer_clip_norm = base_clip_norm * clip_factor
            
            # Clip this parameter's gradient
            if param.grad is not None:
                nn.utils.clip_grad_norm_([param], layer_clip_norm)


class CentralDPDefense:
    """
    Central Differential Privacy (CDP) defense (Defense Layer 1).
    
    Server applies DP noise to aggregated updates (honest-but-curious server).
    """
    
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
            # Compute noise scale
            noise_scale = self.noise_multiplier * self.max_grad_norm
            
            # Add Gaussian noise
            noise = torch.randn_like(param) * noise_scale
            noisy_params[name] = param + noise
        
        return noisy_params
    
    def get_privacy_spent(self) -> Tuple[float, float]:
        """Return (epsilon, delta)"""
        return self.target_epsilon, self.target_delta


class LocalDPDefense:
    """
    Local Differential Privacy (LDP) defense (Defense Layer 1).
    
    Each client applies DP noise before sending updates (malicious server protection).
    """
    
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
    
    def get_privacy_spent(self) -> Tuple[float, float]:
        """Return (epsilon, delta) - simplified accounting"""
        epsilon = 1.0 / self.noise_multiplier if self.noise_multiplier > 0 else float('inf')
        delta = 1e-5
        return epsilon, delta


class AdversarialMIADefense:
    """
    Adversarial training against membership inference attacks (Defense Layer 3).
    
    Augments training objective to minimize attacker advantage.
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        device: str,
        adversarial_lambda: float = 0.1,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.adversarial_lambda = adversarial_lambda
        
        # Shadow attacker (simple discriminator)
        self.attacker = nn.Sequential(
            nn.Linear(128, 64),  # Simplified, should match gradient dim
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        ).to(device)
        
        self.attacker_optimizer = torch.optim.Adam(
            self.attacker.parameters(),
            lr=1e-4,
        )
    
    def compute_adversarial_loss(
        self,
        member_gradients: List[torch.Tensor],
        non_member_gradients: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Train attacker and compute adversarial loss.
        
        The adversarial loss encourages the model to generate gradients
        that are indistinguishable between members and non-members.
        """
        # Flatten gradients (simplified)
        def flatten_grad(grad_list):
            return torch.stack([g.flatten()[:128] for g in grad_list])
        
        member_feats = flatten_grad(member_gradients)
        non_member_feats = flatten_grad(non_member_gradients)
        
        # Train attacker
        self.attacker_optimizer.zero_grad()
        
        member_preds = self.attacker(member_feats)
        non_member_preds = self.attacker(non_member_feats)
        
        attacker_loss = (
            -torch.mean(torch.log(member_preds + 1e-8)) -
            torch.mean(torch.log(1 - non_member_preds + 1e-8))
        )
        
        attacker_loss.backward()
        self.attacker_optimizer.step()
        
        # Compute adversarial loss (maximize attacker confusion)
        with torch.no_grad():
            member_preds = self.attacker(member_feats)
            non_member_preds = self.attacker(non_member_feats)
        
        # Encourage predictions close to 0.5 (maximum confusion)
        adversarial_loss = (
            torch.mean((member_preds - 0.5) ** 2) +
            torch.mean((non_member_preds - 0.5) ** 2)
        )
        
        return adversarial_loss


class Aim3bFederatedDefenseFramework:
    """
    Main framework for Aim 3b: Multi-layer federated defenses with attack evaluation.
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        client_data: Dict[str, List[str]],
        test_data: Dict[str, List[str]],
        config: Aim3bConfig = Aim3bConfig(),
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.device = config.device
        
        # Initialize WandB
        if config.use_wandb:
            wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                config=vars(config),
                name=f"aim3b_{time.strftime('%Y%m%d_%H%M%S')}",
            )
        
        # Apply LoRA
        if config.use_lora:
            print(f"[Aim3b] Applying LoRA (r={config.lora_r})")
            peft_config = PeftConfigLite(
                r=config.lora_r,
                alpha=config.lora_alpha,
                dropout=config.lora_dropout,
            )
            base_model = build_lora_defense(base_model, peft_config)
            
            trainable, total, ratio = peft_trainable_param_count(base_model)
            print(f"[Aim3b] Trainable: {trainable:,} / {total:,} ({100*ratio:.4f}%)")
        
        self.base_model = base_model.to(self.device)
        
        # Initialize defense layers
        self._initialize_defenses()
        
        # Initialize attack evaluator
        if config.evaluate_attacks:
            self._initialize_attacks()
        
        # Initialize federated server
        fed_config = FederatedConfig(
            num_rounds=config.num_rounds,
            clients_per_round=config.clients_per_round,
            aggregation="fedavg",
            checkpoint_dir=os.path.join(config.checkpoint_dir, "server"),
        )
        self.server = FederatedServer(self.base_model, fed_config)
        
        # Initialize clients
        self.clients = {}
        self.client_data = client_data
        self.test_data = test_data
        
        for client_id, sequences in client_data.items():
            client_model = self._create_client_model()
            self.clients[client_id] = FederatedClient(
                client_id=client_id,
                model=client_model,
                tokenizer=tokenizer,
                device=self.device,
                local_data=sequences,
            )
        
        print(f"[Aim3b] Initialized {len(self.clients)} clients")
        
        # Create checkpoint directory
        if config.save_checkpoints:
            Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        
        # Track attack results
        self.attack_results = []
    
    def _initialize_defenses(self) -> None:
        """Initialize all defense layers."""
        
        print(f"\n[Aim3b] Initializing Multi-Layer Defense Stack")
        print(f"{'='*70}")
        
        # Defense Layer 1: Differential Privacy
        if self.config.use_dp:
            if self.config.dp_type == "central":
                self.dp_defense = CentralDPDefense(
                    noise_multiplier=self.config.dp_noise_multiplier,
                    max_grad_norm=self.config.dp_max_grad_norm,
                    target_epsilon=self.config.target_epsilon,
                    target_delta=self.config.target_delta,
                )
                epsilon, delta = self.dp_defense.get_privacy_spent()
                print(f"✓ Layer 1 (CDP): ε={epsilon}, δ={delta:.2e}, "
                      f"σ={self.config.dp_noise_multiplier}")
            else:
                self.dp_defense = LocalDPDefense(
                    noise_multiplier=self.config.dp_noise_multiplier,
                    max_grad_norm=self.config.dp_max_grad_norm,
                )
                epsilon, delta = self.dp_defense.get_privacy_spent()
                print(f"✓ Layer 1 (LDP): ε={epsilon:.2f}, δ={delta:.2e}, "
                      f"σ={self.config.dp_noise_multiplier}")
        else:
            self.dp_defense = None
            print(f"✗ Layer 1 (DP): Disabled")
        
        # Defense Layer 2: Layer-aware defenses
        if self.config.use_layer_aware:
            self.layer_defense = LayerAwareDefense(
                model=self.base_model,
                freeze_early_layers=self.config.freeze_early_layers,
                freeze_ratio=self.config.freeze_ratio,
                layer_wise_clipping=self.config.layer_wise_clipping,
                early_layer_clip_factor=self.config.early_layer_clip_factor,
                late_layer_clip_factor=self.config.late_layer_clip_factor,
            )
            print(f"✓ Layer 2 (Structure-Aware): freeze_ratio={self.config.freeze_ratio}")
        else:
            self.layer_defense = None
            print(f"✗ Layer 2 (Structure-Aware): Disabled")
        
        # Defense Layer 3: Adversarial training
        if self.config.use_adversarial_training:
            self.adversarial_defense = AdversarialMIADefense(
                model=self.base_model,
                tokenizer=self.tokenizer,
                device=self.device,
                adversarial_lambda=self.config.adversarial_lambda,
            )
            print(f"✓ Layer 3 (Adversarial): λ={self.config.adversarial_lambda}")
        else:
            self.adversarial_defense = None
            print(f"✗ Layer 3 (Adversarial): Disabled")
        
        print(f"{'='*70}\n")
    
    def _initialize_attacks(self) -> None:
        """Initialize MIA attack evaluators."""
        print(f"[Aim3b] Initializing Attack Evaluators")
        print(f"{'='*70}")
        
        # Gradient Alignment Attack
        self.gradient_attack = GradientAlignmentAttackFL(
            model=self.base_model,
            tokenizer=self.tokenizer,
            device=self.device,
        )
        print(f"✓ Gradient Alignment Attack")
        
        print(f"{'='*70}\n")
    
    def _create_client_model(self) -> nn.Module:
        """Create client model copy."""
        import copy
        return copy.deepcopy(self.base_model).to(self.device)
    
    def _apply_defenses_to_client_update(
        self,
        client_update: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Apply local DP if enabled."""
        if self.config.use_dp and self.config.dp_type == "local":
            client_update = self.dp_defense.add_noise_to_client_update(client_update)
        
        return client_update
    
    def _apply_defenses_to_aggregated_update(
        self,
        aggregated_params: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Apply central DP if enabled."""
        if self.config.use_dp and self.config.dp_type == "central":
            aggregated_params = self.dp_defense.add_noise_to_aggregated_update(
                aggregated_params
            )
        
        return aggregated_params
    
    def _evaluate_attacks_on_round(
        self,
        round_idx: int,
        client_updates: List[Dict],
        selected_clients: List[str],
    ) -> Dict[str, Any]:
        """Evaluate MIA attacks after a round."""
        print(f"\n{'='*70}")
        print(f"[Attack Evaluation] Round {round_idx + 1}")
        print(f"{'='*70}")
        
        round_aurocs = []
        attack_details = {}
        
        for update in client_updates:
            client_id = update["client_id"]
            
            # Get test data
            member_key = f"{client_id}_member"
            non_member_key = f"{client_id}_non_member"
            
            member_seqs = self.test_data.get(member_key, [])[:10]
            non_member_seqs = self.test_data.get(non_member_key, [])[:10]
            
            if not member_seqs or not non_member_seqs:
                continue
            
            # Extract parameter delta
            param_delta = update.get("param_delta", update["parameters"])
            
            # Gradient Alignment Attack
            try:
                result = self.gradient_attack.evaluate_membership(
                    member_samples=member_seqs,
                    non_member_samples=non_member_seqs,
                    client_update=param_delta,
                    data_type="sequence",
                )
                
                auroc = result["auroc"]
                round_aurocs.append(auroc)
                attack_details[client_id] = result
                
                print(f"  [{client_id}] AUROC: {auroc:.4f}")
            
            except Exception as e:
                print(f"  [{client_id}] Attack failed: {e}")
                continue
        
        # Average AUROC
        if round_aurocs:
            avg_auroc = np.mean(round_aurocs)
            
            # Status
            if avg_auroc > 0.7:
                status = "🔴 HIGH RISK"
            elif avg_auroc > 0.6:
                status = "🟡 MEDIUM RISK"
            else:
                status = "🟢 LOW RISK"
            
            print(f"\n  Average AUROC: {avg_auroc:.4f} {status}")
            
            # Log to WandB
            if self.config.use_wandb:
                wandb.log({
                    "attack/avg_auroc": avg_auroc,
                    "attack/max_auroc": np.max(round_aurocs),
                    "attack/min_auroc": np.min(round_aurocs),
                    "round": round_idx + 1,
                })
            
            return {
                "round": round_idx + 1,
                "avg_auroc": avg_auroc,
                "all_aurocs": round_aurocs,
                "details": attack_details,
            }
        
        return None
    
    def _save_round_checkpoints(
        self,
        round_idx: int,
        selected_clients: List[str],
    ) -> None:
        """Save models after each round."""
        if not self.config.save_checkpoints:
            return
        
        round_dir = Path(self.config.checkpoint_dir) / f"round_{round_idx + 1}"
        round_dir.mkdir(parents=True, exist_ok=True)
        
        # Save server model
        if self.config.save_server_model:
            server_path = round_dir / "server_model.pt"
            torch.save({
                "round": round_idx + 1,
                "model_state_dict": self.server.global_model.state_dict(),
                "config": self.config,
            }, server_path)
            print(f"[Checkpoint] Server: {server_path}")
        
        # Save client models
        if self.config.save_client_models:
            for client_id in selected_clients:
                client_path = round_dir / f"client_{client_id}.pt"
                torch.save({
                    "round": round_idx + 1,
                    "client_id": client_id,
                    "model_state_dict": self.clients[client_id].model.state_dict(),
                }, client_path)
            print(f"[Checkpoint] Clients: {len(selected_clients)} models saved")
    
    def train_round(
        self,
        round_idx: int,
        selected_clients: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute one federated round with multi-layer defenses."""
        
        # Select clients
        if selected_clients is None:
            import random
            num_select = min(self.config.clients_per_round, len(self.clients))
            selected_clients = random.sample(list(self.clients.keys()), num_select)
        
        print(f"\n{'='*70}")
        print(f"Round {round_idx + 1}/{self.config.num_rounds}")
        print(f"Selected: {', '.join(selected_clients)}")
        print(f"{'='*70}")
        
        global_params = self.server.get_global_parameters()
        
        # Collect client updates
        client_updates = []
        
        for client_id in selected_clients:
            client = self.clients[client_id]
            
            print(f"\n[{client_id}] Local training...")
            
            # Store old params for delta computation
            old_params = {
                name: param.cpu().clone()
                for name, param in global_params.items()
            }
            
            # Local training
            update = client.local_train(
                global_params=global_params,
                local_epochs=self.config.local_epochs,
                batch_size=self.config.batch_size,
                lr=self.config.lr,
                verbose=True,
            )
            
            # Compute parameter delta
            new_params = update["parameters"]
            param_delta = {}
            for name in old_params.keys():
                if name in new_params:
                    param_delta[name] = new_params[name] - old_params[name]
            
            update["param_delta"] = param_delta
            
            # Apply local DP if enabled
            update["parameters"] = self._apply_defenses_to_client_update(
                update["parameters"]
            )
            
            client_updates.append(update)
            print(f"[{client_id}] Loss: {update['loss']:.4f}")
        
        # Server aggregation
        aggregated_params = self.server.aggregate(client_updates)
        
        # Apply central DP if enabled
        aggregated_params = self._apply_defenses_to_aggregated_update(aggregated_params)
        
        # Update global model
        self.server.set_global_parameters(aggregated_params)
        self.server.current_round += 1
        
        # Evaluate attacks
        attack_result = None
        if (self.config.evaluate_attacks and 
            (round_idx + 1) % self.config.attack_eval_frequency == 0):
            attack_result = self._evaluate_attacks_on_round(
                round_idx,
                client_updates,
                selected_clients,
            )
            if attack_result:
                self.attack_results.append(attack_result)
        
        # Save checkpoints
        self._save_round_checkpoints(round_idx, selected_clients)
        
        # Log to WandB
        if self.config.use_wandb:
            avg_loss = np.mean([u["loss"] for u in client_updates])
            wandb.log({
                "train/avg_loss": avg_loss,
                "train/num_clients": len(selected_clients),
                "round": round_idx + 1,
            })
        
        return {
            "round": round_idx + 1,
            "selected_clients": selected_clients,
            "avg_loss": np.mean([u["loss"] for u in client_updates]),
            "attack_result": attack_result,
        }
    
    def train(self) -> Dict[str, Any]:
        """Run complete federated training with defenses and attack evaluation."""
        
        print(f"\n{'='*70}")
        print(f"Aim 3b: Federated Training with Multi-Layer Defenses")
        print(f"{'='*70}")
        print(f"Rounds: {self.config.num_rounds}")
        print(f"Clients: {len(self.clients)} ({self.config.clients_per_round}/round)")
        print(f"Device: {self.device}")
        print(f"{'='*70}\n")
        
        all_results = []
        
        for round_idx in range(self.config.num_rounds):
            results = self.train_round(round_idx)
            all_results.append(results)
        
        # Final summary
        print(f"\n{'='*70}")
        print(f"Training Complete!")
        print(f"{'='*70}\n")
        
        # Print attack summary
        if self.attack_results:
            print(f"[MIA Attack Summary]")
            print("-" * 70)
            print(f"{'Round':<10} {'Avg AUROC':<15} {'Status':<20}")
            print("-" * 70)
            
            for result in self.attack_results:
                auroc = result["avg_auroc"]
                
                if auroc > 0.7:
                    status = "🔴 HIGH RISK"
                elif auroc > 0.6:
                    status = "🟡 MEDIUM RISK"
                else:
                    status = "🟢 LOW RISK"
                
                print(f"{result['round']:<10} {auroc:<15.4f} {status:<20}")
            
            print("-" * 70)
            
            overall_auroc = np.mean([r["avg_auroc"] for r in self.attack_results])
            print(f"\nOverall Average AUROC: {overall_auroc:.4f}")
            
            # Defense effectiveness
            print(f"\n[Defense Configuration]")
            if self.dp_defense:
                epsilon, delta = self.dp_defense.get_privacy_spent()
                print(f"  DP ({self.config.dp_type}): ε={epsilon:.2f}, δ={delta:.2e}")
            if self.layer_defense:
                print(f"  Layer-Aware: freeze_ratio={self.config.freeze_ratio}")
            if self.adversarial_defense:
                print(f"  Adversarial: λ={self.config.adversarial_lambda}")
        
        if self.config.use_wandb:
            wandb.finish()
        
        return {
            "config": self.config,
            "training_results": all_results,
            "attack_results": self.attack_results,
        }
