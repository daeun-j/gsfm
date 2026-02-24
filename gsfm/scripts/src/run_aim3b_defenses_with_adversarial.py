"""
Aim 3b: Multi-Layer Federated Defenses with MIA Attacks (with Adversarial Training)
====================================================================================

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
import sys

try:
    from federated_config_loader import load_config
    from federated_data_loader import load_federated_data_from_config
    from preprocess import load_gfm_to_device
    from utils import fix_seed
    from lora_implementation import apply_lora_to_model
    from federated_client import FederatedClient
except ImportError:
    from core.federated_config_loader import load_config
    from core.federated_data_loader import load_federated_data_from_config
    from core.preprocess import load_gfm_to_device
    from core.utils import fix_seed
    from core.lora_implementation import apply_lora_to_model
    from core.federated_client import FederatedClient

# FL-specific MIA attacks
from attacks.fl_specific_mia_attacks import GradientAlignmentAttackFL

from defenses.baseline_defenses import DPFedAvgDefense

# Adversarial MIA Defense (Layer 3)
from run_aim3b_defenses import AdversarialMIADefense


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
    defense_config: str = "all",  # "none", "dp", "layer", "adversarial", "all"
    dp_type: str = "local",  # "local" or "central"
    enable_adversarial: bool = True,
):
    """
    Run Aim 3b with multi-layer defenses and attack evaluation
    
    Parameters
    ----------
    defense_config : str
        Which defenses to enable
    dp_type : str
        DP type (local or central)
    enable_adversarial : bool
        Whether to enable adversarial training
    """
    print("\n" + "="*70)
    print("Aim 3b: Multi-Layer Defenses with Attack Evaluation")
    print("(Including Adversarial Training Against MIA)")
    print("="*70 + "\n")
    
    # ========================================
    # Step 1: Load Config
    # ========================================
    
    config_path = "./federated_config.json"
    if not Path(config_path).exists():
        config_path = "./examples/federated_config.json"
    
    print("[1/6] Loading configuration...")
    config = load_config(config_path)
    
    print(f"  Defense config: {defense_config}")
    print(f"  DP type: {dp_type}")
    print(f"  Adversarial training: {enable_adversarial}\n")
    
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
    
    # Defense Layer 3: Adversarial Training
    if defense_config in ["adversarial", "all"] and enable_adversarial:
        defenses["adversarial"] = AdversarialMIADefense(
            model=model,
            tokenizer=tokenizer,
            device=config.device,
            discriminator_hidden_dim=128,
            adversarial_weight=0.1,
            discriminator_lr=1e-4,
        )
        print(f"  ✓ Layer 3 (Adversarial MIA): weight=0.1, hidden_dim=128")
    else:
        defenses["adversarial"] = None
        print(f"  ✗ Layer 3 (Adversarial): Disabled")
    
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
        
        # Apply Adversarial Regularization
        if defenses["adversarial"] is not None:
            aggregated = defenses["adversarial"].apply_adversarial_regularization(
                aggregated,
                loss_weight=0.1,
            )
        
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
            
            # Train adversarial discriminator if enabled
            if defenses["adversarial"] is not None:
                member_seqs = test_data.get(f"{client_id}_member", [])[:5]
                non_member_seqs = test_data.get(f"{client_id}_non_member", [])[:5]
                
                if member_seqs and non_member_seqs:
                    adv_loss = defenses["adversarial"].train_discriminator(
                        member_samples=member_seqs,
                        non_member_samples=non_member_seqs,
                        num_epochs=1,
                        batch_size=4,
                    )
                    print(f"    Adversarial discriminator loss: {adv_loss:.4f}")
            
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
        # Attack Evaluation (every round)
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
        print(f"  Layer 1 - DP ({dp_type}): ε={epsilon:.2f}, δ={delta:.2e}")
    if defenses["layer"]:
        print(f"  Layer 2 - Layer-Aware: freeze_ratio=0.3")
    if defenses["adversarial"]:
        print(f"  Layer 3 - Adversarial: weight=0.1")
    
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
        "adversarial_enabled": defenses["adversarial"] is not None,
        "overall_auroc": np.mean([r["avg_auroc"] for r in attack_results]) if attack_results else 0.0,
        "attack_results": attack_results,
    }
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to: {output_file}\n")
    
    return model, attack_results, defenses


if __name__ == "__main__":
    # Parse arguments
    defense_config = "adversarial"  # none, dp, layer, adversarial, all
    dp_type = "local"  # local or central
    
    if len(sys.argv) > 1:
        defense_config = sys.argv[1].lower()
    if len(sys.argv) > 2:
        dp_type = sys.argv[2].lower()
    
    valid_configs = ["none", "dp", "layer", "adversarial", "all"]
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
        model, results, defenses = run_aim3b_with_attacks(
            defense_config=defense_config,
            dp_type=dp_type,
            enable_adversarial=True,
        )
        print("✅ Complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
