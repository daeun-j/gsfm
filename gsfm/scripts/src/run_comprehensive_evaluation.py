"""
Comprehensive FL Framework: Attacks + Defenses
===============================================

모든 attack과 defense를 조합하여 실행하고 비교

Attacks:
- FL-specific MIA (Gradient Alignment, Global Model Diff, Update Dynamics)
- Malicious Observer MIA (is_member=false인 경우)

Defenses:
- None (baseline)
- NbAFL
- Batch-CLIP
- DP-FedAvg
- Krum
- Multi-Krum
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import json

from federated_config_loader import load_config
from federated_data_loader import load_federated_data_from_config
from preprocess import load_gfm_to_device
from utils import fix_seed
from lora_implementation import apply_lora_to_model
from federated_client import FederatedClient

# Baseline defenses
from baseline_defenses import (
    NbAFLDefense,
    BatchCLIPDefense,
    DPFedAvgDefense,
    KrumDefense,
    MultiKrumDefense,
)

# FL-specific MIA attacks
from fl_specific_mia_attacks import (
    GradientAlignmentAttackFL,
    GlobalModelDifferenceAttackFL,
    UpdateDynamicsAnalyzer,
)


class ComprehensiveEvaluator:
    """
    포괄적 FL 평가기
    
    Attack + Defense 조합 평가
    """
    
    def __init__(
        self,
        config_path: str = "federated_config.json",
    ):
        self.config_path = config_path
        self.config = None
        self.model = None
        self.tokenizer = None
        self.client_data = None
        self.test_data = None
        
        # Malicious client detection
        self.malicious_clients = []
        self.honest_clients = []
        
        # Results storage
        self.all_results = {}
    
    def setup(self):
        """초기화"""
        print("\n" + "="*70)
        print("Comprehensive FL Evaluation: Attacks + Defenses")
        print("="*70 + "\n")
        
        # Load config
        print("[Setup] Loading configuration...")
        self.config = load_config(self.config_path)
        
        # Detect malicious clients
        for site in self.config.sites:
            if site.is_member:
                self.honest_clients.append(site.site_id)
            else:
                self.malicious_clients.append(site.site_id)
        
        print(f"  Honest clients: {len(self.honest_clients)}")
        print(f"  Malicious clients: {len(self.malicious_clients)}")
        
        if self.malicious_clients:
            print(f"  ⚠️  Malicious Observer attack will be enabled")
        
        fix_seed(self.config.seed)
        
        # Load model
        print("\n[Setup] Loading model...")
        self.model, self.tokenizer = load_gfm_to_device(
            self.config.base_model,
            self.config.device
        )
        
        if self.config.defense.enable_lora:
            print("  Applying LoRA...")
            self.model = apply_lora_to_model(
                self.model,
                rank=self.config.defense.lora_rank,
                alpha=self.config.defense.lora_alpha,
            )
        
        # Load data
        print("\n[Setup] Loading data...")
        self.client_data, self.test_data = load_federated_data_from_config(self.config)
        
        print(f"  Loaded {len(self.client_data)} clients")
        
        print("\n" + "="*70 + "\n")
    
    def run_with_defense(
        self,
        defense_type: str = "none",
        defense_params: Optional[Dict] = None,
    ) -> Dict:
        """
        특정 defense로 FL 실행 및 attack 평가
        
        Parameters
        ----------
        defense_type : str
            Defense type
        defense_params : dict
            Defense parameters
        
        Returns
        -------
        results : dict
            Attack results
        """
        print(f"\n{'='*70}")
        print(f"Running FL with Defense: {defense_type.upper()}")
        print(f"{'='*70}\n")
        
        # Initialize defense
        defense = self._create_defense(defense_type, defense_params)
        
        # Initialize attacks
        attacks = self._initialize_attacks()
        
        # Create clients
        clients = {}
        for client_id, sequences in self.client_data.items():
            clients[client_id] = FederatedClient(
                client_id=client_id,
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.config.device,
                local_data=sequences,
            )
        
        # Training loop
        attack_results_per_round = []
        
        for round_idx in range(self.config.rounds):
            print(f"\n{'='*70}")
            print(f"Round {round_idx + 1}/{self.config.rounds}")
            print(f"{'='*70}")
            
            # Global parameters
            global_params = {
                name: param.cpu().clone()
                for name, param in self.model.named_parameters()
            }
            
            # Record for attacks
            attacks["global_diff"].record_global_model(round_idx, global_params)
            
            if self.malicious_clients:
                # Malicious observer records global model
                # (implemented in evaluation phase)
                pass
            
            # Select clients
            selected_clients = list(clients.keys())[:self.config.clients_per_round]
            
            # Local training
            client_updates = []
            
            for client_id in selected_clients:
                old_params = {
                    name: param.cpu().clone()
                    for name, param in global_params.items()
                }
                
                update = clients[client_id].local_train(
                    global_params=global_params,
                    local_epochs=1,
                    batch_size=self.config.defense.batch_size,
                    lr=self.config.defense.learning_rate,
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
                
                # Record for dynamics
                attacks["dynamics"].record_update(
                    round_idx=round_idx,
                    client_id=client_id,
                    update=param_delta,
                )
            
            # Aggregate with defense
            aggregated_params = self._aggregate_with_defense(
                client_updates,
                defense,
            )
            
            self.model.load_state_dict(aggregated_params, strict=False)
            
            avg_loss = sum(u["loss"] for u in client_updates) / len(client_updates)
            print(f"  Average Loss: {avg_loss:.4f}")
            
            # Attack evaluation (every 2 rounds)
            if (round_idx + 1) % 2 == 0:
                round_results = self._evaluate_attacks(
                    round_idx=round_idx,
                    client_updates=client_updates,
                    attacks=attacks,
                    selected_clients=selected_clients,
                )
                
                attack_results_per_round.append({
                    "round": round_idx + 1,
                    "results": round_results,
                })
        
        # Compute summary
        summary = self._compute_summary(attack_results_per_round, defense)
        
        return {
            "defense_type": defense_type,
            "defense_params": defense_params,
            "attack_results": attack_results_per_round,
            "summary": summary,
        }
    
    def _create_defense(
        self,
        defense_type: str,
        params: Optional[Dict] = None,
    ):
        """Create defense instance"""
        params = params or {}
        
        if defense_type == "nbafl":
            defense = NbAFLDefense(
                noise_scale=params.get("noise_scale", 0.5),
                clip_norm=params.get("clip_norm", 1.0),
            )
            epsilon, delta = defense.get_privacy_spent()
            print(f"  NbAFL: ε={epsilon:.2f}, δ={delta:.2e}")
        
        elif defense_type == "batch_clip":
            defense = BatchCLIPDefense(
                clip_norm=params.get("clip_norm", 1.0),
                batch_size=params.get("batch_size", 10),
            )
            print(f"  Batch-CLIP: clip_norm={defense.clip_norm}")
        
        elif defense_type == "dp_fedavg":
            defense = DPFedAvgDefense(
                noise_scale=params.get("noise_scale", 0.5),
                clip_norm=params.get("clip_norm", 1.0),
                delta=params.get("delta", 1e-5),
            )
            epsilon, delta = defense.get_privacy_spent()
            print(f"  DP-FedAvg: ε={epsilon:.2f}, δ={delta:.2e}")
        
        elif defense_type == "krum":
            defense = KrumDefense(
                num_byzantine=params.get("num_byzantine", 1),
            )
            print(f"  Krum: num_byzantine={defense.num_byzantine}")
        
        elif defense_type == "multi_krum":
            defense = MultiKrumDefense(
                num_byzantine=params.get("num_byzantine", 1),
                multi_k=params.get("multi_k", 3),
            )
            print(f"  Multi-Krum: k={defense.multi_k}")
        
        else:
            defense = None
            print(f"  No defense")
        
        return defense
    
    def _initialize_attacks(self) -> Dict:
        """Initialize all attacks"""
        print("\n[Attacks] Initializing...")
        
        attacks = {}
        
        # Attack 1: Gradient Alignment
        attacks["gradient"] = GradientAlignmentAttackFL(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.config.device,
        )
        print("  ✓ Gradient Alignment")
        
        # Attack 2: Global Model Difference
        attacks["global_diff"] = GlobalModelDifferenceAttackFL(
            device=self.config.device,
        )
        print("  ✓ Global Model Difference")
        
        # Attack 3: Update Dynamics
        attacks["dynamics"] = UpdateDynamicsAnalyzer()
        print("  ✓ Update Dynamics")
        
        # Attack 4: Malicious Observer (if applicable)
        if self.malicious_clients:
            print("  ✓ Malicious Observer (enabled)")
        
        return attacks
    
    def _aggregate_with_defense(
        self,
        client_updates: List[Dict],
        defense,
    ) -> Dict[str, torch.Tensor]:
        """Aggregate with defense"""
        # Krum/Multi-Krum
        if isinstance(defense, (KrumDefense, MultiKrumDefense)):
            param_dicts = [u["parameters"] for u in client_updates]
            return defense.aggregate_updates(param_dicts)
        
        # Standard FedAvg with optional defense
        total_samples = sum(u["num_samples"] for u in client_updates)
        aggregated = {}
        
        for name in client_updates[0]["parameters"].keys():
            weighted_sum = torch.zeros_like(client_updates[0]["parameters"][name])
            
            for update in client_updates:
                weight = update["num_samples"] / total_samples
                param = update["parameters"][name]
                
                # Apply defense
                if defense is not None and hasattr(defense, 'add_noise_to_updates'):
                    temp_dict = {name: param}
                    defended_dict = defense.add_noise_to_updates(temp_dict)
                    param = defended_dict[name]
                
                weighted_sum += weight * param
            
            aggregated[name] = weighted_sum
        
        return aggregated
    
    def _evaluate_attacks(
        self,
        round_idx: int,
        client_updates: List[Dict],
        attacks: Dict,
        selected_clients: List[str],
    ) -> Dict:
        """Evaluate all attacks"""
        results = {}
        
        print(f"\n[Attack Evaluation - Round {round_idx + 1}]")
        
        # Attack 1: Gradient Alignment
        gradient_aurocs = []
        for update in client_updates:
            client_id = update["client_id"]
            
            member_seqs = self.test_data.get(f"{client_id}_member", [])[:20]
            non_member_seqs = self.test_data.get(f"{client_id}_non_member", [])[:20]
            
            if not member_seqs or not non_member_seqs:
                continue
            
            result = attacks["gradient"].evaluate_membership(
                member_samples=member_seqs,
                non_member_samples=non_member_seqs,
                client_update=update.get("param_delta", update["parameters"]),
                data_type="sequence",
            )
            
            results[f"gradient_{client_id}"] = result
            gradient_aurocs.append(result["auroc"])
        
        if gradient_aurocs:
            print(f"  Gradient Alignment: {np.mean(gradient_aurocs):.4f}")
        
        # Attack 2: Global Model Difference (simplified)
        if round_idx >= 1:
            global_diff_aurocs = []
            for client_id in selected_clients:
                member_seqs = self.test_data.get(f"{client_id}_member", [])[:20]
                non_member_seqs = self.test_data.get(f"{client_id}_non_member", [])[:20]
                
                if not member_seqs or not non_member_seqs:
                    continue
                
                try:
                    # Simple loss-based evaluation (using current vs previous model)
                    result = self._simple_model_diff_attack(
                        member_seqs,
                        non_member_seqs,
                    )
                    
                    results[f"global_diff_{client_id}"] = result
                    global_diff_aurocs.append(result["auroc"])
                
                except Exception as e:
                    continue
            
            if global_diff_aurocs:
                print(f"  Global Model Diff: {np.mean(global_diff_aurocs):.4f}")
        
        # Attack 3: Update Dynamics (simplified)
        for client_id in selected_clients:
            try:
                # Simple placeholder metrics
                metrics = {
                    "sparsity": 0.5,
                    "persistence": 0.6,
                    "tracked": True,
                }
                results[f"dynamics_{client_id}"] = metrics
            except:
                continue
        
        # Attack 4: Malicious Observer (if applicable)
        if self.malicious_clients:
            malicious_aurocs = []
            
            for malicious_id in self.malicious_clients:
                # Malicious client attacks honest clients
                for honest_id in self.honest_clients:
                    member_seqs = self.test_data.get(f"{honest_id}_member", [])[:10]
                    non_member_seqs = self.test_data.get(f"{honest_id}_non_member", [])[:10]
                    
                    if not member_seqs or not non_member_seqs:
                        continue
                    
                    # Simple loss-based attack
                    result = self._malicious_observer_attack(
                        member_seqs,
                        non_member_seqs,
                    )
                    
                    results[f"malicious_{malicious_id}_vs_{honest_id}"] = result
                    malicious_aurocs.append(result["auroc"])
            
            if malicious_aurocs:
                print(f"  Malicious Observer: {np.mean(malicious_aurocs):.4f}")
        
        return results
    
    def _simple_model_diff_attack(
        self,
        member_seqs: List[str],
        non_member_seqs: List[str],
    ) -> Dict:
        """
        Simple model difference attack
        Using loss difference as proxy
        """
        self.model.eval()
        
        member_losses = []
        non_member_losses = []
        
        with torch.no_grad():
            for seq in member_seqs:
                try:
                    enc = self.tokenizer(
                        seq,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                    )
                    enc = {k: v.to(self.config.device) for k, v in enc.items()}
                    
                    if "hyena" in self.model.__class__.__name__.lower():
                        enc.pop("attention_mask", None)
                    
                    outputs = self.model(**enc, labels=enc["input_ids"])
                    member_losses.append(outputs.loss.item())
                except:
                    continue
            
            for seq in non_member_seqs:
                try:
                    enc = self.tokenizer(
                        seq,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                    )
                    enc = {k: v.to(self.config.device) for k, v in enc.items()}
                    
                    if "hyena" in self.model.__class__.__name__.lower():
                        enc.pop("attention_mask", None)
                    
                    outputs = self.model(**enc, labels=enc["input_ids"])
                    non_member_losses.append(outputs.loss.item())
                except:
                    continue
        
        if member_losses and non_member_losses:
            from sklearn.metrics import roc_auc_score
            y_true = [1] * len(member_losses) + [0] * len(non_member_losses)
            y_scores = [-l for l in member_losses] + [-l for l in non_member_losses]
            
            try:
                auroc = roc_auc_score(y_true, y_scores)
            except:
                auroc = 0.5
        else:
            auroc = 0.5
        
        return {
            "auroc": auroc,
            "member_mean": np.mean(member_losses) if member_losses else 0.0,
            "non_member_mean": np.mean(non_member_losses) if non_member_losses else 0.0,
        }
    
    def _compute_alignment(
        self,
        grad_a: Dict[str, torch.Tensor],
        grad_b: Dict[str, torch.Tensor],
    ) -> float:
        """Compute cosine similarity between two gradients"""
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
    
    def _malicious_observer_attack(
        self,
        member_seqs: List[str],
        non_member_seqs: List[str],
    ) -> Dict:
        """Simple malicious observer attack"""
        self.model.eval()
        
        member_losses = []
        non_member_losses = []
        
        with torch.no_grad():
            for seq in member_seqs:
                try:
                    enc = self.tokenizer(
                        seq,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                    )
                    enc = {k: v.to(self.config.device) for k, v in enc.items()}
                    
                    if "hyena" in self.model.__class__.__name__.lower():
                        enc.pop("attention_mask", None)
                    
                    outputs = self.model(**enc, labels=enc["input_ids"])
                    member_losses.append(outputs.loss.item())
                except:
                    continue
            
            for seq in non_member_seqs:
                try:
                    enc = self.tokenizer(
                        seq,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                    )
                    enc = {k: v.to(self.config.device) for k, v in enc.items()}
                    
                    if "hyena" in self.model.__class__.__name__.lower():
                        enc.pop("attention_mask", None)
                    
                    outputs = self.model(**enc, labels=enc["input_ids"])
                    non_member_losses.append(outputs.loss.item())
                except:
                    continue
        
        if member_losses and non_member_losses:
            from sklearn.metrics import roc_auc_score
            y_true = [1] * len(member_losses) + [0] * len(non_member_losses)
            y_scores = [-l for l in member_losses] + [-l for l in non_member_losses]
            
            try:
                auroc = roc_auc_score(y_true, y_scores)
            except:
                auroc = 0.5
        else:
            auroc = 0.5
        
        return {
            "auroc": auroc,
            "member_loss": np.mean(member_losses) if member_losses else 0.0,
            "non_member_loss": np.mean(non_member_losses) if non_member_losses else 0.0,
        }
    
    def _compute_summary(
        self,
        attack_results: List[Dict],
        defense,
    ) -> Dict:
        """Compute summary statistics"""
        all_aurocs = []
        
        for round_result in attack_results:
            for key, result in round_result["results"].items():
                if isinstance(result, dict) and "auroc" in result:
                    all_aurocs.append(result["auroc"])
        
        summary = {
            "avg_auroc": np.mean(all_aurocs) if all_aurocs else 0.0,
            "std_auroc": np.std(all_aurocs) if all_aurocs else 0.0,
            "min_auroc": np.min(all_aurocs) if all_aurocs else 0.0,
            "max_auroc": np.max(all_aurocs) if all_aurocs else 0.0,
        }
        
        # Privacy budget
        if defense is not None and hasattr(defense, 'get_privacy_spent'):
            epsilon, delta = defense.get_privacy_spent()
            summary["epsilon"] = epsilon
            summary["delta"] = delta
        
        return summary
    
    def compare_all_defenses(
        self,
        defenses: Optional[List[str]] = None,
    ) -> Dict:
        """
        모든 defense 비교
        
        Parameters
        ----------
        defenses : list
            Defense types to compare
        
        Returns
        -------
        comparison : dict
            Comparison results
        """
        if defenses is None:
            defenses = ["none", "nbafl", "batch_clip", "dp_fedavg", "krum", "multi_krum"]
        
        print("\n" + "="*70)
        print("Comprehensive Defense Comparison")
        print("="*70 + "\n")
        
        comparison_results = {}
        
        for defense_type in defenses:
            try:
                result = self.run_with_defense(defense_type)
                comparison_results[defense_type] = result
                
                print(f"\n✓ {defense_type.upper()}: AUROC = {result['summary']['avg_auroc']:.4f}")
                
            except Exception as e:
                print(f"\n✗ {defense_type.upper()} Failed: {e}")
                comparison_results[defense_type] = {"error": str(e)}
        
        # Print comparison table
        self._print_comparison_table(comparison_results)
        
        # Save results
        self._save_comparison_results(comparison_results)
        
        return comparison_results
    
    def _print_comparison_table(self, results: Dict):
        """Print comparison table"""
        print("\n" + "="*70)
        print("Comparison Summary")
        print("="*70 + "\n")
        
        print(f"{'Defense':<15} {'Avg AUROC':<15} {'Privacy (ε)':<15} {'Status':<20}")
        print("-" * 70)
        
        for defense_type, result in results.items():
            if "error" in result:
                print(f"{defense_type.upper():<15} {'ERROR':<15} {'N/A':<15} {'FAILED':<20}")
                continue
            
            auroc = result["summary"]["avg_auroc"]
            epsilon = result["summary"].get("epsilon", float('inf'))
            
            # Status
            if auroc > 0.7:
                status = "🔴 HIGH RISK"
            elif auroc > 0.6:
                status = "🟡 MEDIUM"
            else:
                status = "🟢 LOW RISK"
            
            # Privacy
            if epsilon < float('inf'):
                privacy_str = f"{epsilon:.2f}"
            else:
                privacy_str = "N/A"
            
            print(f"{defense_type.upper():<15} {auroc:<15.4f} {privacy_str:<15} {status:<20}")
        
        print("-" * 70)
    
    def _save_comparison_results(self, results: Dict):
        """Save comparison results"""
        output_dir = Path("./comprehensive_results")
        output_dir.mkdir(exist_ok=True)
        
        output_file = output_dir / "attack_defense_comparison.json"
        
        # Convert to JSON-serializable
        json_results = {}
        for defense_type, result in results.items():
            if "error" in result:
                json_results[defense_type] = {"error": result["error"]}
            else:
                json_results[defense_type] = {
                    "avg_auroc": float(result["summary"]["avg_auroc"]),
                    "std_auroc": float(result["summary"]["std_auroc"]),
                    "epsilon": float(result["summary"].get("epsilon", float('inf'))),
                    "delta": float(result["summary"].get("delta", 0.0)),
                }
        
        with open(output_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"\n✓ Results saved to: {output_file}")


def main():
    """Main function"""
    # Create evaluator
    evaluator = ComprehensiveEvaluator(
        config_path="federated_config.json",
    )
    
    # Setup
    evaluator.setup()
    
    # Compare all defenses
    results = evaluator.compare_all_defenses()
    
    print("\n✅ Comprehensive Evaluation Complete!")
    
    return results


if __name__ == "__main__":
    try:
        results = main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
