"""
FL-Specific MIA Attacks - Complete Example
===========================================

Gradient Alignment Attack + Global Model Difference Attack + Update Dynamics
"""

import sys
from pathlib import Path
from datetime import datetime
import torch
import numpy as np

# Import FL components
from core.federated_config_loader import load_config
from core.federated_data_loader import load_federated_data_from_config
from core.preprocess import load_gfm_to_device
from core.utils import fix_seed
from core.lora_implementation import apply_lora_to_model

# Import MIA attacks
from attacks.fl_specific_mia_attacks import (
    GradientAlignmentAttackFL,
    GlobalModelDifferenceAttackFL,
    UpdateDynamicsAnalyzer,
)

# Import existing FL components
from core.federated_client import FederatedClient


def _avg_metrics(results_list):
    """여러 결과 dict에서 숫자형 키만 평균한 dict 반환."""
    if not results_list:
        return {}
    keys = set()
    for r in results_list:
        if isinstance(r, dict):
            keys.update(k for k, v in r.items() if isinstance(v, (int, float, np.floating)))
    out = {}
    for k in keys:
        vals = [r[k] for r in results_list if isinstance(r, dict) and k in r and isinstance(r.get(k), (int, float, np.floating))]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    return out


def _print_avg_metrics(avg_dict, prefix="    "):
    """평균 메트릭 한 줄씩 출력."""
    for k, v in sorted(avg_dict.items()):
        if isinstance(v, (int, np.integer)):
            print(f"{prefix}{k}: {v}")
        else:
            print(f"{prefix}{k}: {v:.4f}")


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
    
    
def run_fl_with_mia_attacks():
    """
    Complete FL training with all MIA attacks
    """
    print("\n" + "="*70)
    print("Federated Learning with MIA Attacks")
    print("="*70 + "\n")
    
    # ========================================
    # Step 1: Load Configuration
    # ========================================
    
    config_path = "examples/federated_config.json"
    
    if not Path(config_path).exists():
        print(f"❌ {config_path} not found!")
        print("Using federated_config_example.json as template:")
        print("  cp /mnt/user-data/outputs/federated_config_example.json federated_config.json")
        sys.exit(1)
    
    print("[1/6] Loading configuration...")
    config = load_config(config_path)
    
    print(f"  Model: {config.base_model}")
    print(f"  Sites: {len(config.sites)}")
    print(f"  Rounds: {config.rounds}")
    
    # ========================================
    # Step 2: Fix Seed
    # ========================================
    
    fix_seed(config.seed)
    
    # ========================================
    # Step 3: Load Model
    # ========================================
    
    print("\n[2/6] Loading model...")
    model, tokenizer = load_gfm_to_device(config.base_model, config.device)
    
    # Apply LoRA
    if config.defense.enable_lora:
        print("  Applying LoRA...")
        model = apply_lora_to_model(
            model,
            rank=config.defense.lora_rank,
            alpha=config.defense.lora_alpha,
        )
        
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    
    # ========================================
    # Step 4: Load Data
    # ========================================
    
    print("\n[3/6] Loading data...")
    client_data, test_data = load_federated_data_from_config(config)
    
    print(f"\nLoaded {len(client_data)} clients:")
    for client_id, sequences in client_data.items():
        member_test = len(test_data.get(f"{client_id}_member", []))
        non_member_test = len(test_data.get(f"{client_id}_non_member", []))
        print(f"  {client_id}:")
        print(f"    Train: {len(sequences)}")
        print(f"    Test (member): {member_test}")
        print(f"    Test (non-member): {non_member_test}")
    
    # ========================================
    # Step 5: Initialize Attacks
    # ========================================
    
    print("\n[4/6] Initializing MIA attacks...")
    
    # Attack 1: Gradient Alignment (honest-but-curious server)
    gradient_attack = GradientAlignmentAttackFL(
        model=model,
        tokenizer=tokenizer,
        device=config.device,
    )
    print("  ✓ Gradient Alignment Attack")
    
    # Attack 2: Global Model Difference (malicious observer)
    global_diff_attack = GlobalModelDifferenceAttackFL(
        device=config.device,
    )
    print("  ✓ Global Model Difference Attack")
    
    # Attack 3: Update Dynamics Analyzer
    dynamics_analyzer = UpdateDynamicsAnalyzer()
    print("  ✓ Update Dynamics Analyzer")
    
    # ========================================
    # Step 6: FL Training Loop (Simplified)
    # ========================================
    
    print("\n[5/6] Starting Federated Learning with MIA Attacks...")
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
    
    print(f"✓ Created {len(clients)} clients")

    # Checkpoint directory (매 라운드 클라이언트/서버 모델 저장)
    save_dir = Path("./fl_mia_checkpoints")
    save_dir.mkdir(parents=True, exist_ok=True)
    server_dir = save_dir / "server"
    clients_dir = save_dir / "clients"
    server_dir.mkdir(exist_ok=True)
    clients_dir.mkdir(exist_ok=True)
    
    # Simple FedAvg aggregation function
    def aggregate_updates(client_updates):
        """FedAvg aggregation"""
        total_samples = sum(u["num_samples"] for u in client_updates)
        
        aggregated = {}
        for name in client_updates[0]["parameters"].keys():
            weighted_sum = torch.zeros_like(client_updates[0]["parameters"][name])
            
            for update in client_updates:
                weight = update["num_samples"] / total_samples
                weighted_sum += weight * update["parameters"][name]
            
            aggregated[name] = weighted_sum
        
        return aggregated
    
    # ========================================
    # Step 6: FL Training with MIA Evaluation
    # ========================================
    
    all_results = []
    
    for round_idx in range(config.rounds):
        print(f"\n{'='*70}")
        print(f"Round {round_idx + 1}/{config.rounds}")
        print('='*70)
        
        # Get global parameters
        global_params = {
            name: param.cpu().clone()
            for name, param in model.named_parameters()
        }
        
        # Record global model for Attack 2
        global_diff_attack.record_global_model(
            round_idx=round_idx,
            model_state=global_params,
        )
        
        # Select clients (all for now)
        selected_clients = list(clients.keys())[:config.clients_per_round]
        print(f"\nSelected clients: {selected_clients}")
        
        # Local training
        client_updates = []
        
        for client_id in selected_clients:
            print(f"\n[{client_id}] Local training...")
            
            # Store old params for delta computation
            old_params = {
                name: param.cpu().clone()
                for name, param in global_params.items()
            }
            
            update = clients[client_id].local_train(
                global_params=global_params,
                local_epochs=1,
                batch_size=2,
                lr=config.defense.learning_rate,
                verbose=True,
            )
            
            # Compute parameter delta for MIA attacks
            new_params = update["parameters"]
            param_delta = {}
            for name in old_params.keys():
                if name in new_params:
                    param_delta[name] = new_params[name] - old_params[name]
            
            # Store delta for attacks
            update["param_delta"] = param_delta
            update["client_id"] = client_id

            client_updates.append(update)

            # 매 라운드 학습된 클라이언트 모델 저장
            client_ckpt_path = clients_dir / f"round_{round_idx + 1}_{client_id}.pt"
            torch.save({
                "round": round_idx + 1,
                "client_id": client_id,
                "model_state_dict": new_params,
                "loss": update["loss"],
                "num_samples": update["num_samples"],
                "timestamp": datetime.now().isoformat(),
            }, client_ckpt_path)
            
            # Record for Attack 3 (use delta, not absolute params)
            dynamics_analyzer.record_update(
                round_idx=round_idx,
                client_id=client_id,
                update=param_delta,
            )
        
        # Aggregate
        aggregated_params = aggregate_updates(client_updates)
        model.load_state_dict(aggregated_params, strict=False)

        avg_loss = sum(u["loss"] for u in client_updates) / len(client_updates)

        # 매 라운드 aggregated server model 저장
        server_ckpt_path = server_dir / f"round_{round_idx + 1}.pt"
        torch.save({
            "round": round_idx + 1,
            "model_state_dict": aggregated_params,
            "avg_loss": avg_loss,
            "selected_clients": selected_clients,
            "timestamp": datetime.now().isoformat(),
        }, server_ckpt_path)
        print(f"  [Save] Server model: {server_ckpt_path}")

        print(f"\nRound {round_idx + 1} Average Loss: {avg_loss:.4f}")
        
        # ========================================
        # MIA Attack Evaluation
        # ========================================
        
        if (round_idx + 1) % 1 == 0:  # Every round
            print(f"\n{'='*70}")
            print(f"MIA Attack Evaluation - Round {round_idx + 1}")
            print('='*70)
            
            attack_results = {}
            
            # Attack 1: Gradient Alignment (라운드별 클라이언트 평균 메트릭 출력)
            print("\n[Attack 1] Gradient Alignment (Honest-but-Curious Server)")
            print("-" * 70)
            
            for update in client_updates:
                client_id = update.get("client_id")
                if client_id is None:
                    continue
                member_key = f"{client_id}_member"
                non_member_key = f"{client_id}_non_member"
                member_seqs = test_data.get(member_key, [])[:80]
                non_member_seqs = test_data.get(non_member_key, [])[:80]
                if not member_seqs or not non_member_seqs:
                    continue
                param_delta = update.get("param_delta", update["parameters"])
                result = gradient_attack.evaluate_membership(
                    member_samples=member_seqs,
                    non_member_samples=non_member_seqs,
                    client_update=param_delta,
                    data_type="sequence",
                    verbose=False,
                )
                attack_results[f"gradient_{client_id}"] = result

            grad_results = [v for k, v in attack_results.items() if k.startswith("gradient_") and isinstance(v, dict)]
            if grad_results:
                grad_avg = _avg_metrics(grad_results)
                grad_clients = [k.replace("gradient_", "") for k in attack_results if k.startswith("gradient_")]
                print(f"  [Gradient Alignment] Round {round_idx + 1}  (clients: {', '.join(sorted(grad_clients))})")
                _print_avg_metrics(grad_avg)

            # Attack 2: Global Model Difference (라운드별 전체 메트릭 출력)
            if round_idx >= 0:
                print("\n[Attack 2] Global Model Difference (Malicious Observer)")
                print("-" * 70)
                
                test_client = selected_clients[-1]
                member_seqs = test_data.get(f"{test_client}_member", [])[:80]
                non_member_seqs = test_data.get(f"{test_client}_non_member", [])[:80]
                
                if member_seqs and non_member_seqs:
                    target_rounds = list(range(max(0, round_idx - 3), round_idx + 1))
                    result = global_diff_attack.evaluate_membership_across_rounds(
                        member_samples=member_seqs,
                        non_member_samples=non_member_seqs,
                        model=model,
                        tokenizer=tokenizer,
                        target_rounds=target_rounds,
                        data_type="sequence",
                    )
                    attack_results["global_diff"] = result
                    print(f"  [Global Model Difference] Round {round_idx + 1}  (test client: {test_client})")
                    _print_avg_metrics({k: v for k, v in result.items() if isinstance(v, (int, float, np.floating))})
            
            # Attack 3: Update Dynamics
            if round_idx >= 0:
                print("\n[Attack 3] Update Dynamics Analysis")
                print("-" * 70)
                
                for client_id in selected_clients:
                    # Get latest update
                    client_updates_history = [
                        u for r, c, u in dynamics_analyzer.update_history
                        if c == client_id and r == round_idx
                    ]
                    
                    if client_updates_history:
                        # Sparsity
                        sparsity = dynamics_analyzer.compute_gradient_sparsity(
                            client_updates_history[0]
                        )
                        
                        # Persistence
                        persistence = dynamics_analyzer.compute_temporal_persistence(
                            client_id=client_id,
                            window=5,
                        )
                        
                        # Layer-wise concentration
                        concentration = dynamics_analyzer.compute_layerwise_concentration(
                            client_updates_history[0]
                        )
                        
                        # Top 3 concentrated layers
                        top_layers = sorted(
                            concentration.items(),
                            key=lambda x: x[1],
                            reverse=True
                        )[:3]
                        
                        print(f"\n  {client_id}:")
                        print(f"    Gradient Sparsity: {sparsity:.4f}")
                        print(f"    Temporal Persistence: {persistence:.4f}")
                        print(f"    Top concentrated layers:")
                        for layer_name, norm in top_layers:
                            print(f"      - {layer_name}: {norm:.4f}")
                        
                        attack_results[f"dynamics_{client_id}"] = {
                            "sparsity": sparsity,
                            "persistence": persistence,
                            "top_layers": [l for l, _ in top_layers],
                        }
        
        all_results.append({
            "round": round_idx + 1,
            "avg_loss": avg_loss,
            "attack_results": attack_results if (round_idx + 1) % 2 == 0 else {},
        })
    
    # ========================================
    # Final Report
    # ========================================
    
    print("\n" + "="*70)
    print("Training Complete - Final Privacy Report")
    print("="*70)
    
    # Generate comprehensive report
    report = dynamics_analyzer.generate_report()
    
    print(f"\nOverall Statistics:")
    print(f"  Total updates recorded: {report['total_updates']}")
    print(f"  Clients: {len(report['clients'])}")
    print(f"  Rounds: {len(report['rounds'])}")
    
    print(f"\nGradient Sparsity:")
    print(f"  Mean: {report['sparsity']['mean']:.4f}")
    print(f"  Std: {report['sparsity']['std']:.4f}")
    print(f"  Range: [{report['sparsity']['min']:.4f}, {report['sparsity']['max']:.4f}]")
    
    print(f"\nTemporal Persistence:")
    print(f"  Mean: {report['persistence']['mean']:.4f}")
    print(f"  Std: {report['persistence']['std']:.4f}")
    
    # Privacy risk assessment
    print(f"\n{'='*70}")
    print("Privacy Risk Assessment")
    print('='*70)
    
    # Collect all AUROC scores
    all_aurocs = []
    for result in all_results:
        if result["attack_results"]:
            for key, val in result["attack_results"].items():
                if isinstance(val, dict) and "auroc" in val:
                    all_aurocs.append(val["auroc"])
    
    if all_aurocs:
        avg_auroc = sum(all_aurocs) / len(all_aurocs)
        max_auroc = max(all_aurocs)
        
        print(f"\nMIA Attack Performance:")
        print(f"  Average AUROC: {avg_auroc:.4f}")
        print(f"  Maximum AUROC: {max_auroc:.4f}")
        
        if max_auroc > 0.7:
            risk = "🔴 HIGH"
        elif max_auroc > 0.6:
            risk = "🟡 MEDIUM"
        else:
            risk = "🟢 LOW"
        
        print(f"\n  Privacy Risk: {risk}")
        
        if max_auroc > 0.6:
            print(f"\n  Recommendations:")
            print(f"    - Enable Differential Privacy")
            print(f"    - Increase LoRA rank for more diffusion")
            print(f"    - Add gradient clipping")
            print(f"    - Use secure aggregation")
    
    print("\n" + "="*70 + "\n")
    
    return all_results, report


if __name__ == "__main__":
    try:
        results, report = run_fl_with_mia_attacks()
        print("✅ Complete!")
        
    except FileNotFoundError as e:
        print(f"\n❌ File not found: {e}")
        print("\nMake sure you have:")
        print("  1. federated_config.json")
        print("  2. All required .py files")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
