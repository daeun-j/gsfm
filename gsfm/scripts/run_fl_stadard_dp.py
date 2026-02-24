"""
Compare Malicious Client + Baseline Defenses
==============================================

compare_defenses.py와 동일한 defense 목록 유지.
방금 작성한 어택 방식 적용: Malicious Observer (매 2라운드) + Gradient Alignment /
Global Model Difference / Update Dynamics (매 라운드).
매 라운드 클라이언트·서버 모델 저장.
"""

import sys
from pathlib import Path
from datetime import datetime
import torch
import numpy as np
import json

from core.federated_config_loader import load_config
from core.federated_data_loader import load_federated_data_from_config
from core.preprocess import load_gfm_to_device
from core.utils import fix_seed
from core.lora_implementation import apply_lora_to_model
from core.federated_client import FederatedClient

from defenses.baseline_defenses import (
    NbAFLDefense,
    BatchCLIPDefense,
    DPFedAvgDefense,
    KrumDefense,
    MultiKrumDefense,
)

from attacks.fl_specific_mia_attacks import (
    GradientAlignmentAttackFL,
    GlobalModelDifferenceAttackFL,
    UpdateDynamicsAnalyzer,
    MaliciousObserverAttack
)

def aggregate_updates(client_updates, defense=None):
    """run_fl_with_defenses와 동일: FedAvg + optional defense."""
    if isinstance(defense, (KrumDefense, MultiKrumDefense)):
        param_dicts = [u["parameters"] for u in client_updates]
        return defense.aggregate_updates(param_dicts)

    total_samples = sum(u["num_samples"] for u in client_updates)
    aggregated = {}
    for name in client_updates[0]["parameters"].keys():
        weighted_sum = torch.zeros_like(client_updates[0]["parameters"][name])
        for update in client_updates:
            weight = update["num_samples"] / total_samples
            param = update["parameters"][name].clone()
            if defense is not None and hasattr(defense, "add_noise_to_updates"):
                temp_dict = {name: param}
                defended_dict = defense.add_noise_to_updates(temp_dict)
                param = defended_dict[name]
            weighted_sum += weight * param
        aggregated[name] = weighted_sum
    return aggregated


def _collect_all_aurocs(attack_results_list, all_results_list):
    """Malicious Observer AUROCs + MIA (gradient/global_diff) AUROCs를 모아 평균."""
    aurocs = []
    for r in attack_results_list:
        aurocs.append(r["avg_auroc"])
    for result in all_results_list:
        for _k, val in (result.get("attack_results") or {}).items():
            if isinstance(val, dict) and "auroc" in val:
                aurocs.append(val["auroc"])
    return np.mean(aurocs) if aurocs else 0.0


def run_one_defense_malicious(
    defense_type: str,
    config_path: str = "federated_config.json",
    save_base_dir: str = "fl_mal_defenses_checkpoints",
):
    """
    한 가지 baseline defense로 FL 실행.
    어택: Malicious Observer (매 2라운드) + Gradient Alignment / Global Model Difference / Update Dynamics (매 라운드).
    Returns: dict with attack_results, all_results, defense, epsilon, delta, defense_type
    """
    save_dir = Path(save_base_dir) / defense_type
    server_dir = save_dir / "server"
    clients_dir = save_dir / "clients"
    server_dir.mkdir(parents=True, exist_ok=True)
    clients_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Defense: {defense_type.upper()}] Loading...")
    config = load_config(config_path)
    fix_seed(config.seed)

    malicious_clients = [s.site_id for s in config.sites if not getattr(s, "is_member", True)]
    honest_clients = [s.site_id for s in config.sites if getattr(s, "is_member", True)]
    malicious_observer_mode = len(malicious_clients) > 0

    model, tokenizer = load_gfm_to_device(config.base_model, config.device)
    if config.defense.enable_lora:
        model = apply_lora_to_model(
            model, rank=config.defense.lora_rank, alpha=config.defense.lora_alpha
        )

    client_data, test_data = load_federated_data_from_config(config)

    # Initialize defense (run_fl_with_defenses와 동일)
    defense = None
    if defense_type == "nbafl":
        defense = NbAFLDefense(noise_scale=0.5, clip_norm=1.0)
    elif defense_type == "batch_clip":
        defense = BatchCLIPDefense(clip_norm=1.0, batch_size=10)
    elif defense_type == "dp_fedavg":
        defense = DPFedAvgDefense(noise_scale=0.5, clip_norm=1.0, delta=1e-5)
    elif defense_type == "krum":
        defense = KrumDefense(num_byzantine=1, multi_k=None)
    elif defense_type == "multi_krum":
        defense = MultiKrumDefense(num_byzantine=1, multi_k=3)

    epsilon, delta = float("inf"), 0.0
    if defense is not None and hasattr(defense, "get_privacy_spent"):
        epsilon, delta = defense.get_privacy_spent()

    malicious_observer = None
    if malicious_observer_mode:
        malicious_observer = MaliciousObserverAttack(
            malicious_client_id=malicious_clients[0],
            model=model, tokenizer=tokenizer, device=config.device,
        )

    # FL-Specific MIA (run_fl_with_mal_client와 동일)
    gradient_attack = GradientAlignmentAttackFL(
        model=model, tokenizer=tokenizer, device=config.device,
    )
    global_diff_attack = GlobalModelDifferenceAttackFL(device=config.device)
    dynamics_analyzer = UpdateDynamicsAnalyzer()

    clients = {}
    for client_id, sequences in client_data.items():
        clients[client_id] = FederatedClient(
            client_id=client_id, model=model, tokenizer=tokenizer,
            device=config.device, local_data=sequences,
        )

    all_attack_results = []   # Malicious Observer (매 2라운드)
    all_results = []           # MIA gradient/global_diff/dynamics (매 라운드)

    for round_idx in range(config.rounds):
        global_params = {
            name: param.cpu().clone()
            for name, param in model.named_parameters()
        }
        if malicious_observer_mode:
            malicious_observer.record_global_model(round_idx)
        global_diff_attack.record_global_model(
            round_idx=round_idx,
            model_state=global_params,
        )

        selected_clients = list(clients.keys())[: config.clients_per_round]
        client_updates = []

        for client_id in selected_clients:
            old_params = {name: p.cpu().clone() for name, p in global_params.items()}
            update = clients[client_id].local_train(
                global_params=global_params,
                local_epochs=1,
                batch_size=config.defense.batch_size,
                lr=config.defense.learning_rate,
                verbose=False,
            )
            new_params = update["parameters"]
            param_delta = {}
            for name in old_params:
                if name in new_params:
                    param_delta[name] = new_params[name] - old_params[name]
            update["param_delta"] = param_delta
            update["client_id"] = client_id
            client_updates.append(update)

            dynamics_analyzer.record_update(
                round_idx=round_idx,
                client_id=client_id,
                update=param_delta,
            )

            cpath = clients_dir / f"round_{round_idx + 1}_{client_id}.pt"
            torch.save({
                "round": round_idx + 1,
                "client_id": client_id,
                "model_state_dict": new_params,
                "loss": update["loss"],
                "num_samples": update["num_samples"],
                "timestamp": datetime.now().isoformat(),
            }, cpath)

        aggregated_params = aggregate_updates(client_updates, defense)
        model.load_state_dict(aggregated_params, strict=False)
        avg_loss = sum(u["loss"] for u in client_updates) / len(client_updates)

        spath = server_dir / f"round_{round_idx + 1}.pt"
        torch.save({
            "round": round_idx + 1,
            "model_state_dict": aggregated_params,
            "avg_loss": avg_loss,
            "selected_clients": selected_clients,
            "timestamp": datetime.now().isoformat(),
        }, spath)
        print(f"  Round {round_idx + 1}: loss={avg_loss:.4f}  [Save] server={spath.name}")

        # Malicious Observer Attack (매 2 라운드)
        if malicious_observer_mode and (round_idx + 1) % 2 == 0:
            attack_results_mal = {}
            for target_id in honest_clients:
                member_seqs = test_data.get(f"{target_id}_member", [])
                non_member_seqs = test_data.get(f"{target_id}_non_member", [])
                if not member_seqs or not non_member_seqs:
                    continue
                result = malicious_observer.attack_other_clients(
                    target_client_id=target_id,
                    suspected_member_seqs=member_seqs,
                    suspected_non_member_seqs=non_member_seqs,
                )
                attack_results_mal[target_id] = result
            if attack_results_mal:
                avg_auroc = np.mean([r["auroc"] for r in attack_results_mal.values()])
                all_attack_results.append({
                    "round": round_idx + 1,
                    "results": attack_results_mal,
                    "avg_auroc": avg_auroc,
                })

            # MIA Evaluation (매 라운드): Gradient Alignment, Global Model Difference, Update Dynamics
            attack_results = {}
            for update in client_updates:
                client_id = update["client_id"]
                member_seqs = test_data.get(f"{client_id}_member", [])[:80]
                non_member_seqs = test_data.get(f"{client_id}_non_member", [])[:80]
                if not member_seqs or not non_member_seqs:
                    continue
                param_delta = update.get("param_delta", update["parameters"])
                result = gradient_attack.evaluate_membership(
                    member_samples=member_seqs,
                    non_member_samples=non_member_seqs,
                    client_update=param_delta,
                    data_type="sequence",
                )
                attack_results[f"gradient_{client_id}"] = result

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

            for client_id in selected_clients:
                history = [
                    u for r, c, u in dynamics_analyzer.update_history
                    if c == client_id and r == round_idx
                ]
                if not history:
                    continue
                sparsity = dynamics_analyzer.compute_gradient_sparsity(history[0])
                persistence = dynamics_analyzer.compute_temporal_persistence(client_id=client_id, window=5)
                concentration = dynamics_analyzer.compute_layerwise_concentration(history[0])
                top_layers = sorted(concentration.items(), key=lambda x: x[1], reverse=True)[:3]
                attack_results[f"dynamics_{client_id}"] = {
                    "sparsity": sparsity,
                    "persistence": persistence,
                    "top_layers": [l for l, _ in top_layers],
                }

            all_results.append({
                "round": round_idx + 1,
                "avg_loss": avg_loss,
                "attack_results": attack_results,
            })

    return {
        "attack_results": all_attack_results,
        "all_results": all_results,
        "defense": defense,
        "epsilon": epsilon,
        "delta": delta,
        "defense_type": defense_type,
    }


def compare_all_defenses():
    """compare_defenses.py와 동일한 defense 목록 + 새 어택 방식 + 모델 저장."""
    print("\n" + "=" * 70)
    print("Compare: Malicious Observer + FL-Specific MIA vs Baseline Defenses")
    print("(매 라운드 클라이언트/서버 모델 저장 포함)")
    print("=" * 70 + "\n")

    config_path = "federated_config.json"
    if not Path(config_path).exists():
        config_path = "examples/federated_config.json"
    if not Path(config_path).exists():
        config_path = "examples/federated_config_malicious.json"
    if not Path(config_path).exists():
        print("Config not found. Tried federated_config.json, examples/...")
        sys.exit(1)
    print(f"Using config: {config_path}\n")

    defenses = [
        "none",
        "nbafl",
        # "batch_clip",
        # "dp_fedavg",
        # "krum",
        # "multi_krum",
    ]
    save_base = "fl_mal_defenses_checkpoints"
    all_results = {}

    for defense_type in defenses:
        print(f"\n{'='*70}")
        print(f"Defense: {defense_type.upper()}")
        print("=" * 70)
        try:
            out = run_one_defense_malicious(
                defense_type=defense_type,
                config_path=config_path,
                save_base_dir=save_base,
            )
            avg_auroc = _collect_all_aurocs(out["attack_results"], out["all_results"])
            all_results[defense_type] = {
                "avg_auroc": avg_auroc,
                "epsilon": out["epsilon"],
                "delta": out["delta"],
                "attack_results": out["attack_results"],
                "all_results": out["all_results"],
            }
            print(f"\n✓ {defense_type.upper()} Complete: AUROC={avg_auroc:.4f}")
            
        except Exception as e:
            print(f"\n✗ {defense_type.upper()} Failed: {e}")
            all_results[defense_type] = {"avg_auroc": 0.0, "error": str(e)}

    # Comparison table
    print("\n" + "=" * 70)
    print("Defense Comparison Results")
    print("=" * 70 + "\n")
    print(f"{'Defense':<15} {'Avg AUROC':<15} {'Privacy (ε)':<15} {'Status':<20}")
    print("-" * 70)
    for defense_type in defenses:
        if defense_type not in all_results:
            continue
        result = all_results[defense_type]
        auroc = result.get("avg_auroc", 0.0)
        epsilon = result.get("epsilon", float("inf"))
        privacy_str = f"{epsilon:.2f}" if epsilon < float("inf") else "N/A"
        if auroc > 0.7:
            status = "HIGH RISK"
        elif auroc > 0.6:
            status = "MEDIUM RISK"
        else:
            status = "LOW RISK"
        print(f"{defense_type.upper():<15} {auroc:<15.4f} {privacy_str:<15} {status:<20}")
    print("-" * 70)

    print("\n[Recommendation]")
    valid = {k: v.get("avg_auroc", 1.0) for k, v in all_results.items() if "error" not in v}
    if valid:
        best = min(valid.keys(), key=lambda k: valid[k])
        print(f"  Best Defense (lowest AUROC): {best.upper()}")
        print(f"    AUROC: {all_results[best]['avg_auroc']:.4f}")
        if all_results[best].get("epsilon", float("inf")) < float("inf"):
            print(f"    Privacy: ε={all_results[best]['epsilon']:.2f}, δ={all_results[best].get('delta', 0):.2e}")

    print("\n[Privacy-Utility Trade-off]")
    baseline_auroc = all_results.get("none", {}).get("avg_auroc", 0.0)
    for defense_type in defenses:
        if defense_type == "none":
            continue
        if defense_type not in all_results or "error" in all_results[defense_type]:
            continue
        auroc = all_results[defense_type].get("avg_auroc", 0.0)
        gain = baseline_auroc - auroc
        if gain > 0:
            print(f"  {defense_type.upper()}: AUROC reduction = {gain:.4f} ({gain/baseline_auroc*100:.1f}%)")
        else:
            print(f"  {defense_type.upper()}: No privacy gain")

    output_dir = Path("./defense_comparison_results")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "compare_mal_client_defenses.json"
    json_out = {}
    for defense_type, result in all_results.items():
        json_out[defense_type] = {
            "avg_auroc": float(result.get("avg_auroc", 0.0)),
            "epsilon": float(result.get("epsilon", float("inf"))),
            "delta": float(result.get("delta", 0.0)),
        }
        if "error" in result:
            json_out[defense_type]["error"] = result["error"]
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(json_out, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Results saved to: {output_file}")
    print(f"✓ Checkpoints saved under: {save_base}/")
    print("\n" + "=" * 70 + "\n")
    return all_results


if __name__ == "__main__":
    try:
        compare_all_defenses()
        print("Done.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
