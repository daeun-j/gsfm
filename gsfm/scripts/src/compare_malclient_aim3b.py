"""
Compare Malicious Client + Aim 3b Defenses
============================================

run_fl_with_mal_client.py 적용: Malicious Observer MIA 공격
+ Aim 3b 다층 디펜스 조합별 비교
+ 매 라운드 클라이언트 모델 / aggregated server 모델 저장
"""

import sys
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
import numpy as np
import json

# Framework imports (scripts 실행 시 경로)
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

# Aim 3b defenses (run_aim3b_defenses와 동일)
from run_aim3b_defenses import (
    LayerAwareDefense,
    LocalDPDefense,
    CentralDPDefense,
)

# Malicious Observer (run_fl_with_mal_client 동일)
from run_fl_with_mal_client import MaliciousObserverAttack


def aggregate_with_defenses(client_updates, defenses, dp_type):
    """Aim 3b: FedAvg + Local/Central DP."""
    total_samples = sum(u["num_samples"] for u in client_updates)
    aggregated = {}
    for name in client_updates[0]["parameters"].keys():
        weighted_sum = torch.zeros_like(client_updates[0]["parameters"][name])
        for update in client_updates:
            weight = update["num_samples"] / total_samples
            param = update["parameters"][name].clone()
            if defenses["dp"] is not None and dp_type == "local":
                temp = defenses["dp"].add_noise_to_client_update({name: param})
                param = temp[name]
            weighted_sum += weight * param
        aggregated[name] = weighted_sum
    if defenses["dp"] is not None and dp_type == "central":
        aggregated = defenses["dp"].add_noise_to_aggregated_update(aggregated)
    return aggregated


def run_one_config_malicious(
    defense_config: str,
    dp_type: str,
    config_path: str = "federated_config.json",
    save_base_dir: str = "fl_mal_aim3b_checkpoints",
):
    """
    한 가지 디펜스 설정으로 FL 실행 + Malicious Observer 공격 평가 + 매 라운드 모델 저장.
    Returns: (attack_results, defenses)
    """
    config_name = f"{defense_config}_{dp_type}"
    save_dir = Path(save_base_dir) / config_name
    server_dir = save_dir / "server"
    clients_dir = save_dir / "clients"
    server_dir.mkdir(parents=True, exist_ok=True)
    clients_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Config: {config_name}] Loading...")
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

    # Aim 3b defenses
    defenses = {"dp": None, "layer": None, "adversarial": None}
    if defense_config in ["dp", "all"]:
        defenses["dp"] = (
            LocalDPDefense(noise_multiplier=0.5, max_grad_norm=1.0)
            if dp_type == "local"
            else CentralDPDefense(
                noise_multiplier=0.5, max_grad_norm=1.0,
                target_epsilon=8.0, target_delta=1e-5,
            )
        )
    if defense_config in ["layer", "all"]:
        defenses["layer"] = LayerAwareDefense(
            model=model, freeze_early_layers=True, freeze_ratio=0.3,
            layer_wise_clipping=True, early_layer_clip_factor=0.5, late_layer_clip_factor=2.0,
        )

    malicious_observer = None
    if malicious_observer_mode:
        malicious_observer = MaliciousObserverAttack(
            malicious_client_id=malicious_clients[0],
            model=model, tokenizer=tokenizer, device=config.device,
        )

    clients = {}
    for client_id, sequences in client_data.items():
        clients[client_id] = FederatedClient(
            client_id=client_id, model=model, tokenizer=tokenizer,
            device=config.device, local_data=sequences,
        )

    all_attack_results = []

    for round_idx in range(config.rounds):
        global_params = {
            name: param.cpu().clone()
            for name, param in model.named_parameters()
        }
        if malicious_observer_mode:
            malicious_observer.record_global_model(round_idx)

        selected_clients = list(clients.keys())[: config.clients_per_round]
        client_updates = []

        for client_id in selected_clients:
            update = clients[client_id].local_train(
                global_params=global_params,
                local_epochs=1,
                batch_size=config.defense.batch_size,
                lr=config.defense.learning_rate,
                verbose=False,
            )
            client_updates.append(update)

            # 매 라운드 학습된 클라이언트 모델 저장
            cpath = clients_dir / f"round_{round_idx + 1}_{client_id}.pt"
            torch.save({
                "round": round_idx + 1,
                "client_id": client_id,
                "model_state_dict": update["parameters"],
                "loss": update["loss"],
                "num_samples": update["num_samples"],
                "timestamp": datetime.now().isoformat(),
            }, cpath)

        aggregated_params = aggregate_with_defenses(client_updates, defenses, dp_type)
        model.load_state_dict(aggregated_params, strict=False)
        avg_loss = sum(u["loss"] for u in client_updates) / len(client_updates)

        # 매 라운드 aggregated server 모델 저장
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
            attack_results = {}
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
                attack_results[target_id] = result
            if attack_results:
                avg_auroc = np.mean([r["auroc"] for r in attack_results.values()])
                all_attack_results.append({
                    "round": round_idx + 1,
                    "results": attack_results,
                    "avg_auroc": avg_auroc,
                })

    epsilon, delta = float("inf"), 0.0
    if defenses["dp"]:
        epsilon, delta = defenses["dp"].get_privacy_spent()
    return {
        "attack_results": all_attack_results,
        "defenses": defenses,
        "epsilon": epsilon,
        "delta": delta,
        "config_name": config_name,
    }


def compare_all():
    """모든 Aim 3b 디펜스 조합에 대해 Malicious Observer + 모델 저장 실행 후 비교."""
    print("\n" + "=" * 70)
    print("Compare: Malicious Observer Attack + Aim 3b Defenses")
    print("(매 라운드 클라이언트/서버 모델 저장 포함)")
    print("=" * 70 + "\n")

    config_path = "federated_config.json"
    if not Path(config_path).exists():
        config_path = "examples/federated_config.json"
    if not Path(config_path).exists():
        config_path = "examples/federated_config_malicious.json"
    if not Path(config_path).exists():
        print(f"Config not found. Tried federated_config.json, examples/...")
        sys.exit(1)
    print(f"Using config: {config_path}\n")

    configurations = [
        ("none", "local"),
        ("dp", "local"),
        ("dp", "central"),
        ("layer", "local"),
        ("all", "local"),
        ("all", "central"),
    ]
    save_base = "fl_mal_aim3b_checkpoints"
    all_results = {}

    for defense_config, dp_type in configurations:
        config_name = f"{defense_config}_{dp_type}"
        print(f"\n{'='*70}")
        print(f"Configuration: {config_name.upper()}")
        print("=" * 70)
        try:
            out = run_one_config_malicious(
                defense_config=defense_config,
                dp_type=dp_type,
                config_path=config_path,
                save_base_dir=save_base,
            )
            aurocs = [r["avg_auroc"] for r in out["attack_results"]]
            avg_auroc = float(np.mean(aurocs)) if aurocs else 0.0
            all_results[config_name] = {
                "defense_config": defense_config,
                "dp_type": dp_type,
                "avg_auroc": avg_auroc,
                "epsilon": out["epsilon"],
                "delta": out["delta"],
                "attack_results": out["attack_results"],
            }
            print(f"\n✓ {config_name.upper()} Complete: AUROC={avg_auroc:.4f}")
        except Exception as e:
            print(f"\n✗ {config_name.upper()} Failed: {e}")
            all_results[config_name] = {"error": str(e)}

    # Comparison table
    print("\n" + "=" * 70)
    print("Comparison: Attack + Defenses")
    print("=" * 70 + "\n")
    print(f"{'Configuration':<20} {'AUROC':<12} {'Privacy (ε)':<15} {'Status':<20}")
    print("-" * 70)
    for config_name, result in all_results.items():
        if "error" in result:
            print(f"{config_name.upper():<20} {'ERROR':<12} {'N/A':<15} {'FAILED':<20}")
            continue
        auroc = result.get("avg_auroc", 0.0)
        eps = result.get("epsilon", float("inf"))
        privacy_str = f"{eps:.2f}" if eps < float("inf") else "N/A"
        if auroc > 0.7:
            status = "HIGH RISK"
        elif auroc > 0.6:
            status = "MEDIUM"
        else:
            status = "LOW RISK"
        print(f"{config_name.upper():<20} {auroc:<12.4f} {privacy_str:<15} {status:<20}")
    print("-" * 70)

    # Save JSON (attack summary only; full attack_results optional)
    output_dir = Path("./aim3b_comparison")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "compare_mal_client_aim3b.json"
    json_out = {}
    for k, v in all_results.items():
        if "error" in v:
            json_out[k] = {"error": v["error"]}
        else:
            json_out[k] = {
                "avg_auroc": float(v.get("avg_auroc", 0.0)),
                "epsilon": float(v.get("epsilon", float("inf"))),
                "delta": float(v.get("delta", 0.0)),
            }
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(json_out, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_file}")
    print(f"Checkpoints saved under: {save_base}/")
    print("\n" + "=" * 70 + "\n")
    return all_results


if __name__ == "__main__":
    try:
        compare_all()
        print("Done.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
