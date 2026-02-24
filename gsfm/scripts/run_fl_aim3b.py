"""
Compare Malicious Client + Aim 3b Defenses (with Adversarial Training)
========================================================================

디펜스 방식 유지: Aim 3b 다층 디펜스 (Local/Central DP, Layer-Aware, Adversarial MIA).
어택 방식: run_fl_with_mal_client와 동일 — Malicious Observer (매 2라운드) + Gradient Alignment /
Global Model Difference / Update Dynamics (매 라운드).
매 라운드 클라이언트·서버 모델 저장.
"""

import sys
import time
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

try:
    from run_aim3b_defenses import (
        LayerAwareDefense,
        LocalDPDefense,
        CentralDPDefense,
        AdversarialMIADefense,
    )
except ImportError:
    from src.run_aim3b_defenses import (
        LayerAwareDefense,
        LocalDPDefense,
        CentralDPDefense,
        AdversarialMIADefense,
    )

from attacks.fl_specific_mia_attacks import (
    GradientAlignmentAttackFL,
    GlobalModelDifferenceAttackFL,
    UpdateDynamicsAnalyzer,
    MaliciousObserverAttack
)


def aggregate_with_defenses(client_updates, defenses, dp_type, adversarial_loss_weight=0.01):
    """
    Aim 3b: FedAvg + Local/Central DP + Adversarial Training.
    """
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

    if defenses["adversarial"] is not None:
        aggregated = defenses["adversarial"].apply_adversarial_regularization(
            aggregated,
            loss_weight=adversarial_loss_weight
        )

    return aggregated


def _collect_all_aurocs(attack_results_list, all_results_list):
    """Malicious Observer AUROCs + MIA AUROCs 평균."""
    aurocs = []
    for r in attack_results_list:
        aurocs.append(r["avg_auroc"])
    for result in all_results_list:
        for _k, val in (result.get("attack_results") or {}).items():
            if isinstance(val, dict) and "auroc" in val:
                aurocs.append(val["auroc"])
    return np.mean(aurocs) if aurocs else 0.0


def _state_dict_bytes(state_dict, dtype_bytes=4):
    """state_dict의 총 바이트 수 (float32 기준)."""
    return sum(p.numel() * dtype_bytes for p in state_dict.values())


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


def _print_avg_metrics(avg_dict, prefix="      "):
    """평균 메트릭 한 줄씩 출력 (auroc, loss_gap, score_gap, tpr_at_*, attack_success_rate 등)."""
    for k, v in sorted(avg_dict.items()):
        if isinstance(v, (int, np.integer)):
            print(f"{prefix}{k}: {v}")
        else:
            print(f"{prefix}{k}: {v:.4f}")


def run_one_config_malicious(
    defense_config: str,
    dp_type: str,
    config_path: str = "federated_config.json",
    save_base_dir: str = "fl_mal_aim3b_checkpoints",
    enable_adversarial: bool = True,
):
    """
    한 가지 디펜스 설정으로 FL 실행.
    어택: Malicious Observer (매 2라운드) + Gradient Alignment / Global Model Difference / Update Dynamics (매 라운드).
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
        print(f"  [Defense Layer 1] DP: {dp_type.upper()} (noise_multiplier=0.5)")

    if defense_config in ["layer", "all"]:
        defenses["layer"] = LayerAwareDefense(
            model=model,
            freeze_early_layers=True,
            freeze_ratio=0.3,
            layer_wise_clipping=True,
            early_layer_clip_factor=0.5,
            late_layer_clip_factor=2.0,
        )
        print(f"  [Defense Layer 2] Layer-Aware: freeze_ratio=0.3")

    if defense_config in ["adversarial", "all"] and enable_adversarial:
        defenses["adversarial"] = AdversarialMIADefense(
            model=model,
            tokenizer=tokenizer,
            device=config.device,
            discriminator_hidden_dim=128,
            adversarial_weight=0.01,
        )
        print(f"  [Defense Layer 3] Adversarial MIA: weight=0.1")

    malicious_observer = None
    if malicious_observer_mode:
        malicious_observer = MaliciousObserverAttack(
            malicious_client_id=malicious_clients[0],
            model=model,
            tokenizer=tokenizer,
            device=config.device,
        )
        print(f"  [Malicious Observer] Enabled for client: {malicious_clients[0]}")

    gradient_attack = GradientAlignmentAttackFL(
        model=model, tokenizer=tokenizer, device=config.device,
    )
    global_diff_attack = GlobalModelDifferenceAttackFL(device=config.device)
    dynamics_analyzer = UpdateDynamicsAnalyzer()

    clients = {}
    for client_id, sequences in client_data.items():
        clients[client_id] = FederatedClient(
            client_id=client_id,
            model=model,
            tokenizer=tokenizer,
            device=config.device,
            local_data=sequences,
        )

    all_attack_results = []
    all_results = []
    round_times_sec = []
    total_upload_bytes = 0
    total_download_bytes = 0

    for round_idx in range(config.rounds):
        t_round_start = time.perf_counter()
        print(f"\n  Round {round_idx + 1}/{config.rounds}")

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

            if defenses["adversarial"] is not None:
                member_seqs = test_data.get(f"{client_id}_member", [])[:20]
                non_member_seqs = test_data.get(f"{client_id}_non_member", [])[:20]
                if member_seqs and non_member_seqs:
                    adv_loss = defenses["adversarial"].train_discriminator(
                        member_samples=member_seqs,
                        non_member_samples=non_member_seqs,
                        num_epochs=20,
                    )
                    print(f"    [{client_id}] Adversarial loss: {adv_loss:.4f}")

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

        aggregated_params = aggregate_with_defenses(
            client_updates,
            defenses,
            dp_type,
            adversarial_loss_weight=0.2,
        )

        model.load_state_dict(aggregated_params, strict=False)
        avg_loss = sum(u["loss"] for u in client_updates) / len(client_updates)

        # Communication: client updates -> server (upload), server broadcast -> clients (download)
        global_bytes = _state_dict_bytes(global_params)
        upload_round = sum(_state_dict_bytes(u["parameters"]) for u in client_updates)
        download_round = len(selected_clients) * global_bytes
        total_upload_bytes += upload_round
        total_download_bytes += download_round
        round_times_sec.append(time.perf_counter() - t_round_start)

        spath = server_dir / f"round_{round_idx + 1}.pt"
        torch.save({
            "round": round_idx + 1,
            "model_state_dict": aggregated_params,
            "avg_loss": avg_loss,
            "selected_clients": selected_clients,
            "defenses_enabled": {
                "dp": defenses["dp"] is not None,
                "layer": defenses["layer"] is not None,
                "adversarial": defenses["adversarial"] is not None,
            },
            "timestamp": datetime.now().isoformat(),
        }, spath)
        print(f"    Loss: {avg_loss:.4f}  [Saved] {spath.name}")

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
                avg_metrics = _avg_metrics(list(attack_results_mal.values()))
                avg_auroc = avg_metrics.get("auroc", np.mean([r["auroc"] for r in attack_results_mal.values()]))
                targets_str = ", ".join(sorted(attack_results_mal.keys()))
                print(f"    [Malicious Observer] Round {round_idx + 1}  (targets: {targets_str})")
                _print_avg_metrics(avg_metrics)
                all_attack_results.append({
                    "round": round_idx + 1,
                    "results": attack_results_mal,
                    "avg_auroc": avg_auroc,
                    "avg_metrics": avg_metrics,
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
                verbose=False,
            )
            attack_results[f"gradient_{client_id}"] = result

        grad_results = [
            v for k, v in attack_results.items()
            if k.startswith("gradient_") and isinstance(v, dict)
        ]
        if grad_results:
            grad_avg_metrics = _avg_metrics(grad_results)
            grad_clients = [k.replace("gradient_", "") for k in attack_results if k.startswith("gradient_")]
            print(f"    [Gradient Alignment] Round {round_idx + 1}  (clients: {', '.join(sorted(grad_clients))})")
            _print_avg_metrics(grad_avg_metrics)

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
            print(f"    [Global Model Difference] Round {round_idx + 1}  (test client: {test_client})")
            _print_avg_metrics({k: v for k, v in result.items() if isinstance(v, (int, float, np.floating))})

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

    epsilon, delta = float("inf"), 0.0
    if defenses["dp"]:
        epsilon, delta = defenses["dp"].get_privacy_spent()

    communication = {
        "total_upload_bytes": total_upload_bytes,
        "total_download_bytes": total_download_bytes,
        "total_upload_mb": round(total_upload_bytes / (1024 ** 2), 4),
        "total_download_mb": round(total_download_bytes / (1024 ** 2), 4),
        "rounds": config.rounds,
    }
    computation = {
        "total_wall_seconds": round(sum(round_times_sec), 2),
        "seconds_per_round_mean": round(float(np.mean(round_times_sec)), 2) if round_times_sec else 0.0,
    }

    return {
        "attack_results": all_attack_results,
        "all_results": all_results,
        "defenses": defenses,
        "epsilon": epsilon,
        "delta": delta,
        "config_name": config_name,
        "communication": communication,
        "computation": computation,
    }


def compare_all():
    """모든 Aim 3b 디펜스 조합에 대해 새 어택 방식 적용 후 비교."""
    print("\n" + "=" * 70)
    print("Compare: Malicious Observer + FL-Specific MIA vs Aim 3b Defenses")
    print("(Adversarial Training Against MIA 포함)")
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
        # ("dp", "local"),
        # ("dp", "central"),
        # ("layer", "local"),
        # ("adversarial", "local"),
        # ("all", "local"),
        # ("all", "central"),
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
                enable_adversarial=True,
            )

            avg_auroc = _collect_all_aurocs(out["attack_results"], out["all_results"])

            all_results[config_name] = {
                "defense_config": defense_config,
                "dp_type": dp_type,
                "avg_auroc": avg_auroc,
                "epsilon": out["epsilon"],
                "delta": out["delta"],
                "attack_results": out["attack_results"],
                "all_results": out["all_results"],
                "communication": out.get("communication"),
                "computation": out.get("computation"),
            }

            print(f"\n✓ {config_name.upper()} Complete: AUROC={avg_auroc:.4f}")
            # _print_attack_diagnostic(out["attack_results"], out["all_results"], defense_type) 

        except Exception as e:
            print(f"\n✗ {config_name.upper()} Failed: {e}")
            import traceback
            traceback.print_exc()
            all_results[config_name] = {"error": str(e)}

    print("\n" + "=" * 70)
    print("Comparison: Malicious Observer + FL-Specific MIA vs Aim 3b Defenses")
    print("=" * 70 + "\n")

    print(f"{'Configuration':<25} {'AUROC':<12} {'Privacy (ε)':<15} {'Status':<20}")
    print("-" * 72)

    for config_name, result in all_results.items():
        if "error" in result:
            print(f"{config_name.upper():<25} {'ERROR':<12} {'N/A':<15} {'❌ FAILED':<20}")
            continue

        auroc = result.get("avg_auroc", 0.0)
        eps = result.get("epsilon", float("inf"))
        privacy_str = f"{eps:.2f}" if eps < float("inf") else "N/A"

        if auroc > 0.7:
            status = "🔴 HIGH RISK"
        elif auroc > 0.6:
            status = "🟡 MEDIUM"
        else:
            status = "🟢 LOW RISK"

        print(f"{config_name.upper():<25} {auroc:<12.4f} {privacy_str:<15} {status:<20}")

    print("-" * 72)

    valid_results = {k: v for k, v in all_results.items() if "error" not in v}
    if valid_results:
        best_config = min(valid_results.items(), key=lambda x: x[1]["avg_auroc"])
        print(f"\n🏆 Best Configuration: {best_config[0].upper()}")
        print(f"   AUROC: {best_config[1]['avg_auroc']:.4f}")
        print(f"   Privacy: ε={best_config[1]['epsilon']:.2f}, δ={best_config[1]['delta']:.2e}")

    print("\n" + "=" * 70)
    print("Communication & Computation")
    print("=" * 70)
    print(f"{'Configuration':<25} {'Upload (MB)':<14} {'Download (MB)':<16} {'Total (s)':<12} {'Sec/Round':<12}")
    print("-" * 72)
    for config_name, result in all_results.items():
        if "error" in result:
            print(f"{config_name.upper():<25} {'N/A':<14} {'N/A':<16} {'N/A':<12} {'N/A':<12}")
            continue
        comm = result.get("communication") or {}
        comp = result.get("computation") or {}
        up = comm.get("total_upload_mb", 0)
        down = comm.get("total_download_mb", 0)
        total_sec = comp.get("total_wall_seconds", 0)
        sec_round = comp.get("seconds_per_round_mean", 0)
        print(f"{config_name.upper():<25} {up:<14.4f} {down:<16.4f} {total_sec:<12.2f} {sec_round:<12.2f}")
    print("-" * 72)

    output_dir = Path("./aim3b_comparison")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "compare_mal_client_aim3b_with_adversarial.json"

    json_out = {}
    for k, v in all_results.items():
        if "error" in v:
            json_out[k] = {"error": v["error"]}
        else:
            json_out[k] = {
                "avg_auroc": float(v.get("avg_auroc", 0.0)),
                "epsilon": float(v.get("epsilon", float("inf"))),
                "delta": float(v.get("delta", 0.0)),
                "defense_config": v.get("defense_config", "unknown"),
                "dp_type": v.get("dp_type", "unknown"),
                "communication": v.get("communication"),
                "computation": v.get("computation"),
            }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(json_out, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Results saved to: {output_file}")
    print(f"✅ Checkpoints saved under: {save_base}/")
    print("\n" + "=" * 70 + "\n")

    return all_results


if __name__ == "__main__":
    try:
        compare_all()
        print("✅ Done.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
