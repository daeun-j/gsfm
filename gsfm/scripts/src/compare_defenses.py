"""
Defense Comparison Script
==========================

모든 baseline defense를 순차적으로 실행하고 비교
"""

import numpy as np
import json
from pathlib import Path

from run_fl_with_defenses import run_fl_with_baseline_defenses


def compare_all_defenses():
    """
    모든 defense mechanism 비교
    """
    print("\n" + "="*70)
    print("Baseline Defense Comparison")
    print("="*70 + "\n")
    
    defenses = [
        "none",          # Baseline (no defense)
        "nbafl",         # Noise-based Aggregation
        "batch_clip",    # Batch Gradient Clipping
        "dp_fedavg",     # DP-FedAvg
        "krum",          # Krum
        "multi_krum",    # Multi-Krum
    ]
    
    all_results = {}
    
    for defense_type in defenses:
        print(f"\n{'='*70}")
        print(f"Running with Defense: {defense_type.upper()}")
        print(f"{'='*70}\n")
        
        try:
            print(f"  Starting {defense_type.upper()}...")
            model, attack_results, defense = run_fl_with_baseline_defenses(defense_type)
            
            # Extract AUROC
            aurocs = []
            for result in attack_results:
                if "avg_auroc" in result:
                    aurocs.append(result["avg_auroc"])
            
            avg_auroc = np.mean(aurocs) if aurocs else 0.0
            
        except Exception as e:
            print(f"\n✗ {defense_type.upper()} Failed!")
            print(f"  Error: {str(e)[:100]}...")  # First 100 chars
            
            # Save error for debugging
            all_results[defense_type] = {
                "avg_auroc": 0.0,
                "error": str(e),
            }
            
            # Continue with next defense instead of crashing
            import traceback
            print(f"  Traceback (first 5 lines):")
            tb_lines = traceback.format_exc().split('\n')[:5]
            for line in tb_lines:
                print(f"    {line}")
            if defense is not None and hasattr(defense, 'get_privacy_spent'):
                epsilon, delta = defense.get_privacy_spent()
            
            all_results[defense_type] = {
                "avg_auroc": avg_auroc,
                "all_aurocs": aurocs,
                "epsilon": epsilon,
                "delta": delta,
                "attack_results": attack_results,
            }
            
            print(f"\n✓ {defense_type.upper()} Complete:")
            print(f"  Average AUROC: {avg_auroc:.4f}")
            if epsilon < float('inf'):
                print(f"  Privacy: ε={epsilon:.2f}, δ={delta:.2e}")
            
        except Exception as e:
            print(f"\n✗ {defense_type.upper()} Failed: {e}")
            all_results[defense_type] = {
                "avg_auroc": 0.0,
                "error": str(e),
            }
    
    # ========================================
    # Comparison Table
    # ========================================
    
    print("\n" + "="*70)
    print("Defense Comparison Results")
    print("="*70 + "\n")
    
    print(f"{'Defense':<15} {'Avg AUROC':<15} {'Privacy (ε)':<15} {'Status':<20}")
    print("-" * 70)
    
    for defense_type in defenses:
        if defense_type not in all_results:
            continue
        
        result = all_results[defense_type]
        auroc = result.get("avg_auroc", 0.0)
        epsilon = result.get("epsilon", float('inf'))
        
        # Status
        if auroc > 0.7:
            status = "🔴 HIGH RISK"
        elif auroc > 0.6:
            status = "🟡 MEDIUM RISK"
        else:
            status = "🟢 LOW RISK"
        
        # Privacy budget string
        if epsilon < float('inf'):
            privacy_str = f"{epsilon:.2f}"
        else:
            privacy_str = "N/A"
        
        print(f"{defense_type.upper():<15} {auroc:<15.4f} {privacy_str:<15} {status:<20}")
    
    print("-" * 70)
    
    # ========================================
    # Best Defense
    # ========================================
    
    print("\n[Recommendation]")
    
    # AUROC 기준 best
    aurocs = {k: v.get("avg_auroc", 1.0) for k, v in all_results.items() if "error" not in v}
    if aurocs:
        best_defense = min(aurocs.keys(), key=lambda k: aurocs[k])
        best_auroc = aurocs[best_defense]
        
        print(f"  Best Defense (lowest AUROC): {best_defense.upper()}")
        print(f"    AUROC: {best_auroc:.4f}")
        
        # Privacy budget
        if best_defense in all_results:
            epsilon = all_results[best_defense].get("epsilon", float('inf'))
            delta = all_results[best_defense].get("delta", 0.0)
            if epsilon < float('inf'):
                print(f"    Privacy: ε={epsilon:.2f}, δ={delta:.2e}")
    
    # ========================================
    # Privacy-Utility Trade-off
    # ========================================
    
    print("\n[Privacy-Utility Trade-off]")
    
    baseline_auroc = all_results.get("none", {}).get("avg_auroc", 0.0)
    
    for defense_type in defenses:
        if defense_type == "none":
            continue
        
        if defense_type not in all_results or "error" in all_results[defense_type]:
            continue
        
        auroc = all_results[defense_type].get("avg_auroc", 0.0)
        privacy_gain = baseline_auroc - auroc
        
        if privacy_gain > 0:
            print(f"  {defense_type.upper()}: AUROC reduction = {privacy_gain:.4f} ({privacy_gain/baseline_auroc*100:.1f}%)")
        else:
            print(f"  {defense_type.upper()}: No privacy gain")
    
    # ========================================
    # Save Results
    # ========================================
    
    output_dir = Path("./defense_comparison_results")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "defense_comparison.json"
    
    # Convert to JSON-serializable
    json_results = {}
    for defense_type, result in all_results.items():
        json_results[defense_type] = {
            "avg_auroc": float(result.get("avg_auroc", 0.0)),
            "epsilon": float(result.get("epsilon", float('inf'))),
            "delta": float(result.get("delta", 0.0)),
            "all_aurocs": [float(x) for x in result.get("all_aurocs", [])],
        }
    
    with open(output_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_file}")
    
    print("\n" + "="*70 + "\n")
    
    return all_results


if __name__ == "__main__":
    try:
        results = compare_all_defenses()
        print("✅ Defense Comparison Complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
