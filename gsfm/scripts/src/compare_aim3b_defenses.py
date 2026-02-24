"""
Aim 3b Defense Comparison
==========================

Compare all defense layer combinations
"""

import numpy as np
import json
from pathlib import Path

from run_aim3b_defenses import run_aim3b_with_attacks


def compare_all_aim3b_configurations():
    """
    Compare all Aim 3b defense configurations
    """
    print("\n" + "="*70)
    print("Aim 3b: Multi-Layer Defense Comparison")
    print("="*70 + "\n")
    
    configurations = [
        ("none", "local"),      # No defense
        ("dp", "local"),        # Local DP only
        ("dp", "central"),      # Central DP only
        ("layer", "local"),     # Layer-aware only
        ("all", "local"),       # All defenses (LDP)
        ("all", "central"),     # All defenses (CDP)
    ]
    
    all_results = {}
    
    for defense_config, dp_type in configurations:
        config_name = f"{defense_config}_{dp_type}"
        
        print(f"\n{'='*70}")
        print(f"Configuration: {config_name.upper()}")
        print(f"{'='*70}\n")
        
        try:
            model, attack_results, defenses = run_aim3b_with_attacks(
                defense_config=defense_config,
                dp_type=dp_type,
            )
            
            # Extract results
            if attack_results:
                aurocs = [r["avg_auroc"] for r in attack_results]
                avg_auroc = np.mean(aurocs)
            else:
                avg_auroc = 0.0
            
            # Privacy budget
            epsilon, delta = float('inf'), 0.0
            if defenses["dp"]:
                epsilon, delta = defenses["dp"].get_privacy_spent()
            
            all_results[config_name] = {
                "defense_config": defense_config,
                "dp_type": dp_type,
                "avg_auroc": avg_auroc,
                "epsilon": epsilon,
                "delta": delta,
                "attack_results": attack_results,
            }
            
            print(f"\n✓ {config_name.upper()} Complete:")
            print(f"  AUROC: {avg_auroc:.4f}")
            if epsilon < float('inf'):
                print(f"  Privacy: ε={epsilon:.2f}, δ={delta:.2e}")
            
        except Exception as e:
            print(f"\n✗ {config_name.upper()} Failed: {e}")
            all_results[config_name] = {
                "error": str(e),
            }
    
    # ========================================
    # Comparison Table
    # ========================================
    
    print("\n" + "="*70)
    print("Aim 3b Defense Comparison Results")
    print("="*70 + "\n")
    
    print(f"{'Configuration':<20} {'AUROC':<12} {'Privacy (ε)':<15} {'Status':<20}")
    print("-" * 70)
    
    for config_name, result in all_results.items():
        if "error" in result:
            print(f"{config_name.upper():<20} {'ERROR':<12} {'N/A':<15} {'FAILED':<20}")
            continue
        
        auroc = result.get("avg_auroc", 0.0)
        epsilon = result.get("epsilon", float('inf'))
        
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
        
        print(f"{config_name.upper():<20} {auroc:<12.4f} {privacy_str:<15} {status:<20}")
    
    print("-" * 70)
    
    # ========================================
    # Analysis
    # ========================================
    
    print("\n[Defense Layer Analysis]")
    
    # Compare baseline vs defenses
    baseline_auroc = all_results.get("none_local", {}).get("avg_auroc", 0.0)
    
    print(f"\nBaseline (No Defense): {baseline_auroc:.4f}")
    print("\nDefense Effectiveness:")
    
    for config_name, result in all_results.items():
        if config_name == "none_local" or "error" in result:
            continue
        
        auroc = result.get("avg_auroc", 0.0)
        improvement = baseline_auroc - auroc
        
        if improvement > 0:
            pct = (improvement / baseline_auroc) * 100
            print(f"  {config_name.upper()}: -{improvement:.4f} ({pct:.1f}% reduction)")
        else:
            print(f"  {config_name.upper()}: No improvement")
    
    # Compare DP types
    print("\n[DP Type Comparison]")
    
    ldp_auroc = all_results.get("dp_local", {}).get("avg_auroc", 0.0)
    cdp_auroc = all_results.get("dp_central", {}).get("avg_auroc", 0.0)
    
    if ldp_auroc > 0 and cdp_auroc > 0:
        print(f"  Local DP:   {ldp_auroc:.4f}")
        print(f"  Central DP: {cdp_auroc:.4f}")
        if ldp_auroc < cdp_auroc:
            print(f"  → Local DP is more effective ({cdp_auroc - ldp_auroc:.4f} lower AUROC)")
        else:
            print(f"  → Central DP is more effective ({ldp_auroc - cdp_auroc:.4f} lower AUROC)")
    
    # Best configuration
    print("\n[Best Configuration]")
    
    valid_results = {
        k: v for k, v in all_results.items()
        if "error" not in v and v.get("avg_auroc", 1.0) > 0
    }
    
    if valid_results:
        best_config = min(valid_results.keys(), key=lambda k: valid_results[k]["avg_auroc"])
        best_auroc = valid_results[best_config]["avg_auroc"]
        best_epsilon = valid_results[best_config].get("epsilon", float('inf'))
        
        print(f"  Best: {best_config.upper()}")
        print(f"    AUROC: {best_auroc:.4f}")
        if best_epsilon < float('inf'):
            print(f"    Privacy: ε={best_epsilon:.2f}")
        print(f"    Reduction from baseline: {baseline_auroc - best_auroc:.4f} "
              f"({(baseline_auroc - best_auroc)/baseline_auroc*100:.1f}%)")
    
    # ========================================
    # Save Results
    # ========================================
    
    output_dir = Path("./aim3b_comparison")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "defense_comparison.json"
    
    # Convert to JSON-serializable
    json_results = {}
    for config_name, result in all_results.items():
        if "error" in result:
            json_results[config_name] = {"error": result["error"]}
        else:
            json_results[config_name] = {
                "avg_auroc": float(result.get("avg_auroc", 0.0)),
                "epsilon": float(result.get("epsilon", float('inf'))),
                "delta": float(result.get("delta", 0.0)),
            }
    
    with open(output_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_file}")
    
    print("\n" + "="*70 + "\n")
    
    return all_results


if __name__ == "__main__":
    try:
        results = compare_all_aim3b_configurations()
        print("✅ Aim 3b Comparison Complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
