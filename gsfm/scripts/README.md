# Execution Scripts

Main scripts for running experiments.

## Quick Commands

### Defense Comparison
```bash
python scripts/compare_defenses.py
```

### Aim 3b Multi-layer Defenses
```bash
python scripts/compare_aim3b_defenses.py
```

### Malicious Observer
```bash
python scripts/run_fl_with_malicious_observer.py
```

### Comprehensive Evaluation
```bash
python scripts/run_comprehensive_evaluation.py
```

## All Scripts

- `run_fl_with_defenses.py` - FL with single defense
- `compare_defenses.py` - Compare all baseline defenses
- `run_fl_with_malicious_observer.py` - Malicious observer attack
- `run_centralized_with_mia.py` - Centralized training + MIA
- `run_centralized_lora_mia.py` - Centralized + LoRA + MIA
- `run_aim3b_defenses.py` - Aim 3b single config
- `compare_aim3b_defenses.py` - Compare all Aim 3b configs
- `run_comprehensive_evaluation.py` - All attacks + defenses
- `run_fair_comparison.py` - FL vs Centralized comparison
