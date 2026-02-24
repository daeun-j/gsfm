# Genomic Federated Learning Framework

Complete framework for privacy-preserving federated learning on genomic data with comprehensive attack and defense evaluation.

## 📁 Directory Structure

```
genomic_fl_framework/
├── core/                   # Core infrastructure (필수)
│   ├── federated_config_loader.py
│   ├── federated_data_loader.py
│   ├── federated_client.py
│   └── lora_implementation.py
│
├── attacks/                # MIA attack implementations
│   ├── fl_specific_mia_attacks.py
│   └── centralized_mia_attacks.py
│
├── defenses/              # Defense mechanisms
│   ├── baseline_defenses.py (5 defenses)
│   └── aim3b_multi_layer_defenses.py
│
├── scripts/               # Execution scripts
│   ├── compare_defenses.py
│   ├── compare_aim3b_defenses.py
│   ├── run_comprehensive_evaluation.py
│   └── ... (9 total)
│
├── tests/                 # Test scripts
│   ├── minimal_test.py
│   └── quick_test_defense.py
│
├── docs/                  # Documentation
│   ├── FILE_STRUCTURE_GUIDE.md
│   ├── WORKFLOW_DIAGRAM.md
│   ├── BASELINE_DEFENSES_GUIDE.md
│   ├── AIM3B_GUIDE.md
│   └── ... (10 total)
│
├── examples/              # Example configurations
│   ├── federated_config_example.json
│   └── federated_config_malicious.json
│
└── README.md             # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install torch transformers scikit-learn numpy

# Or from requirements.txt
pip install -r requirements.txt
```

### 2. Basic Test

```bash
# Verify installation
python tests/minimal_test.py
```

### 3. Run Your First Experiment

```bash
# Compare all baseline defenses
python scripts/compare_defenses.py
```

## 🎯 Main Features

### 1. Baseline Defenses (5 types)
- **NbAFL**: Noise-based Aggregation
- **Batch-CLIP**: Batch Gradient Clipping
- **DP-FedAvg**: Differential Privacy
- **Krum**: Byzantine-robust aggregation
- **Multi-Krum**: Enhanced Krum

### 2. Aim 3b Multi-layer Defenses
- **Layer 1**: Differential Privacy (Local/Central)
- **Layer 2**: Layer-Aware Defense
- **Layer 3**: Adversarial Training

### 3. FL-specific MIA Attacks
- Gradient Alignment Attack
- Global Model Difference Attack
- Update Dynamics Analysis
- Malicious Observer Attack

### 4. Comprehensive Evaluation
- FL vs Centralized comparison
- Defense effectiveness analysis
- Privacy-utility trade-off

## 📖 Usage Examples

### Example 1: Compare All Defenses

```bash
python scripts/compare_defenses.py
```

**Output:** `defense_comparison_results/defense_comparison.json`

### Example 2: Aim 3b Multi-layer Defenses

```bash
# Run all configurations
python scripts/compare_aim3b_defenses.py

# Or run single configuration
python scripts/run_aim3b_defenses.py all local
```

**Output:** `aim3b_comparison/defense_comparison.json`

### Example 3: Malicious Observer Attack

```bash
# First, set is_member=false in config
# Use examples/federated_config_malicious.json

python scripts/run_fl_with_malicious_observer.py
```

### Example 4: Comprehensive Evaluation

```bash
# Evaluate all attack-defense combinations
python scripts/run_comprehensive_evaluation.py
```

**Output:** `comprehensive_results/attack_defense_comparison.json`

## 🔧 Configuration

### Basic Config (`federated_config.json`)

```json
{
  "sites": [
    {
      "site_id": "hospital_1",
      "is_member": true,
      "data_path": "./data/hospital_1"
    }
  ],
  "defense": {
    "enable_lora": true,
    "lora_rank": 8,
    "batch_size": 2,
    "learning_rate": 5e-5
  },
  "rounds": 10,
  "device": "cuda"
}
```

See `examples/` for more configurations.

## 📊 Expected Results

### Defense Comparison Output

```
Defense Comparison Results
----------------------------------------------------------------------
Defense         Avg AUROC       Privacy (ε)     Status              
----------------------------------------------------------------------
NONE            0.7234          N/A             🔴 HIGH RISK        
NBAFL           0.6194          2.00            🟡 MEDIUM           
DP_FEDAVG       0.5891          2.00            🟢 LOW RISK         
KRUM            0.6789          N/A             🟡 MEDIUM           
----------------------------------------------------------------------

Best Defense: DP-FedAvg (18.6% privacy improvement)
```

### Aim 3b Output

```
Configuration        AUROC        Privacy (ε)     Status              
----------------------------------------------------------------------
NONE_LOCAL           0.7234       N/A             🔴 HIGH RISK        
ALL_LOCAL            0.5891       2.00            🟢 LOW RISK         
----------------------------------------------------------------------

Privacy gain: 0.1343 (18.6% reduction)
```

## 📚 Documentation

Complete guides in `docs/`:

- **FILE_STRUCTURE_GUIDE.md** - Complete file structure and dependencies
- **WORKFLOW_DIAGRAM.md** - Visual workflows and execution flows
- **BASELINE_DEFENSES_GUIDE.md** - Detailed defense usage
- **AIM3B_GUIDE.md** - Multi-layer defense guide
- **COMPREHENSIVE_EVALUATION_GUIDE.md** - All-in-one evaluation
- **DATA_SPLIT_FINAL_SUMMARY.md** - Data splitting explanation
- **MALICIOUS_OBSERVER_GUIDE.md** - Malicious observer attack guide

## 🎓 Research Scenarios

### Scenario 1: Privacy Baseline
Compare FL privacy vs Centralized:
```bash
python scripts/run_fair_comparison.py
```

### Scenario 2: Defense Effectiveness
Find best defense for your dataset:
```bash
python scripts/compare_defenses.py
```

### Scenario 3: Advanced Multi-layer
Test cutting-edge defenses:
```bash
python scripts/compare_aim3b_defenses.py
```

### Scenario 4: Malicious Threat
Evaluate worst-case attacks:
```bash
python scripts/run_fl_with_malicious_observer.py
```

## 📋 Requirements

- Python 3.8+
- PyTorch 1.10+
- Transformers 4.20+
- scikit-learn 1.0+
- NumPy 1.20+

## 🐛 Troubleshooting

### Import Errors

```bash
# Verify core files
python tests/minimal_test.py
```

### Config Errors

```bash
# Use example config
cp examples/federated_config_example.json ./federated_config.json
```

### GPU Issues

```json
{
  "device": "cpu"  // Change in config
}
```

## 📄 Citation

If you use this framework in your research, please cite:

```bibtex
@software{genomic_fl_framework,
  title={Genomic Federated Learning Framework},
  author={[Your Name]},
  year={2024},
  url={https://github.com/...}
}
```

## 📜 License

Research use only. See LICENSE file for details.

## 🤝 Contributing

Contributions welcome! Please see CONTRIBUTING.md for guidelines.

## 📧 Contact

For questions or issues:
- GitHub Issues: [Link]
- Email: [Your Email]

## 🙏 Acknowledgments

Built for genomic privacy research. Implements techniques from:
- NIH R01 Proposal (Aim 3a, 3b)
- Federated Learning literature
- Privacy-preserving ML research

---

**Version:** 1.0.0  
**Last Updated:** February 2024
