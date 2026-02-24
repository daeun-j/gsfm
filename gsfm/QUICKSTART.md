# Quick Start Guide

Get up and running in 5 minutes!

## ⚡ Super Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Test
python tests/minimal_test.py

# 3. Run
python scripts/compare_defenses.py
```

Done! Results in `defense_comparison_results/defense_comparison.json`

## 📋 Step-by-Step

### Step 1: Download & Extract

```bash
# Extract archive
tar -xzf genomic_fl_framework.tar.gz
cd genomic_fl_framework
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Prepare Configuration

```bash
# Copy example config
cp examples/federated_config_example.json ./federated_config.json

# Edit if needed
nano federated_config.json  # or your favorite editor
```

### Step 4: Run Your First Experiment

```bash
# Option A: Quick test
python tests/quick_test_defense.py none

# Option B: Full comparison
python scripts/compare_defenses.py
```

## 🎯 What to Try Next

### Scenario 1: Test Different Defenses

```bash
# Single defense
python scripts/run_fl_with_defenses.py dp_fedavg

# All defenses
python scripts/compare_defenses.py
```

### Scenario 2: Multi-layer Defenses (Aim 3b)

```bash
# All Aim 3b configurations
python scripts/compare_aim3b_defenses.py

# Single configuration
python scripts/run_aim3b_defenses.py all local
```

### Scenario 3: Malicious Observer Attack

```bash
# Use malicious config
cp examples/federated_config_malicious.json ./federated_config.json

# Run attack
python scripts/run_fl_with_malicious_observer.py
```

### Scenario 4: Comprehensive Evaluation

```bash
# All attacks + all defenses
python scripts/run_comprehensive_evaluation.py
```

## 📊 Understanding Results

Results are saved as JSON files in various directories:

- `defense_comparison_results/` - Defense comparisons
- `aim3b_comparison/` - Aim 3b results
- `comprehensive_results/` - Full evaluations

Example result:
```json
{
  "dp_fedavg": {
    "avg_auroc": 0.5891,
    "epsilon": 2.0,
    "delta": 1e-05
  }
}
```

**Lower AUROC = Better Privacy**

## 🔧 Common Configurations

### High Privacy

```json
{
  "defense": {
    "enable_lora": true,
    "lora_rank": 4
  }
}
```

### Balanced

```json
{
  "defense": {
    "enable_lora": true,
    "lora_rank": 8
  }
}
```

### High Utility

```json
{
  "defense": {
    "enable_lora": true,
    "lora_rank": 16
  }
}
```

## ❓ Troubleshooting

### "Module not found"

```bash
# Make sure you're in the framework directory
cd genomic_fl_framework
python tests/minimal_test.py
```

### "CUDA out of memory"

```json
{
  "device": "cpu",
  "defense": {
    "batch_size": 1
  }
}
```

### "Config file not found"

```bash
cp examples/federated_config_example.json ./federated_config.json
```

## 📚 More Information

- **Full Docs**: See `docs/` folder
- **Examples**: See `examples/` folder
- **API Reference**: See individual `README.md` in each folder

## 🎓 Learning Path

1. **Start**: `python tests/minimal_test.py`
2. **Basic**: `python scripts/run_fl_with_defenses.py dp_fedavg`
3. **Compare**: `python scripts/compare_defenses.py`
4. **Advanced**: `python scripts/compare_aim3b_defenses.py`
5. **Expert**: `python scripts/run_comprehensive_evaluation.py`

## 💡 Tips

- Start with **small rounds** (5-10) for testing
- Use **CPU** for debugging, **GPU** for full runs
- Check **docs/** for detailed guides
- **Compare** different defenses to find best for your data

---

**Need Help?** Check `README.md` or `INSTALL.md`
