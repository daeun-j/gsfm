# Installation Guide

## Quick Install

### 1. Download Framework

```bash
# Download and extract
# (or git clone if using git)
cd genomic_fl_framework
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install in development mode:

```bash
pip install -e .
```

### 3. Verify Installation

```bash
python tests/minimal_test.py
```

Expected output:
```
Testing imports...
  ✓ federated_config_loader
  ✓ federated_data_loader
  ✓ baseline_defenses
  ✓ fl_specific_mia_attacks

✅ All imports successful!
```

## Detailed Installation

### Option 1: Using pip

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install
pip install -r requirements.txt
```

### Option 2: Using conda

```bash
# Create conda environment
conda create -n genomic_fl python=3.9
conda activate genomic_fl

# Install PyTorch (CUDA 11.8)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install transformers scikit-learn numpy pandas matplotlib
```

### Option 3: Development Install

```bash
# For development
pip install -e .
pip install pytest black flake8  # Development tools
```

## Verify GPU Support

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
```

## Troubleshooting

### Import Errors

```bash
# Make sure you're in the framework directory
cd genomic_fl_framework
python tests/minimal_test.py
```

### CUDA Issues

```bash
# CPU-only installation
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Dependencies

```bash
# Update pip
pip install --upgrade pip

# Force reinstall
pip install -r requirements.txt --force-reinstall
```

## Next Steps

After installation:

1. **Prepare Config**: Copy example config
   ```bash
   cp examples/federated_config_example.json ./federated_config.json
   ```

2. **Prepare Data**: Organize your genomic data
   ```bash
   mkdir -p data/hospital_1 data/hospital_2
   # Add your .fasta or .txt files
   ```

3. **Run Test**: Quick defense test
   ```bash
   python tests/quick_test_defense.py none
   ```

4. **Run Experiment**: Full comparison
   ```bash
   python scripts/compare_defenses.py
   ```

## System Requirements

- **Python**: 3.8 or higher
- **RAM**: 8GB minimum, 16GB+ recommended
- **GPU**: NVIDIA GPU with 8GB+ VRAM (optional but recommended)
- **Storage**: 10GB for framework + models + results

## Optional Dependencies

### For WandB Logging

```bash
pip install wandb
wandb login
```

### For Visualization

```bash
pip install matplotlib seaborn plotly
```

### For Jupyter Notebooks

```bash
pip install jupyter ipykernel
python -m ipykernel install --user --name=genomic_fl
```

## Uninstall

```bash
pip uninstall genomic-fl-framework
# or if using -e install
pip uninstall -e .
```
