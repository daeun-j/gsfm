# Defense Mechanisms

Privacy-preserving defense implementations.

## Files

- `baseline_defenses.py` - 5 baseline defenses
  - NbAFL (Noise-based Aggregation)
  - Batch-CLIP (Gradient Clipping)
  - DP-FedAvg (Differential Privacy)
  - Krum (Byzantine-robust)
  - Multi-Krum (Byzantine-robust)

- `aim3b_multi_layer_defenses.py` - Multi-layer defense framework
  - Layer 1: Differential Privacy (Local/Central)
  - Layer 2: Layer-Aware Defense
  - Layer 3: Adversarial Training

## Usage

```python
from defenses.baseline_defenses import DPFedAvgDefense

defense = DPFedAvgDefense(noise_scale=0.5, clip_norm=1.0)
noisy_update = defense.add_noise_to_updates(update)
```
