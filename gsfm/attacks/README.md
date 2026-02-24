# MIA Attacks

Membership Inference Attack implementations.

## Files

- `fl_specific_mia_attacks.py` - FL-specific attacks
  - GradientAlignmentAttackFL
  - GlobalModelDifferenceAttackFL
  - UpdateDynamicsAnalyzer

- `centralized_mia_attacks.py` - Centralized attacks
  - GradientAnalysisAttack
  - ModelUpdateAnalysisAttack
  - TrainingDynamicsAnalyzer

## Usage

```python
from attacks.fl_specific_mia_attacks import GradientAlignmentAttackFL

attack = GradientAlignmentAttackFL(model, tokenizer, device)
result = attack.evaluate_membership(member_samples, non_member_samples, client_update)
```
