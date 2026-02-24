# Core Infrastructure

Essential infrastructure files used by all scripts.

## Files

- `federated_config_loader.py` - Configuration loader
- `federated_data_loader.py` - Data loading and splitting
- `federated_client.py` - Client-side training
- `lora_implementation.py` - LoRA adapter implementation

## Usage

These files are imported by all execution scripts. No direct execution needed.

```python
from core.federated_config_loader import load_config
from core.federated_data_loader import load_federated_data_from_config
from core.federated_client import FederatedClient
from core.lora_implementation import apply_lora_to_model
from core.preprocess import .
from core.run import .
from core.utils import .
```
