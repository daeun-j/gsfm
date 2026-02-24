"""
Centralized MIA Attacks with LoRA
==================================

Fair comparison을 위한 LoRA 기반 centralized training + MIA attacks

FL과 동일한 조건:
- LoRA adapter (same rank, alpha)
- Same hyperparameters
- Same evaluation protocol
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
from datetime import datetime

# gfm/src를 path에 넣어 run.py와 동일하게 utils 사용 (SNP loss)
_script_dir = os.path.dirname(os.path.abspath(__file__))
_framework_root = os.path.normpath(os.path.join(_script_dir, ".."))
_gfm_src_candidates = [
    os.path.join(_framework_root, "gfm", "gfm", "src"),
    os.path.join(_framework_root, "gfm", "src"),
    os.path.join(os.path.dirname(_framework_root), "gfm", "gfm", "src"),
    os.path.join(os.path.dirname(_framework_root), "gfm", "src"),
]
for _p in _gfm_src_candidates:
    if os.path.isdir(_p) and os.path.isfile(os.path.join(_p, "utils.py")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
        break

from core.federated_config_loader import load_config
from core.federated_data_loader import load_federated_data_from_config
from core.preprocess import load_gfm_to_device
from core.utils import fix_seed
from core.lora_implementation import apply_lora_to_model

# SNP loss: run.py와 동일하게 gfm src/utils 사용
try:
    from utils import compute_snp_loss_and_perplexity
except ImportError:
    compute_snp_loss_and_perplexity = None
    print("[Warning] SNP loss skipped: utils.compute_snp_loss_and_perplexity not found (add gfm/gfm/src to path).")


def _get_snp_loss_sample(seq, model, tokenizer, device, step=30, max_pos=3000):
    """run.py 방식: SNP 위치에서만 loss. 위치 없으면 균등 간격 proxy 사용."""
    if compute_snp_loss_and_perplexity is None or not seq or not isinstance(seq, str):
        return None, None
    try:
        # proxy SNP positions (run.py는 diff_indices / snp_pos 사용)
        n = min(len(seq), max_pos)
        snp_positions = list(range(0, n, step))
        if not snp_positions:
            return None, None
        was_training = model.training
        model.eval()
        snp_loss, snp_ppl = compute_snp_loss_and_perplexity(seq, snp_positions, model, tokenizer, device)
        if was_training:
            model.train()
        return float(snp_loss), float(snp_ppl)
    except Exception as e:
        if not model.training:
            model.train()
        return None, None

# Import centralized MIA attacks
from attacks.centralized_mia_attacks import (
    GradientAnalysisAttack,
    ModelUpdateAnalysisAttack,
    TrainingDynamicsAnalyzer,
)


def _print_attack_metrics(metrics, prefix="  "):
    """어택 결과의 모든 숫자 메트릭 출력 (FL run_fl_aim3b와 동일 스타일)."""
    for k in sorted(metrics.keys()):
        v = metrics[k]
        if isinstance(v, (int, np.integer)):
            print(f"{prefix}{k}: {v}")
        elif isinstance(v, (float, np.floating)):
            print(f"{prefix}{k}: {v:.4f}")


class CentralizedTrainerWithLoRA:
    """
    LoRA 기반 Centralized Trainer
    
    FL과 fair comparison을 위해 동일한 LoRA 설정 사용
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: str = "cuda",
        lora_config: Optional[Dict] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.lora_config = lora_config or {}
        
        # MIA attacks
        self.gradient_attack = None
        self.update_attack = None
        self.dynamics_analyzer = None
        
        # Training history
        self.training_history = []
        self.attack_results = []
    
    def setup_lora(self):
        """
        Apply LoRA to model
        
        FL과 동일한 설정 사용
        """
        if self.lora_config.get("enable_lora", True):
            rank = self.lora_config.get("lora_rank", 8)
            alpha = self.lora_config.get("lora_alpha", 16)
            
            print(f"\n[LoRA Configuration]")
            print(f"  Rank: {rank}")
            print(f"  Alpha: {alpha}")
            print(f"  → Same as FL for fair comparison")
            
            self.model = apply_lora_to_model(
                self.model,
                rank=rank,
                alpha=alpha,
            )
            
            # Count parameters
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.model.parameters())
            
            print(f"  Trainable params: {trainable:,} / {total:,}")
            print(f"  Percentage: {100*trainable/total:.2f}%")
            print(f"  ✓ LoRA applied successfully\n")
        else:
            print("\n⚠️  LoRA disabled - full fine-tuning")
            print("   Not comparable with LoRA-based FL!\n")
    
    def setup_mia_attacks(self):
        """Initialize MIA attacks"""
        print("[MIA Attacks Setup]")
        
        # Attack 1: Gradient Analysis
        self.gradient_attack = GradientAnalysisAttack(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
        )
        print("  ✓ Gradient Analysis Attack")
        
        # Attack 2: Model Update Analysis
        self.update_attack = ModelUpdateAnalysisAttack(
            device=self.device,
        )
        print("  ✓ Model Update Analysis Attack")
        
        # Attack 3: Training Dynamics
        self.dynamics_analyzer = TrainingDynamicsAnalyzer()
        print("  ✓ Training Dynamics Analyzer\n")
    
    def train(
        self,
        train_data: List[str],
        member_test: List[str],
        non_member_test: List[str],
        num_epochs: int = 10,
        batch_size: int = 2,
        lr: float = 1e-4,
        eval_frequency: int = 2,
    ):
        """
        Centralized training with MIA evaluation
        
        Parameters
        ----------
        train_data : List[str]
            All training data (combined from all sites)
        member_test : List[str]
            Member test sequences
        non_member_test : List[str]
            Non-member test sequences
        num_epochs : int
            Number of training epochs
        batch_size : int
            Batch size
        lr : float
            Learning rate
        eval_frequency : int
            MIA evaluation frequency (every N epochs)
        """
        from torch.utils.data import Dataset, DataLoader
        
        print(f"[Centralized Training]")
        print(f"  Training data: {len(train_data)} sequences")
        print(f"  Member test: {len(member_test)} sequences")
        print(f"  Non-member test: {len(non_member_test)} sequences")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {lr}")
        print(f"  MIA eval frequency: every {eval_frequency} epochs\n")
        
        # Dataset
        class SimpleDataset(Dataset):
            def __init__(self, sequences, tokenizer, device):
                self.sequences = sequences
                self.tokenizer = tokenizer
                self.device = device
            
            def __len__(self):
                return len(self.sequences)
            
            def __getitem__(self, idx):
                seq = self.sequences[idx]
                enc = self.tokenizer(
                    seq,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=2048,
                )
                return {k: v.squeeze(0) for k, v in enc.items()}
        
        dataset = SimpleDataset(train_data, self.tokenizer, self.device)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        
        # Optimizer (only LoRA parameters)
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr,
        )
        
        # Training loop
        print("="*70)
        print("Training Start")
        print("="*70 + "\n")
        
        for epoch in range(num_epochs):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print('='*70)
            
            # Record checkpoint for Update Analysis
            model_state = {
                name: param.cpu().clone()
                for name, param in self.model.named_parameters()
                if param.requires_grad  # Only LoRA params
            }
            self.update_attack.record_checkpoint(epoch, model_state)
            
            # Training
            self.model.train()
            epoch_loss = 0.0
            epoch_gradients = {}
            num_batches = 0
            
            for batch_idx, batch in enumerate(dataloader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Remove attention_mask for HyenaDNA
                if "hyena" in self.model.__class__.__name__.lower():
                    batch.pop("attention_mask", None)
                
                # Forward
                outputs = self.model(**batch, labels=batch["input_ids"])
                loss = outputs.loss
                
                # Backward
                optimizer.zero_grad()
                loss.backward()
                
                # Record gradients (first batch only)
                if batch_idx == 0:
                    for name, param in self.model.named_parameters():
                        if param.requires_grad and param.grad is not None:
                            epoch_gradients[name] = param.grad.detach().cpu().clone()
                
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                
                if (batch_idx + 1) % 10 == 0:
                    line = f"  Batch {batch_idx + 1}/{len(dataloader)}: Loss = {loss.item():.4f}"
                    snp_loss, snp_ppl = _get_snp_loss_sample(
                        train_data[0], self.model, self.tokenizer, self.device
                    )
                    if snp_loss is not None:
                        line += f"  SNP loss = {snp_loss:.4f}"
                        if snp_ppl is not None:
                            line += f"  SNP ppl = {snp_ppl:.4f}"
                    print(line)
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            line = f"\nEpoch {epoch + 1} Average Loss: {avg_loss:.4f}"
            snp_loss, snp_ppl = _get_snp_loss_sample(
                train_data[0], self.model, self.tokenizer, self.device
            )
            if snp_loss is not None:
                line += f"  SNP loss = {snp_loss:.4f}"
                if snp_ppl is not None:
                    line += f"  SNP ppl = {snp_ppl:.4f}"
            print(line)
            
            # Record training history
            self.training_history.append({
                "epoch": epoch + 1,
                "loss": avg_loss,
            })
            
            # Record gradients for Dynamics Analysis
            if epoch_gradients:
                self.dynamics_analyzer.record_gradients(epoch, epoch_gradients)
            
            # ========================================
            # MIA Evaluation
            # ========================================
            
            if (epoch + 1) % eval_frequency == 0:
                print(f"\n{'='*70}")
                print(f"MIA Evaluation - Epoch {epoch + 1}")
                print('='*70)
                
                eval_results = self._evaluate_mia(
                    epoch=epoch,
                    member_test=member_test,
                    non_member_test=non_member_test,
                )
                
                self.attack_results.append({
                    "epoch": epoch + 1,
                    "results": eval_results,
                })
    
    def _evaluate_mia(
        self,
        epoch: int,
        member_test: List[str],
        non_member_test: List[str],
    ) -> Dict:
        """
        Run all MIA attacks
        """
        results = {}
        
        # ========================================
        # Attack 1: Gradient Analysis
        # ========================================
        
        print("\n[Attack 1] Gradient Analysis")
        print("-" * 70)
        
        gradient_result = self.gradient_attack.evaluate_membership(
            member_samples=member_test[:100],
            non_member_samples=non_member_test[:100],
            data_type="sequence",
        )
        
        results["gradient_analysis"] = gradient_result
        _print_attack_metrics(gradient_result)
        
        # Risk assessment
        auroc = gradient_result['auroc']
        if auroc > 0.7:
            risk = "🔴 HIGH"
        elif auroc > 0.6:
            risk = "🟡 MEDIUM"
        else:
            risk = "🟢 LOW"
        print(f"  Privacy Risk: {risk}")
        
        # ========================================
        # Attack 2: Model Update Analysis (if enough epochs)
        # ========================================
        
        if epoch >= 1:
            print("\n[Attack 2] Model Update Analysis")
            print("-" * 70)
            
            # Use last few epochs
            target_epochs = list(range(max(0, epoch - 3), epoch + 1))
            
            update_result = self.update_attack.evaluate_membership_across_epochs(
                member_samples=member_test[:100],
                non_member_samples=non_member_test[:100],
                model=self.model,
                tokenizer=self.tokenizer,
                target_epochs=target_epochs,
                data_type="sequence",
            )
            
            results["update_analysis"] = update_result
            _print_attack_metrics(update_result)
            
            # Risk
            auroc = update_result['auroc']
            if auroc > 0.7:
                risk = "🔴 HIGH"
            elif auroc > 0.6:
                risk = "🟡 MEDIUM"
            else:
                risk = "🟢 LOW"
            print(f"  Privacy Risk: {risk}")
        
        # ========================================
        # Attack 3: Training Dynamics
        # ========================================
        
        if epoch >= 2:
            print("\n[Attack 3] Training Dynamics")
            print("-" * 70)
            
            # Get latest gradient
            if len(self.dynamics_analyzer.gradient_history) > 0:
                _, latest_grad = self.dynamics_analyzer.gradient_history[-1]
                
                sparsity = self.dynamics_analyzer.compute_gradient_sparsity(latest_grad)
                consistency = self.dynamics_analyzer.compute_temporal_consistency(window=min(5, epoch))
                
                results["dynamics"] = {
                    "sparsity": sparsity,
                    "temporal_consistency": consistency,
                }
                
                print(f"  Gradient Sparsity: {sparsity:.4f}")
                print(f"  Temporal Consistency: {consistency:.4f}")
                
                # Risk interpretation
                if sparsity > 0.7:
                    print(f"  Sparsity Risk: 🔴 HIGH (very sparse)")
                elif sparsity > 0.5:
                    print(f"  Sparsity Risk: 🟡 MEDIUM")
                else:
                    print(f"  Sparsity Risk: 🟢 LOW")
                
                if consistency > 0.8:
                    print(f"  Consistency Risk: 🔴 HIGH (very stable)")
                elif consistency > 0.6:
                    print(f"  Consistency Risk: 🟡 MEDIUM")
                else:
                    print(f"  Consistency Risk: 🟢 LOW")
        
        return results
    
    def generate_final_report(self) -> Dict:
        """
        Generate comprehensive final report
        """
        print("\n" + "="*70)
        print("Final Privacy Report")
        print("="*70)
        
        # Training summary
        print(f"\nTraining Summary:")
        print(f"  Total Epochs: {len(self.training_history)}")
        if self.training_history:
            final_loss = self.training_history[-1]["loss"]
            print(f"  Final Loss: {final_loss:.4f}")
        
        # Dynamics summary
        dynamics_report = self.dynamics_analyzer.generate_report()
        print(f"\nTraining Dynamics:")
        print(f"  Total Epochs Recorded: {dynamics_report['total_epochs']}")
        print(f"  Average Gradient Sparsity: {dynamics_report['sparsity']['mean']:.4f}")
        print(f"  Temporal Consistency: {dynamics_report['temporal_consistency']:.4f}")
        
        # MIA summary
        if self.attack_results:
            print(f"\nMIA Attack Summary:")
            print("-" * 70)
            print(f"{'Epoch':<10} {'Gradient':<15} {'Update':<15} {'Status':<20}")
            print("-" * 70)
            
            all_aurocs = []
            
            for result in self.attack_results:
                epoch = result["epoch"]
                results_dict = result["results"]
                
                grad_auroc = results_dict.get("gradient_analysis", {}).get("auroc", 0.0)
                update_auroc = results_dict.get("update_analysis", {}).get("auroc", 0.0)
                
                # Average AUROC
                aurocs = [grad_auroc]
                if update_auroc > 0:
                    aurocs.append(update_auroc)
                avg_auroc = np.mean(aurocs)
                all_aurocs.append(avg_auroc)
                
                if avg_auroc > 0.7:
                    status = "🔴 HIGH RISK"
                elif avg_auroc > 0.6:
                    status = "🟡 MEDIUM RISK"
                else:
                    status = "🟢 LOW RISK"
                
                update_str = f"{update_auroc:.4f}" if update_auroc > 0 else "N/A"
                print(f"{epoch:<10} {grad_auroc:<15.4f} {update_str:<15} {status:<20}")
            
            print("-" * 70)
            
            if all_aurocs:
                overall_auroc = np.mean(all_aurocs)
                print(f"\nOverall Average AUROC: {overall_auroc:.4f}")
                
                if overall_auroc > 0.6:
                    print("\n⚠️  WARNING: Privacy risk detected!")
                    print("   Recommendations:")
                    print("   - Consider using Differential Privacy")
                    print("   - Increase LoRA rank (more capacity)")
                    print("   - Use gradient clipping")
        
        print("\n" + "="*70 + "\n")
        
        # Return summary
        return {
            "training_history": self.training_history,
            "attack_results": self.attack_results,
            "dynamics_report": dynamics_report,
            "overall_auroc": np.mean(all_aurocs) if all_aurocs else 0.0,
        }


def run_centralized_with_lora():
    """
    Main function: Centralized training with LoRA + MIA
    """
    print("\n" + "="*70)
    print("Centralized Training with LoRA + MIA Attacks")
    print("="*70 + "\n")
    
    # ========================================
    # Step 1: Load Config
    # ========================================
    
    config_path = "examples/federated_config.json"
    print("[1/4] Loading configuration...")
    config = load_config(config_path)
    
    print(f"  Sites: {len(config.sites)}")
    print(f"  → Centralized: Combining all site data")
    print(f"  Rounds/Epochs: {config.rounds}")
    print(f"  Batch size: {config.defense.batch_size}")
    print(f"  Learning rate: {config.defense.learning_rate}\n")
    
    fix_seed(config.seed)
    
    # ========================================
    # Step 2: Load Model
    # ========================================
    
    print("[2/4] Loading model...")
    model, tokenizer = load_gfm_to_device(config.base_model, config.device)
    
    # ========================================
    # Step 3: Load and Combine Data
    # ========================================
    
    print("\n[3/4] Loading data...")
    client_data, test_data = load_federated_data_from_config(config)
    
    # Combine all training data
    all_train_data = []
    for client_id, sequences in client_data.items():
        all_train_data.extend(sequences)
        print(f"  {client_id}: {len(sequences)} sequences")
    
    print(f"\nCentralized training data: {len(all_train_data)} sequences")
    
    # Member/Non-member test (첫 번째 사이트 기준)
    first_client = list(client_data.keys())[0]
    member_test = test_data.get(f"{first_client}_member", [])
    non_member_test = test_data.get(f"{first_client}_non_member", [])
    
    print(f"Test data ({first_client}):")
    print(f"  Member: {len(member_test)} sequences")
    print(f"  Non-member: {len(non_member_test)} sequences")
    
    # ========================================
    # Step 4: Initialize Trainer with LoRA
    # ========================================
    
    print("\n[4/4] Initializing Centralized Trainer with LoRA...")
    
    lora_config = {
        "enable_lora": config.defense.enable_lora,
        "lora_rank": config.defense.lora_rank,
        "lora_alpha": config.defense.lora_alpha,
    }
    
    trainer = CentralizedTrainerWithLoRA(
        model=model,
        tokenizer=tokenizer,
        device=config.device,
        lora_config=lora_config,
    )
    
    # Setup LoRA
    trainer.setup_lora()
    
    # Setup MIA attacks
    trainer.setup_mia_attacks()
    
    # ========================================
    # Step 5: Train
    # ========================================
    
    print("="*70)
    print("Starting Training")
    print("="*70 + "\n")
    
    trainer.train(
        train_data=all_train_data,
        member_test=member_test,
        non_member_test=non_member_test,
        num_epochs=config.rounds,
        batch_size=config.defense.batch_size,
        lr=config.defense.learning_rate,
        eval_frequency=2,
    )
    
    # ========================================
    # Step 6: Generate Report
    # ========================================
    
    report = trainer.generate_final_report()
    
    # Save results
    output_dir = Path("./centralized_results")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "centralized_lora_mia_results.json"
    
    # Convert to JSON-serializable
    json_report = {
        "config": {
            "model": config.base_model,
            "lora_rank": config.defense.lora_rank,
            "lora_alpha": config.defense.lora_alpha,
            "epochs": config.rounds,
            "batch_size": config.defense.batch_size,
            "learning_rate": config.defense.learning_rate,
        },
        "overall_auroc": float(report["overall_auroc"]),
        "attack_results": [
            {
                "epoch": r["epoch"],
                "gradient_auroc": float(r["results"].get("gradient_analysis", {}).get("auroc", 0.0)),
                "update_auroc": float(r["results"].get("update_analysis", {}).get("auroc", 0.0)),
            }
            for r in report["attack_results"]
        ],
    }
    
    with open(output_file, 'w') as f:
        json.dump(json_report, f, indent=2)
    
    print(f"✓ Results saved to: {output_file}\n")
    
    # ========================================
    # Step 7: Save Model
    # ========================================
    
    save_dir = Path("./centralized_mia_checkpoints")
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / "centralized_lora_mia_final.pt"
    
    final_loss = report["training_history"][-1]["loss"] if report["training_history"] else 0.0
    checkpoint = {
        "model_state_dict": trainer.model.state_dict(),
        "epoch": config.rounds,
        "loss": final_loss,
        "config": {
            "base_model": getattr(config, "base_model", None),
            "rounds": getattr(config, "rounds", None),
            "seed": getattr(config, "seed", None),
            "lora_enabled": getattr(config.defense, "enable_lora", False),
            "lora_rank": getattr(config.defense, "lora_rank", None),
            "lora_alpha": getattr(config.defense, "lora_alpha", None),
        },
        "timestamp": datetime.now().isoformat(),
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"[Save] Model saved: {checkpoint_path}")
    print(f"  Epochs: {config.rounds}, Final loss: {final_loss:.4f}\n")
    
    return trainer.model, report


if __name__ == "__main__":
    try:
        model, report = run_centralized_with_lora()
        print("✅ Complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
