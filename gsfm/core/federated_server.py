"""Federated Learning Server for Genomic Foundation Models

This module implements a centralized federated learning server that:
- Aggregates model updates from multiple clients (hospitals/institutions)
- Performs FedAvg or FedProx aggregation
- Manages global model state
- Supports LoRA/PEFT-based parameter-efficient federated learning
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from pathlib import Path

import torch
import numpy as np


@dataclass
class FederatedConfig:
    """Configuration for federated learning."""
    # Communication rounds
    num_rounds: int = 10
    
    # Client selection
    clients_per_round: int = 3
    min_clients: int = 2
    
    # Aggregation method: "fedavg" or "fedprox"
    aggregation: str = "fedavg"
    
    # FedProx regularization parameter (mu)
    fedprox_mu: float = 0.01
    
    # Differential Privacy
    use_dp: bool = False
    dp_noise_multiplier: float = 1.0
    dp_clip_norm: float = 1.0
    
    # Model checkpointing
    save_every: int = 5
    checkpoint_dir: str = "./federated_checkpoints"


class FederatedServer:
    """Federated Learning Server that coordinates training across clients."""
    
    def __init__(
        self,
        global_model: torch.nn.Module,
        config: FederatedConfig = FederatedConfig(),
    ):
        """Initialize federated server.
        
        Parameters
        ----------
        global_model : torch.nn.Module
            Initial global model (can be PEFT/LoRA wrapped)
        config : FederatedConfig
            Federated learning configuration
        """
        self.global_model = global_model
        self.config = config
        self.current_round = 0
        
        # Store training history
        self.history = {
            "rounds": [],
            "train_losses": [],
            "client_losses": [],
        }
        
        # Create checkpoint directory
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    def get_global_parameters(self) -> Dict[str, torch.Tensor]:
        """Extract trainable parameters from global model.
        
        Returns only parameters with requires_grad=True (e.g., LoRA adapters).
        """
        return {
            name: param.detach().cpu().clone()
            for name, param in self.global_model.named_parameters()
            if param.requires_grad
        }
    
    def set_global_parameters(self, parameters: Dict[str, torch.Tensor]) -> None:
        """Update global model with aggregated parameters."""
        state_dict = self.global_model.state_dict()
        
        for name, param in parameters.items():
            if name in state_dict:
                state_dict[name] = param.clone()
        
        self.global_model.load_state_dict(state_dict, strict=False)
    
    def aggregate_fedavg(
        self,
        client_parameters: List[Dict[str, torch.Tensor]],
        client_weights: Optional[List[float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """FedAvg aggregation: weighted average of client parameters.
        
        Parameters
        ----------
        client_parameters : List[Dict[str, torch.Tensor]]
            List of parameter dictionaries from each client
        client_weights : Optional[List[float]]
            Weight for each client (typically proportional to data size)
            If None, uses uniform weights
        
        Returns
        -------
        Dict[str, torch.Tensor]
            Aggregated global parameters
        """
        num_clients = len(client_parameters)
        
        if client_weights is None:
            client_weights = [1.0 / num_clients] * num_clients
        else:
            # Normalize weights
            total_weight = sum(client_weights)
            client_weights = [w / total_weight for w in client_weights]
        
        # Initialize aggregated parameters
        aggregated = {}
        
        # Get parameter names from first client
        param_names = client_parameters[0].keys()
        
        for name in param_names:
            # Weighted sum across clients
            weighted_sum = sum(
                client_weights[i] * client_parameters[i][name]
                for i in range(num_clients)
            )
            aggregated[name] = weighted_sum
        
        return aggregated
    
    def aggregate_fedprox(
        self,
        client_parameters: List[Dict[str, torch.Tensor]],
        client_weights: Optional[List[float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """FedProx aggregation with proximal term regularization.
        
        Similar to FedAvg but clients train with proximal term to global model.
        Server-side aggregation is identical to FedAvg.
        """
        return self.aggregate_fedavg(client_parameters, client_weights)
    
    def add_dp_noise(
        self,
        parameters: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Add Gaussian noise for differential privacy (server-side DP).
        
        Parameters
        ----------
        parameters : Dict[str, torch.Tensor]
            Aggregated parameters before noise addition
        
        Returns
        -------
        Dict[str, torch.Tensor]
            Parameters with added DP noise
        """
        noisy_params = {}
        
        for name, param in parameters.items():
            noise = torch.randn_like(param) * self.config.dp_noise_multiplier
            noisy_params[name] = param + noise
        
        return noisy_params
    
    def aggregate(
        self,
        client_updates: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """Aggregate client updates into new global parameters.
        
        Parameters
        ----------
        client_updates : List[Dict[str, Any]]
            List of dictionaries with keys:
            - "parameters": Dict[str, torch.Tensor]
            - "num_samples": int (optional, for weighted aggregation)
            - "loss": float (optional, for tracking)
        
        Returns
        -------
        Dict[str, torch.Tensor]
            New global parameters
        """
        # Extract parameters and weights
        client_parameters = [update["parameters"] for update in client_updates]
        
        # Use data size for weighted aggregation if available
        if all("num_samples" in update for update in client_updates):
            client_weights = [update["num_samples"] for update in client_updates]
        else:
            client_weights = None
        
        # Track client losses
        if all("loss" in update for update in client_updates):
            client_losses = [update["loss"] for update in client_updates]
            self.history["client_losses"].append(client_losses)
        
        # Aggregate based on strategy
        if self.config.aggregation == "fedavg":
            aggregated = self.aggregate_fedavg(client_parameters, client_weights)
        elif self.config.aggregation == "fedprox":
            aggregated = self.aggregate_fedprox(client_parameters, client_weights)
        else:
            raise ValueError(f"Unknown aggregation method: {self.config.aggregation}")
        
        # Add DP noise if enabled
        if self.config.use_dp:
            aggregated = self.add_dp_noise(aggregated)
        
        return aggregated
    
    def run_round(
        self,
        client_updates: List[Dict[str, Any]],
    ) -> None:
        """Execute one federated learning round.
        
        Parameters
        ----------
        client_updates : List[Dict[str, Any]]
            Updates from selected clients
        """
        print(f"\n{'='*60}")
        print(f"Federated Round {self.current_round + 1}/{self.config.num_rounds}")
        print(f"{'='*60}")
        
        if len(client_updates) < self.config.min_clients:
            raise ValueError(
                f"Need at least {self.config.min_clients} clients, got {len(client_updates)}"
            )
        
        # Aggregate client updates
        aggregated_params = self.aggregate(client_updates)
        
        # Update global model
        self.set_global_parameters(aggregated_params)
        
        # Record history
        self.current_round += 1
        self.history["rounds"].append(self.current_round)
        
        if self.history["client_losses"]:
            avg_loss = np.mean(self.history["client_losses"][-1])
            self.history["train_losses"].append(avg_loss)
            print(f"Average client loss: {avg_loss:.4f}")
        
        # Save checkpoint
        if self.current_round % self.config.save_every == 0:
            self.save_checkpoint()
    
    def save_checkpoint(self) -> None:
        """Save global model checkpoint."""
        checkpoint_path = Path(self.config.checkpoint_dir) / f"round_{self.current_round}.pt"
        
        checkpoint = {
            "round": self.current_round,
            "model_state_dict": self.global_model.state_dict(),
            "history": self.history,
            "config": self.config,
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load global model from checkpoint."""
        checkpoint = torch.load(checkpoint_path)
        
        self.global_model.load_state_dict(checkpoint["model_state_dict"])
        self.current_round = checkpoint["round"]
        self.history = checkpoint["history"]
        
        print(f"Loaded checkpoint from round {self.current_round}")
