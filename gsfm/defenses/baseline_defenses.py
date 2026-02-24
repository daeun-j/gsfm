"""
Baseline Defense Mechanisms
NbAFL, Batch-CLIP, DP-FedAvg, Krum/Multi-Krum 구현
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import sys
import os


class NbAFLDefense:
    """
    Noise-based Aggregation for Federated Learning
    클라이언트 업데이트에 노이즈를 추가하여 프라이버시 보호
    """
    
    def __init__(
        self,
        noise_scale: float = 0.5,
        clip_norm: float = 1.0
    ):
        """
        Parameters
        ----------
        noise_scale : float
            노이즈 스케일
        clip_norm : float
            Gradient clipping norm
        """
        self.noise_scale = noise_scale
        self.clip_norm = clip_norm
    
    def add_noise_to_updates(
        self,
        update: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        업데이트에 노이즈 추가
        
        Parameters
        ----------
        update : Dict[str, torch.Tensor]
            원본 업데이트
        
        Returns
        -------
        noisy_update : Dict[str, torch.Tensor]
            노이즈가 추가된 업데이트
        """
        noisy_update = {}
        
        for name, param in update.items():
            # Gradient clipping
            param_norm = torch.norm(param)
            if param_norm > self.clip_norm:
                param = param * (self.clip_norm / param_norm)
            
            # Gaussian noise 추가
            noise = torch.randn_like(param) * self.noise_scale
            noisy_update[name] = param + noise
        
        return noisy_update
    
    def get_privacy_spent(self) -> Tuple[float, float]:
        """
        Privacy budget 계산 (간단한 추정)
        """
        # NbAFL은 명시적 DP가 아니지만, 노이즈 스케일로 추정
        epsilon = 1.0 / self.noise_scale if self.noise_scale > 0 else float('inf')
        delta = 1e-5
        return epsilon, delta


class BatchCLIPDefense:
    """
    Batch Gradient Clipping
    배치 단위로 gradient clipping을 적용하여 프라이버시 보호
    """
    
    def __init__(
        self,
        clip_norm: float = 1.0,
        batch_size: int = 10
    ):
        """
        Parameters
        ----------
        clip_norm : float
            Gradient clipping norm
        batch_size : int
            배치 크기
        """
        self.clip_norm = clip_norm
        self.batch_size = batch_size
        self.update_buffer = []
    
    def add_noise_to_updates(
        self,
        update: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        배치 단위로 gradient clipping 적용
        
        Parameters
        ----------
        update : Dict[str, torch.Tensor]
            원본 업데이트
        
        Returns
        -------
        clipped_update : Dict[str, torch.Tensor]
            Clipping이 적용된 업데이트
        """
        # 업데이트를 버퍼에 추가
        self.update_buffer.append(update)
        
        # 배치 크기에 도달하면 평균 계산
        if len(self.update_buffer) >= self.batch_size:
            # 배치 평균 계산
            batch_avg = {}
            for name in update.keys():
                stacked = torch.stack([u[name] for u in self.update_buffer])
                batch_avg[name] = stacked.mean(dim=0)
            
            # Gradient clipping
            clipped_update = {}
            for name, param in batch_avg.items():
                param_norm = torch.norm(param)
                if param_norm > self.clip_norm:
                    clipped_update[name] = param * (self.clip_norm / param_norm)
                else:
                    clipped_update[name] = param
            
            # 버퍼 초기화
            self.update_buffer = []
            
            return clipped_update
        else:
            # 배치가 채워지지 않으면 원본 반환 (clipping만 적용)
            clipped_update = {}
            for name, param in update.items():
                param_norm = torch.norm(param)
                if param_norm > self.clip_norm:
                    clipped_update[name] = param * (self.clip_norm / param_norm)
                else:
                    clipped_update[name] = param
            
            return clipped_update
    
    def get_privacy_spent(self) -> Tuple[float, float]:
        """
        Privacy budget 계산 (명시적 DP가 아님)
        """
        return float('inf'), 0.0


class DPFedAvgDefense:
    """
    Differential Privacy Federated Averaging
    DP를 적용한 FedAvg
    """
    
    def __init__(
        self,
        noise_scale: float = 0.5,
        clip_norm: float = 1.0,
        delta: float = 1e-5
    ):
        """
        Parameters
        ----------
        noise_scale : float
            노이즈 스케일
        clip_norm : float
            Gradient clipping norm
        delta : float
            Delta 값 (DP)
        """
        self.noise_scale = noise_scale
        self.clip_norm = clip_norm
        self.delta = delta
    
    def add_noise_to_updates(
        self,
        update: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        DP-FedAvg: Clipping + Noise
        
        Parameters
        ----------
        update : Dict[str, torch.Tensor]
            원본 업데이트
        
        Returns
        -------
        dp_update : Dict[str, torch.Tensor]
            DP가 적용된 업데이트
        """
        dp_update = {}
        
        for name, param in update.items():
            # Gradient clipping
            param_norm = torch.norm(param)
            if param_norm > self.clip_norm:
                param = param * (self.clip_norm / param_norm)
            
            # Gaussian noise 추가 (DP)
            noise = torch.randn_like(param) * self.noise_scale
            dp_update[name] = param + noise
        
        return dp_update
    
    def get_privacy_spent(self) -> Tuple[float, float]:
        """
        Privacy budget 계산
        """
        # 간단한 추정 (실제로는 privacy accounting 필요)
        epsilon = 1.0 / self.noise_scale if self.noise_scale > 0 else float('inf')
        return epsilon, self.delta


class KrumDefense:
    """
    Krum / Multi-Krum Byzantine-robust aggregation
    악의적인 클라이언트를 필터링하는 aggregation 방법
    """
    
    def __init__(
        self,
        num_byzantine: int = 1,
        multi_k: Optional[int] = None
    ):
        """
        Parameters
        ----------
        num_byzantine : int
            예상되는 악의적 클라이언트 수
        multi_k : Optional[int]
            Multi-Krum에서 선택할 클라이언트 수 (None이면 Krum)
        """
        self.num_byzantine = num_byzantine
        self.multi_k = multi_k
    
    def aggregate_updates(
        self,
        updates: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Krum/Multi-Krum aggregation
        
        Parameters
        ----------
        updates : List[Dict[str, torch.Tensor]]
            클라이언트 업데이트 리스트
        
        Returns
        -------
        aggregated : Dict[str, torch.Tensor]
            Aggregated 업데이트
        """
        if len(updates) == 0:
            return {}
        
        if len(updates) == 1:
            return updates[0]
        
        # 각 업데이트를 벡터로 변환
        update_vectors = []
        for update in updates:
            vec = torch.cat([param.flatten() for param in update.values()])
            update_vectors.append(vec)
        
        # 거리 행렬 계산
        n = len(update_vectors)
        distances = torch.zeros(n, n)
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    distances[i, j] = torch.norm(update_vectors[i] - update_vectors[j])
        
        if self.multi_k is None:
            # Krum: 가장 작은 score를 가진 클라이언트 선택
            k = n - self.num_byzantine - 2  # 최소 k개 이웃
            scores = []
            
            for i in range(n):
                # i번째 클라이언트와 가장 가까운 k개 클라이언트의 거리 합
                sorted_distances = torch.sort(distances[i])[0]
                score = sorted_distances[1:k+1].sum()  # 자기 자신 제외
                scores.append(score.item())
            
            # 가장 작은 score를 가진 클라이언트 선택
            selected_idx = np.argmin(scores)
            return updates[selected_idx]
        
        else:
            # Multi-Krum: 상위 k개 클라이언트 선택
            k = min(self.multi_k, n - self.num_byzantine)
            scores = []
            
            for i in range(n):
                sorted_distances = torch.sort(distances[i])[0]
                score = sorted_distances[1:k+1].sum()
                scores.append(score.item())
            
            # 상위 k개 클라이언트 선택
            selected_indices = np.argsort(scores)[:k]
            
            # 선택된 클라이언트들의 평균
            aggregated = {}
            for name in updates[0].keys():
                selected_params = [updates[idx][name] for idx in selected_indices]
                aggregated[name] = torch.stack(selected_params).mean(dim=0)
            
            return aggregated
    
    def add_noise_to_updates(
        self,
        update: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Krum은 aggregation 단계에서 적용되므로 여기서는 그대로 반환
        """
        return update
    
    def get_privacy_spent(self) -> Tuple[float, float]:
        """
        Privacy budget 계산 (Krum은 명시적 DP가 아님)
        """
        return float('inf'), 0.0


class MultiKrumDefense(KrumDefense):
    """
    Multi-Krum: Krum의 확장 버전
    """
    
    def __init__(
        self,
        num_byzantine: int = 1,
        multi_k: int = 3
    ):
        """
        Parameters
        ----------
        num_byzantine : int
            예상되는 악의적 클라이언트 수
        multi_k : int
            선택할 클라이언트 수
        """
        super().__init__(num_byzantine=num_byzantine, multi_k=multi_k)
