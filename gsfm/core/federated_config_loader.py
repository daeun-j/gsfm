"""
Federated Learning Configuration Loader
========================================

JSON 기반 설정 파일을 로드하고 검증하는 모듈.
VCF 샘플 ID 기반 클라이언트 데이터 구성을 지원.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import torch


@dataclass
class SiteConfig:
    """개별 클라이언트(site) 설정"""
    site_id: str
    region: str
    is_member: bool
    dataset_type: str
    chromosomes: List[str]
    seq_length: int
    stride: int
    sequences_per_round: int
    samples: List[str]
    allow_neighbors: bool
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SiteConfig':
        return cls(
            site_id=data["site_id"],
            region=data["region"],
            is_member=data.get("is_member", True),
            dataset_type=data["dataset_type"],
            chromosomes=data["chromosomes"],
            seq_length=data["seq_length"],
            stride=data["stride"],
            sequences_per_round=data["sequences_per_round"],
            samples=data["samples"],
            allow_neighbors=data.get("allow_neighbors", False),
        )


@dataclass
class DefenseConfig:
    """Defense 설정"""
    enable_lora: bool
    lora_rank: int
    lora_alpha: float
    lora_dropout: float
    learning_rate: float
    batch_size: int  # Added
    max_steps_per_round: int
    dp_clip: float
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DefenseConfig':
        return cls(
            enable_lora=data.get("enable_lora", True),
            lora_rank=data.get("lora_rank", 8),
            lora_alpha=data.get("lora_alpha", 16.0),
            lora_dropout=data.get("lora_dropout", 0.0),
            learning_rate=data.get("learning_rate", 5e-5),
            batch_size=data.get("batch_size", 2),  # Added
            max_steps_per_round=data.get("max_steps_per_round", 4),
            dp_clip=data.get("dp_clip", 1.0),
        )


@dataclass
class WandbConfig:
    """WandB 설정"""
    enabled: bool
    project: str
    name: str
    entity: Optional[str]
    mode: str
    group: Optional[str]
    tags: List[str]
    log_every_steps: int
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WandbConfig':
        return cls(
            enabled=data.get("enabled", True),
            project=data.get("project", "fl-gfm"),
            name=data.get("name", "experiment"),
            entity=data.get("entity"),
            mode=data.get("mode", "online"),
            group=data.get("group"),
            tags=data.get("tags", []),
            log_every_steps=data.get("log_every_steps", 1),
        )


@dataclass
class FederatedLearningConfig:
    """전체 Federated Learning 설정"""
    base_model: str
    device: str
    rounds: int
    clients_per_round: int
    evaluation_interval: int
    weighting: str
    seed: int
    output_root: str
    vcf_path: str
    ref_path: str
    seq_start: int
    seq_end: int
    sites: List[SiteConfig]
    defense: DefenseConfig
    wandb: WandbConfig
    use_sweep: bool
    sweep_config: Optional[Dict[str, Any]]
    
    @classmethod
    def from_json(cls, json_path: str) -> 'FederatedLearningConfig':
        """JSON 파일에서 설정 로드"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Sites 파싱
        sites = [SiteConfig.from_dict(site) for site in data["sites"]]
        
        # Defense 파싱
        defense = DefenseConfig.from_dict(data["defense"])
        
        # WandB 파싱
        wandb = WandbConfig.from_dict(data["wandb"])
        
        return cls(
            base_model=data["base_model"],
            device=data.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
            rounds=data["rounds"],
            clients_per_round=data["clients_per_round"],
            evaluation_interval=data.get("evaluation_interval", 1),
            weighting=data.get("weighting", "uniform"),
            seed=data.get("seed", 42),
            output_root=data.get("output_root", "./outputs"),
            vcf_path=data["vcf_path"],
            ref_path=data["ref_path"],
            seq_start=data["seq_start"],
            seq_end=data["seq_end"],
            sites=sites,
            defense=defense,
            wandb=wandb,
            use_sweep=data.get("use_sweep", False),
            sweep_config=data.get("sweep_config"),
        )
    
    def validate(self) -> None:
        """설정 검증"""
        # VCF/REF 파일 존재 확인
        if not Path(self.vcf_path).exists():
            raise FileNotFoundError(f"VCF 파일을 찾을 수 없습니다: {self.vcf_path}")
        
        if not Path(self.ref_path).exists():
            raise FileNotFoundError(f"Reference 파일을 찾을 수 없습니다: {self.ref_path}")
        
        # 최소 클라이언트 수 확인
        if len(self.sites) < self.clients_per_round:
            raise ValueError(
                f"sites 수({len(self.sites)})가 clients_per_round({self.clients_per_round})보다 작습니다."
            )
        
        # 각 site에 최소 1개 샘플 확인
        for site in self.sites:
            if len(site.samples) == 0:
                raise ValueError(f"Site {site.site_id}에 샘플이 없습니다.")
        
        print("✓ 설정 검증 완료")
    
    def print_summary(self) -> None:
        """설정 요약 출력"""
        print(f"\n{'='*70}")
        print(f"Federated Learning Configuration Summary")
        print(f"{'='*70}")
        print(f"Model: {self.base_model}")
        print(f"Device: {self.device}")
        print(f"Rounds: {self.rounds}")
        print(f"Clients per round: {self.clients_per_round}/{len(self.sites)}")
        print(f"Sequence range: chr1:{self.seq_start}-{self.seq_end}")
        print(f"\n[Sites/Clients]")
        for site in self.sites:
            print(f"  {site.site_id} ({site.region}): "
                  f"{len(site.samples)} samples, "
                  f"seq_len={site.seq_length}, "
                  f"stride={site.stride}")
        print(f"\n[Defense]")
        print(f"  LoRA: {self.defense.enable_lora} (r={self.defense.lora_rank})")
        print(f"  Learning rate: {self.defense.learning_rate}")
        print(f"  Steps/round: {self.defense.max_steps_per_round}")
        print(f"\n[WandB]")
        print(f"  Enabled: {self.wandb.enabled}")
        print(f"  Project: {self.wandb.project}")
        print(f"  Name: {self.wandb.name}")
        print(f"{'='*70}\n")


def load_config(json_path: str) -> FederatedLearningConfig:
    """
    JSON 설정 파일 로드 및 검증
    
    Parameters
    ----------
    json_path : str
        설정 JSON 파일 경로
    
    Returns
    -------
    FederatedLearningConfig
        검증된 설정 객체
    """
    config = FederatedLearningConfig.from_json(json_path)
    config.validate()
    return config
