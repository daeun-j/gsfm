"""
LoRA (Low-Rank Adaptation) 구현
모든 모델에 LoRA 적용하여 효율적인 파인튜닝
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Set
import copy


class LoRALayer(nn.Module):
    """
    LoRA 레이어
    W = W_0 + BA (B: r x d, A: d x r)
    """
    
    def __init__(
        self,
        base_layer: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        target_modules: Optional[List[str]] = None
    ):
        """
        Parameters
        ----------
        base_layer : nn.Module
            원본 레이어 (Linear, Conv 등)
        rank : int
            LoRA rank (r)
        alpha : float
            LoRA alpha (scaling factor)
        dropout : float
            Dropout 비율
        target_modules : Optional[List[str]]
            LoRA를 적용할 모듈 이름 패턴 리스트
        """
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # 원본 레이어의 device 확인
        device = next(base_layer.parameters()).device if list(base_layer.parameters()) else torch.device("cpu")
        
        # 원본 파라미터 freeze
        for param in self.base_layer.parameters():
            param.requires_grad = False
        
        # LoRA 파라미터 초기화
        if isinstance(base_layer, nn.Linear):
            in_features = base_layer.in_features
            out_features = base_layer.out_features
            
            # A: (rank, in_features) - Kaiming 초기화 (device에 맞춤)
            self.lora_A = nn.Parameter(torch.randn(rank, in_features, device=device) * 0.02)
            # B: (out_features, rank) - 0으로 초기화 (device에 맞춤)
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device))
            
            self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.merged = False
            
        elif isinstance(base_layer, nn.Conv1d):
            # Conv1d에 대한 LoRA (간단한 구현)
            in_channels = base_layer.in_channels
            out_channels = base_layer.out_channels
            
            self.lora_A = nn.Parameter(torch.randn(rank, in_channels, device=device) * 0.02)
            self.lora_B = nn.Parameter(torch.zeros(out_channels, rank, device=device))
            self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.merged = False
        else:
            raise ValueError(f"Unsupported layer type: {type(base_layer)}")
    
    def forward(self, x):
        """Forward pass with LoRA"""
        # 원본 출력
        base_output = self.base_layer(x)
        
        if self.merged:
            return base_output
        
        # LoRA 출력
        if isinstance(self.base_layer, nn.Linear):
            # x: (batch, ..., in_features) 또는 (seq_len, batch, in_features) 등 다양한 shape
            x_dropout = self.lora_dropout(x)
            
            # 입력 shape 저장
            original_shape = x_dropout.shape
            in_features = self.base_layer.in_features
            out_features = self.base_layer.out_features
            
            # 마지막 차원이 in_features인지 확인
            if x_dropout.shape[-1] != in_features:
                # 마지막 차원이 in_features가 아니면 LoRA 적용 안 함
                return base_output
            
            # 모든 차원을 (..., in_features)로 flatten
            # 예: (batch, seq_len, in_features) -> (batch*seq_len, in_features)
            # 또는 (seq_len, in_features) -> (seq_len, in_features)
            x_flat = x_dropout.reshape(-1, in_features)  # (N, in_features)
            
            # LoRA 계산: x @ A^T @ B^T
            # A: (rank, in_features), A^T: (in_features, rank)
            # x_flat: (N, in_features)
            # x_flat @ A^T: (N, rank)
            try:
                lora_A_t = self.lora_A.t()  # (in_features, rank)
                lora_output = torch.matmul(x_flat, lora_A_t)  # (N, rank)
                
                # B: (out_features, rank), B^T: (rank, out_features)
                # lora_output @ B^T: (N, out_features)
                lora_B_t = self.lora_B.t()  # (rank, out_features)
                lora_output = torch.matmul(lora_output, lora_B_t)  # (N, out_features)
                
                # Scaling 적용
                lora_output = lora_output * self.scaling
                
                # 원본 shape로 복원
                # original_shape[:-1]은 마지막 차원을 제외한 모든 차원
                # 예: (batch, seq_len, in_features) -> (batch, seq_len)
                output_shape = list(original_shape[:-1]) + [out_features]
                lora_output = lora_output.reshape(*output_shape)
                
                return base_output + lora_output
            except RuntimeError as e:
                # Shape mismatch 발생 시 원본 출력만 반환
                return base_output
        
        elif isinstance(self.base_layer, nn.Conv1d):
            # Conv1d에 대한 LoRA (간단한 구현)
            x_dropout = self.lora_dropout(x)
            original_shape = x_dropout.shape
            batch_size = x_dropout.shape[0]
            x_flat = x_dropout.view(batch_size, -1)
            
            # LoRA 계산
            lora_output = torch.matmul(x_flat, self.lora_A.t())
            lora_output = torch.matmul(lora_output, self.lora_B.t())
            lora_output = lora_output.view_as(base_output) * self.scaling
            
            return base_output + lora_output
        
        return base_output
    
    def merge_weights(self):
        """LoRA weights를 base layer에 병합"""
        if self.merged:
            return
        
        if isinstance(self.base_layer, nn.Linear):
            with torch.no_grad():
                # W = W_0 + B * A * scaling
                delta_w = self.lora_B @ self.lora_A * self.scaling
                self.base_layer.weight.data += delta_w.t()
        
        self.merged = True
    
    def unmerge_weights(self):
        """LoRA weights를 base layer에서 분리"""
        if not self.merged:
            return
        
        if isinstance(self.base_layer, nn.Linear):
            with torch.no_grad():
                # W = W_0 - B * A * scaling
                delta_w = self.lora_B @ self.lora_A * self.scaling
                self.base_layer.weight.data -= delta_w.t()
        
        self.merged = False
    
    def get_lora_parameters(self) -> List[torch.nn.Parameter]:
        """LoRA 파라미터만 반환"""
        return [self.lora_A, self.lora_B]


def apply_lora_to_model(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: Optional[List[str]] = None,
    exclude_modules: Optional[List[str]] = None
) -> nn.Module:
    """
    모델에 LoRA 적용
    
    Parameters
    ----------
    model : nn.Module
        대상 모델
    rank : int
        LoRA rank
    alpha : float
        LoRA alpha
    dropout : float
        Dropout 비율
    target_modules : Optional[List[str]]
        LoRA를 적용할 모듈 이름 패턴 (예: ["attention", "ffn"])
    exclude_modules : Optional[List[str]]
        제외할 모듈 이름 패턴 (예: ["embedding", "lm_head"])
    
    Returns
    -------
    model : nn.Module
        LoRA가 적용된 모델
    """
    # 기본 target_modules 설정 (더 포괄적으로)
    if target_modules is None:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            "query", "key", "value", "dense", "attention", "ffn", "mlp",
            "linear", "fc", "proj", "weight", "out_proj", "in_proj"
        ]
    
    if exclude_modules is None:
        exclude_modules = [
            "embedding", "lm_head", "classifier", "pooler", "norm", "layer_norm", "batch_norm",
            # Flash Attention 관련 모듈 제외 (DNABERT-2 등)
            "flash_attn", "self.self", "self_attn", "qkv", "attn_qkv",
            # Attention 내부 구현 모듈 제외
            "self", "attention.self"
        ]
    
    # 모델 타입 확인 (DNABERT-2 등 Flash Attention 사용 모델 감지)
    model_class_name = model.__class__.__name__.lower()
    model_str = str(model.__class__).lower()
    is_flash_attn_model = any(keyword in model_class_name for keyword in ["dnabert", "bert", "flash"]) or \
                          any(keyword in model_str for keyword in ["dnabert", "flash_attn"])
    
    # 모델의 모든 모듈 이름을 미리 수집하여 Flash Attention 관련 모듈 감지
    all_module_names = [name for name, _ in model.named_modules()]
    has_flash_attention = any("flash" in name.lower() or "self.self" in name for name in all_module_names)
    
    def should_apply_lora(name: str, module: nn.Module) -> bool:
        """모듈에 LoRA를 적용할지 결정"""
        # 제외 모듈 확인
        name_lower = name.lower()
        name_parts = name.split('.')
        
        # Flash Attention 사용 모델의 경우 attention 관련 모든 모듈 제외
        if is_flash_attn_model or has_flash_attention:
            # "attention"이 경로에 포함된 모든 모듈 제외
            if "attention" in name_lower:
                return False
            # "attn"이 포함된 모든 모듈 제외 (더 엄격하게)
            if "attn" in name_lower:
                return False
            # "self"가 포함된 경우도 제외 (Flash Attention의 self.self 패턴)
            if "self" in name_lower and ("layer" in name_lower or "encoder" in name_lower):
                return False
        
        # Flash Attention 관련 모듈 제외 (더 엄격한 체크)
        flash_attn_patterns = [
            "flash_attn", "self.self", "qkv", "attn_qkv", "flash",
            "flash_attention", "bert_layers", "attention.self"
        ]
        for pattern in flash_attn_patterns:
            if pattern in name_lower or pattern in name:
                return False
        
        # 모듈 경로에서 "self"가 연속으로 나타나는 경우 제외 (예: "attention.self.self")
        if len(name_parts) >= 2:
            for i in range(len(name_parts) - 1):
                if name_parts[i] == "self" and name_parts[i+1] == "self":
                    return False
                # "attention" 다음에 오는 모든 모듈 제외
                if name_parts[i] == "attention":
                    return False
                # "layer" 다음에 "self"가 오는 경우 제외 (BERT layer 구조)
                if name_parts[i] == "layer" and i + 1 < len(name_parts):
                    if "self" in name_parts[i+1] or "attention" in name_parts[i+1]:
                        return False
        
        # 모듈 타입 체크: Flash Attention 관련 커스텀 모듈 제외
        module_type_str = str(type(module)).lower()
        if "flash" in module_type_str or "triton" in module_type_str:
            return False
        
        for exclude in exclude_modules:
            if exclude.lower() in name_lower:
                return False
        
        # 타겟 모듈 확인
        for target in target_modules:
            if target.lower() in name_lower:
                # 하지만 Flash Attention 관련이면 제외
                if any(pattern in name_lower for pattern in flash_attn_patterns):
                    return False
                # Flash Attention 모델에서 attention 관련이면 제외
                if (is_flash_attn_model or has_flash_attention) and ("attention" in name_lower or "attn" in name_lower):
                    return False
                return True
        
        # Linear layer이고 제외되지 않으면 적용 (더 관대한 조건)
        if isinstance(module, nn.Linear):
            # Flash Attention 관련이면 제외
            if any(pattern in name_lower for pattern in flash_attn_patterns):
                return False
            # Flash Attention 모델에서 attention 관련이면 제외
            if (is_flash_attn_model or has_flash_attention) and ("attention" in name_lower or "attn" in name_lower):
                return False
            # 너무 작은 레이어는 제외 (예: bias나 작은 projection)
            if module.in_features >= 64 and module.out_features >= 64:
                return True
        
        return False
    
    # 모델의 device 확인
    model_device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
    
    # 모델의 모든 모듈 순회하며 LoRA 적용
    applied_count = 0
    modules_to_replace = []
    
    # 먼저 교체할 모듈 목록 수집
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)) and should_apply_lora(name, module):
            modules_to_replace.append((name, module))
    
    # 모듈 교체 실행
    for name, module in modules_to_replace:
        try:
            # 부모 모듈 찾기
            name_parts = name.split('.')
            if len(name_parts) == 1:
                # 최상위 모듈
                parent = model
                module_name = name
            else:
                # 중첩된 모듈
                parent = model
                for part in name_parts[:-1]:
                    parent = getattr(parent, part)
                module_name = name_parts[-1]
            
            # LoRA 레이어 생성 및 교체
            lora_layer = LoRALayer(module, rank=rank, alpha=alpha, dropout=dropout)
            # LoRA 레이어를 모델과 같은 device로 이동
            lora_layer = lora_layer.to(model_device)
            setattr(parent, module_name, lora_layer)
            applied_count += 1
        except Exception as e:
            print(f"[WARNING] Failed to apply LoRA to {name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # LoRA가 적용되지 않았으면 모든 Linear 레이어에 적용 시도
    if applied_count == 0:
        print("[LoRA] No modules matched target patterns, applying to all Linear layers...")
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                name_lower = name.lower()
                # 제외 모듈만 확인
                should_exclude = False
                for exclude in exclude_modules:
                    if exclude.lower() in name_lower:
                        should_exclude = True
                        break
                
                if not should_exclude and module.in_features >= 64 and module.out_features >= 64:
                    try:
                        name_parts = name.split('.')
                        if len(name_parts) == 1:
                            parent = model
                            module_name = name
                        else:
                            parent = model
                            for part in name_parts[:-1]:
                                parent = getattr(parent, part)
                            module_name = name_parts[-1]
                        
                        lora_layer = LoRALayer(module, rank=rank, alpha=alpha, dropout=dropout)
                        # LoRA 레이어를 모델과 같은 device로 이동
                        lora_layer = lora_layer.to(model_device)
                        setattr(parent, module_name, lora_layer)
                        applied_count += 1
                    except Exception as e:
                        print(f"[WARNING] Failed to apply LoRA to {name}: {e}")
                        import traceback
                        traceback.print_exc()
                        continue
    
    print(f"[LoRA] Applied LoRA to {applied_count} modules (rank={rank}, alpha={alpha})")
    
    if applied_count == 0:
        print("[WARNING] No LoRA modules were applied! Model structure may not be supported.")
    
    return model


def get_lora_parameters(model: nn.Module) -> List[torch.nn.Parameter]:
    """
    모델의 LoRA 파라미터만 반환
    
    Parameters
    ----------
    model : nn.Module
    
    Returns
    -------
    lora_params : List[torch.nn.Parameter]
        LoRA 파라미터 리스트
    """
    lora_params = []
    
    for module in model.modules():
        if isinstance(module, LoRALayer):
            lora_params.extend(module.get_lora_parameters())
    
    return lora_params


def merge_lora_weights(model: nn.Module):
    """
    모든 LoRA weights를 base layer에 병합
    """
    for module in model.modules():
        if isinstance(module, LoRALayer):
            module.merge_weights()


def unmerge_lora_weights(model: nn.Module):
    """
    모든 LoRA weights를 base layer에서 분리
    """
    for module in model.modules():
        if isinstance(module, LoRALayer):
            module.unmerge_weights()


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    LoRA 파라미터만 포함한 state_dict 반환
    
    Parameters
    ----------
    model : nn.Module
    
    Returns
    -------
    lora_state_dict : Dict[str, torch.Tensor]
        LoRA 파라미터만 포함한 state_dict
    """
    lora_state_dict = {}
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALayer):
            lora_state_dict[f"{name}.lora_A"] = module.lora_A
            lora_state_dict[f"{name}.lora_B"] = module.lora_B
    
    return lora_state_dict


def load_lora_state_dict(model: nn.Module, lora_state_dict: Dict[str, torch.Tensor]):
    """
    LoRA state_dict를 모델에 로드
    
    Parameters
    ----------
    model : nn.Module
    lora_state_dict : Dict[str, torch.Tensor]
        LoRA 파라미터만 포함한 state_dict
    """
    model_state_dict = model.state_dict()
    
    for name, param in lora_state_dict.items():
        if name in model_state_dict:
            model_state_dict[name].copy_(param)
    
    model.load_state_dict(model_state_dict, strict=False)
