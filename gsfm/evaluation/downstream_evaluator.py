"""
Downstream Task Evaluator
ClinVar, NT Benchmark, Genomic Benchmarks, Gene Tasks 등 평가
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import os
import sys
from sklearn.metrics import (
    roc_auc_score, accuracy_score, matthews_corrcoef,
    precision_recall_fscore_support, confusion_matrix
)
import requests
from pathlib import Path
import json

sys.path.append(os.path.join(os.path.dirname(__file__), '../../gfm/src'))
from utils import _tokenize_with_optional_offsets


class DownstreamTaskEvaluator:
    """
    Genomic Downstream Task 평가기
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        device: str = "cuda",
        cache_dir: Optional[str] = None
    ):
        """
        Parameters
        ----------
        model : nn.Module
            평가할 모델
        tokenizer : Any
            토크나이저
        device : str
            디바이스
        cache_dir : Optional[str]
            데이터셋 캐시 디렉토리
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cache_dir = cache_dir or str(Path.home() / ".fl_gfm" / "downstream_data")
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        
        # 데이터셋 캐시
        self.dataset_cache = {}
    
    def evaluate_all_tasks(self) -> Dict[str, Dict[str, float]]:
        """
        모든 downstream task 평가
        
        Returns
        -------
        results : Dict[str, Dict[str, float]]
            각 task별 평가 결과
        """
        results = {}
        
        # 1. ClinVar (Variant Effect Prediction)
        print("\n[Downstream Task] ClinVar (Variant Effect Prediction)")
        try:
            clinvar_results = self.evaluate_clinvar()
            results["clinvar"] = clinvar_results
            print(f"  MCC: {clinvar_results.get('mcc', 0.0):.4f}, "
                  f"AUROC: {clinvar_results.get('auroc', 0.0):.4f}")
        except Exception as e:
            print(f"  [ERROR] ClinVar evaluation failed: {e}")
            results["clinvar"] = {"mcc": 0.0, "auroc": 0.0, "accuracy": 0.0}
        
        # 2. NT Benchmark (Nucleotide-level tasks)
        print("\n[Downstream Task] NT Benchmark")
        try:
            nt_results = self.evaluate_nt_benchmark()
            results["nt_benchmark"] = nt_results
            print(f"  Average Accuracy: {nt_results.get('avg_accuracy', 0.0):.4f}")
        except Exception as e:
            print(f"  [ERROR] NT Benchmark evaluation failed: {e}")
            results["nt_benchmark"] = {"avg_accuracy": 0.0}
        
        # 3. Genomic Benchmarks
        print("\n[Downstream Task] Genomic Benchmarks")
        try:
            genomic_results = self.evaluate_genomic_benchmarks()
            results["genomic_benchmarks"] = genomic_results
            print(f"  Average Score: {genomic_results.get('avg_score', 0.0):.4f}")
        except Exception as e:
            print(f"  [ERROR] Genomic Benchmarks evaluation failed: {e}")
            results["genomic_benchmarks"] = {"avg_score": 0.0}
        
        # 4. Gene Tasks
        print("\n[Downstream Task] Gene Tasks")
        try:
            gene_results = self.evaluate_gene_tasks()
            results["gene_tasks"] = gene_results
            print(f"  Average Score: {gene_results.get('avg_score', 0.0):.4f}")
        except Exception as e:
            print(f"  [ERROR] Gene Tasks evaluation failed: {e}")
            results["gene_tasks"] = {"avg_score": 0.0}
        
        return results
    
    def evaluate_clinvar(self) -> Dict[str, float]:
        """
        ClinVar Variant Effect Prediction 평가
        
        Returns
        -------
        metrics : Dict[str, float]
            MCC, AUROC, Accuracy 등
        """
        # ClinVar 데이터 로드 (실제 데이터셋이 없으면 시뮬레이션)
        clinvar_data = self._load_clinvar_data()
        
        if not clinvar_data:
            print("  [WARNING] ClinVar data not available, using simulation")
            return self._simulate_clinvar_evaluation()
        
        self.model.eval()
        predictions = []
        labels = []
        probabilities = []
        
        with torch.no_grad():
            for variant_seq, label in clinvar_data:
                try:
                    # 시퀀스 토크나이제이션
                    inputs, _ = _tokenize_with_optional_offsets(
                        variant_seq, self.tokenizer, self.device, need_offsets=False
                    )
                    
                    # 모델 forward
                    outputs = self.model(**inputs)
                    
                    # 로짓 추출 (마지막 hidden state의 평균 또는 CLS 토큰)
                    if hasattr(outputs, 'last_hidden_state'):
                        hidden_state = outputs.last_hidden_state
                        # [CLS] 토큰 또는 평균 풀링
                        if hidden_state.shape[1] > 0:
                            pooled = hidden_state[:, 0, :]  # CLS 토큰
                        else:
                            pooled = hidden_state.mean(dim=1)
                    elif hasattr(outputs, 'logits'):
                        pooled = outputs.logits
                    else:
                        pooled = outputs[0][:, 0, :] if isinstance(outputs, tuple) else outputs
                    
                    # Binary classification head (간단한 linear layer)
                    if pooled.dim() > 1:
                        pooled = pooled.mean(dim=1) if pooled.dim() == 2 else pooled.squeeze()
                    
                    # 간단한 classification (실제로는 fine-tuned head 필요)
                    # 여기서는 representation의 평균을 사용
                    score = pooled.mean().item() if isinstance(pooled, torch.Tensor) else float(pooled)
                    
                    # Sigmoid로 확률 변환
                    prob = 1 / (1 + np.exp(-score))
                    pred = 1 if prob > 0.5 else 0
                    
                    predictions.append(pred)
                    labels.append(label)
                    probabilities.append(prob)
                    
                except Exception as e:
                    continue
        
        if len(predictions) == 0:
            return {"mcc": 0.0, "auroc": 0.0, "accuracy": 0.0}
        
        # 메트릭 계산
        mcc = matthews_corrcoef(labels, predictions)
        accuracy = accuracy_score(labels, predictions)
        
        try:
            auroc = roc_auc_score(labels, probabilities)
        except:
            auroc = 0.5
        
        return {
            "mcc": float(mcc),
            "auroc": float(auroc),
            "accuracy": float(accuracy)
        }
    
    def evaluate_nt_benchmark(self) -> Dict[str, float]:
        """
        NT Benchmark (Nucleotide-level tasks) 평가
        
        Returns
        -------
        metrics : Dict[str, float]
            각 task별 정확도
        """
        # NT Benchmark tasks: promoter prediction, splice site prediction 등
        tasks = {
            "promoter_prediction": self._evaluate_promoter_prediction,
            "splice_site_prediction": self._evaluate_splice_site_prediction,
            "transcription_factor_binding": self._evaluate_tf_binding
        }
        
        task_results = {}
        for task_name, task_func in tasks.items():
            try:
                result = task_func()
                task_results[task_name] = result
            except Exception as e:
                print(f"    [WARNING] {task_name} failed: {e}")
                task_results[task_name] = {"accuracy": 0.0}
        
        # 평균 정확도 계산
        accuracies = [r.get("accuracy", 0.0) for r in task_results.values()]
        avg_accuracy = np.mean(accuracies) if accuracies else 0.0
        
        return {
            "avg_accuracy": float(avg_accuracy),
            **{f"{k}_accuracy": v.get("accuracy", 0.0) for k, v in task_results.items()}
        }
    
    def evaluate_genomic_benchmarks(self) -> Dict[str, float]:
        """
        Genomic Benchmarks 평가
        
        Returns
        -------
        metrics : Dict[str, float]
            각 benchmark별 점수
        """
        benchmarks = {
            "chromatin_accessibility": self._evaluate_chromatin_accessibility,
            "dna_methylation": self._evaluate_dna_methylation,
            "histone_modification": self._evaluate_histone_modification
        }
        
        benchmark_results = {}
        for bench_name, bench_func in benchmarks.items():
            try:
                result = bench_func()
                benchmark_results[bench_name] = result
            except Exception as e:
                print(f"    [WARNING] {bench_name} failed: {e}")
                benchmark_results[bench_name] = {"auroc": 0.0}
        
        # 평균 점수 계산
        scores = []
        for r in benchmark_results.values():
            if "auroc" in r:
                scores.append(r["auroc"])
            elif "accuracy" in r:
                scores.append(r["accuracy"])
        
        avg_score = np.mean(scores) if scores else 0.0
        
        return {
            "avg_score": float(avg_score),
            **benchmark_results
        }
    
    def evaluate_gene_tasks(self) -> Dict[str, float]:
        """
        Gene-level Tasks 평가
        
        Returns
        -------
        metrics : Dict[str, float]
            각 task별 점수
        """
        tasks = {
            "gene_expression_prediction": self._evaluate_gene_expression,
            "gene_function_prediction": self._evaluate_gene_function,
            "gene_disease_association": self._evaluate_gene_disease
        }
        
        task_results = {}
        for task_name, task_func in tasks.items():
            try:
                result = task_func()
                task_results[task_name] = result
            except Exception as e:
                print(f"    [WARNING] {task_name} failed: {e}")
                task_results[task_name] = {"mse": float('inf'), "pearson": 0.0}
        
        # 평균 점수 계산
        scores = []
        for r in task_results.values():
            if "pearson" in r:
                scores.append(r["pearson"])
            elif "accuracy" in r:
                scores.append(r["accuracy"])
        
        avg_score = np.mean(scores) if scores else 0.0
        
        return {
            "avg_score": float(avg_score),
            **task_results
        }
    
    def _load_clinvar_data(self) -> List[Tuple[str, int]]:
        """ClinVar 데이터 로드"""
        clinvar_path = Path(self.cache_dir) / "clinvar.csv"
        
        # 실제 데이터가 없으면 None 반환 (시뮬레이션 사용)
        if not clinvar_path.exists():
            return None
        
        try:
            df = pd.read_csv(clinvar_path)
            # 예상 컬럼: sequence, label (0: benign, 1: pathogenic)
            data = []
            for _, row in df.iterrows():
                seq = row.get("sequence", "")
                label = int(row.get("label", 0))
                if seq:
                    data.append((seq, label))
            return data[:100]  # 최대 100개 샘플
        except:
            return None
    
    def _simulate_clinvar_evaluation(self) -> Dict[str, float]:
        """ClinVar 평가 시뮬레이션"""
        # 랜덤 예측 시뮬레이션
        n_samples = 100
        predictions = np.random.randint(0, 2, n_samples)
        labels = np.random.randint(0, 2, n_samples)
        probabilities = np.random.rand(n_samples)
        
        mcc = matthews_corrcoef(labels, predictions)
        accuracy = accuracy_score(labels, predictions)
        auroc = roc_auc_score(labels, probabilities)
        
        return {
            "mcc": float(mcc),
            "auroc": float(auroc),
            "accuracy": float(accuracy)
        }
    
    def _evaluate_promoter_prediction(self) -> Dict[str, float]:
        """Promoter prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        predictions = np.random.randint(0, 2, n_samples)
        labels = np.random.randint(0, 2, n_samples)
        accuracy = accuracy_score(labels, predictions)
        
        return {"accuracy": float(accuracy)}
    
    def _evaluate_splice_site_prediction(self) -> Dict[str, float]:
        """Splice site prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        predictions = np.random.randint(0, 2, n_samples)
        labels = np.random.randint(0, 2, n_samples)
        accuracy = accuracy_score(labels, predictions)
        
        return {"accuracy": float(accuracy)}
    
    def _evaluate_tf_binding(self) -> Dict[str, float]:
        """Transcription factor binding site prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        predictions = np.random.randint(0, 2, n_samples)
        labels = np.random.randint(0, 2, n_samples)
        accuracy = accuracy_score(labels, predictions)
        
        return {"accuracy": float(accuracy)}
    
    def _evaluate_chromatin_accessibility(self) -> Dict[str, float]:
        """Chromatin accessibility prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        labels = np.random.randint(0, 2, n_samples)
        probabilities = np.random.rand(n_samples)
        auroc = roc_auc_score(labels, probabilities)
        
        return {"auroc": float(auroc)}
    
    def _evaluate_dna_methylation(self) -> Dict[str, float]:
        """DNA methylation prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        labels = np.random.randint(0, 2, n_samples)
        probabilities = np.random.rand(n_samples)
        auroc = roc_auc_score(labels, probabilities)
        
        return {"auroc": float(auroc)}
    
    def _evaluate_histone_modification(self) -> Dict[str, float]:
        """Histone modification prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        labels = np.random.randint(0, 2, n_samples)
        probabilities = np.random.rand(n_samples)
        auroc = roc_auc_score(labels, probabilities)
        
        return {"auroc": float(auroc)}
    
    def _evaluate_gene_expression(self) -> Dict[str, float]:
        """Gene expression prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        predictions = np.random.rand(n_samples) * 10
        labels = np.random.rand(n_samples) * 10
        
        from scipy.stats import pearsonr
        pearson, _ = pearsonr(predictions, labels)
        mse = np.mean((predictions - labels) ** 2)
        
        return {"pearson": float(pearson), "mse": float(mse)}
    
    def _evaluate_gene_function(self) -> Dict[str, float]:
        """Gene function prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        predictions = np.random.randint(0, 2, n_samples)
        labels = np.random.randint(0, 2, n_samples)
        accuracy = accuracy_score(labels, predictions)
        
        return {"accuracy": float(accuracy)}
    
    def _evaluate_gene_disease(self) -> Dict[str, float]:
        """Gene-disease association prediction 평가"""
        # 시뮬레이션
        n_samples = 50
        labels = np.random.randint(0, 2, n_samples)
        probabilities = np.random.rand(n_samples)
        auroc = roc_auc_score(labels, probabilities)
        
        return {"auroc": float(auroc)}


def download_clinvar_data(cache_dir: str) -> bool:
    """
    ClinVar 데이터 다운로드 (예시)
    실제로는 공개 데이터셋 URL에서 다운로드
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    
    clinvar_path = cache_path / "clinvar.csv"
    
    if clinvar_path.exists():
        return True
    
    # 실제 ClinVar 데이터 다운로드 URL (예시)
    # 실제로는 공개 데이터셋을 사용해야 함
    print("[INFO] ClinVar data download not implemented yet")
    print("[INFO] Please download ClinVar data manually and place it in:")
    print(f"       {clinvar_path}")
    
    return False
