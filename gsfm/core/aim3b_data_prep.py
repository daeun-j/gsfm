"""
aim3b_data_prep.py
==================
preprocess.py 에 정의된 함수만 사용해서
aim3b_evaluation_framework.py 의 모든 입력 데이터를 준비합니다.

사용하는 함수 (preprocess.py):
  - fetch_grch38_region(chrom, start, end)
  - fetch_snps_in_region(chrom, start, end)
  - reconstruct_sequence(chrom, start, end, sample, vcf_path, ref_path)
  - create_variant_sequences(chrom, start, end, probs, dataset, sample)

run.py 의 설정값과 동일한 상수를 기본값으로 사용합니다.
"""

import random
import numpy as np
from typing import Dict, List, Tuple

from .preprocess import (
    fetch_grch38_region,
    fetch_snps_in_region,
    reconstruct_sequence,
    create_variant_sequences,
)

# run.py 와 동일한 상수
SEQ_START_IDX = 10_000_000
SEQ_END_IDX   = 10_250_000
SEQ_LENGTH    = 10_000
SEQ_STRIDE    = 5_000
CHROMOSOME_ID = ["1"]
REPLACE_PROB  = [0.1, 0.2, 0.3]
VCF_SAMPLES   = ["HG00096", "HG00097"]
VCF_PATH = "./data/ALL.chr1.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
REF_PATH = "./data/Homo_sapiens.GRCh38.dna.chromosome.1.fa"


def _gc_content(seq: str) -> float:
    if not seq:
        return 0.0
    upper = seq.upper()
    return (upper.count("G") + upper.count("C")) / len(upper)


def _count_substitutions(seq_a: str, seq_b: str) -> int:
    return sum(a != b for a, b in zip(seq_a, seq_b))


def _sliding_windows(chrom, scan_start, scan_end, seq_len, stride):
    windows = []
    idx = scan_start
    while True:
        end_idx = idx + seq_len
        if end_idx > scan_end:
            break
        windows.append((chrom, idx, end_idx))
        idx += stride
    return windows


def prepare_evaluation_data(
    chrom: str = CHROMOSOME_ID[0],
    scan_start: int = SEQ_START_IDX,
    scan_end: int = SEQ_END_IDX,
    seq_len: int = SEQ_LENGTH,
    stride: int = SEQ_STRIDE,
    vep_benign_prob: float = 0.1,
    vep_pathogenic_prob: float = 0.3,
    train_ratio: float = 0.7,
    include_vcf: bool = False,
    vcf_sample: str = VCF_SAMPLES[0],
    vcf_path: str = VCF_PATH,
    ref_path: str = REF_PATH,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    슬라이딩 윈도우로 GRCh38 영역을 순회하며 create_variant_sequences() 로
    모든 평가 데이터를 생성합니다.

    Returns
    -------
    dict:
        ref_sequences    List[str]
        vep_ref          List[str]
        vep_alt          List[str]
        vep_labels       np.ndarray  (1=pathogenic, 0=benign)
        vep_scores       np.ndarray  (실제 치환 비율)
        expr_train_seqs  List[str]
        expr_train_vals  np.ndarray  (GC 기반 log-TPM proxy)
        expr_test_seqs   List[str]
        expr_test_vals   np.ndarray
    """
    random.seed(seed)
    np.random.seed(seed)

    windows = _sliding_windows(chrom, scan_start, scan_end, seq_len, stride)
    probs = sorted(set([vep_benign_prob, vep_pathogenic_prob]))

    if verbose:
        print(f"\n[DataPrep] 윈도우 {len(windows)}개 처리 시작")
        print(f"  chrom={chrom}, range={scan_start:,}~{scan_end:,}")
        print(f"  seq_len={seq_len:,}, stride={stride:,}")
        print(f"  benign_prob={vep_benign_prob}, pathogenic_prob={vep_pathogenic_prob}\n")

    ref_sequences, vep_ref, vep_alt = [], [], []
    vep_label_list, vep_score_list  = [], []
    expr_seqs, expr_vals            = [], []

    for i, (chrom_, start, end) in enumerate(windows):
        if verbose:
            print(f"  [{i+1}/{len(windows)}] {chrom_}:{start:,}-{end:,}", end="  ")
        try:
            # ── preprocess.py 의 create_variant_sequences 호출 ──────
            res = create_variant_sequences(
                chrom=chrom_,
                start=start,
                end=end,
                probs=probs,
                dataset="grch38",
            )

            ref_seq    = res["ref_seq"]
            benign_alt = res["var_seq"][f"var_{vep_benign_prob}"]
            patho_alt  = res["var_seq"][f"var_{vep_pathogenic_prob}"]
            n_snps     = len(res["snp_pos"])

            if verbose:
                print(f"snps={n_snps}, "
                      f"benign_subs={_count_substitutions(ref_seq, benign_alt)}, "
                      f"patho_subs={_count_substitutions(ref_seq, patho_alt)}")

            # (A) Perplexity 용 reference
            ref_sequences.append(ref_seq)

            # (B) VEP 쌍 — benign
            vep_ref.append(ref_seq)
            vep_alt.append(benign_alt)
            vep_label_list.append(0)
            vep_score_list.append(
                _count_substitutions(ref_seq, benign_alt) / max(len(ref_seq), 1)
            )

            # (B) VEP 쌍 — pathogenic
            vep_ref.append(ref_seq)
            vep_alt.append(patho_alt)
            vep_label_list.append(1)
            vep_score_list.append(
                _count_substitutions(ref_seq, patho_alt) / max(len(ref_seq), 1)
            )

            # (C) Gene Expression proxy (GC 기반 log-TPM)
            gc = _gc_content(ref_seq)
            expr_val = float(np.clip(gc * 12.0 + np.random.normal(0, 0.3), 0, 12))
            expr_seqs.append(ref_seq)
            expr_vals.append(expr_val)

            # (D) VCF 개인 시퀀스 추가 옵션
            if include_vcf:
                ind_seq = reconstruct_sequence(
                    chrom=chrom_, start=start, end=end,
                    sample=vcf_sample, vcf_path=vcf_path, ref_path=ref_path,
                )
                if ind_seq is not None and len(ind_seq) == len(ref_seq):
                    ref_sequences.append(ind_seq)
                    gc_ind = _gc_content(ind_seq)
                    expr_seqs.append(ind_seq)
                    expr_vals.append(
                        float(np.clip(gc_ind * 12.0 + np.random.normal(0, 0.3), 0, 12))
                    )

        except AssertionError as e:
            if verbose:
                print(f"\n    ⚠️  건너뜀 (fetch 실패): {e}")
            continue
        except Exception as e:
            if verbose:
                print(f"\n    ⚠️  건너뜀 (오류): {e}")
            continue

    # train / test 분할
    n = len(expr_seqs)
    n_train = max(1, int(n * train_ratio))
    idx_all = list(range(n))
    random.shuffle(idx_all)
    train_idx = idx_all[:n_train]
    test_idx  = idx_all[n_train:] if n_train < n else idx_all[:max(1, n_train // 2)]

    expr_seqs_arr = np.array(expr_seqs, dtype=object)
    expr_vals_arr = np.array(expr_vals, dtype=np.float32)

    out = {
        "ref_sequences":   ref_sequences,
        "vep_ref":         vep_ref,
        "vep_alt":         vep_alt,
        "vep_labels":      np.array(vep_label_list, dtype=int),
        "vep_scores":      np.array(vep_score_list, dtype=np.float32),
        "expr_train_seqs": list(expr_seqs_arr[train_idx]),
        "expr_train_vals": expr_vals_arr[train_idx],
        "expr_test_seqs":  list(expr_seqs_arr[test_idx]),
        "expr_test_vals":  expr_vals_arr[test_idx],
    }

    if verbose:
        _print_summary(out)

    return out


def build_evaluator_kwargs(
    chrom: str = CHROMOSOME_ID[0],
    scan_start: int = SEQ_START_IDX,
    scan_end: int = SEQ_END_IDX,
    seq_len: int = SEQ_LENGTH,
    stride: int = SEQ_STRIDE,
    vep_benign_prob: float = REPLACE_PROB[0],
    vep_pathogenic_prob: float = REPLACE_PROB[2],
    train_ratio: float = 0.7,
    include_vcf: bool = False,
    vcf_sample: str = VCF_SAMPLES[0],
    vcf_path: str = VCF_PATH,
    ref_path: str = REF_PATH,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    prepare_evaluation_data() 결과를
    run_full_aim3b_evaluation(**eval_kwargs) 에 바로 넘길 수 있게 반환.

    Usage
    -----
    from aim3b_data_prep import build_evaluator_kwargs
    from aim3b_evaluation_framework import run_full_aim3b_evaluation

    eval_kwargs = build_evaluator_kwargs()

    results = run_full_aim3b_evaluation(
        model=model, tokenizer=tokenizer, device=config.device,
        clients=clients, config=config, defenses=defenses,
        client_data=client_data, test_data=test_data,
        defense_config=defense_config, dp_type=dp_type,
        **eval_kwargs,
    )
    """
    return prepare_evaluation_data(
        chrom=chrom, scan_start=scan_start, scan_end=scan_end,
        seq_len=seq_len, stride=stride,
        vep_benign_prob=vep_benign_prob, vep_pathogenic_prob=vep_pathogenic_prob,
        train_ratio=train_ratio, include_vcf=include_vcf,
        vcf_sample=vcf_sample, vcf_path=vcf_path, ref_path=ref_path,
        seed=seed, verbose=verbose,
    )


def _print_summary(data: Dict) -> None:
    n_patho  = int(data["vep_labels"].sum())
    n_benign = len(data["vep_labels"]) - n_patho
    all_expr = np.concatenate([data["expr_train_vals"], data["expr_test_vals"]])
    print("\n" + "=" * 60)
    print("  DataPrep 완료 요약")
    print("=" * 60)
    print(f"  ref_sequences  : {len(data['ref_sequences'])} 개")
    print(f"  VEP 쌍         : {len(data['vep_ref'])} 개  "
          f"(pathogenic={n_patho}, benign={n_benign})")
    print(f"  vep_scores     : {data['vep_scores'].min():.4f} ~ "
          f"{data['vep_scores'].max():.4f}")
    print(f"  expr train     : {len(data['expr_train_seqs'])} 개")
    print(f"  expr test      : {len(data['expr_test_seqs'])} 개")
    print(f"  expr_vals      : {all_expr.min():.2f} ~ {all_expr.max():.2f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # run.py 와 동일한 설정으로 테스트
    eval_kwargs = build_evaluator_kwargs()

    print("✅ build_evaluator_kwargs() 완료")
    print(f"   ref_sequences[0][:40]: {eval_kwargs['ref_sequences'][0][:40]}...")
    print(f"   vep_labels           : {eval_kwargs['vep_labels']}")
    print(f"   expr_test_vals       : {eval_kwargs['expr_test_vals']}")
