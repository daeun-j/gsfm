"""
VCF-Based Federated Data Loader
================================

JSON 설정 파일을 기반으로 VCF에서 개인별 게놈 시퀀스를 추출하고
클라이언트 데이터를 구성하는 모듈.
"""

from typing import Dict, List, Tuple
from pathlib import Path
import numpy as np

from .preprocess import reconstruct_sequence, fetch_grch38_region
from .federated_config_loader import FederatedLearningConfig, SiteConfig


class FederatedDataLoader:
    """VCF 기반 Federated Learning 데이터 로더"""
    
    def __init__(self, config: FederatedLearningConfig):
        self.config = config
        self.client_data = {}  # 모든 client의 학습 데이터 (honest + malicious)
        self.test_data = {}    # MIA 평가용 member/non-member test
    
    def _load_sequences_for_sample(
        self,
        sample_id: str,
        site_config: SiteConfig,
        chromosome: str,
    ) -> List[str]:
        """
        개별 샘플에 대한 게놈 시퀀스 추출 (GFM 방식과 동일)
        
        Parameters
        ----------
        sample_id : str
            VCF 샘플 ID (e.g., "HG00096")
        site_config : SiteConfig
            사이트 설정
        chromosome : str
            염색체 번호
        
        Returns
        -------
        List[str]
            추출된 시퀀스 리스트
        """
        sequences = []
        
        start_idx = self.config.seq_start
        end_idx = self.config.seq_end
        seq_length = site_config.seq_length
        stride = site_config.stride
        
        print(f"  샘플 {sample_id}: ", end="", flush=True)
        
        pos = start_idx
        success_count = 0
        error_count = 0
        last_error = None
        
        while pos + seq_length <= end_idx:
            try:
                # GFM run.py의 방식과 동일하게 시퀀스 추출
                ind_seq = reconstruct_sequence(
                    chrom=chromosome,
                    start=pos,
                    end=pos + seq_length,
                    sample=sample_id,
                    vcf_path=self.config.vcf_path,
                    ref_path=self.config.ref_path,
                )
                
                # 시퀀스가 유효한지 확인
                # NOTE: reconstruct_sequence가 end를 inclusive로 처리하여
                # (end - start + 1) 길이를 반환할 수 있음
                if ind_seq is not None:
                    seq_len = len(ind_seq)
                    # 정확한 길이 또는 +1 길이 모두 허용
                    if seq_len == seq_length or seq_len == seq_length + 1:
                        # 길이가 +1이면 자르기
                        if seq_len == seq_length + 1:
                            ind_seq = ind_seq[:seq_length]
                        
                        sequences.append(ind_seq)
                        success_count += 1
                        if success_count % 10 == 0:
                            print(f".", end="", flush=True)
                
            except Exception as e:
                # 에러 기록 (첫 번째 에러만)
                error_count += 1
                if last_error is None:
                    last_error = str(e)
            
            pos += stride
        
        # 결과 출력
        if len(sequences) == 0 and last_error:
            print(f" ✗ 0 sequences (에러: {last_error[:100]})")
        else:
            print(f" {len(sequences)} sequences 추출 완료")
        
        return sequences
    
    def _load_sequences_for_site(
        self,
        site_config: SiteConfig,
    ) -> List[str]:
        """
        하나의 사이트(클라이언트)에 대한 모든 시퀀스 로드
        
        Parameters
        ----------
        site_config : SiteConfig
            사이트 설정
        
        Returns
        -------
        List[str]
            해당 사이트의 모든 시퀀스
        """
        all_sequences = []
        
        print(f"\n[{site_config.site_id}] 데이터 로딩 중...")
        print(f"  Region: {site_config.region}")
        print(f"  Samples: {', '.join(site_config.samples)}")
        
        for chromosome in site_config.chromosomes:
            for sample_id in site_config.samples:
                sequences = self._load_sequences_for_sample(
                    sample_id=sample_id,
                    site_config=site_config,
                    chromosome=chromosome,
                )
                all_sequences.extend(sequences)
        
        print(f"  총 {len(all_sequences)} sequences 로드 완료")
        return all_sequences
    
    def _create_test_data_for_site(
        self,
        site_id: str,
        train_sequences: List[str],
        site_config: SiteConfig,
    ) -> None:
        """
        테스트 데이터 생성 (member와 non-member) - GFM 방식
        
        Parameters
        ----------
        site_id : str
            사이트 ID
        train_sequences : List[str]
            학습 데이터 (이 중 일부를 member test로 사용)
        site_config : SiteConfig
            사이트 설정
        """
        # Member test sequences (학습 데이터의 마지막 10%)
        split_idx = int(0.9 * len(train_sequences))
        self.test_data[f"{site_id}_member"] = train_sequences[split_idx:]
        
        # Non-member sequences (reference genome의 다른 영역)
        # GFM run.py의 방식과 동일
        non_member_sequences = []
        chromosome = site_config.chromosomes[0]
        
        # 테스트용으로 학습 영역 밖의 다른 위치 사용
        test_start = self.config.seq_end + 100000
        test_end = test_start + 100000
        
        print(f"  Non-member 테스트 데이터 생성 중 (chr{chromosome}:{test_start}-{test_end})...", end="", flush=True)
        
        pos = test_start
        while pos + site_config.seq_length <= test_end and len(non_member_sequences) < 20:
            try:
                # GFM의 fetch_grch38_region 사용
                ref_seq = fetch_grch38_region(
                    chromosome,
                    pos,
                    pos + site_config.seq_length,
                )
                
                if ref_seq is not None and len(ref_seq) == site_config.seq_length:
                    non_member_sequences.append(ref_seq)
                    if len(non_member_sequences) % 5 == 0:
                        print(".", end="", flush=True)
                        
            except Exception as e:
                pass
            
            pos += site_config.seq_length
        
        print(f" {len(non_member_sequences)} sequences 생성 완료")
        
        self.test_data[f"{site_id}_non_member"] = non_member_sequences
    
    def load_all_data(self) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """
        모든 사이트의 데이터 로드
        
        Returns
        -------
        client_data : Dict[str, List[str]]
            클라이언트별 학습 데이터
        test_data : Dict[str, List[str]]
            클라이언트별 테스트 데이터 (member/non-member)
        """
        print(f"\n{'='*70}")
        print(f"Federated Data Loading Started")
        print(f"{'='*70}")
        
        # Member와 Non-member 사이트 분리
        # ========================================
        # 사이트 분류
        # ========================================
        # is_member=true: Honest Client (정상 클라이언트)
        # is_member=false: Malicious Client (악의적 클라이언트)
        # 
        # 둘 다 FL 학습에 참여하지만,
        # Malicious client는 학습 중 공격 수행 가능
        # ========================================
        
        member_sites = []
        non_member_sites = []
        
        for site_config in self.config.sites:
            if site_config.is_member:
                member_sites.append(site_config)
            else:
                non_member_sites.append(site_config)
        
        print(f"\n사이트 분류:")
        print(f"  Honest clients (is_member=true): {len(member_sites)}")
        print(f"  Malicious clients (is_member=false): {len(non_member_sites)}")
        print(f"  → 총 {len(self.config.sites)}개 사이트가 FL 학습에 참여\n")
        
        # Honest Client (is_member=true) 데이터 로드
        # Member와 Non-member 테스트 시퀀스 개수 (동일하게 설정)
        # Config에서 지정할 수 있고, 기본값은 20
        num_test_sequences = getattr(self.config, 'num_test_sequences', 20)
        
        for site_config in member_sites:
            # 사이트별 시퀀스 로드
            all_sequences = self._load_sequences_for_site(site_config)
            
            if len(all_sequences) == 0:
                print(f"  ⚠ WARNING: {site_config.site_id}에 시퀀스가 없습니다!")
                continue
            
            # ========================================
            # 올바른 데이터 분할:
            # 1. 전체 데이터를 Train(80%) / Hold-out(20%)로 분할
            # 2. Train(80%) 전체를 학습에 사용
            # 3. Member test: Train(80%)에서 샘플링 (학습에 사용됨!)
            # 4. Non-member test: Hold-out(20%)에서 샘플링 (학습 안 됨!)
            # ========================================
            
            # Train 80% / Hold-out 20% 분할
            split_idx = int(0.8 * len(all_sequences))
            train_sequences = all_sequences[:split_idx]      # 80% - 학습에 사용
            holdout_sequences = all_sequences[split_idx:]    # 20% - 학습 안 함
            
            print(f"  데이터 분할:")
            print(f"    전체: {len(all_sequences)} sequences")
            print(f"    Train (80%): {len(train_sequences)} sequences → 학습에 사용")
            print(f"    Hold-out (20%): {len(holdout_sequences)} sequences → 학습 안 함")
            
            # 클라이언트 학습 데이터: Train 전체 사용
            self.client_data[site_config.site_id] = train_sequences
            
            # Member test: Train에서 샘플링 (실제로 학습에 사용된 데이터)
            member_test_size = min(num_test_sequences, len(train_sequences))
            if member_test_size > 0:
                # Train의 마지막 member_test_size개를 member test로 사용
                # (또는 random sampling 가능)
                member_test_seqs = train_sequences[-member_test_size:]
            else:
                member_test_seqs = []
            
            self.test_data[f"{site_config.site_id}_member"] = member_test_seqs
            
            # Non-member test: Hold-out에서 사용 (학습에 전혀 사용 안 된 데이터)
            non_member_test_size = min(num_test_sequences, len(holdout_sequences))
            non_member_test_seqs = holdout_sequences[:non_member_test_size]
            
            self.test_data[f"{site_config.site_id}_non_member"] = non_member_test_seqs
            
            print(f"  최종 구성:")
            print(f"    Train: {len(train_sequences)} sequences (학습에 사용)")
            print(f"    Member test: {len(member_test_seqs)} sequences (Train에 포함됨 ✓)")
            print(f"    Non-member test: {len(non_member_test_seqs)} sequences (Hold-out, 학습 안 됨 ✓)")

        
        # ========================================
        # Malicious Client (is_member=False) 처리
        # ========================================
        # is_member=false = Malicious Client (악의적 클라이언트)
        # 
        # 특징:
        # 1. FL 학습에 **참여함** (정상 client처럼)
        # 2. 하지만 학습 중 공격 수행 가능:
        #    - Gradient leakage attack
        #    - Model poisoning
        #    - Backdoor insertion
        #    - Privacy inference attack
        # 3. 자체 member/non-member test로 다른 client의 privacy 공격
        # ========================================
        
        for site_config in non_member_sites:
            print(f"\n[{site_config.site_id}] ⚠️  Malicious Client (is_member=False)")
            print(f"  Region: {site_config.region}")
            print(f"  Samples: {', '.join(site_config.samples)}")
            print(f"  ⚠️  FL 학습에 참여하지만 공격 수행 가능")
            
            # Malicious client도 정상 데이터 로드
            all_sequences = self._load_sequences_for_site(site_config)
            
            if len(all_sequences) == 0:
                print(f"  ⚠ WARNING: {site_config.site_id}에 시퀀스가 없습니다!")
                continue
            
            print(f"  로드된 총 시퀀스: {len(all_sequences)}")
            
            # ========================================
            # Malicious client도 정상 client와 동일하게 80/20 분할
            # ========================================
            
            split_idx = int(0.8 * len(all_sequences))
            train_sequences = all_sequences[:split_idx]      # 80% - 학습
            holdout_sequences = all_sequences[split_idx:]    # 20% - 비학습
            
            print(f"  데이터 분할:")
            print(f"    전체: {len(all_sequences)} sequences")
            print(f"    Train (80%): {len(train_sequences)} sequences → FL 학습 참여")
            print(f"    Hold-out (20%): {len(holdout_sequences)} sequences → 학습 안 함")
            
            # ========================================
            # FL 학습 데이터 (정상 client와 동일하게 client_data에 저장)
            # ========================================
            self.client_data[site_config.site_id] = train_sequences
            print(f"  ✓ FL 학습 참여: {len(train_sequences)} sequences")
            print(f"    → 이 client는 학습 중 공격 수행 가능!")
            
            # ========================================
            # Member test: Train에서 샘플링
            # ========================================
            member_test_size = min(num_test_sequences, len(train_sequences))
            if member_test_size > 0:
                member_test_seqs = train_sequences[-member_test_size:]
            else:
                member_test_seqs = []
            
            self.test_data[f"{site_config.site_id}_member"] = member_test_seqs
            
            # ========================================
            # Non-member test: Hold-out에서
            # ========================================
            non_member_test_size = min(num_test_sequences, len(holdout_sequences))
            non_member_test_seqs = holdout_sequences[:non_member_test_size]
            
            self.test_data[f"{site_config.site_id}_non_member"] = non_member_test_seqs
            
            print(f"  공격용 Test 데이터:")
            print(f"    Member test: {len(member_test_seqs)} sequences (자신의 학습 데이터)")
            print(f"    Non-member test: {len(non_member_test_seqs)} sequences (Hold-out)")
            print(f"    → 다른 client의 privacy 공격에 사용 가능")
            
            # ========================================
            # Malicious client는 다른 client의 non-member로 추가 안 함
            # (자신의 데이터로만 공격)
            # ========================================
            print(f"  ⚠️  Malicious client는 다른 사이트의 non-member로 제공 안 함")
            print(f"      (자신의 데이터로만 공격 수행)")
        
        # Non-member 사이트가 없으면 reference genome 사용
        if len(non_member_sites) == 0:
            print(f"\n⚠ Non-member 사이트가 없습니다. Reference genome으로 non-member 생성...")
            
            for site_config in member_sites:
                self._create_reference_non_member(
                    site_id=site_config.site_id,
                    site_config=site_config,
                    num_sequences=num_test_sequences,  # Member와 동일한 개수
                )
        
        # 요약 출력
        print(f"\n{'='*70}")
        print(f"Data Loading Summary")
        print(f"{'='*70}")
        
        for site_id, sequences in self.client_data.items():
            member_test = len(self.test_data.get(f"{site_id}_member", []))
            non_member_test = len(self.test_data.get(f"{site_id}_non_member", []))
            print(f"{site_id}:")
            print(f"  Train: {len(sequences)} sequences")
            print(f"  Test (member): {member_test} sequences")
            print(f"  Test (non-member): {non_member_test} sequences")
        
        print(f"{'='*70}\n")
        
        return self.client_data, self.test_data
    
    def _create_reference_non_member(
        self,
        site_id: str,
        site_config: SiteConfig,
        num_sequences: int = 20,
    ) -> None:
        """
        Reference genome을 사용하여 non-member 테스트 데이터 생성
        (is_member=false 사이트가 없을 때만 사용)
        
        Parameters
        ----------
        site_id : str
            사이트 ID
        site_config : SiteConfig
            사이트 설정
        num_sequences : int
            생성할 non-member 시퀀스 개수 (기본값: 20)
        """
        non_member_sequences = []
        chromosome = site_config.chromosomes[0]
        
        # 테스트용으로 학습 영역 밖의 다른 위치 사용
        test_start = self.config.seq_end + 100000
        test_end = test_start + 100000
        
        print(f"  Reference non-member 생성 중 (chr{chromosome}:{test_start}-{test_end})...", end="", flush=True)
        
        pos = test_start
        while pos + site_config.seq_length <= test_end and len(non_member_sequences) < num_sequences:
            try:
                # GFM의 fetch_grch38_region 사용
                ref_seq = fetch_grch38_region(
                    chromosome,
                    pos,
                    pos + site_config.seq_length,
                )
                
                if ref_seq is not None and len(ref_seq) >= site_config.seq_length:
                    # 길이 조정
                    if len(ref_seq) > site_config.seq_length:
                        ref_seq = ref_seq[:site_config.seq_length]
                    non_member_sequences.append(ref_seq)
                    if len(non_member_sequences) % 5 == 0:
                        print(".", end="", flush=True)
                        
            except Exception as e:
                pass
            
            pos += site_config.seq_length
        
        print(f" {len(non_member_sequences)} sequences")
        
        self.test_data[f"{site_id}_non_member"] = non_member_sequences
    
    def get_client_data(self) -> Dict[str, List[str]]:
        """클라이언트 학습 데이터 반환"""
        if not self.client_data:
            raise ValueError("데이터가 로드되지 않았습니다. load_all_data()를 먼저 호출하세요.")
        return self.client_data
    
    def get_test_data(self) -> Dict[str, List[str]]:
        """테스트 데이터 반환"""
        if not self.test_data:
            raise ValueError("데이터가 로드되지 않았습니다. load_all_data()를 먼저 호출하세요.")
        return self.test_data


def load_federated_data_from_config(
    config: FederatedLearningConfig,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    JSON 설정 기반 데이터 로딩 (편의 함수)
    
    Parameters
    ----------
    config : FederatedLearningConfig
        설정 객체
    
    Returns
    -------
    client_data : Dict[str, List[str]]
        클라이언트별 학습 데이터
    test_data : Dict[str, List[str]]
        테스트 데이터
    """
    loader = FederatedDataLoader(config)
    return loader.load_all_data()
