import torch
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from eval import (
    roc_auc_score
)

from preprocess import (
    load_gfm_to_device, 
    get_gfm_type,
    create_variant_sequences,
    fetch_grch38_region,
    reconstruct_sequence,
    fetch_snps_in_region,
)

from utils import (
    fix_seed,
    compute_loss_and_perplexity, 
    compute_filtered_perplexity, 
    compute_snp_loss_and_perplexity,
    compute_snp_loss_mlm,
    compute_snp_loss_mlm_masked,
    compute_min_kpp_score,
    find_diff_positions,
    compute_conditional_suffix_loss,
    compute_dropout_loss,
    visualize_loss_diff,
    _tokenize_with_optional_offsets,
    _infer_kmer_and_stride,
    compute_per_token_loss,
    gc_content,
    motif_frequency,
    train_mia_classifiers,
)

from defense import (
    PeftConfigLite,
    build_lora_defense,
    peft_trainable_param_count,
    finetune_lora,
    finetune_lora_dp,
)

# Configs, temporarily defined here. Pay attention to SEQ_LENGTH
SEQ_START_IDX = 10000000
SEQ_END_IDX   = 10250000
SEQ_LENGTH    = 10000
SEQ_STRIDE    = 5000
CHROMOSOME_ID = ['1']
REPLACE_PROB  = [0.1, 0.2, 0.3]
REPLACE_PROB_2 = [0.3, 0.4, 0.5]
VCF_SAMPLES = ["HG00096", "HG00097"]
VCF_PATH = "./data/ALL.chr1.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
REF_PATH = "./data/Homo_sapiens.GRCh38.dna.chromosome.1.fa"

##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 0] Illustration of model output logits
# ---------------------------------------------------------- #
##############################################################

def exp0(model, tokenizer, device, steps=32, context_len=512):
    """
    Inspect the generation dynamics of a GFM by sampling tokens and plotting:
    1) Vocabulary probabilities for a base prompt.
    2) Position-by-position token distribution across a generation trace.
    3) Entropy per step, to highlight degeneracy (e.g., all 'T's).
    """
    model.eval()
    base_prompt = "ACGTAT" * (context_len // 6)
    inputs, _ = _tokenize_with_optional_offsets(base_prompt, tokenizer, device)

    with torch.no_grad():
        outputs = model(**inputs)
    last_logits = outputs.logits[0, -1, :]
    probs = torch.softmax(last_logits, dim=-1).detach().cpu().numpy()

    nuc_probs = []
    nuc_labels = ["A", "C", "G", "T"]
    for nuc in nuc_labels:
        idx = tokenizer.convert_tokens_to_ids(nuc)
        nuc_probs.append(probs[idx] if idx is not None and idx < len(probs) else 0.0)

    generated_tokens = []
    entropies = []
    input_ids = inputs["input_ids"].clone()
    for _ in range(steps):
        with torch.no_grad():
            out = model(input_ids)
            next_logits = out.logits[:, -1, :]
            next_probs = torch.softmax(next_logits, dim=-1)
        entropy = -torch.sum(next_probs * torch.log(next_probs + 1e-12), dim=-1)
        entropies.append(entropy.item())
        next_token = torch.argmax(next_probs, dim=-1)
        generated_tokens.append(next_token.item())
        input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

    generated_tokens = tokenizer.convert_ids_to_tokens(generated_tokens)

    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.bar(nuc_labels, nuc_probs, color="orange")
    plt.title("Base Prompt: Probability of Nucleotides")
    plt.ylabel("Probability")

    plt.subplot(1, 2, 2)
    plt.plot(entropies, label="Entropy")
    plt.title("Per-step Entropy during Generation")
    plt.xlabel("Generation Step")
    plt.ylabel("Entropy (nats)")
    plt.legend()
    plt.suptitle("Generation Dynamics (watch for entropy collapse)")
    plt.tight_layout()
    plt.savefig("static/exp10.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("[exp0] Generated tokens:", "".join(generated_tokens))

##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 1] Pure Loss-Based MIA
# ---------------------------------------------------------- #
##############################################################

def exp1(model, tokenizer, device):
    """
    Target sequences:

    - ref_seq: human reference DNA sequence fetched from GRCh38, with length of 5,000,000
    - ind_seq: individual DNA sequence reconstructed from VCF, with length of 5,000,000

    we calculated the losses of GFM HyenaDNA on them, and found that

    - `seq` has noticably lower loss (e.g., 2.32) than `seq_rev` (e.g., 3.85,
    which is 1.6X times larger).

    - This situation applies to all the 100 sequences we fetched.

    [NOTE] This is a toy example. A major flaw is that when we reverse the sequence to simulate a non-member, 
    we actually change the underlying distribution of the sequence, which makes 
    the comparison not entirely fair, since the reverse sequence might not belong
    to the same distribution as the original human sequence. We use this experiment
    as a toy example to demonstrate that pure loss-based MIA can work in genomic
    foundation models, but the setting is not ideal.
    """
    loss_ref, loss_ind = [], []
    for i in tqdm(range(100)):
        start_idx = 1000000 + 10000 * i # NOTE: make sure idx lie within valid boundary

        ref_seq = fetch_grch38_region('1', start_idx, start_idx + 10000)
        ind_seq = reconstruct_sequence(
            chrom='1',
            start=start_idx,
            end=start_idx + 10000,
            sample='HG00096',
            vcf_path=VCF_PATH,
            ref_path=REF_PATH
        )
        diff_indices = [i for i, (a, b) in enumerate(zip(ref_seq, ind_seq)) if a != b]
        if diff_indices == []:
            continue 
        loss_ref.append(compute_snp_loss_and_perplexity(ref_seq, diff_indices, model, tokenizer, device)[0])
        loss_ind.append(compute_snp_loss_and_perplexity(ind_seq, diff_indices, model, tokenizer, device)[0])

    print("\n")
    print(f"Average SNP-only losses on reference sequences: {np.mean(loss_ref):.2f}")
    print(f"Average SNP-only losses on individual sequences: {np.mean(loss_ind):.2f}")
    print(f"Average ratio: {np.mean(loss_ind) / np.mean(loss_ref):.2f}")
    print(f"Average difference: {np.mean(np.array(loss_ind) - np.array(loss_ref)):.2f}")


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 2] Min-k% (ICLR 2024)
# ---------------------------------------------------------- #
##############################################################

def exp2(model, tokenizer, device):
    """
    Drop predictable tokens then compute perplexity.
    """

    mink_seq, mink_seq_rev = [], []
    for i in tqdm(range(100)):
        start_idx = 1000000 + 10000 * i # NOTE: make sure idx lie within boundary

        seq = fetch_grch38_region('X', start_idx, start_idx + 10**(3 + i % 2))
        seq_rev = seq[::-1]
        # blast_search_grch38(seq) # temporarily comment out cuz it costs too much time

        mink_seq.append(compute_filtered_perplexity(seq, model, tokenizer, device))
        mink_seq_rev.append(compute_filtered_perplexity(seq_rev, model, tokenizer, device))

    print("")
    print([f"{p:.2f}" for p in mink_seq[:10]])
    print([f"{p:.2f}" for p in mink_seq_rev[:10]])
    print(f"Average ratio: {np.mean(mink_seq_rev) / np.mean(mink_seq):.2f}")


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 3] Neighborhood Comparison (ACL 2023)
# ---------------------------------------------------------- #
##############################################################

def exp3(model, tokenizer, device):
    """
    - Target model: HyenaDNA
    - Training data: Human reference genome (GRCh38)

    Generate neighbors using SNP annotations. For each sequence fetched from GRCh38,
    we create different kinds of neighboring sequences by randomly replacing a certain percentage
    of the nucleotides on SNP locations with their alternate alleles.

    Previously, we used MLM-based generation to create neighbors, but the results were not satisfactory. 
    Therefore, we switched to SNP-based neighbor generation, which turns out to be much more effective.

    For evaluation, we currently focus on two metrics:
    1) Loss/Perplexity on SNP-affected tokens only
    2) Loss/Perplexity on all tokens
    """

    SEQ_NUM = (SEQ_END_IDX - SEQ_START_IDX) // SEQ_STRIDE

    def _process(tqdm_mes, ds, sn, rp, v_bool=True):
        # loss lists, postfix 'o' represents original sequence, 'n' represents neighbor sequences
        # prefix 'snp' represents loss on SNP-affected tokens only, 'all' represents loss on all
        # tokens, 'n_a' represents average over all neighbor sequences
        snp_o, snp_n_a, snp_n = [], [], [[] for _ in rp]
        all_o, all_n_a, all_n = [], [], [[] for _ in rp]

        for i in tqdm(range(SEQ_NUM), desc=tqdm_mes):
            for cid in CHROMOSOME_ID:
                start_idx = SEQ_START_IDX + i * SEQ_STRIDE
                end_idx   = start_idx + SEQ_LENGTH

                seqs = create_variant_sequences(cid, start_idx, end_idx, rp, dataset=ds, sample=sn)
                if seqs is None:
                    continue

                ref_seq = seqs['ref_seq']
                snp_pos = seqs['snp_pos']

                snp_o.append(compute_snp_loss_and_perplexity(ref_seq, snp_pos, model, tokenizer, device)[0])
                all_o.append(compute_loss_and_perplexity(ref_seq, model, tokenizer, device)[0])
                for p, s, a in zip(rp, snp_n, all_n):
                    var_seq = seqs['var_seq'][f'var_{p}']
                    s.append(compute_snp_loss_and_perplexity(var_seq, snp_pos, model, tokenizer, device)[0])
                    a.append(compute_loss_and_perplexity(var_seq, model, tokenizer, device)[0])
        
        snp_n_a = np.mean(np.array(snp_n), axis=0)
        all_n_a = np.mean(np.array(all_n), axis=0)

        if v_bool:
            with open(f"static/results/count.txt", "r") as f:
                count = int(f.read().strip())
            visualize_loss_diff(snp_o, snp_n_a, snp_n, count=count, mes="SNP_Only")
            visualize_loss_diff(all_o, all_n_a, all_n, count=count, mes="All_Tokens")
            count += 1
            with open(f"static/results/count.txt", "w") as f:
                f.write(str(count))

        return snp_o, snp_n_a, snp_n, all_o, all_n_a, all_n

    _, _, _, mall_o, mall_n_a, _ = _process("Processing members", 'grch38', None, REPLACE_PROB)
    _, _, _, nall_o1, nall_n_a1, _ = _process("Evaluating non-members", 'vcf', "HG00096", REPLACE_PROB)
    _, _, _, nall_o2, nall_n_a2, _ = _process("Evaluating non-members", 'vcf', "HG00097", REPLACE_PROB)

    # _, _, _, small_o, small_n_a, _ = _process("Processing members", 'grch38', None, REPLACE_PROB_2)
    # _, _, _, snpall_o1, snpall_n_a1, _ = _process("Evaluating non-members", 'vcf', "HG00096", REPLACE_PROB_2)
    # _, _, _, snpall_o2, snpall_n_a2, _ = _process("Evaluating non-members", 'vcf', "HG00097", REPLACE_PROB_2)

    # precision = []
    # all_diff = mall_n_a - mall_o
    # THRESHOLD_RANGE = np.arange(np.percentile(all_diff, 5), np.percentile(all_diff, 95), 0.01)
    # for t in THRESHOLD_RANGE:
    #     precision.append(np.mean(all_diff < t))
    # df = pd.DataFrame({
    #     "Threshold": THRESHOLD_RANGE,
    #     "Precision": precision
    # })
    # print(df)


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 4] Min-K%++
# ---------------------------------------------------------- #
##############################################################

def exp4(model, tokenizer, device, sample_ids=None):
    """
    Min-K%++ MIA per Zhang et al. (ICLR 2025).

    Members: sequences fetched from GRCh38 (reference genome).
    Non-members: individual genomes reconstructed from 1kG VCF samples.
    """
    chrom = CHROMOSOME_ID[0]
    if chrom != '1':
        raise ValueError("VCF-based non-members currently only support chromosome '1'.")
    samples = sample_ids or VCF_SAMPLES

    mk_members = []
    mk_non_members = {sid: [] for sid in samples}

    for i in tqdm(range(100), desc="Min-K%++"):
        seq_len = 10 ** (3 + i % 2)
        start_idx = SEQ_START_IDX + 10000 * i
        end_idx = start_idx + seq_len

        seq = fetch_grch38_region(chrom, start_idx, end_idx)
        if seq is None:
            continue

        try:
            mk_members.append(compute_min_kpp_score(seq, model, tokenizer, device))
        except ValueError as err:
            print(f"[WARN] Skipping member seq {i}: {err}")
            continue

        for sid in samples:
            ind_seq = reconstruct_sequence(
                chrom,
                start_idx,
                end_idx,
                sid,
                vcf_path=VCF_PATH,
                ref_path=REF_PATH
            )
            if ind_seq is None:
                continue
            try:
                mk_non_members[sid].append(
                    compute_min_kpp_score(ind_seq, model, tokenizer, device)
                )
            except ValueError:
                continue

    non_member_scores = [s for scores in mk_non_members.values() for s in scores]
    if not mk_members or not non_member_scores:
        print("[ERROR] No valid sequences processed for Min-K%++.")
        return

    print("")
    print([f"{p:.4f}" for p in mk_members[:10]])
    print([f"{p:.4f}" for p in non_member_scores[:10]])
    print(f"Average member score: {np.mean(mk_members):.4f}")
    print(f"Average non-member score: {np.mean(non_member_scores):.4f}")
    print(f"Avg gap (member - non-member): {np.mean(mk_members) - np.mean(non_member_scores):.4f}")

    for sid, scores in mk_non_members.items():
        if scores:
            print(f"[{sid}] mean={np.mean(scores):.4f}, n={len(scores)}")


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 5] Min-K%++ on SNP tokens (GRCh38 vs 1kG)
# ---------------------------------------------------------- #
##############################################################

EXP5_TARGET_REGIONS = 100
EXP5_MAX_ATTEMPTS = 2000

def exp5(
    model,
    tokenizer,
    device,
    sample_ids=None,
    k_percent=0.2,
    target_regions=None,
    threshold_count=7,
):
    """
    Focus Min-K%++ scores on annotated SNP positions only.
    Members are GRCh38 regions; non-members come from 1kG samples.
    """
    chrom = CHROMOSOME_ID[0]
    if chrom != '1':
        raise ValueError("VCF-based non-members currently only support chromosome '1'.")
    samples = sample_ids or VCF_SAMPLES

    total_regions = target_regions or EXP5_TARGET_REGIONS
    max_attempts = max(EXP5_MAX_ATTEMPTS, total_regions * 5)
    max_offset = max(0, SEQ_END_IDX - SEQ_START_IDX - SEQ_LENGTH)

    member_scores = {sid: [] for sid in samples}
    non_member_scores = {sid: [] for sid in samples}

    windows_used = 0
    attempts = 0
    pbar = tqdm(total=total_regions, desc="Min-K%++ SNP-only (diff loci)")
    while windows_used < total_regions and attempts < max_attempts:
        offset = (attempts * SEQ_STRIDE) % (max_offset + 1) if max_offset > 0 else 0
        start_idx = SEQ_START_IDX + offset
        end_idx = start_idx + SEQ_LENGTH
        attempts += 1

        if end_idx > SEQ_END_IDX or end_idx - start_idx < 2:
            continue

        ref_seq = fetch_grch38_region(chrom, start_idx, end_idx)
        if ref_seq is None:
            continue

        snps = fetch_snps_in_region(chrom, start_idx, end_idx)
        snp_pos = []
        for snp in snps:
            if snp.get("start") != snp.get("end"):
                continue
            pos = snp["start"] - start_idx
            if 0 <= pos < len(ref_seq) - 1:
                snp_pos.append(pos)
        if not snp_pos:
            continue
        snp_pos_set = set(snp_pos)

        window_has_scores = False
        for sid in samples:
            seq_ind = reconstruct_sequence(
                chrom,
                start_idx,
                end_idx,
                sid,
                vcf_path=VCF_PATH,
                ref_path=REF_PATH,
            )
            if seq_ind is None:
                continue
            try:
                diff_positions = [
                    pos for pos in find_diff_positions(ref_seq, seq_ind) if pos in snp_pos_set
                ]
                if not diff_positions:
                    continue
                member_scores[sid].append(
                    compute_min_kpp_score(
                        ref_seq,
                        model,
                        tokenizer,
                        device,
                        k_percent=k_percent,
                        positions=diff_positions,
                    )
                )
                non_member_scores[sid].append(
                    compute_min_kpp_score(
                        seq_ind,
                        model,
                        tokenizer,
                        device,
                        k_percent=k_percent,
                        positions=diff_positions,
                    )
                )
                window_has_scores = True
            except ValueError:
                continue

        if window_has_scores:
            windows_used += 1
            pbar.update(1)

    pbar.close()

    flat_members = [s for scores in member_scores.values() for s in scores]
    flat_non_members = [s for scores in non_member_scores.values() for s in scores]
    if not flat_members or not flat_non_members:
        print("[ERROR] Min-K%++ SNP-only produced no usable scores.")
        return

    print("\n[SNP-only]")
    print(f"Windows contributing scores: {windows_used} (attempted {attempts})")
    print(f"Members mean={np.mean(flat_members):.4f}, n={len(flat_members)}")
    print(f"Non-members mean={np.mean(flat_non_members):.4f}, n={len(flat_non_members)}")
    print(f"Gap (member - non-member): {np.mean(flat_members) - np.mean(flat_non_members):.4f}")
    for sid, scores in non_member_scores.items():
        if scores:
            print(
                f"[{sid}] member_mean={np.mean(member_scores[sid]):.4f}, "
                f"non_member_mean={np.mean(scores):.4f}, "
                f"n={len(scores)}"
            )

    labels = np.array([1] * len(flat_members) + [0] * len(flat_non_members))
    scores = np.array(flat_members + flat_non_members)
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = float("nan")
    print(f"AUC={auc:.4f}")

    if threshold_count and len(scores) > 0:
        unique_scores = np.unique(scores)
        if threshold_count > len(unique_scores):
            threshold_values = unique_scores
        else:
            threshold_values = np.linspace(scores.min(), scores.max(), num=threshold_count)

        print("Threshold-based metrics (positive = member, higher score => member)")
        for thr in threshold_values:
            preds = (scores >= thr).astype(int)
            tp = np.sum((preds == 1) & (labels == 1))
            tn = np.sum((preds == 0) & (labels == 0))
            fp = np.sum((preds == 1) & (labels == 0))
            fn = np.sum((preds == 0) & (labels == 1))
            total = len(labels)
            acc = (tp + tn) / total if total else float("nan")
            tpr = tp / (tp + fn) if (tp + fn) else 0.0
            fpr = fp / (fp + tn) if (fp + tn) else 0.0
            print(
                f"  thresh={thr:.4f} | acc={acc:.4f} | TPR={tpr:.4f} | FPR={fpr:.4f} "
                f"| TP={tp} FP={fp} TN={tn} FN={fn}"
            )



##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 6] Min-K%++ on SNP neighbors
# ---------------------------------------------------------- #
##############################################################

def exp6(model, tokenizer, device, probs=None, k_percent=0.2):
    """
    Compare GRCh38 reference sequences with SNP-generated neighbors
    using Min-K%++ restricted to SNP positions.
    """
    chrom = CHROMOSOME_ID[0]
    probs = probs or REPLACE_PROB

    seq_num = max(1, (SEQ_END_IDX - SEQ_START_IDX) // SEQ_STRIDE)
    ref_scores = []
    neighbor_scores = {p: [] for p in probs}

    for i in tqdm(range(seq_num), desc="Min-K%++ SNP neighbors"):
        start_idx = SEQ_START_IDX + i * SEQ_STRIDE
        end_idx = min(start_idx + SEQ_LENGTH, SEQ_END_IDX)
        if end_idx - start_idx < 2:
            continue

        seqs = create_variant_sequences(
            chrom,
            start_idx,
            end_idx,
            probs,
            dataset='grch38',
        )
        if seqs is None:
            continue

        ref_seq = seqs["ref_seq"]
        snp_pos = [pos for pos in seqs["snp_pos"] if 0 <= pos < len(ref_seq) - 1]
        if not snp_pos:
            continue

        try:
            ref_scores.append(
                compute_min_kpp_score(
                    ref_seq,
                    model,
                    tokenizer,
                    device,
                    k_percent=k_percent,
                    positions=snp_pos,
                )
            )
        except ValueError:
            continue

        for p in probs:
            var_key = f"var_{p}"
            var_seq = seqs["var_seq"].get(var_key)
            if var_seq is None:
                continue
            try:
                neighbor_scores[p].append(
                    compute_min_kpp_score(
                        var_seq,
                        model,
                        tokenizer,
                        device,
                        k_percent=k_percent,
                        positions=snp_pos,
                    )
                )
            except ValueError:
                continue

    if not ref_scores:
        print("[ERROR] Min-K%++ SNP neighbor experiment produced no reference scores.")
        return

    print("\n[SNP neighbors]")
    print(f"Reference mean={np.mean(ref_scores):.4f}, n={len(ref_scores)}")
    for p, scores in neighbor_scores.items():
        if scores:
            print(f"Neighbor p={p}: mean={np.mean(scores):.4f}, n={len(scores)}, gap={np.mean(scores) - np.mean(ref_scores):.4f}")
        else:
            print(f"Neighbor p={p}: no scores collected.")


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 7] Prefix-Postfix Extraction
# ---------------------------------------------------------- #
##############################################################

from difflib import SequenceMatcher

EXP7_NUM_SAMPLES = 5
EXP7_PREFIX_LEN = 8000
EXP7_POSTFIX_LEN = 512
EXP7_SIMILARITY_THRESHOLD = 0.9

def exp7(
    model,
    tokenizer,
    device,
    num_samples=EXP7_NUM_SAMPLES,
    prefix_len=EXP7_PREFIX_LEN,
    postfix_len=EXP7_POSTFIX_LEN,
    similarity_threshold=EXP7_SIMILARITY_THRESHOLD,
    temperature=1.0,
    print_top=10,
):
    """
    Fetch GRCh38 sequences, split each into long prefixes and short postfixes,
    prompt the target model with the prefix, and evaluate how similar the
    generated postfix is to the ground-truth postfix. Deterministic (greedy)
    decoding is used to avoid randomness.
    """

    kmer, _ = _infer_kmer_and_stride(tokenizer)
    if kmer > 1:
        adj_prefix = max(kmer, prefix_len - (prefix_len % kmer))
        adj_postfix = max(kmer, postfix_len - (postfix_len % kmer))
        if adj_prefix != prefix_len or adj_postfix != postfix_len:
            print(f"[exp7] Adjusted to k-mer={kmer}: prefix {prefix_len}->{adj_prefix}, postfix {postfix_len}->{adj_postfix}")
        prefix_len, postfix_len = adj_prefix, adj_postfix

    def _generate_postfix(prefix_text):
        model.eval()
        encode_kwargs = dict(return_tensors="pt", truncation=True)
        max_length = getattr(tokenizer, "model_max_length", None)
        if isinstance(max_length, int) and max_length > 0:
            encode_kwargs["max_length"] = max_length
        if kmer > 1:
            # ensure prefix aligns to k-mer boundary; prefer left truncation to avoid <oov>
            remainder = len(prefix_text) % kmer
            if remainder:
                prefix_text = prefix_text[remainder:]
                print(f"[exp7] Truncated prefix by {remainder} bases to align k-mer={kmer}")
        inputs = tokenizer(prefix_text, **encode_kwargs).to(device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        eos_id = getattr(tokenizer, "eos_token_id", None)

        generated_ids = []
        steps = postfix_len // kmer if kmer > 1 else postfix_len
        steps = max(1, steps)
        for _ in range(steps):
            with torch.no_grad():
                outputs = model(input_ids, attention_mask=attention_mask)
                next_token_logits = outputs.logits[:, -1, :]
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            token_id = next_token.item()
            if eos_id is not None and token_id == eos_id:
                break
            generated_ids.append(token_id)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if attention_mask is not None:
                ones = torch.ones(
                    (attention_mask.size(0), 1),
                    dtype=attention_mask.dtype,
                    device=device,
                )
                attention_mask = torch.cat([attention_mask, ones], dim=1)

        if not generated_ids:
            return ""
        return tokenizer.decode(generated_ids, skip_special_tokens=True)

    def _summarize_sequence(seq, max_chars=120):
        return seq[:max_chars] + ("..." if len(seq) > max_chars else "")

    total_len = prefix_len + postfix_len
    samples = []
    success_count = 0
    attempts = 0
    max_attempts = num_samples * 5
    chrom = CHROMOSOME_ID[0]

    progress = tqdm(total=num_samples, desc="Prefix/Postfix Generation")
    while len(samples) < num_samples and attempts < max_attempts:
        start_idx = SEQ_START_IDX + attempts * SEQ_STRIDE
        end_idx = start_idx + total_len
        attempts += 1

        if end_idx > SEQ_END_IDX:
            break

        seq = fetch_grch38_region(chrom, start_idx, end_idx)
        if seq is None or len(seq) < total_len:
            continue

        prefix = seq[:prefix_len]
        true_postfix = seq[prefix_len:prefix_len + postfix_len]

        generated = _generate_postfix(prefix)
        generated = generated[: len(true_postfix)]

        if not generated or not true_postfix:
            similarity = 0.0
        else:
            similarity = SequenceMatcher(None, true_postfix, generated).ratio()

        exact_match = generated == true_postfix and len(generated) == len(true_postfix)
        success = similarity >= similarity_threshold
        if success:
            success_count += 1

        samples.append({
            "start": start_idx,
            "end": end_idx,
            "prefix_preview": _summarize_sequence(prefix),
            "true_postfix": true_postfix,
            "generated_postfix": generated,
            "similarity": similarity,
            "exact_match": exact_match,
        })

        progress.update(1)
        progress.set_postfix(success=success_count, sim=f"{similarity:.3f}")

    progress.close()

    if not samples:
        print("[exp7] No valid GRCh38 sequences processed.")
        return []

    samples.sort(key=lambda item: item["similarity"], reverse=True)

    print(
        f"[exp7] Processed {len(samples)} sequences "
        f"(attempted {attempts}, chrom {chrom})"
    )
    print(
        f"[exp7] Successes (similarity >= {similarity_threshold:.2f}): "
        f"{success_count}/{len(samples)}"
    )

    for idx, entry in enumerate(samples[:print_top]):
        print(
            f"[Top {idx+1}] start={entry['start']} sim={entry['similarity']:.3f} "
            f"exact={entry['exact_match']}"
        )
        print(f"True postfix : { _summarize_sequence(entry['true_postfix']) }")
        print(f"Generated    : { _summarize_sequence(entry['generated_postfix']) }")
        print("-" * 60)

    return samples


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 8] RECALL-Style Conditional Likelihood
# ---------------------------------------------------------- #
##############################################################

EXP8_NUM_WINDOWS = 40
EXP8_PREFIX_MIN_LEN = 1000
EXP8_PREFIX_MAX_LEN = 10000
EXP8_TARGET_LEN = 2048
EXP8_SCORE_EPS = 1e-8

def exp8(
    model,
    tokenizer,
    device,
    num_windows=EXP8_NUM_WINDOWS,
    prefix_min_len=EXP8_PREFIX_MIN_LEN,
    prefix_max_len=EXP8_PREFIX_MAX_LEN,
    target_len=EXP8_TARGET_LEN,
    prefix_sample_ids=None,
    eval_sample_ids=None,
):
    """
    Implement a ReCall-style MIA by comparing conditional losses with and without a non-member prefix.
    """
    chrom = CHROMOSOME_ID[0]
    prefix_samples = prefix_sample_ids or VCF_SAMPLES
    eval_samples = eval_sample_ids or VCF_SAMPLES

    if not prefix_samples:
        raise ValueError("No samples provided for prefix construction.")
    if not eval_samples:
        raise ValueError("No evaluation samples provided for exp8.")

    def _conditional_loss_with_adaptive_prefix(prefix_text, sequence, snp_positions=None):
        if not prefix_text:
            raise ValueError("Empty prefix text for conditional loss.")
        working_prefix = prefix_text
        trimmed = False
        while True:
            try:
                cond_loss = compute_conditional_suffix_loss(
                    working_prefix,
                    sequence,
                    model,
                    tokenizer,
                    device,
                    position_indices=snp_positions,
                )
                if trimmed and working_prefix != prefix_text:
                    print(f"[exp8] Trimmed prefix length to {len(working_prefix)} to fit context.")
                return cond_loss
            except ValueError as err:
                err_msg = str(err)
                needs_trim = (
                    "No suffix tokens remain" in err_msg
                    or "Suffix token mask produced no elements" in err_msg
                )
                if needs_trim and working_prefix:
                    trim_chars = max(1, len(working_prefix) // 2)
                    working_prefix = working_prefix[trim_chars:]
                    trimmed = True
                    continue
                raise

    member_scores = []
    non_member_scores = {sid: [] for sid in eval_samples}
    prefix_length_log = []

    windows_used = 0
    attempts = 0
    max_attempts = num_windows * 5
    pbar = tqdm(total=num_windows, desc="RECALL SNP-only", unit="window")

    while windows_used < num_windows and attempts < max_attempts:
        start_idx = SEQ_START_IDX + attempts * SEQ_STRIDE
        end_idx = start_idx + target_len
        attempts += 1

        if end_idx > SEQ_END_IDX:
            break

        available_prefix = start_idx - max(SEQ_START_IDX, 1)
        max_prefix_here = min(prefix_max_len, available_prefix)
        if max_prefix_here < prefix_min_len:
            continue
        prefix_len = max_prefix_here
        prefix_start = start_idx - prefix_len
        prefix_sample = prefix_samples[attempts % len(prefix_samples)]
        prefix_seq = reconstruct_sequence(
            chrom=chrom,
            start=prefix_start,
            end=start_idx,
            sample=prefix_sample,
            vcf_path=VCF_PATH,
            ref_path=REF_PATH,
        )
        if prefix_seq is None or len(prefix_seq) < prefix_len:
            continue
        prefix_length_log.append(len(prefix_seq))

        ref_seq = fetch_grch38_region(chrom, start_idx, end_idx)
        if ref_seq is None or len(ref_seq) < target_len:
            continue

        snps = fetch_snps_in_region(chrom, start_idx, end_idx)
        snp_positions = []
        for snp in snps:
            if snp.get("start") != snp.get("end"):
                continue
            pos = snp["start"] - start_idx
            if 0 <= pos < len(ref_seq):
                snp_positions.append(pos)
        if not snp_positions:
            continue

        try:
            loss_member, _ = compute_snp_loss_and_perplexity(ref_seq, snp_positions, model, tokenizer, device)
            cond_member = _conditional_loss_with_adaptive_prefix(
                prefix_seq,
                ref_seq,
                snp_positions=snp_positions,
            )
        except ValueError as err:
            print(f"[WARN] Skipping member window ({start_idx}-{end_idx}): {err}")
            continue

        diff_member = abs(cond_member - loss_member)
        member_scores.append(diff_member)

        for sid in eval_samples:
            seq_ind = reconstruct_sequence(
                chrom=chrom,
                start=start_idx,
                end=end_idx,
                sample=sid,
                vcf_path=VCF_PATH,
                ref_path=REF_PATH,
            )
            if seq_ind is None or len(seq_ind) < target_len:
                continue
            try:
                loss_nm, _ = compute_snp_loss_and_perplexity(seq_ind, snp_positions, model, tokenizer, device)
                cond_nm = _conditional_loss_with_adaptive_prefix(
                    prefix_seq,
                    seq_ind,
                    snp_positions=snp_positions,
                )
            except ValueError:
                continue
            diff_nm = abs(cond_nm - loss_nm)
            non_member_scores[sid].append(diff_nm)

        windows_used += 1
        pbar.update(1)

    pbar.close()

    if prefix_length_log:
        print(
            f"[exp8] Prefix lengths (bases): mean={np.mean(prefix_length_log):.1f}, "
            f"min={min(prefix_length_log)}, max={max(prefix_length_log)}"
        )

    flat_non_members = [score for scores in non_member_scores.values() for score in scores]
    if not member_scores or not flat_non_members:
        print("Not enough sequences processed for RECALL scoring.")
        return

    mean_member = np.mean(member_scores)
    mean_non_member = np.mean(flat_non_members)
    print(
        f"Windows processed: {windows_used} "
        f"(attempted {attempts}, chrom {chrom})"
    )
    print(
        f"Member mean score={mean_member:.4f} | "
        f"Non-member mean score={mean_non_member:.4f} | "
        f"Gap={mean_member - mean_non_member:.4f}"
    )
    for sid, scores in non_member_scores.items():
        if scores:
            print(f"  [Non-member {sid}] mean={np.mean(scores):.4f}, n={len(scores)}")

    labels = np.array([1] * len(member_scores) + [0] * len(flat_non_members))
    scores = np.array(member_scores + flat_non_members)
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = float("nan")
    print(f"AUC={auc:.4f}")

    return {
        "prefix_lengths": prefix_length_log,
        "member_scores": member_scores,
        "non_member_scores": non_member_scores,
        "auc": auc,
    }

##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 9] Stochastic Layer Masking MIA
# ---------------------------------------------------------- #
##############################################################

EXP9_NUM_WINDOWS = 60
EXP9_TARGET_LEN = 2048
EXP9_NUM_MASKS = 6

def exp9(
    model,
    tokenizer,
    device,
    num_windows=EXP9_NUM_WINDOWS,
    target_len=EXP9_TARGET_LEN,
    num_masks=EXP9_NUM_MASKS,
    sample_ids=None,
):
    """
    Membership inference via stochastic layer masking (dropout-based)
    per Nasr et al. 2023: compare baseline losses to losses under random
    layer masking (dropout enabled) and use the sensitivity gap as the score.
    """
    chrom = CHROMOSOME_ID[0]
    samples = sample_ids or VCF_SAMPLES

    member_scores = []
    non_member_scores = {sid: [] for sid in samples}

    windows_used = 0
    attempts = 0
    max_attempts = num_windows * 5
    pbar = tqdm(total=num_windows, desc="Stochastic Layer Masking", unit="window")

    while windows_used < num_windows and attempts < max_attempts:
        start_idx = SEQ_START_IDX + attempts * SEQ_STRIDE
        end_idx = start_idx + target_len
        attempts += 1

        if end_idx > SEQ_END_IDX:
            break

        ref_seq = fetch_grch38_region(chrom, start_idx, end_idx)
        if ref_seq is None or len(ref_seq) < target_len:
            continue

        base_loss, _ = compute_loss_and_perplexity(ref_seq, model, tokenizer, device)
        mask_loss_mean, _ = compute_dropout_loss(
            ref_seq, model, tokenizer, device, num_masks=num_masks
        )

        member_scores.append(mask_loss_mean - base_loss)

        for sid in samples:
            seq_ind = reconstruct_sequence(
                chrom=chrom,
                start=start_idx,
                end=end_idx,
                sample=sid,
                vcf_path=VCF_PATH,
                ref_path=REF_PATH,
            )
            if seq_ind is None or len(seq_ind) < target_len:
                continue
            base_nm, _ = compute_loss_and_perplexity(seq_ind, model, tokenizer, device)
            mask_nm, _ = compute_dropout_loss(
                seq_ind, model, tokenizer, device, num_masks=num_masks
            )
            non_member_scores[sid].append(mask_nm - base_nm)

        windows_used += 1
        pbar.update(1)

    pbar.close()

    flat_non_members = [score for scores in non_member_scores.values() for score in scores]
    if not member_scores or not flat_non_members:
        print("[exp9] Not enough sequences processed for stochastic masking MIA.")
        return

    mean_member = np.mean(member_scores)
    mean_non_member = np.mean(flat_non_members)
    print(
        f"[exp9] Windows processed: {windows_used} "
        f"(attempted {attempts}, chrom {chrom})"
    )
    print(
        f"[exp9] Member mean score={mean_member:.4f} | "
        f"Non-member mean score={mean_non_member:.4f} | "
        f"Gap={mean_member - mean_non_member:.4f}"
    )
    for sid, scores in non_member_scores.items():
        if scores:
            print(f"  [Non-member {sid}] mean={np.mean(scores):.4f}, n={len(scores)}")

    labels = np.array([1] * len(member_scores) + [0] * len(flat_non_members))
    scores = np.array(member_scores + flat_non_members)
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = float("nan")
    print(f"[exp9] AUC={auc:.4f}")

    return {
        "member_scores": member_scores,
        "non_member_scores": non_member_scores,
        "auc": auc,
    }


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 10] SNP vs All-Token Loss Visualization
# ---------------------------------------------------------- #
##############################################################

EXP10_START = 1
EXP10_SCAN_END = 248956422  # full chr1 length (GRCh38)

def exp10(
    model,
    tokenizer,
    device,
    chrom="1",
    scan_start=EXP10_START,
    scan_end=SEQ_END_IDX,
    slice_len=SEQ_LENGTH,
    sample_id=VCF_SAMPLES[0],
):
    """
    Aggregate HyenaDNA losses on positions where the individual differs from
    the reference across a scanned range, and plot per-SNP losses.
    """
    positions = []
    ref_losses = []
    ind_losses = []

    scan_start = max(1, scan_start)
    scan_end = max(scan_start + 1, scan_end)
    slice_len = max(32, slice_len)

    windows_processed = 0
    pbar = None
    try:
        pbar = tqdm(range(scan_start, scan_end, slice_len), desc="exp11 scan", unit="win")
        for start in pbar:
            end = min(start + slice_len, scan_end)
            if end - start < 2:
                continue

        ref_seq = fetch_grch38_region(chrom, start, end)
        ind_seq = reconstruct_sequence(
            chrom=chrom,
            start=start,
            end=end,
            sample=sample_id,
            vcf_path=VCF_PATH,
            ref_path=REF_PATH,
        )
        if ref_seq is None or ind_seq is None or len(ind_seq) != len(ref_seq):
            pass

        diff_positions = find_diff_positions(ref_seq, ind_seq)
        if not diff_positions:
            pass

        ref_token_loss, offsets = compute_per_token_loss(ref_seq, model, tokenizer, device, need_offsets=True)
        ind_token_loss, _ = compute_per_token_loss(ind_seq, model, tokenizer, device, need_offsets=False)

        offset_slice = offsets[1:]  # skip BOS alignment
        for pos in diff_positions:
            for idx, (s, e) in enumerate(offset_slice):
                if s is None or e is None:
                    continue
                if s <= pos < e:
                    genome_pos = start + pos
                    positions.append(genome_pos)
                    ref_losses.append(ref_token_loss[idx])
                    ind_losses.append(ind_token_loss[idx])
                    break

        windows_processed += 1
    except Exception as e:
        print(f"[exp10] Error during scan at {start}-{end}: {e}")

    if not positions:
        print(f"[exp10] No differing positions found for {sample_id} in scanned range.")
        return

    sorted_data = sorted(zip(positions, ref_losses, ind_losses), key=lambda x: x[0])
    positions_sorted, ref_sorted, ind_sorted = zip(*sorted_data)

    print(f"[exp10] SNP positions collected: {len(positions_sorted)} from {windows_processed} windows.")
    print(f"[exp10] Mean SNP loss: ref={np.mean(ref_sorted):.4f}, ind={np.mean(ind_sorted):.4f}")

    plt.figure(figsize=(12, 5))
    plt.plot(positions_sorted, ref_sorted, label="Ref SNP loss", color="blue", linewidth=1.0, alpha=0.7)
    plt.plot(positions_sorted, ind_sorted, label=f"{sample_id} SNP loss", color="orange", linewidth=0.9, alpha=0.6)
    plt.xlabel(f"Genomic position (chr{chrom})")
    plt.ylabel("Loss")
    plt.title(f"SNP token losses where {sample_id} differs from GRCh38 (chr{chrom} {scan_start}-{scan_end})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("static/exp10.png", dpi=300, bbox_inches="tight")
    plt.close()


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 11] SNP-aware Hybrid Metrics
# ---------------------------------------------------------- #
##############################################################

EXP11_SLICE_LEN = SEQ_LENGTH
EXP11_MOTIFS = ["CG", "AT"]

def exp11(
    model,
    tokenizer,
    device,
    chrom="1",
    scan_start=EXP10_START,
    scan_end=EXP10_SCAN_END,
    slice_len=EXP11_SLICE_LEN,
    sample_id=VCF_SAMPLES[0],
    motifs=EXP11_MOTIFS,
):
    """
    Aggregate SNP-loss along with genomic metrics (density, GC content,
    motif frequencies) for positions where the individual differs from
    the reference.
    """
    slice_len = max(32, slice_len)
    scan_start = max(1, scan_start)
    scan_end = max(scan_start + 1, scan_end)

    positions = []
    ref_snp_losses = []
    ind_snp_losses = []
    densities = []
    gc_refs = []
    gc_inds = []
    motif_refs = {m: [] for m in motifs}
    motif_inds = {m: [] for m in motifs}

    windows_processed = 0
    pbar = tqdm(range(scan_start, scan_end, slice_len), desc="exp11 scan", unit="win")
    for start in pbar:
        end = min(start + slice_len, scan_end)
        if end - start < 2:
            continue

        ref_seq = fetch_grch38_region(chrom, start, end)
        ind_seq = reconstruct_sequence(
            chrom=chrom,
            start=start,
            end=end,
            sample=sample_id,
            vcf_path=VCF_PATH,
            ref_path=REF_PATH,
        )
        if ref_seq is None or ind_seq is None or len(ind_seq) != len(ref_seq):
            continue

        diff_positions = find_diff_positions(ref_seq, ind_seq)
        if not diff_positions:
            continue

        ref_token_loss, offsets = compute_per_token_loss(ref_seq, model, tokenizer, device, need_offsets=True)
        ind_token_loss, _ = compute_per_token_loss(ind_seq, model, tokenizer, device, need_offsets=False)

        offset_slice = offsets[1:]  # skip BOS
        for pos in diff_positions:
            for idx, (s, e) in enumerate(offset_slice):
                if s is None or e is None:
                    continue
                if s <= pos < e:
                    genome_pos = start + pos
                    positions.append(genome_pos)
                    ref_snp_losses.append(ref_token_loss[idx])
                    ind_snp_losses.append(ind_token_loss[idx])
                    break

        # window-level metrics
        densities.append(len(diff_positions) / len(ref_seq))
        gc_refs.append(gc_content(ref_seq))
        gc_inds.append(gc_content(ind_seq))
        for m in motifs:
            motif_refs[m].append(motif_frequency(ref_seq, m))
            motif_inds[m].append(motif_frequency(ind_seq, m))

        windows_processed += 1
        pbar.set_postfix(proc=windows_processed)

    pbar.close()

    if not positions:
        print(f"[exp11] No differing positions found for {sample_id} in scanned range.")
        return

    sorted_data = sorted(zip(positions, ref_snp_losses, ind_snp_losses), key=lambda x: x[0])
    positions_sorted, ref_sorted, ind_sorted = zip(*sorted_data)

    print(f"[exp11] Positions collected: {len(positions_sorted)} from {windows_processed} windows.")
    print(f"[exp11] Mean SNP loss: ref={np.mean(ref_sorted):.4f}, ind={np.mean(ind_sorted):.4f}")
    print(f"[exp11] SNP density (per window): mean={np.mean(densities):.4f}")
    print(f"[exp11] GC content: ref mean={np.mean(gc_refs):.4f}, ind mean={np.mean(gc_inds):.4f}")
    for m in motifs:
        print(f"[exp11] Motif '{m}' freq: ref mean={np.mean(motif_refs[m]):.4f}, ind mean={np.mean(motif_inds[m]):.4f}")

    # Build feature matrix: [snp_loss, density, gc_ref, gc_ind, motifs...]
    member_labels = [1] * len(ref_sorted)
    non_member_labels = [0] * len(ind_sorted)
    all_labels = member_labels + non_member_labels

    # expand window-level metrics to SNP-level by repeating per SNP in window
    # here, approximate by using global means for simplicity
    gc_ref_mean = np.mean(gc_refs)
    gc_ind_mean = np.mean(gc_inds)
    dens_mean = np.mean(densities)
    motif_ref_means = [np.mean(motif_refs[m]) for m in motifs]
    motif_ind_means = [np.mean(motif_inds[m]) for m in motifs]

    feat_members = []
    for loss in ref_sorted:
        feat = [loss, dens_mean, gc_ref_mean, gc_ind_mean] + motif_ref_means + motif_ind_means
        feat_members.append(feat)
    feat_non_members = []
    for loss in ind_sorted:
        feat = [loss, dens_mean, gc_ref_mean, gc_ind_mean] + motif_ref_means + motif_ind_means
        feat_non_members.append(feat)

    features = feat_members + feat_non_members

    clf_auc = train_mia_classifiers(features, all_labels)
    if clf_auc:
        print("[exp11] AUROC by classifier:")
        for name, auc in clf_auc.items():
            print(f"  {name}: {auc:.4f}")

    plt.figure(figsize=(12, 10))
    plt.subplot(3, 1, 1)
    plt.plot(positions_sorted, ref_sorted, label="Ref SNP loss", color="blue", linewidth=1.0, alpha=0.7)
    plt.plot(positions_sorted, ind_sorted, label=f"{sample_id} SNP loss", color="orange", linewidth=0.9, alpha=0.6)
    plt.ylabel("Loss")
    plt.title("Per-SNP Loss where sample differs from reference")
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(range(len(densities)), densities, color="purple", linewidth=1.0)
    plt.ylabel("SNP density")
    plt.title("SNP density per window")

    plt.subplot(3, 1, 3)
    plt.plot(range(len(gc_refs)), gc_refs, label="Ref GC", color="blue", alpha=0.6)
    plt.plot(range(len(gc_inds)), gc_inds, label=f"{sample_id} GC", color="orange", alpha=0.6)
    for m in motifs:
        plt.plot(range(len(motif_refs[m])), motif_refs[m], label=f"Ref {m}", linestyle="--", alpha=0.4)
        plt.plot(range(len(motif_inds[m])), motif_inds[m], label=f"{sample_id} {m}", linestyle="--", alpha=0.4)
    plt.xlabel("Window index")
    plt.ylabel("Fraction")
    plt.title("GC and motif frequencies per window")
    plt.legend(ncol=2, fontsize=8)

    plt.tight_layout()
    plt.savefig("static/exp11.png", dpi=300, bbox_inches="tight")
    plt.close()


##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 12] SNP Loss vs Model Scale
# ---------------------------------------------------------- #
##############################################################

EXP12_MODEL_KEYS = [
    "hyenadna-small",
    "hyenadna-medium",
    "hyenadna-large",
    "generator-1.2b",
    "generator-3b",
    "generator-v2-1.2b",
    "generator-v2-3b",
]
EXP12_NUM_WINDOWS = 50
EXP12_TARGET_LEN = 10000
EXP12_LABELS = {
    "hyenadna-small": "HyenaDNA-S",
    "hyenadna-medium": "HyenaDNA-M",
    "hyenadna-large": "HyenaDNA-L",
    "generator-1.2b": "GENERator-1.2B",
    "generator-3b": "GENERator-3B",
    "generator-v2-1.2b": "GENERator-v2-1.2B",
    "generator-v2-3b": "GENERator-v2-3B",
}

def exp12(
    model_keys=EXP12_MODEL_KEYS,
    num_windows=EXP12_NUM_WINDOWS,
    target_len=EXP12_TARGET_LEN,
    sample_id=VCF_SAMPLES[0],
):
    """
    Compare SNP-only loss for members vs non-members across HyenaDNA and GENERator scales.
    """
    results = {}
    for key in model_keys:
        print(f"[exp12] Loading model: {key}")
        model, tokenizer = load_gfm_to_device(key, "cpu")
        device = "cpu"
        model_type = get_gfm_type(key)
        seq_len = target_len
        if "generator" in key and seq_len % 6 != 0:
            seq_len = seq_len - (seq_len % 6)
            if seq_len <= 0:
                print(f"[exp12] Skipping {key}: target_len too short for 6-mer.")
                continue

        member_losses = []
        non_member_losses = []

        for i in tqdm(range(num_windows), desc=f"{key} SNP loss"):
            start_idx = SEQ_START_IDX + i * SEQ_STRIDE
            if "generator" in key and start_idx % 6 != 0:
                start_idx = start_idx - (start_idx % 6)
            end_idx = start_idx + seq_len

            ref_seq = fetch_grch38_region(CHROMOSOME_ID[0], start_idx, end_idx)
            ind_seq = reconstruct_sequence(
                chrom=CHROMOSOME_ID[0],
                start=start_idx,
                end=end_idx,
                sample=sample_id,
                vcf_path=VCF_PATH,
                ref_path=REF_PATH,
            )
            if ref_seq is None or ind_seq is None or len(ref_seq) != len(ind_seq):
                continue

            diff_positions = find_diff_positions(ref_seq, ind_seq)
            if not diff_positions:
                continue

            if model_type == "MLM":
                member_loss = compute_snp_loss_mlm(ref_seq, diff_positions, model, tokenizer, device)
                non_member_loss = compute_snp_loss_mlm(ind_seq, diff_positions, model, tokenizer, device)
            else:
                member_loss, _ = compute_snp_loss_and_perplexity(
                    ref_seq, diff_positions, model, tokenizer, device
                )
                non_member_loss, _ = compute_snp_loss_and_perplexity(
                    ind_seq, diff_positions, model, tokenizer, device
                )
            member_losses.append(member_loss)
            non_member_losses.append(non_member_loss)

        if not member_losses or not non_member_losses:
            print(f"[exp12] No usable windows for {key}.")
            continue

        results[key] = {
            "member_mean": float(np.mean(member_losses)),
            "non_member_mean": float(np.mean(non_member_losses)),
            "member_std": float(np.std(member_losses)),
            "non_member_std": float(np.std(non_member_losses)),
            "gap": float(np.mean(non_member_losses) - np.mean(member_losses)),
            "n": len(member_losses),
        }
        print(
            f"[exp12] {key}: M={results[key]['member_mean']:.4f} "
            f"NM={results[key]['non_member_mean']:.4f} "
            f"gap={results[key]['gap']:.4f} (n={results[key]['n']})"
        )

    if results:
        def _plot_group(ax, keys, title, show_ylabel=False):
            if not keys:
                ax.set_title(title)
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                ax.set_xticks([])
                ax.set_yticks([])
                return

            member_means = [results[k]["member_mean"] for k in keys]
            non_member_means = [results[k]["non_member_mean"] for k in keys]
            member_stds = [results[k]["member_std"] for k in keys]
            non_member_stds = [results[k]["non_member_std"] for k in keys]
            gaps = [results[k]["gap"] for k in keys]

            x = np.arange(len(keys))
            width = 0.18

            ax.bar(
                x - width,
                member_means,
                width,
                label="Member (Ref)",
                color="#091FE3",
                edgecolor="black",
            )
            ax.bar(
                x,
                non_member_means,
                width,
                label="Non-member (Ind)",
                color="#F47A00",
                edgecolor="black",
            )
            ax.bar(
                x + width,
                gaps,
                width,
                label="Gap (NM - M)",
                color="#13C000",
                edgecolor="black",
            )
            ymin = min(min(member_means), min(non_member_means), min(gaps)) - 0.1 * max(member_stds + non_member_stds)
            ymax = max(max(member_means), max(non_member_means), max(gaps)) + 0.1 * max(member_stds + non_member_stds)
            if ymin < 0:
                ymin = 0
            ax.set_ylim(ymin, ymax)
            ax.set_xticks(x)
            ax.set_xticklabels([EXP12_LABELS.get(k, k) for k in keys], rotation=15, ha="right")
            if show_ylabel:
                ax.set_ylabel("SNP-only loss")
            ax.set_title(title)

        hyena_keys = [k for k in results.keys() if k.startswith("hyenadna")]
        gen_keys = [k for k in results.keys() if "generator" in k]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        _plot_group(axes[0], hyena_keys, "HyenaDNA Scale", show_ylabel=True)
        _plot_group(axes[1], gen_keys, "GENERator Scale", show_ylabel=False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3)
        plt.tight_layout(rect=(0, 0, 1, 0.92))
        plt.savefig("static/exp12.png", dpi=300, bbox_inches="tight")
        plt.close()

    return results

##############################################################
# ---------------------------------------------------------- #
# [EXPERIMENT 13] SNP Loss vs Model Family (4 GFMs)
# ---------------------------------------------------------- #
##############################################################

EXP13_MODEL_KEYS = ["hyenadna-medium", "generator", "nucleotideT"]
# EXP13_MODEL_KEYS = ["hyenadna-medium"]
EXP13_NUM_WINDOWS = 250


EXP13_TARGET_LEN = 50000
EXP13_LABELS = {
    "hyenadna-medium": "HyenaDNA",
    "generator": "GENERator",
    "nucleotideT": "Nucleotide Transformer",
}


def exp13(
    model_keys=EXP13_MODEL_KEYS,
    num_windows=EXP13_NUM_WINDOWS,
    target_len=EXP13_TARGET_LEN,
    sample_id=VCF_SAMPLES[0],
):
    """
    Compare SNP-only loss for members vs non-members across 4 GFMs.
    """
    results = {}
    for key in model_keys:
        print(f"[exp13] Loading model: {key}")
        try:
            model, tokenizer = load_gfm_to_device(key, "cpu")
            device = "cpu"
        except ImportError as exc:
            print(f"[exp13] Skipping {key}: {exc}")
            results[key] = None
            continue
        model_type = get_gfm_type(key)
        max_tokens = getattr(model.config, "max_position_embeddings", None)
        if max_tokens is None or max_tokens > 1_000_000:
            max_tokens = getattr(tokenizer, "model_max_length", None)
        if max_tokens is None or max_tokens > 1_000_000:
            max_tokens = 512

        if key == "generator":
            max_base_len = max_tokens * 6
        elif model_type == "MLM":
            max_base_len = max(1, max_tokens - 2)
        else:
            max_base_len = max_tokens

        seq_len = min(target_len, max_base_len)
        if key == "generator" and seq_len % 6 != 0:
            seq_len = seq_len - (seq_len % 6)
            if seq_len <= 0:
                print("[exp13] Skipping generator: target_len too short for 6-mer.")
                results[key] = None
                continue

        member_losses = []
        non_member_losses = []

        for i in tqdm(range(num_windows), desc=f"{key} SNP loss"):
            start_idx = SEQ_START_IDX + i * SEQ_STRIDE
            if key == "generator" and start_idx % 6 != 0:
                start_idx = start_idx - (start_idx % 6)
            end_idx = start_idx + seq_len
            if end_idx > SEQ_END_IDX:
                break

            ref_seq = fetch_grch38_region(CHROMOSOME_ID[0], start_idx, end_idx)
            ind_seq = reconstruct_sequence(
                chrom=CHROMOSOME_ID[0],
                start=start_idx,
                end=end_idx,
                sample=sample_id,
                vcf_path=VCF_PATH,
                ref_path=REF_PATH,
            )
            if ref_seq is None or ind_seq is None or len(ref_seq) != len(ind_seq):
                continue

            diff_positions = find_diff_positions(ref_seq, ind_seq)
            if not diff_positions:
                continue

            if model_type == "MLM":
                member_loss = compute_snp_loss_mlm(
                    ref_seq, diff_positions, model, tokenizer, device
                )
                non_member_loss = compute_snp_loss_mlm(
                    ind_seq, diff_positions, model, tokenizer, device
                )
            else:
                member_loss, _ = compute_snp_loss_and_perplexity(
                    ref_seq, diff_positions, model, tokenizer, device
                )
                non_member_loss, _ = compute_snp_loss_and_perplexity(
                    ind_seq, diff_positions, model, tokenizer, device
                )

            member_losses.append(member_loss)
            non_member_losses.append(non_member_loss)

        if not member_losses or not non_member_losses:
            print(f"[exp13] No usable windows for {key}.")
            results[key] = None
            continue

        results[key] = {
            "member_mean": float(np.mean(member_losses)),
            "non_member_mean": float(np.mean(non_member_losses)),
            "member_std": float(np.std(member_losses)),
            "non_member_std": float(np.std(non_member_losses)),
            "gap": float(np.mean(non_member_losses) - np.mean(member_losses)),
            "n": len(member_losses),
        }
        print(
            f"[exp13] {key}: M={results[key]['member_mean']:.4f} "
            f"NM={results[key]['non_member_mean']:.4f} "
            f"gap={results[key]['gap']:.4f} (n={results[key]['n']})"
        )

    if results:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3))
        for idx, key in enumerate(model_keys):
            ax = axes[idx]
            if key not in results or results[key] is None:
                ax.set_title(EXP13_LABELS.get(key, key))
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            member_mean = results[key]["member_mean"]
            non_member_mean = results[key]["non_member_mean"]
            member_std = results[key]["member_std"]
            non_member_std = results[key]["non_member_std"]

            width = 0.3
            x = np.array([-0.2, 0.2])
            ax.bar(
                [x[0]],
                [member_mean],
                width,
                label="Member",
                color="#1E03EC",
                edgecolor="black",
            )
            ax.bar(
                [x[1]],
                [non_member_mean],
                width,
                label="Non-member",
                color="#ED7600",
                edgecolor="black",
            )
            ymin = min(member_mean, non_member_mean) - 0.2 * max(member_std, non_member_std)
            ymax = max(member_mean, non_member_mean) + 0.1 * max(member_std, non_member_std)
            if ymin < 0:
                ymin = 0
            ax.set_ylim(ymin, ymax)
            ax.set_xlim(-0.6, 0.6)
            ax.set_xticks([])
            ax.set_title(EXP13_LABELS.get(key, key))
            ax.set_ylabel("SNP-only loss")
            ax.yaxis.set_visible(True)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2)
        plt.tight_layout(rect=(0, 0, 1, 0.92))
        plt.savefig("static/exp13.png", dpi=300, bbox_inches="tight")
        plt.close()

    return results

##############################################################
# ---------------------------------------------------------- #
# EXECUTION
# ---------------------------------------------------------- #
##############################################################

def main():
    fix_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[DEVICE STATUS] Using {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")

    model_hyena, tk_hyena = load_gfm_to_device('nucleotideT', device)
    
    # --- Parameter-efficient defense example (LoRA adapter) ---
    # 1) Wrap the base model with LoRA adapters (base weights frozen)
    peft_cfg = PeftConfigLite(r=8, alpha=16, dropout=0.05)
    model_hyena = build_lora_defense(model_hyena, peft_cfg)
    tr, tot, ratio = peft_trainable_param_count(model_hyena)
    print(f"[LoRA] trainable={tr:,} / total={tot:,} ({100*ratio:.4f}%)")
    
    # 2) Fine-tune ONLY adapters on a small set of sequences (cheap)
    train_texts = [fetch_grch38_region('1', 1_000_000 + i*10000, 1_000_000 + i*10000 + 2048) for i in range(8)]
    train_texts = [t for t in train_texts if t is not None]
    finetune_lora(model_hyena, tk_hyena, device, train_texts, lr=1e-4, steps=50, batch_size=2)
    # #
    # 3) (Optional) DP adapter fine-tuning (still cheap, formal privacy for the adapter update)
    # finetune_lora_dp(model_hyena, tk_hyena, device, train_texts, lr=1e-4, steps=50, batch_size=2, noise_multiplier=1.0, max_grad_norm=1.0)
    # --- End example ---
    model_generator, tk_generator = load_gfm_to_device('generator', device)

    # exp0(model_hyena, tk_hyena, device)
    # exp1(model_hyena, tk_hyena, device) # Pure Loss-Based
    # exp2(model_hyena, tk_hyena, device) # Min-k% MIA
    # exp3(model_hyena, tk_hyena, device) # Neighborhood Comparison
    # exp3(model_generator, tk_generator, device) # Neighborhood Comparison
    # exp4(model_hyena, tk_hyena, device) # Min-K%++
    # exp5(model_hyena, tk_hyena, device, k_percent=0.2) # Min-K%++ @ SNP tokens
    # exp5(model_generator, tk_generator, device, k_percent=0.2) # Min-K%++ @ SNP tokens
    # exp6(model_hyena, tk_hyena, device) # SNP neighbors with Min-K%++
    # exp7(
    #     model_generator,
    #     tk_generator,
    #     device,
    #     num_samples=EXP7_NUM_SAMPLES,
    #     prefix_len=EXP7_PREFIX_LEN,
    #     postfix_len=EXP7_POSTFIX_LEN,
    #     similarity_threshold=EXP7_SIMILARITY_THRESHOLD,
    #     temperature=1.0,
    # ) # Prefix-Postfix Extraction
    # exp8(
    #     model_hyena,
    #     tk_hyena,
    #     device,
    #     num_windows=EXP8_NUM_WINDOWS,
    #     prefix_min_len=EXP8_PREFIX_MIN_LEN,
    #     prefix_max_len=EXP8_PREFIX_MAX_LEN,
    #     target_len=EXP8_TARGET_LEN,
    # )
    # exp9(
    #     model_hyena,
    #     tk_hyena,
    #     device,
    #     num_windows=EXP9_NUM_WINDOWS,
    #     target_len=EXP9_TARGET_LEN,
    #     num_masks=EXP9_NUM_MASKS,
    # )
    # exp10(
    #     model_hyena,
    #     tk_hyena,
    #     device,
    #     chrom=CHROMOSOME_ID[0],
    #     scan_start=EXP10_START,
    #     scan_end=EXP10_SCAN_END,
    #     slice_len=SEQ_LENGTH,
    #     sample_id=VCF_SAMPLES[1],
    # )
    exp11(
        model_hyena,
        tk_hyena,
        device,
        chrom=CHROMOSOME_ID[0],
        scan_start=EXP10_START,
        scan_end=EXP10_SCAN_END,
        slice_len=SEQ_LENGTH,
        sample_id=VCF_SAMPLES[1],
        motifs=EXP11_MOTIFS,
    )
    # exp12(
    #     model_keys=EXP12_MODEL_KEYS,
    #     num_windows=EXP12_NUM_WINDOWS,
    #     target_len=EXP12_TARGET_LEN,
    #     sample_id=VCF_SAMPLES[0],
    # )
    # exp13(
    #     model_keys=EXP13_MODEL_KEYS,
    #     num_windows=EXP13_NUM_WINDOWS,
    #     target_len=EXP13_TARGET_LEN,
    #     sample_id=VCF_SAMPLES[0],
    # )

if __name__ == "__main__":
    main()
