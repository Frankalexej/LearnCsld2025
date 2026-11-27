import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import random
from scipy.spatial.distance import cdist
from sklearn.metrics import pairwise_distances

import os

from sklearn.metrics import silhouette_score
from itertools import combinations

from sklearn.preprocessing import normalize

import importlib.util
import argparse

def load_config(config_path):
    spec = importlib.util.spec_from_file_location("config", config_path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config

def select_pairs(indices_list, size):
    all_pairs = [(indices_list[i], indices_list[j]) for i in range(len(indices_list)) for j in range(i + 1, len(indices_list))]
    selected_pairs = random.sample(all_pairs, min(len(all_pairs), size))
    return selected_pairs


def _abx_device(device):
    """Use CUDA when requested/available, otherwise CPU."""
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _abx_prepare(vec_a, vec_b, metric, device):
    """Prepare both categories together for stable matrix-product distances."""
    device = _abx_device(device)
    a = torch.as_tensor(vec_a, dtype=torch.float64, device=device)
    b = torch.as_tensor(vec_b, dtype=torch.float64, device=device)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("ABX expects two [N, D] arrays with matching D.")
    if not (torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
        raise ValueError("ABX input contains NaN or infinity.")

    if metric == "euclidean":
        # A common translation and positive scale preserve all Euclidean
        # distance comparisons and reduce cancellation in the Gram formula.
        center = a[0].clone()
        a, b = a - center, b - center
        scale = torch.maximum(a.abs().amax(), b.abs().amax()).clamp_min(
            torch.finfo(a.dtype).tiny
        )
        a, b = a / scale, b / scale
    elif metric == "cosine":
        na = torch.linalg.vector_norm(a, dim=1, keepdim=True)
        nb = torch.linalg.vector_norm(b, dim=1, keepdim=True)
        if (na == 0).any().item() or (nb == 0).any().item():
            return None  # cosine distance is undefined for zero vectors
        a, b = a / na, b / nb
    else:
        raise ValueError(f"Unsupported ABX metric: {metric}")
    return a.contiguous(), b.contiguous()


def _abx_distance(q, ref, metric, q_norm2=None, ref_norm2=None):
    """Pairwise squared Euclidean or cosine distances using GEMM."""
    if metric == "euclidean":
        d = q_norm2[:, None] + ref_norm2[None, :]
        d.addmm_(q, ref.T, beta=1.0, alpha=-2.0)
        return d.clamp_min_(0.0)  # squared distances preserve ordering
    return (q @ ref.T).neg_().add_(1.0).clamp_(0.0, 2.0)


def _directional_abx_counts(same, other, metric, chunk_size, tie_tol):
    """Batched exact triplet counting (up to floating-point tie tolerance).

    Each row is one X. Exclude A=X and compare all remaining A against
    every B using two batched binary searches. No cubic triplet tensor.
    """
    n_same, n_other = len(same), len(other)
    if metric == "euclidean":
        norm_same = (same * same).sum(dim=1)
        norm_other = (other * other).sum(dim=1)
    else:
        norm_same = norm_other = None

    # Integer accumulation: an error counts twice, a tie once.
    twice_errors = torch.zeros((), dtype=torch.int64, device=same.device)
    for start in range(0, n_same, chunk_size):
        stop = min(start + chunk_size, n_same)
        q = same[start:stop]
        q_norm = None if norm_same is None else norm_same[start:stop]
        da = _abx_distance(q, same, metric, q_norm, norm_same)
        db = _abx_distance(q, other, metric, q_norm, norm_other)
        db = torch.sort(db, dim=1).values.contiguous()

        # left = number of B closer than A (excluding numerical ties).
        # right = number of B closer than or tied with A.
        lo = da - tie_tol if tie_tol else da
        hi = da + tie_tol if tie_tol else da
        left = torch.searchsorted(db, lo.contiguous(), right=False)
        right = torch.searchsorted(db, hi.contiguous(), right=True)
        counts = left + right
        rows = torch.arange(stop - start, device=same.device)
        counts[rows, rows + start] = 0  # remove only self, not duplicate vectors
        twice_errors += counts.sum()

    return twice_errors, n_same * (n_same - 1) * n_other


@torch.no_grad()
def directional_abx_error(same, other, metric="euclidean", chunk_size=256,
                          device="auto", tie_tol=1e-12):
    """Directional ABX: A and X from same, B from other; A != X."""
    if len(same) < 2 or len(other) < 1:
        return np.nan
    if chunk_size < 1 or tie_tol < 0 or not np.isfinite(tie_tol):
        raise ValueError("chunk_size must be positive; tie_tol finite and nonnegative.")
    prepared = _abx_prepare(same, other, metric, device)
    if prepared is None:
        return np.nan
    count, total = _directional_abx_counts(*prepared, metric, chunk_size, tie_tol)
    return count.item() / (2 * total)


@torch.no_grad()
def abx_error(vec_a, vec_b, metric="euclidean", chunk_size=256,
              device="auto", tie_tol=1e-12):
    """Symmetric ABX: equal weight for the two directions."""
    if len(vec_a) < 2 or len(vec_b) < 2:
        return np.nan
    if chunk_size < 1 or tie_tol < 0 or not np.isfinite(tie_tol):
        raise ValueError("chunk_size must be positive; tie_tol finite and nonnegative.")
    prepared = _abx_prepare(vec_a, vec_b, metric, device)
    if prepared is None:
        return np.nan
    a, b = prepared
    count_a, total_a = _directional_abx_counts(a, b, metric, chunk_size, tie_tol)
    count_b, total_b = _directional_abx_counts(b, a, metric, chunk_size, tie_tol)
    return 0.25 * (count_a.item() / total_a + count_b.item() / total_b)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Training script with config path')
    parser.add_argument('--config', type=str, required=True, help='Path to config.py')
    args = parser.parse_args()

    config = load_config(args.config)

    # False: use the same sampled tokens as silhouette. True: all tokens.
    abx_use_all_tokens = getattr(config, "ABX_USE_ALL_TOKENS", False)
    abx_device = _abx_device(getattr(config, "ABX_DEVICE", "auto"))
    abx_chunk_size = getattr(config, "ABX_CHUNK_SIZE", 256)
    abx_tie_tol = getattr(config, "ABX_TIE_TOL", 1e-12)
    if hasattr(config, "ABX_CPU_THREADS"):
        torch.set_num_threads(config.ABX_CPU_THREADS)
    print(f"ABX device: {abx_device}, chunk size: {abx_chunk_size}")

    run_names = config.RUN_NAMES
    run_names_short = config.RUN_NAMES_SHORT

    vector_storage_path = config.READ_BASE_PATH
    for run_name, run_name_short in zip(run_names, run_names_short):
        save_path = f"{config.WRITE_BASE_PATH}/{run_name_short}/"
        os.makedirs(save_path, exist_ok=True)
        for run_time in range(config.RUN_TIMES_START, config.RUN_TIMES_END): 
            for epoch in range(config.EPOCH_START, config.EPOCH_END, config.EPOCH_INTERVAL):
                # -------------------------------
                # Load data
                # -------------------------------
                run_name_path = os.path.join(".", vector_storage_path, run_name, f"{run_time}")
                vec_L2 = np.load(os.path.join(run_name_path, f"vec_E{epoch}_L2.npy"))           # shape (N, 4)
                meta_L2 = pd.read_csv(os.path.join(run_name_path, f"meta_E{epoch}_L2.csv"))     # must align row-by-row
                assert len(vec_L2) == len(meta_L2), "Vector and metadata length mismatch (L2)!"
                vec_L1 = np.load(os.path.join(run_name_path, f"vec_E{epoch}_L1.npy")) # shape (N, 4)
                meta_L1 = pd.read_csv(os.path.join(run_name_path, f"meta_E{epoch}_L1.csv")) # must align row-by-row
                assert len(vec_L1) == len(meta_L1), "Vector and metadata length mismatch (L1)!"
        
                vecs = np.vstack((vec_L2, vec_L1))
                metas = pd.concat([meta_L2, meta_L1], axis=0, ignore_index=True)

                # -----------------------------------------------
                # NEW: vowel-by-vowel pairwise computation
                # -----------------------------------------------
                vowels = metas["vowel"].unique()
                sil_results = []

                consonant_list = metas["consonant"].unique().tolist()

                rng = np.random.default_rng(12345)  # stable randomness

                for vowel in vowels:

                    mask_vowel = metas["vowel"] == vowel
                    vec_v = vecs[mask_vowel]
                    meta_v = metas[mask_vowel].reset_index(drop=True)

                    # PRECOMPUTE distance matrix ONCE
                    # D_v = pairwise_distances(vec_v, metric="euclidean")

                    # restrict to consonants present in this vowel
                    consonants_here = meta_v["consonant"].unique().tolist()
                    consonants_here = [c for c in consonant_list if c in consonants_here]

                    C = len(consonants_here)
                    if C == 0:
                        continue

                    # ------------------------------------------------
                    # all consonant pairs including self-pair
                    # BUT only i ≤ j to avoid AB / BA duplicates
                    # ------------------------------------------------
                    for i in range(C):
                        for j in range(i, C):
                            c1 = consonants_here[i]
                            c2 = consonants_here[j]

                            if ((c1 == "ts") and (c2 == "c")) or ((c2 == "ts") and (c1 == "c")): 
                                if vowel in ["i", "e", "u", "o"]: 
                                    diff_trained = 'trained'
                                else: 
                                    diff_trained = 'vowel_untrained'
                            elif c1 == c2: 
                                if c1 in ["ts", "c"]: 
                                    if vowel in ["i", "e", "u", "o"]: 
                                        diff_trained = "trained"
                                    else: 
                                        diff_trained = "vowel_untrained"
                                else: 
                                    if vowel in ["i", "e", "u", "o"]: 
                                        diff_trained = 'consonant_untrained'
                                    else: 
                                        diff_trained = 'untrained'
                            else: 
                                if vowel in ["i", "e", "u", "o"]: 
                                    diff_trained = 'consonant_untrained'
                                else: 
                                    diff_trained = 'untrained'


                            # indices for this vowel
                            idx_c1 = meta_v.index[meta_v["consonant"] == c1].to_numpy()
                            idx_c2 = meta_v.index[meta_v["consonant"] == c2].to_numpy()

                            # -------------------------------
                            # Case 1: Same-category pair
                            # -------------------------------
                            if c1 == c2:
                                n = len(idx_c1)
                                if n < 4:
                                    # need at least 2 per artificial class
                                    sil_results.append({
                                        "vowel": vowel,
                                        "sil_type": f"{c1}_{c1}",
                                        "sil_score": np.nan,
                                        "sil_score_cos": np.nan,
                                        "training": diff_trained, 
                                        "cate_num": 2,
                                        "n_sample": 0
                                    })
                                    continue

                                # sample half for A, half for B
                                k = n // 2
                                idxA = rng.choice(idx_c1, size=k, replace=False)
                                remain = np.setdiff1d(idx_c1, idxA)
                                idxB = rng.choice(remain, size=k, replace=False)

                                vec_sub = np.vstack([vec_v[idxA], vec_v[idxB]])
                                # sub_idx = np.concatenate([idxA, idxB])
                                labels_sub = np.array([c1 + "_A"] * k + [c1 + "_B"] * k)

                                # D_sub = D_v[np.ix_(sub_idx, sub_idx)]
                                score = silhouette_score(vec_sub, labels_sub)
                                cos_score = silhouette_score(normalize(vec_sub), labels_sub, metric="cosine")
                                # score = silhouette_score(D_sub, labels_sub, metric="precomputed")

                                sil_results.append({
                                    "vowel": vowel,
                                    "sil_type": f"{c1}_{c1}",
                                    "sil_score": score,
                                    "sil_score_cos": cos_score, 
                                    "training": diff_trained, 
                                    "cate_num": 2,
                                    "n_sample": 2 * k
                                })

                            # -------------------------------
                            # Case 2: Different-category pair
                            # -------------------------------
                            else:
                                n1 = len(idx_c1)
                                n2 = len(idx_c2)
                                if n1 < 4 or n2 < 4:  # half-sampling needs >=2 per category
                                    sil_results.append({
                                        "vowel": vowel,
                                        "sil_type": f"{c1}_{c2}",
                                        "sil_score": np.nan,
                                        "sil_score_cos": np.nan,
                                        "training": diff_trained, 
                                        "cate_num": 2,
                                        "n_sample": 0
                                    })
                                    continue

                                k1 = n1 // 2
                                k2 = n2 // 2
                                k = min(k1, k2)     # ensure balanced

                                idx1 = rng.choice(idx_c1, size=k, replace=False)
                                idx2 = rng.choice(idx_c2, size=k, replace=False)

                                vec_sub = np.vstack([vec_v[idx1], vec_v[idx2]])
                                # sub_idx = np.concatenate([idx1, idx2])
                                labels_sub = np.array([c1] * k + [c2] * k)

                                if len(np.unique(labels_sub)) < 2:
                                    score = np.nan
                                else:
                                    # D_sub = D_v[np.ix_(sub_idx, sub_idx)]
                                    score = silhouette_score(vec_sub, labels_sub)
                                    cos_score = silhouette_score(normalize(vec_sub), labels_sub, metric="cosine")
                                    # score = silhouette_score(D_sub, labels_sub, metric="precomputed")

                                # ABX: by default use exactly the silhouette subset.
                                abx_vec1 = vec_v[idx_c1] if abx_use_all_tokens else vec_v[idx1]
                                abx_vec2 = vec_v[idx_c2] if abx_use_all_tokens else vec_v[idx2]
                                abx_euc = abx_error(abx_vec1, abx_vec2, metric="euclidean",
                                                    chunk_size=abx_chunk_size, device=abx_device,
                                                    tie_tol=abx_tie_tol)
                                abx_cos = abx_error(abx_vec1, abx_vec2, metric="cosine",
                                                    chunk_size=abx_chunk_size, device=abx_device,
                                                    tie_tol=abx_tie_tol)

                                sil_results.append({
                                    "vowel": vowel,
                                    "sil_type": f"{c1}_{c2}",
                                    "sil_score": score,
                                    "sil_score_cos": cos_score,
                                    "abx_error": abx_euc,
                                    "abx_error_cos": abx_cos,
                                    "abx_accuracy": 1.0 - abx_euc,
                                    "abx_accuracy_cos": 1.0 - abx_cos,
                                    "abx_n_c1": len(abx_vec1),
                                    "abx_n_c2": len(abx_vec2),
                                    "training": diff_trained, 
                                    "cate_num": 2,
                                    "n_sample": 2 * k
                                })

                # Save
                sil_df = pd.DataFrame(sil_results)
                # Ensure these columns exist even if all pairs are invalid/self-pairs.
                for col in ("abx_error", "abx_error_cos", "abx_accuracy",
                            "abx_accuracy_cos", "abx_n_c1", "abx_n_c2"):
                    if col not in sil_df:
                        sil_df[col] = np.nan
                sil_df.to_csv(
                    f"{save_path}/silabx_E{epoch}_R{run_time}.csv",
                    index=False
                )

                print(f"[DONE] Epoch {epoch}, Run {run_time}, Name '{run_name_short}'")

