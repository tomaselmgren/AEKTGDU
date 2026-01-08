""" 
Author: Tomas Elmgren, tmelm@kth.se

This script generates reconfiguration candidates for a dataset by finding candidates that lie 
within a band of similarity derived from human-expert reconfigurations.

"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss

# -------------------------
# Configuration
# -------------------------
EXPERT_CSV   = "data/alessia_reconfigs.csv"    # cols: FR,DP,PV, FR_prime,DP_prime,PV_prime 
DATA_CSV     = "data/10k_triples_dataset.csv"                    # cols: product,category,brand,year,problem_description,FR,DP,PV

MODEL_NAME   = "all-MiniLM-L6-v2"
K_NEIGHBORS  = 50        # retrieve this many nearest neighbors per column before filtering
BAND_K       = 1.0       # keep candidates within mu ± k*sigma 
MAX_CANDIDATES = 100
SEED         = 42       


# -------------------------
# Helpers
# -------------------------
def clean_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()

def safe_mu_sigma(x: np.ndarray):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if x.size > 1 else 1.0
    if sd == 0.0:
        sd = 1e-6
    return mu, sd

def cosine_topk_index(emb: np.ndarray, k: int) -> faiss.Index:
    """Build an IP index over L2-normalized embeddings (cosine == inner product)."""
    d = emb.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(emb)
    return index

def topk_for_row(index: faiss.Index, emb: np.ndarray, row_id: int, k: int):
    """Return (scores, idxs) of top-k for that row's vector, excluding itself."""
    q = emb[row_id].reshape(1, -1)
    D, I = index.search(q, k + 1)  # +1 to allow removing self if present
    sims = D[0].tolist()
    idxs = I[0].tolist()
    # remove self if present
    if row_id in idxs:
        j = idxs.index(row_id)
        idxs.pop(j); sims.pop(j)
    # trim to k
    idxs = idxs[:k]; sims = sims[:k]
    return sims, idxs

def within_band(values, mu, sd, k):
    lo, hi = mu - k * sd, mu + k * sd
    values = np.array(values)
    return (values >= lo) & (values <= hi), (lo, hi)

# -------------------------
# Main
# -------------------------
def main():
    np.random.seed(SEED)

    # 1) Load expert triplets and compute similarity bands per type
    exp = pd.read_csv(EXPERT_CSV)
    for col in ["FR","DP","PV","FR_prime","DP_prime","PV_prime"]:
        if col not in exp.columns:
            raise ValueError(f"Expert CSV missing column: {col}")
    FR_e   = clean_series(exp["FR"]);      FRp_e  = clean_series(exp["FR_prime"])
    DP_e   = clean_series(exp["DP"]);      DPp_e  = clean_series(exp["DP_prime"])
    PV_e   = clean_series(exp["PV"]);      PVp_e  = clean_series(exp["PV_prime"])

    st = SentenceTransformer(MODEL_NAME)

    # Only compute for rows that actually have the prime filled
    mask_fr = FRp_e.str.len() > 0
    mask_dp = DPp_e.str.len() > 0
    mask_pv = PVp_e.str.len() > 0

    print("Computing expert similarity bands...")
    sims_exp = {}

    if mask_fr.any():
        e_fr   = st.encode(FR_e[mask_fr].tolist(),   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        e_frp  = st.encode(FRp_e[mask_fr].tolist(),  normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        s_fr   = np.sum(e_fr * e_frp, axis=1)
        mu_fr, sd_fr = safe_mu_sigma(s_fr)
        sims_exp["FR"] = {"mu": mu_fr, "sd": sd_fr, "n": int(mask_fr.sum())}
    else:
        sims_exp["FR"] = {"mu": 0.0, "sd": 1.0, "n": 0}

    if mask_dp.any():
        e_dp   = st.encode(DP_e[mask_dp].tolist(),   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        e_dpp  = st.encode(DPp_e[mask_dp].tolist(),  normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        s_dp   = np.sum(e_dp * e_dpp, axis=1)
        mu_dp, sd_dp = safe_mu_sigma(s_dp)
        sims_exp["DP"] = {"mu": mu_dp, "sd": sd_dp, "n": int(mask_dp.sum())}
    else:
        sims_exp["DP"] = {"mu": 0.0, "sd": 1.0, "n": 0}

    if mask_pv.any():
        e_pv   = st.encode(PV_e[mask_pv].tolist(),   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        e_pvp  = st.encode(PVp_e[mask_pv].tolist(),  normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        s_pv   = np.sum(e_pv * e_pvp, axis=1)
        mu_pv, sd_pv = safe_mu_sigma(s_pv)
        sims_exp["PV"] = {"mu": mu_pv, "sd": sd_pv, "n": int(mask_pv.sum())}
    else:
        sims_exp["PV"] = {"mu": 0.0, "sd": 1.0, "n": 0}

    print("Expert bands (k = %.2f):" % BAND_K)
    for k, v in sims_exp.items():
        lo, hi = v["mu"] - BAND_K*v["sd"], v["mu"] + BAND_K*v["sd"]
        print(f"  {k}: mu={v['mu']:.3f}, sd={v['sd']:.3f}, n={v['n']}  -> band: [{lo:.3f}, {hi:.3f}]")

    # 2) Load 10k dataset and embed each column
    data = pd.read_csv(DATA_CSV)
    for col in ["FR","DP","PV"]:
        if col not in data.columns:
            raise ValueError(f"DATA_CSV missing column: {col}")
    FR_d = clean_series(data["FR"])
    DP_d = clean_series(data["DP"])
    PV_d = clean_series(data["PV"])

    print("Encoding dataset columns...")
    fr_emb = st.encode(FR_d.tolist(), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    dp_emb = st.encode(DP_d.tolist(), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    pv_emb = st.encode(PV_d.tolist(), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    print("Building FAISS indices...")
    fr_index = cosine_topk_index(fr_emb, K_NEIGHBORS)
    dp_index = cosine_topk_index(dp_emb, K_NEIGHBORS)
    pv_index = cosine_topk_index(pv_emb, K_NEIGHBORS)

    # 3) For each row, get top-K per type and filter by expert band
    rows_fr = []
    rows_dp = []
    rows_pv = []

    lo_fr, hi_fr = sims_exp["FR"]["mu"] - BAND_K*sims_exp["FR"]["sd"], sims_exp["FR"]["mu"] + BAND_K*sims_exp["FR"]["sd"]
    lo_dp, hi_dp = sims_exp["DP"]["mu"] - BAND_K*sims_exp["DP"]["sd"], sims_exp["DP"]["mu"] + BAND_K*sims_exp["DP"]["sd"]
    lo_pv, hi_pv = sims_exp["PV"]["mu"] - BAND_K*sims_exp["PV"]["sd"], sims_exp["PV"]["mu"] + BAND_K*sims_exp["PV"]["sd"]

    print("Generating candidates & applying expert bands...")
    for i in tqdm(range(len(data))):
        # FR
        sims, idxs = topk_for_row(fr_index, fr_emb, i, K_NEIGHBORS)
        candidates = [
            j for j in range(len(idxs))
            if lo_fr <= sims[j] <= hi_fr
        ]

        candidates = sorted(candidates, key=lambda j: -sims[j])

        seen = set()
        kept = 0
        for j in candidates:  
            cand_text = FR_d.iloc[idxs[j]]
            key = cand_text  
            if key in seen:
                continue
            seen.add(key)

            rows_fr.append({
                "row_id": i,
                "original_FR": FR_d.iloc[i],
                "candidate_FR": cand_text,
                "cosine": sims[j],
            })

            kept += 1
            if kept >= MAX_CANDIDATES:
                break


        # DP
        sims, idxs = topk_for_row(dp_index, dp_emb, i, K_NEIGHBORS)
        candidates = [
            j for j in range(len(idxs))
            if lo_dp <= sims[j] <= hi_dp
        ]

        candidates = sorted(candidates, key=lambda j: -sims[j])        
        
        seen = set()
        kept = 0
        for j in candidates:  
            cand_text = DP_d.iloc[idxs[j]]
            key = cand_text  
            if key in seen:
                continue
            seen.add(key)

            rows_dp.append({
                "row_id": i,
                "original_DP": DP_d.iloc[i],
                "candidate_DP": cand_text,
                "cosine": sims[j],
            })

            kept += 1
            if kept >= MAX_CANDIDATES:
                break

        # PV
        sims, idxs = topk_for_row(pv_index, pv_emb, i, K_NEIGHBORS)
        candidates = [
            j for j in range(len(idxs))
            if lo_pv <= sims[j] <= hi_pv
        ]

        candidates = sorted(candidates, key=lambda j: -sims[j])     

        seen = set()
        kept = 0
        for j in candidates:  
            cand_text = PV_d.iloc[idxs[j]]
            key = cand_text  
            if key in seen:
                continue
            seen.add(key)

            rows_pv.append({
                "row_id": i,
                "original_PV": PV_d.iloc[i],
                "candidate_PV": cand_text,
                "cosine": sims[j],
            })

            kept += 1
            if kept >= MAX_CANDIDATES:
                break

    # 4) Save
    fr_out = pd.DataFrame(rows_fr)
    dp_out = pd.DataFrame(rows_dp)
    pv_out = pd.DataFrame(rows_pv)

    fr_out.to_csv("reconfigured_FRs.csv", index=False)
    dp_out.to_csv("reconfigured_DPs.csv", index=False)
    pv_out.to_csv("reconfigured_PVs.csv", index=False)


if __name__ == "__main__":
    main()