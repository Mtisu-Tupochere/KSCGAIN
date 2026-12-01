"""
Cluster stability under missingness: K-Means, FCM and K-Medoids, each with
  (a) mean-proxy  : missing entries filled with training feature means, Euclidean distance
  (b) partial     : missingness-aware partial distance over co-observed features
                    (Hathaway & Bezdek, 2001) — PDS K-Means, PDS-FCM, our K-Medoids

Measures (MCAR, MR = 0.2, 0.4, 0.6, 0.8, five random masks per MR):
  1. ari_vs_complete : ARI between the partition of the masked data and the
                       partition the SAME algorithm finds on the complete data
  2. soft_agreement  : mean cosine similarity between the soft affinities
                       softmax(-d/tau) of the masked and of the complete data,
                       after matching clusters (Hungarian). Reported with
                       uniform_baseline = cosine between the complete-data
                       affinities and a flat vector, so you can see how much
                       of the agreement is just "both are flat".
  3. ari_across_masks: mean pairwise ARI between the partitions found under the
                       five different masks (no complete data needed)
  +  ari_across_inits: mean pairwise ARI over five initialisation seeds on one
                       mask (K-Medoids 'build' is deterministic -> 1.0)

Same settings for every algorithm: the dataset's tuned k and tau, the same
training rows (a fixed subsample of at most 10,000), the same masks, the same
[0, 1] scaling.

Usage (in the kscgain_final folder, next to kscgain_final.py):
  python cluster_stability.py --data credit airquality
Outputs (in kscgain_final_out/stability/):
  stability_raw.csv      one row per dataset x MR x mask x algorithm x distance
  stability_summary.csv  mean +- sd over masks  (the table for the appendix)
  stability_<data>.pdf   figure: ARI vs MR and soft agreement vs MR
"""
import argparse, hashlib, itertools, json, os, time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn_extra.cluster import KMedoids

import kscgain_final as K          # reuse the experiment's data loading and partial distance

MRS         = [0.2, 0.4, 0.6, 0.8]
MASK_SEEDS  = [0, 1, 2, 3, 4]
INIT_SEEDS  = [0, 1, 2, 3, 4]
MAX_ROWS    = 10000               # same cap as the K-Medoids fit in KSCGAIN
FCM_M       = 2.0                 # FCM fuzzifier
# used only if <data>_tuned.json is not found
FALLBACK_TUNED = {'credit': dict(k=4, tau=0.25), 'airquality': dict(k=4, tau=0.5)}


# ---------------------------------------------------------------------------
# Data: training rows, [0,1] scaling, masks
# ---------------------------------------------------------------------------
def prepare(name, data_dir):
    """Training rows (same 80% split as the experiment), capped at MAX_ROWS,
    min-max scaled with the complete training data (one fixed scale, so the
    complete and masked versions are directly comparable)."""
    X, _, cols, _ = K.load_dataset(name, data_dir)
    n = len(X)
    perm = np.random.default_rng(0).permutation(n)
    tr = perm[:int(n * 0.8)]
    if len(tr) > MAX_ROWS:
        tr = np.sort(np.random.default_rng(0).choice(tr, MAX_ROWS, replace=False))
    Xtr = X[tr]
    mn, mx = Xtr.min(0), Xtr.max(0)
    return (Xtr - mn) / (mx - mn + 1e-6)

def mcar_mask(shape, mr, name, mask_seed):
    seed = int(hashlib.md5(f'{name}|stab|{mr}|{mask_seed}'.encode()).hexdigest()[:8], 16)
    return K.mask_mcar(np.zeros(shape), mr, np.random.default_rng(seed))


# ---------------------------------------------------------------------------
# Distances: one function for both options
# ---------------------------------------------------------------------------
def dist_to_centers(X, M, C, MC, mode):
    """Rows x centres. mode='proxy': X is already mean-filled, plain Euclidean.
    mode='partial': distance over co-observed features, rescaled (Eq. partial)."""
    if mode == 'proxy':
        return cdist(X, C)
    return K.partial_distances(X, M, C, MC).astype(np.float64)

def proxy_fill(X, M):
    """Fill missing entries with the column means of the observed values."""
    mu = np.nanmean(np.where(M == 1, X, np.nan), axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.5)
    return np.where(M == 1, X, mu[None, :])


# ---------------------------------------------------------------------------
# The three algorithms (each returns hard labels + centres + centre mask)
# ---------------------------------------------------------------------------
def kmeans(X, M, k, mode, seed, iters=100):
    if mode == 'proxy':                         # standard K-Means on the proxy data
        km = KMeans(k, init='k-means++', n_init=1, random_state=seed).fit(X)
        return km.labels_, km.cluster_centers_, np.ones_like(km.cluster_centers_)
    # PDS K-Means: k-means++ seeding with partial distances, then Lloyd iterations
    rng = np.random.default_rng(seed)
    nobs = M.sum(1)
    cand = np.where(nobs >= max(np.median(nobs), 1))[0]   # seeds from well-observed rows only
    idx = [rng.choice(cand)]
    for _ in range(1, k):
        D = np.nan_to_num(dist_to_centers(X[cand], M[cand], X[idx], M[idx], 'partial').min(1))
        p = D ** 2 / (D ** 2).sum() if (D ** 2).sum() > 0 else np.full(len(cand), 1 / len(cand))
        idx.append(rng.choice(cand, p=p))
    C, MC = X[idx] * M[idx], M[idx].astype(float)
    labels = None
    for _ in range(iters):
        new = dist_to_centers(X, M, C, MC, 'partial').argmin(1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):                      # centre feature = mean of members' OBSERVED values
            r = labels == j
            if r.any():
                cnt = M[r].sum(0)
                C[j] = np.where(cnt > 0, (X[r] * M[r]).sum(0) / np.maximum(cnt, 1), C[j])
                MC[j] = np.maximum(MC[j], (cnt > 0).astype(float))
    return labels, C, MC

def fcm(X, M, k, mode, seed, m=FCM_M, iters=150, tol=1e-5):
    """Fuzzy c-means. mode='partial' = PDS-FCM (Hathaway & Bezdek, 2001):
    centres use observed values only, distances are partial."""
    W = np.ones_like(X) if mode == 'proxy' else M.astype(float)
    rng = np.random.default_rng(seed)
    U = rng.dirichlet(np.ones(k), size=len(X))  # random initial memberships
    for _ in range(iters):
        Um = U ** m
        C = (Um.T @ (X * W)) / np.maximum(Um.T @ W, 1e-12)
        D = np.maximum(dist_to_centers(X, M, C, np.ones_like(C), mode), 1e-10)
        inv = D ** (-2 / (m - 1))
        U_new = inv / inv.sum(1, keepdims=True)
        done = np.abs(U_new - U).max() < tol
        U = U_new
        if done:
            break
    return U.argmax(1), C, np.ones_like(C)

def kmedoids(X, M, k, mode, seed):
    """K-Medoids with the deterministic PAM 'build' initialisation (as in KSCGAIN).
    partial: medoid candidates = rows with >= median observed features."""
    if mode == 'proxy':
        km = KMedoids(k, init='build', random_state=0).fit(X)
        return km.labels_, km.cluster_centers_, np.ones_like(km.cluster_centers_)
    nobs = M.sum(1)
    elig = np.where(nobs >= np.median(nobs))[0]
    Df = K.partial_distances(X[elig], M[elig], X[elig], M[elig]).astype(np.float64)
    km = KMedoids(k, metric='precomputed', init='build', random_state=0).fit(Df)
    rows = elig[km.medoid_indices_]
    C, MC = X[rows] * M[rows], M[rows].astype(float)
    return dist_to_centers(X, M, C, MC, 'partial').argmin(1), C, MC

ALGOS = {'K-Means': kmeans, 'FCM': fcm, 'K-Medoids': kmedoids}


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def soft(D, tau):
    Z = -D / tau
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)

def match_columns(lab_ref, lab, k):
    """Permutation of clusters in `lab` that best matches `lab_ref` (Hungarian)."""
    conf = np.zeros((k, k))
    np.add.at(conf, (lab_ref, lab), 1)
    r, c = linear_sum_assignment(-conf)
    order = np.empty(k, dtype=int); order[r] = c
    return order                                 # column order[j] of P matches ref cluster j

def mean_cos(A, B):
    return float(np.mean((A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run(name, args):
    tp = os.path.join(args.out, 'results', f'{name}_tuned.json')
    tuned = json.load(open(tp)) if os.path.exists(tp) else FALLBACK_TUNED[name]
    k, tau = int(tuned['k']), float(tuned['tau'])
    print(f'[{name}] k={k} tau={tau}', flush=True)
    X = prepare(name, args.data_dir)
    ones = np.ones_like(X)
    rows, labels_store = [], {}

    # complete-data reference for every algorithm (identical for both distances,
    # because the partial distance equals Euclidean when nothing is missing)
    ref = {}
    for alg, f in ALGOS.items():
        lab, C, MC = f(X, ones, k, 'proxy', 0)
        ref[alg] = (lab, soft(cdist(X, C), tau))

    for mr, ms in itertools.product(MRS, MASK_SEEDS):
        M = mcar_mask(X.shape, mr, name, ms)
        Xp = proxy_fill(X, M)
        for alg, f in ALGOS.items():
            for mode in ['proxy', 'partial']:
                t0 = time.time()
                Xin = Xp if mode == 'proxy' else X * M
                lab, C, MC = f(Xin, M, k, mode, 0)
                P = soft(dist_to_centers(Xin, M, C, MC, mode), tau)
                lab_ref, P_ref = ref[alg]
                P = P[:, match_columns(lab_ref, lab, k)]
                labels_store[(mr, ms, alg, mode)] = lab
                rows.append(dict(data=name, mr=mr, mask=ms, algorithm=alg,
                                 distance='mean-proxy' if mode == 'proxy' else 'partial',
                                 ari_vs_complete=adjusted_rand_score(lab_ref, lab),
                                 soft_agreement=mean_cos(P, P_ref),
                                 uniform_baseline=mean_cos(P_ref, np.full_like(P_ref, 1 / k)),
                                 seconds=round(time.time() - t0, 2)))
                print(f'  MR {mr} mask {ms} {alg:9s} {mode:7s} ARI {rows[-1]["ari_vs_complete"]:.3f} '
                      f'soft {rows[-1]["soft_agreement"]:.3f}', flush=True)

    raw = pd.DataFrame(rows)
    # 3. stability across masks: mean pairwise ARI of the five masked partitions
    across = []
    for (mr, alg, mode), _ in raw.groupby(['mr', 'algorithm', 'distance']):
        md = 'proxy' if mode == 'mean-proxy' else 'partial'
        labs = [labels_store[(mr, s, alg, md)] for s in MASK_SEEDS]
        aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]
        across.append(dict(data=name, mr=mr, algorithm=alg, distance=mode, ari_across_masks=np.mean(aris)))
    # + stability across initialisation seeds (first mask only)
    inits = []
    for mr in MRS:
        M = mcar_mask(X.shape, mr, name, MASK_SEEDS[0]); Xp = proxy_fill(X, M)
        for alg, f in ALGOS.items():
            for mode in ['proxy', 'partial']:
                Xin = Xp if mode == 'proxy' else X * M
                labs = [f(Xin, M, k, mode, s)[0] for s in INIT_SEEDS]
                aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]
                inits.append(dict(data=name, mr=mr, algorithm=alg,
                                  distance='mean-proxy' if mode == 'proxy' else 'partial',
                                  ari_across_inits=np.mean(aris)))
    return raw, pd.DataFrame(across), pd.DataFrame(inits)


def summarise_and_plot(raw, across, inits, out):
    g = raw.groupby(['data', 'mr', 'algorithm', 'distance'])
    s = g.agg(ari_vs_complete=('ari_vs_complete', 'mean'), ari_vs_complete_sd=('ari_vs_complete', 'std'),
              soft_agreement=('soft_agreement', 'mean'), soft_agreement_sd=('soft_agreement', 'std'),
              uniform_baseline=('uniform_baseline', 'mean')).reset_index()
    s = s.merge(across, on=['data', 'mr', 'algorithm', 'distance']).merge(inits, on=['data', 'mr', 'algorithm', 'distance'])
    s = s.round(4)
    s.to_csv(os.path.join(out, 'stability_summary.csv'), index=False)
    raw.to_csv(os.path.join(out, 'stability_raw.csv'), index=False)

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'K-Means': '#4C72B0', 'FCM': '#DD8452', 'K-Medoids': '#7B2D8E'}
    for name, d in s.groupby('data'):
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for (alg, dist), dd in d.groupby(['algorithm', 'distance']):
            ls = '-' if dist == 'partial' else '--'
            lbl = f'{alg} ({dist})'
            ax[0].errorbar(dd.mr, dd.ari_vs_complete, yerr=dd.ari_vs_complete_sd, color=colors[alg], ls=ls, marker='o', capsize=3, label=lbl)
            ax[1].errorbar(dd.mr, dd.soft_agreement, yerr=dd.soft_agreement_sd, color=colors[alg], ls=ls, marker='o', capsize=3)
            ax[2].plot(dd.mr, dd.ari_across_masks, color=colors[alg], ls=ls, marker='o')
        ax[1].plot(d.mr.unique(), d.groupby('mr').uniform_baseline.mean(), color='grey', ls=':', label='flat affinities')
        for a, t in zip(ax, ['ARI vs complete-data partition', 'Soft-affinity agreement (cosine)', 'ARI across masks']):
            a.set_title(t, fontsize=10); a.set_xlabel('Missing rate'); a.set_xticks([0.2, 0.4, 0.6, 0.8]); a.grid(alpha=0.3)
        ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
        fig.suptitle(name, fontsize=11); fig.tight_layout()
        fig.savefig(os.path.join(out, f'stability_{name}.pdf')); plt.close(fig)
    print(s.to_string())
    print(f'\nwrote {out}/stability_summary.csv, stability_raw.csv and the figures')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', default=['credit', 'airquality'])
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='kscgain_final_out')
    args = ap.parse_args()
    out = os.path.join(args.out, 'stability'); os.makedirs(out, exist_ok=True)
    parts = [run(n, args) for n in args.data]
    summarise_and_plot(pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts]),
                       pd.concat([p[2] for p in parts]), out)
