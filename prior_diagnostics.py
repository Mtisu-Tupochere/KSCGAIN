"""
Diagnostics of the KSCGAIN structural prior (Section 4.4.3 and Appendix D).

  Experiment 1  Reliability of the prior
      Do the soft affinities computed from the INCOMPLETE data agree with the
      affinities the same medoids would give on the COMPLETE data?
  Experiment 2  Missingness-pattern dependence
      A. hard partitions: ARI / NMI of the KSCGAIN partition (C_P) against the
         complete-data partition (C_X) and a mask-only partition (C_M)
      B. can the affinity vector be predicted from the mask alone?
         (constant / observed-count / full mask / positive control)
      C. Spearman correlation of the number of observed features with the
         affinity entropy and with the affinity error

No GAN is trained. Everything reuses the main pipeline (kscgain_final.py):
  * the same split, scaling, mask and hidden-validation entries
    (rep 0 = EXACTLY the mask of the main experiment, checked against
     K.make_condition);
  * the same medoids, rebuilt with the same deterministic code as
    K.prior_distances, and checked against the cached prior in cache/
    (cache_match = True means the prior used by the reported KSCGAIN runs is
     the one analysed here);
  * the tuned k and tau of each dataset (<data>_tuned.json).
Reps 1-4 are fresh masks on the same split, so the variability over masks can
be reported too. (The five training seeds of the main experiment all share
one mask and one deterministic prior, so they cannot provide this variability.)

The complete data are used ONLY to build the diagnostic reference.

Every finished (dataset, mechanism, MR, rep, distance) is one JSON line in
    kscgain_final_out/results/<data>_diag.jsonl
written with the same UnitLog class as the main log, so the script can be
stopped and restarted. (It is kept in its own file because report() in
kscgain_final.py would try to aggregate validation RMSEs that these records
do not have.) Per-row arrays go to kscgain_final_out/diagnostics/arrays/.

Usage (kscgain_final folder; the tune stage must be finished for the dataset):
  python prior_diagnostics.py --data lendingclub stock credit airquality
  python prior_diagnostics.py --data credit --mechs MCAR MAR      # supplementary MAR
  python prior_diagnostics.py --summary                           # tables + figure only
Outputs (kscgain_final_out/diagnostics/):
  diag_summary.csv   one row per data x mech x MR x distance x row set:
                     rep-0 value and mean / sd over reps
  diag_bins.csv      affinity agreement by sample-to-medoid overlap bin
  diag_overlap.pdf   agreement and entropy vs overlap (the main-text figure)
"""
import argparse, glob, hashlib, json, os, time
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn_extra.cluster import KMedoids

import kscgain_final as K

VERSION      = 1                         # bump if the metrics change (new log lines)
REPS         = [0, 1, 2, 3, 4]           # rep 0 = the main experiment's mask
MRS          = [0.2, 0.4, 0.6, 0.8]
# bins of a row's MEAN number of features co-observed with the medoids
OVERLAP_BINS = [(0, 0.999), (1, 2.999), (3, 5.999), (6, 10.999), (11, 1e9)]
BIN_LABELS   = ['<1', '1-2', '3-5', '6-10', '>10']


# =============================================================================
# 1. The condition: identical to K.make_condition, with a mask seed per rep
# =============================================================================
def build_condition(name, mech, mr, rep, args):
    """Split, scaling, mask and hidden-validation entries, in split order
    [train | val | test]. Line for line the code of K.make_condition; only
    the mask seed changes for rep > 0, and nothing is written to masks/."""
    X, y, cols, info = K.load_dataset(name, args.data_dir)
    n, d = X.shape
    perm = np.random.default_rng(0).permutation(n)               # fixed split, seed 0
    ntr, nva = int(n * 0.8), int(n * 0.1)
    Zs = (X - X.mean(0)) / (X.std(0) + 1e-12)                     # simulator input
    tag = f'{name}|{mech}|{mr}' if rep == 0 else f'{name}|{mech}|{mr}|diag{rep}'
    mseed = int(hashlib.md5(tag.encode()).hexdigest()[:8], 16)
    M = K.MASKERS[mech](Zs, mr, np.random.default_rng(mseed))
    Xp, Mp = X[perm], M[perm]
    # min-max scaling from observed training entries only
    Xtr_obs = np.where(Mp[:ntr] == 1, Xp[:ntr], np.nan)
    mn = np.nanmin(Xtr_obs, axis=0); mx = np.nanmax(Xtr_obs, axis=0)
    bad = ~np.isfinite(mn) | ~np.isfinite(mx)
    mn[bad] = Xp[:ntr, bad].min(0); mx[bad] = Xp[:ntr, bad].max(0)
    Xs = (Xp - mn) / ((mx - mn) + 1e-6)                           # COMPLETE scaled data
    # hidden validation entries (the model never sees them)
    rng = np.random.default_rng(0)
    val_hide = np.zeros_like(Mp, dtype=bool)
    v = slice(ntr, ntr + nva)
    val_hide[v] = (rng.uniform(size=Mp[v].shape) < K.VAL_HIDE_FRAC) & (Mp[v] == 1)
    M_in = Mp.copy(); M_in[val_hide] = 0
    return dict(name=name, mech=mech, mr=mr, X=Xs, M=Mp, M_in=M_in, ntr=ntr, nva=nva, n=n, d=d,
                actual_mr=float(1 - M.mean()))

def check_rep0(C, args):
    """rep 0 must reproduce the main experiment exactly."""
    ref = K.make_condition(C['name'], C['mech'], C['mr'], args)
    same = all(np.array_equal(C[k], ref[k]) for k in ('X', 'M', 'M_in'))
    if not same:
        raise RuntimeError(f"{C['name']} {C['mech']} {C['mr']}: rebuilt condition differs from the "
                           "main experiment - kscgain_final.py has changed since this script was written")


# =============================================================================
# 2. The prior: K.prior_distances, but also returning the medoid ROW indices
# =============================================================================
def fit_prior(C, k, dist):
    """Same deterministic code as K.prior_distances. Returns
       D (rows x k distances used by KSCGAIN), medoid row indices (split order),
       centers, cmask."""
    X, M, ntr = C['X'], C['M_in'], C['ntr']
    if dist == 'mean_proxy':
        col_means = np.nanmean(np.where(M[:ntr] == 1, X[:ntr], np.nan), axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.5)
        proxy = np.where(M == 1, X, col_means[None, :])
        fit = np.arange(ntr)
        if ntr > K.FIT_SUBSAMPLE:
            fit = np.random.default_rng(0).choice(ntr, K.FIT_SUBSAMPLE, replace=False)
        km = KMedoids(n_clusters=k, init='build', random_state=0).fit(proxy[fit])
        rows = fit[km.medoid_indices_]
        centers = km.cluster_centers_; cmask = np.ones_like(centers)
        D = cdist(proxy, centers, 'euclidean')
    else:
        n_obs = M[:ntr].sum(1)
        eligible = np.where(n_obs >= np.median(n_obs))[0]
        if len(eligible) > K.FIT_SUBSAMPLE:
            eligible = np.random.default_rng(0).choice(eligible, K.FIT_SUBSAMPLE, replace=False)
        fit = np.sort(eligible)
        Dfit = K.partial_distances(X[fit], M[fit], X[fit], M[fit]).astype(np.float64)
        km = KMedoids(n_clusters=k, metric='precomputed', init='build', random_state=0).fit(Dfit)
        rows = fit[km.medoid_indices_]
        cmask = M[rows].astype(np.float64); centers = X[rows] * cmask
        D = K.partial_distances(X, M, centers, cmask)
    return np.asarray(D, dtype=np.float64), rows, centers, cmask

def cache_match(C, k, dist, D, centers, args):
    """True/False if the cached prior of the main experiment exists and matches,
    None if there is no cache file (e.g. this distance was never run)."""
    path = os.path.join(args.out, 'cache', f"{C['name']}_{C['mech']}_{C['mr']}_{dist}_k{k}.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path)
    return bool(np.allclose(z['D'], D, atol=1e-5) and np.allclose(z['centers'], centers, atol=1e-6))


# =============================================================================
# 3. Small metric helpers (row-wise)
# =============================================================================
def entropy_n(P):
    """Normalised entropy per row: 1 = uniform, 0 = one-hot."""
    Pc = np.clip(P, 1e-12, 1)
    return -(Pc * np.log(Pc)).sum(1) / np.log(P.shape[1])

def jsd(P, Q):
    """Jensen-Shannon divergence per row, base 2, in [0, 1]."""
    P, Q = np.clip(P, 1e-12, 1), np.clip(Q, 1e-12, 1)
    Mx = 0.5 * (P + Q)
    return 0.5 * (P * np.log2(P / Mx)).sum(1) + 0.5 * (Q * np.log2(Q / Mx)).sum(1)

def cos(P, Q):
    return (P * Q).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(Q, axis=1) + 1e-12)


# =============================================================================
# 4. Experiment 1: agreement with the complete-data affinities
# =============================================================================
def exp1(P, P_ref, overlap, n_obs, idx, rng):
    """Metrics on the rows `idx`.
    skill_* = 1 - JSD(P, ref) / JSD(null, ref): 0 = no better than the null,
    1 = perfect. Nulls: flat affinities, and P permuted across rows (keeps the
    distribution of affinities, removes the link to the row)."""
    P, Q, ov, no = P[idx], P_ref[idx], overlap[idx], n_obs[idx]
    k = P.shape[1]
    U = np.full_like(Q, 1 / k)
    Pp = P[rng.permutation(len(P))]
    j, ju, jp = jsd(P, Q), jsd(U, Q), jsd(Pp, Q)
    top1 = (P.argmax(1) == Q.argmax(1))
    top1_perm = (Pp.argmax(1) == Q.argmax(1))
    H, Href = entropy_n(P), entropy_n(Q)
    rho_H = spearmanr(no, H).correlation if np.std(no) > 0 else np.nan
    rho_J = spearmanr(no, j).correlation if np.std(no) > 0 else np.nan
    res = dict(
        n_rows=len(idx),
        # how much information supports each sample-to-medoid distance
        overlap_mean=float(ov.mean()), overlap_median=float(np.median(ov)),
        pct_zero_overlap=float(100 * (ov == 0).mean()), pct_le2_overlap=float(100 * (ov <= 2).mean()),
        # concentration of the affinities
        entropy=float(H.mean()), entropy_ref=float(Href.mean()),
        # agreement with the complete-data reference
        jsd=float(j.mean()), jsd_uniform=float(ju.mean()), jsd_perm=float(jp.mean()),
        skill_vs_uniform=float(1 - j.mean() / ju.mean()) if ju.mean() > 0 else np.nan,
        skill_vs_perm=float(1 - j.mean() / jp.mean()) if jp.mean() > 0 else np.nan,
        cos=float(cos(P, Q).mean()), cos_uniform=float(cos(U, Q).mean()), cos_perm=float(cos(Pp, Q).mean()),
        top1=float(top1.mean()), top1_perm=float(top1_perm.mean()), top1_chance=1 / k,
        # Experiment 2C: does observation availability drive the affinities?
        spearman_nobs_entropy=float(rho_H), spearman_nobs_jsd=float(rho_J))
    # agreement by overlap bin (mean co-observed features of the row with the medoids)
    ovr = ov.mean(1)
    bins = []
    for (lo, hi), lab in zip(OVERLAP_BINS, BIN_LABELS):
        b = (ovr >= lo) & (ovr <= hi)
        if b.sum() >= 5:
            bins.append(dict(bin=lab, n=int(b.sum()), jsd=float(j[b].mean()),
                             skill_vs_uniform=float(1 - j[b].mean() / ju[b].mean()) if ju[b].mean() > 0 else np.nan,
                             top1=float(top1[b].mean()), entropy=float(H[b].mean())))
    return res, bins


# =============================================================================
# 5. Experiment 2A: hard partitions
# =============================================================================
_CX_CACHE = {}

def complete_partition(C, k):
    """C_X: Euclidean K-Medoids (PAM build) on the COMPLETE training rows,
    fitted on the same <= FIT_SUBSAMPLE subsample rule, then every training
    row assigned to its nearest medoid. Same for every mask (split is fixed)."""
    key = (C['name'], k)
    if key not in _CX_CACHE:
        X, ntr = C['X'], C['ntr']
        fit = np.arange(ntr)
        if ntr > K.FIT_SUBSAMPLE:
            fit = np.random.default_rng(0).choice(ntr, K.FIT_SUBSAMPLE, replace=False)
        km = KMedoids(n_clusters=k, init='build', random_state=0).fit(X[fit])
        _CX_CACHE[key] = cdist(X[:ntr], km.cluster_centers_).argmin(1)
    return _CX_CACHE[key]

def mask_partition(C, k):
    """C_M: K-Medoids (PAM build) on the binary masks with Hamming distance."""
    M, ntr = C['M_in'][:, :C['d']], C['ntr']
    fit = np.arange(ntr)
    if ntr > K.FIT_SUBSAMPLE:
        fit = np.random.default_rng(0).choice(ntr, K.FIT_SUBSAMPLE, replace=False)
    km = KMedoids(n_clusters=k, metric='hamming', init='build', random_state=0).fit(M[fit])
    return cdist(M[:ntr], M[fit][km.medoid_indices_], 'hamming').argmin(1)

def exp2a(lab_P, lab_X, lab_M):
    return dict(ari_P_X=adjusted_rand_score(lab_X, lab_P), nmi_P_X=normalized_mutual_info_score(lab_X, lab_P),
                ari_P_M=adjusted_rand_score(lab_M, lab_P), nmi_P_M=normalized_mutual_info_score(lab_M, lab_P),
                # calibration: how much the masks themselves reflect the data (about 0 under MCAR)
                ari_X_M=adjusted_rand_score(lab_X, lab_M), nmi_X_M=normalized_mutual_info_score(lab_X, lab_M))


# =============================================================================
# 6. Experiment 2B: predict the affinity vector from what a row reveals
# =============================================================================
def fit_predict(Ftr, Ptr, Fte, hidden=0, l2=1e-4, iters=300, seed=0):
    """Softmax regression (or a one-hidden-layer MLP) trained with soft targets
    (cross-entropy to the affinity vector = KL up to a constant), full batch,
    L-BFGS. Inputs are standardised with training statistics."""
    torch.manual_seed(seed)
    mu, sd = Ftr.mean(0), Ftr.std(0)
    sd[sd < 1e-6] = 1.0          # constant in training (e.g. always-observed MAR columns): no rescaling
    A = torch.tensor((Ftr - mu) / sd, dtype=torch.float64)
    B = torch.tensor((Fte - mu) / sd, dtype=torch.float64)
    T = torch.tensor(Ptr, dtype=torch.float64)
    p, k = A.shape[1], T.shape[1]
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(p, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, k)).double()
    else:
        net = torch.nn.Linear(p, k).double()
    opt = torch.optim.LBFGS(net.parameters(), max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = -(T * torch.log_softmax(net(A), 1)).sum(1).mean()
        loss = loss + l2 * sum((w ** 2).sum() for w in net.parameters())
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return torch.softmax(net(B), 1).numpy()

def exp2b(C, P, hidden):
    """Fit on training rows, evaluate on the held-out rows (validation + test).
    Each predictor sees a different part of what the prior could depend on:
      constant  : nothing (mean training affinity)
      count     : only how many features are observed
      mask      : which features are observed (missingness pattern)
      observed  : observed values (mean-filled) + mask = everything the prior
                  can see -> positive control: shows the predictor CAN recover
                  the affinities when the information is there."""
    d, ntr = C['d'], C['ntr']
    M = C['M_in'][:, :d]
    tr, ho = np.arange(ntr), np.arange(ntr, C['n'])
    col_means = np.nanmean(np.where(M[:ntr] == 1, C['X'][:ntr], np.nan), axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.5)
    filled = np.where(M == 1, C['X'], col_means[None, :])
    cnt = M.sum(1, keepdims=True) / d
    feats = {'count': np.hstack([cnt, cnt ** 2]), 'mask': M, 'observed': np.hstack([filled, M])}
    base = jsd(np.repeat(P[tr].mean(0, keepdims=True), len(ho), 0), P[ho]).mean()
    out = dict(pred_jsd_constant=float(base))
    for nm, F_ in feats.items():
        Ph = fit_predict(F_[tr], P[tr], F_[ho], hidden=hidden)
        jj = jsd(Ph, P[ho]).mean()
        out[f'pred_jsd_{nm}'] = float(jj)
        out[f'pred_skill_{nm}'] = float(1 - jj / base) if base > 0 else np.nan   # 0 = no better than constant
    return out


# =============================================================================
# 7. One (dataset, mechanism, MR, rep): both distances, all metrics
# =============================================================================
def run_condition(name, mech, mr, rep, tuned, log, args):
    k, tau = int(tuned['k']), float(tuned['tau'])
    specs = {dist: dict(exp='diag', version=VERSION, data=name, mech=mech, mr=mr, rep=rep, dist=dist,
                        k=k, tau=tau, hidden=args.hidden) for dist in K.DISTANCES}
    todo = [d_ for d_, sp in specs.items() if log.get(sp) is None]
    if not todo:
        return
    t0 = time.time()
    C = build_condition(name, mech, mr, rep, args)
    if rep == 0:
        check_rep0(C, args)
    d, ntr = C['d'], C['ntr']
    Mf = C['M_in'][:, :d]
    n_obs = Mf.sum(1)
    lab_X = complete_partition(C, k)
    lab_M = mask_partition(C, k)
    rng = np.random.default_rng(1)
    rowsets = {'train': np.arange(ntr), 'test': np.arange(ntr + C['nva'], C['n'])}

    for dist in todo:
        D, rows, centers, cmask = fit_prior(C, k, dist)
        P = K.softmax_tau(D, tau)                                    # what KSCGAIN is given
        P_ref = K.softmax_tau(cdist(C['X'], C['X'][rows]), tau)      # same medoids, complete data
        overlap = Mf @ C['M_in'][rows].T                             # co-observed features per pair
        rec = dict(used_by_kscgain=(dist == tuned['dist']), actual_mr=round(C['actual_mr'], 4),
                   cache_match=cache_match(C, k, dist, D, centers, args) if rep == 0 else None,
                   medoid_rows=[int(r) for r in rows],                # split-order indices
                   medoid_nobs=[int(x) for x in C['M_in'][rows].sum(1)],
                   medoid_nobs_median=float(np.median(C['M_in'][rows].sum(1))))
        rec['by_rows'] = {}
        for rs, idx in rowsets.items():
            res, bins = exp1(P, P_ref, overlap, n_obs, idx, rng)
            rec['by_rows'][rs] = dict(res, bins=bins)
        rec.update(exp2a(D[:ntr].argmin(1), lab_X, lab_M))
        rec.update(exp2b(C, P, args.hidden))
        rec['minutes'] = round((time.time() - t0) / 60, 2)
        log.add(specs[dist], rec)
        # per-row arrays for figures (small: rows x k)
        adir = os.path.join(args.out, 'diagnostics', 'arrays'); os.makedirs(adir, exist_ok=True)
        np.savez_compressed(os.path.join(adir, f'{name}_{mech}_{mr}_rep{rep}_{dist}.npz'),
                            P=P.astype(np.float32), P_ref=P_ref.astype(np.float32),
                            overlap=overlap.astype(np.int16), n_obs=n_obs.astype(np.int16),
                            medoid_rows=rows, ntr=ntr, nva=C['nva'])
        tr = rec['by_rows']['train']
        print(f"  {name} {mech} MR {mr} rep {rep} {dist:10s} cache={rec['cache_match']} "
              f"overlap {tr['overlap_mean']:.1f} zero {tr['pct_zero_overlap']:.1f}% "
              f"H {tr['entropy']:.2f} skill {tr['skill_vs_uniform']:.2f} top1 {tr['top1']:.2f} | "
              f"ARI P-X {rec['ari_P_X']:.3f} P-M {rec['ari_P_M']:.3f} | "
              f"mask skill {rec['pred_skill_mask']:.2f} obs skill {rec['pred_skill_observed']:.2f}", flush=True)


# =============================================================================
# 8. Summary tables and the overlap figure
# =============================================================================
SCALARS = ['overlap_mean', 'overlap_median', 'pct_zero_overlap', 'pct_le2_overlap', 'entropy', 'entropy_ref',
           'jsd', 'jsd_uniform', 'jsd_perm', 'skill_vs_uniform', 'skill_vs_perm', 'cos', 'cos_uniform',
           'cos_perm', 'top1', 'top1_perm', 'top1_chance', 'spearman_nobs_entropy', 'spearman_nobs_jsd']
GLOBAL = ['medoid_nobs_median', 'ari_P_X', 'nmi_P_X', 'ari_P_M', 'nmi_P_M', 'ari_X_M', 'nmi_X_M',
          'pred_jsd_constant', 'pred_skill_count', 'pred_skill_mask', 'pred_skill_observed']

def summary(args):
    flat, binrows = [], []
    for path in sorted(glob.glob(os.path.join(args.out, 'results', '*_diag.jsonl'))):
        for r in K.UnitLog(path).done.values():
            if r.get('version') != VERSION:
                continue
            for rs, res in r['by_rows'].items():
                base = dict(data=r['data'], mech=r['mech'], mr=r['mr'], dist=r['dist'],
                            used_by_kscgain=r['used_by_kscgain'], rep=r['rep'], rows=rs,
                            cache_match=r['cache_match'])
                flat.append(dict(base, **{c: res[c] for c in SCALARS}, **{c: r[c] for c in GLOBAL}))
                for b in res['bins']:
                    binrows.append(dict(base, **b))
    if not flat:
        print('no diagnostics yet'); return
    odir = os.path.join(args.out, 'diagnostics'); os.makedirs(odir, exist_ok=True)
    df = pd.DataFrame(flat)
    keys = ['data', 'mech', 'mr', 'dist', 'used_by_kscgain', 'rows']
    cols = SCALARS + GLOBAL
    rep0 = df[df.rep == 0].set_index(keys)[cols + ['cache_match']].add_suffix('_rep0')
    agg = df.groupby(keys)[cols].agg(['mean', 'std'])
    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    nrep = df.groupby(keys).rep.nunique().rename('n_reps')
    s = rep0.join(agg, how='outer').join(nrep).reset_index().round(4)
    s.to_csv(os.path.join(odir, 'diag_summary.csv'), index=False)
    b = pd.DataFrame(binrows)
    if len(b):
        b = b.groupby(keys + ['bin']).agg(n=('n', 'mean'), jsd=('jsd', 'mean'),
                                          skill_vs_uniform=('skill_vs_uniform', 'mean'),
                                          top1=('top1', 'mean'), entropy=('entropy', 'mean')).reset_index().round(4)
        b.to_csv(os.path.join(odir, 'diag_bins.csv'), index=False)

    # console: the KSCGAIN prior, training rows, MCAR
    v = s[(s.rows == 'train') & s.used_by_kscgain]
    show = ['data', 'mech', 'mr', 'n_reps', 'cache_match_rep0', 'overlap_mean_mean', 'pct_zero_overlap_mean',
            'entropy_mean', 'skill_vs_uniform_mean', 'skill_vs_perm_mean', 'top1_mean', 'ari_P_X_mean',
            'ari_P_M_mean', 'ari_X_M_mean', 'pred_skill_mask_mean', 'pred_skill_observed_mean']
    print(v[show].to_string(index=False))

    # figure: agreement and entropy vs overlap bin, KSCGAIN prior, MCAR, training rows
    if len(b):
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        bb = b[(b.rows == 'train') & b.used_by_kscgain & (b.mech == 'MCAR')]
        names = sorted(bb.data.unique())
        fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 2.9), squeeze=False)
        colors = {0.2: '#4C72B0', 0.4: '#DD8452', 0.6: '#7B2D8E', 0.8: '#55A868'}
        for ax, nm in zip(axes[0], names):
            for mr, g in bb[bb.data == nm].groupby('mr'):
                g = g.set_index('bin').reindex(BIN_LABELS).dropna(subset=['jsd'])
                x = [BIN_LABELS.index(i) for i in g.index]
                ax.plot(x, g.skill_vs_uniform, marker='o', color=colors.get(mr), label=f'MR = {mr}')
                ax.plot(x, 1 - g.entropy, ls=':', color=colors.get(mr))
            ax.axhline(0, color='grey', lw=0.8)
            ax.set_xticks(range(len(BIN_LABELS))); ax.set_xticklabels(BIN_LABELS, fontsize=8)
            ax.set_title(nm, fontsize=10); ax.set_xlabel('Mean co-observed features with medoids', fontsize=8)
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel('Skill vs flat (solid)\n1 - entropy (dotted)', fontsize=8)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(odir, 'diag_overlap.pdf')); plt.close(fig)
    print(f'\nwrote {odir}/diag_summary.csv, diag_bins.csv, diag_overlap.pdf')


# =============================================================================
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='*', default=[])
    ap.add_argument('--mechs', nargs='+', default=['MCAR'])
    ap.add_argument('--mrs', nargs='+', type=float, default=MRS)
    ap.add_argument('--reps', nargs='+', type=int, default=REPS)
    ap.add_argument('--hidden', type=int, default=0, help='0 = softmax regression; >0 = MLP width for Exp. 2B')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='kscgain_final_out')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    if not args.summary:
        for name in args.data:
            tp = os.path.join(args.out, 'results', f'{name}_tuned.json')
            if not os.path.exists(tp):
                print(f'[{name}] no tuned.json (run the tune stage first), skipped'); continue
            tuned = json.load(open(tp))
            log = K.UnitLog(os.path.join(args.out, 'results', f'{name}_diag.jsonl'))
            print(f"[{name}] k={tuned['k']} tau={tuned['tau']} KSCGAIN distance={tuned['dist']}", flush=True)
            for mech in args.mechs:
                for mr in args.mrs:
                    for rep in args.reps:
                        run_condition(name, mech, mr, rep, tuned, log, args)
    summary(args)
