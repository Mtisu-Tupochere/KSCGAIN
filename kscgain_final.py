"""
KSCGAIN — final experiment pipeline (corrected protocol)
=========================================================

Method: GAIN conditioned on a soft-affinity prior from missingness-aware K-Medoids.

Everything below follows the experimental protocol described in the paper:
  * 80/10/10 train/validation/test split (fixed, seed 0).
  * Validation = 20% of the OBSERVED entries of the validation rows are hidden,
    and they are hidden *before* the cluster prior is built (no validation leak).
  * No ground-truth missing values enter any loss (reconstruction, alignment
    and clustering losses use observed entries only).
  * Early stopping: the generator weights (and the prior that goes with them)
    with the lowest validation RMSE are restored before testing.
  * K-Medoids uses the PAM 'build' initialisation.
  * Scaling (min-max) uses OBSERVED TRAINING entries only.

Experiments run per dataset (all resumable, every finished seed-run is logged):
  1. tune      MCAR, MR = 0.4, 2 tuning seeds (100, 101):
                 T1  k x distance  (tau = 1, theta = 0)
                 T2  tau           (given best k, distance)
                 T3  theta         (given best k, distance, tau)
               In every step beta is chosen from TUNE_BETAS on validation.
  2. main      MCAR / MAR / MNAR  x  MR 0.2, 0.4, 0.6, 0.8,  5 fresh seeds (0–4),
               V0 (plain GAIN) and KSCGAIN (tuned k, distance, tau, theta),
               beta chosen PER CONDITION on validation from BETA_GRID.
  3. abl_bt    (beta, theta) sensitivity, MCAR, MR 0.2 and 0.6.
               beta = 0 keeps the affinity columns as generator inputs but turns
               the clustering loss off ("conditioning only"). V0 + theta
               (alignment loss without any prior) is also run as a control.
  4. abl_var   Variant ablation, MCAR, MR 0.2 and 0.6:
               S (mean-proxy, static), P (partial, static), R (mean-proxy + refresh),
               PR (partial + refresh), SHUF (tuned KSCGAIN with shuffled affinities,
               at the beta KSCGAIN selected).

Usage
-----
  python kscgain_final.py run    --data letter          # all stages for one dataset
  python kscgain_final.py run    --data letter --stages tune,main
  python kscgain_final.py report                        # merge everything into one CSV
  python kscgain_final.py run    --data airquality --smoke   # 2-minute pipeline test

Outputs (under --out, default ./kscgain_final_out):
  results/<data>_units.jsonl   one line per finished seed-run (the checkpoint log)
  results/<data>_tuned.json    tuned k, distance, tau, theta
  kscgain_final_results.csv    the single summary file (written by `report`, and
                               automatically at the end of every `run`)
  masks/<data>_<mech>_<mr>.npz masks, split and scaling, for running FCM-GAN on
                               exactly the same data
  imputed/<data>/...npz        imputed datasets (original scale and row order) for
                               datasets with save_imputed=True (downstream task)
  cache/                       K-Medoids distances (reused across beta, tau, seeds)
"""
import argparse, hashlib, json, os, time, glob
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import brentq, linear_sum_assignment
from scipy.spatial import distance
from scipy import stats
from sklearn_extra.cluster import KMedoids

torch.set_num_threads(1)

# =============================================================================
# 1. CONFIGURATION — edit this block for your datasets
# =============================================================================
# file        : CSV in --data-dir, numeric columns only, header row
# label       : name of the target column for the downstream task (it is removed
#               before imputation and saved next to the imputed data), or None
# k_grid      : candidate numbers of clusters for tuning
# max_rows    : random subsample (seed 0) for very large datasets, None = all rows
# save_imputed: save imputed datasets of the main experiment (for downstream tasks)
DATASETS = {
    'letter':      dict(file='letter.csv',      label='letter', k_grid=[4, 8, 12, 16], max_rows=None,  save_imputed=True),
    'credit':      dict(file='credit.csv',      label='default', k_grid=[4, 8, 12, 16], max_rows=None,  save_imputed=True),
    'wine':        dict(file='wine.csv',        label='quality', k_grid=[4, 8, 12, 16], max_rows=None,  save_imputed=True),
    'airquality':  dict(file='airquality.csv',  label=None, k_grid=[4, 8, 12, 16], max_rows=None,  save_imputed=False),
    'news':        dict(file='news.csv',        label=None, k_grid=[4, 8, 12, 16], max_rows=None,  save_imputed=False),
    'stock':       dict(file='stock.csv',       label=None, k_grid=[4, 8, 12, 16], max_rows=None,  save_imputed=False),
    'lendingclub': dict(file='lendingclub.csv', label=None, k_grid=[4, 8, 12, 16], max_rows=30000, save_imputed=False),
}

MECHS        = ['MCAR', 'MAR', 'MNAR']
MR_GRID      = [0.2, 0.4, 0.6, 0.8]
BETA_GRID    = [0.5, 1, 2, 5, 10]          # per-condition beta selection (main)
TUNE_MECH, TUNE_MR = 'MCAR', 0.4           # reference condition for tuning
TUNE_SEEDS   = [100, 101]                  # tuning seeds (never reported)
FINAL_SEEDS  = [0, 1, 2, 3, 4]             # fresh seeds for all reported results
TUNE_BETAS   = [1, 5]                      # beta grid used inside tuning steps
TAU_GRID     = [0.05, 0.1, 0.25, 0.5, 1.0]
THETA_GRID   = [0, 0.1, 0.5, 1, 5]
DISTANCES    = ['mean_proxy', 'partial']
ABL_MRS      = [0.2, 0.6]
ABL_BETAS    = [0] + BETA_GRID             # beta = 0: affinity as input only

# GAIN settings (unchanged from the paper)
ALPHA, HINT, BATCH = 10, 0.9, 128
ITERS, EVAL_EVERY  = 10000, 100
REFRESH_EVERY      = 2000                  # only used by R / PR
FIT_SUBSAMPLE      = 10000                 # rows used to fit K-Medoids
VAL_HIDE_FRAC      = 0.2                   # share of observed validation entries hidden
MAR_P_OBS          = 0.3                   # MAR: share of columns that stay fully observed

# =============================================================================
# 2. DATA LOADING
# =============================================================================
def load_dataset(name, data_dir):
    """Read the CSV, separate the label, drop incomplete rows and constant columns."""
    cfg = DATASETS[name]
    df = pd.read_csv(os.path.join(data_dir, cfg['file']))
    df.columns = [c.strip() for c in df.columns]
    y = None
    if cfg['label'] is not None:
        y = df[cfg['label']].values
        df = df.drop(columns=[cfg['label']])
    bad = df.select_dtypes(exclude='number').columns.tolist()
    if bad:
        raise ValueError(f'{name}: non-numeric columns {bad} — encode them before running')
    keep = ~df.isna().any(axis=1).values          # ground truth must be complete
    if y is not None:
        keep &= ~pd.isna(y)
    df = df[keep]; y = y[keep] if y is not None else None
    const = df.columns[df.nunique() <= 1].tolist()
    df = df.drop(columns=const)
    X = df.values.astype(np.float64)
    info = dict(rows_dropped_incomplete=int((~keep).sum()), const_cols_dropped=const)
    if cfg['max_rows'] and len(X) > cfg['max_rows']:
        sel = np.sort(np.random.default_rng(0).choice(len(X), cfg['max_rows'], replace=False))
        X = X[sel]; y = y[sel] if y is not None else None
        info['subsampled_to'] = cfg['max_rows']
    return X, y, list(df.columns), info

# =============================================================================
# 3. MISSINGNESS MECHANISMS  (Muzellec et al., 2020, ICML — "Missing data
#    imputation using optimal transport"; same definitions as in HyperImpute)
#    All return M with 1 = observed, 0 = missing.
# =============================================================================
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def _fit_intercept(logit, p):
    """Intercept b such that mean(sigmoid(logit + b)) = p (bisection / Brent)."""
    return brentq(lambda b: _sigmoid(logit + b).mean() - p, -100, 100)

def mask_mcar(Z, p, rng):
    """MCAR: every entry is missing independently with probability p."""
    return (rng.uniform(size=Z.shape) >= p).astype(np.float64)

def mask_mar(Z, p, rng, p_obs=MAR_P_OBS):
    """MAR (logistic): a random 30% of columns are always observed; each other
    column j is missing with probability sigmoid(z_obs . w_j + b_j), w_j ~ N(0, I)
    rescaled to unit-variance logits, b_j fitted so column j has missing rate p.
    NOTE: p is the missing rate of the 70% affected columns; the overall rate is
    about 0.7 p (the actual overall rate is logged)."""
    n, d = Z.shape
    d_obs = max(int(p_obs * d), 1)
    obs_cols = rng.choice(d, d_obs, replace=False)
    na_cols = np.setdiff1d(np.arange(d), obs_cols)
    W = rng.normal(size=(d_obs, len(na_cols)))
    L = Z[:, obs_cols] @ W
    L = L / (L.std(axis=0, keepdims=True) + 1e-12)
    M = np.ones((n, d))
    for c, j in enumerate(na_cols):
        b = _fit_intercept(L[:, c], p)
        M[:, j] = (rng.uniform(size=n) >= _sigmoid(L[:, c] + b)).astype(np.float64)
    return M

def mask_mnar(Z, p, rng):
    """MNAR (self-masking logistic): entry (i, j) is missing with probability
    sigmoid(s_j z_ij + b_j), s_j = +/-1 at random (so high values are more likely
    missing in some columns, low values in others), b_j fitted to give rate p.
    Missingness depends on the value itself, hence MNAR."""
    n, d = Z.shape
    s = np.sign(rng.normal(size=d))
    M = np.ones((n, d))
    for j in range(d):
        L = s[j] * Z[:, j]
        b = _fit_intercept(L, p)
        M[:, j] = (rng.uniform(size=n) >= _sigmoid(L + b)).astype(np.float64)
    return M

MASKERS = {'MCAR': mask_mcar, 'MAR': mask_mar, 'MNAR': mask_mnar}

# =============================================================================
# 4. ONE EXPERIMENTAL CONDITION  (dataset x mechanism x missing rate)
# =============================================================================
_COND_CACHE = {}

def make_condition(name, mech, mr, args):
    """Build split, mask, scaling and the hidden-validation mask for a condition.
    Arrays are stored in split order [train | val | test]."""
    key = (name, mech, mr)
    if key in _COND_CACHE:
        return _COND_CACHE[key]
    X, y, cols, info = load_dataset(name, args.data_dir)
    n, d = X.shape

    # Fixed split (seed 0) — identical for every mechanism, rate and variant
    perm = np.random.default_rng(0).permutation(n)
    ntr, nva = int(n * 0.8), int(n * 0.1)

    # Mask: simulated on standardised complete data (the simulator may look at
    # true values; the model never does). Seed depends on the condition only.
    Zs = (X - X.mean(0)) / (X.std(0) + 1e-12)
    mseed = int(hashlib.md5(f'{name}|{mech}|{mr}'.encode()).hexdigest()[:8], 16)
    M = MASKERS[mech](Zs, mr, np.random.default_rng(mseed))

    Xp, Mp = X[perm], M[perm]
    # Min-max scaling from OBSERVED TRAINING entries only
    Xtr_obs = np.where(Mp[:ntr] == 1, Xp[:ntr], np.nan)
    mn = np.nanmin(Xtr_obs, axis=0); mx = np.nanmax(Xtr_obs, axis=0)
    bad = ~np.isfinite(mn) | ~np.isfinite(mx)          # column never observed in training
    mn[bad] = Xp[:ntr, bad].min(0); mx[bad] = Xp[:ntr, bad].max(0)
    scale = (mx - mn) + 1e-6
    Xs = (Xp - mn) / scale

    # Hidden validation entries (20% of observed validation entries)
    rng = np.random.default_rng(0)
    val_hide = np.zeros_like(Mp, dtype=bool)
    v = slice(ntr, ntr + nva)
    val_hide[v] = (rng.uniform(size=Mp[v].shape) < VAL_HIDE_FRAC) & (Mp[v] == 1)
    M_in = Mp.copy(); M_in[val_hide] = 0              # what the model is allowed to see

    C = dict(name=name, mech=mech, mr=mr, X=Xs, M=Mp, M_in=M_in, val_hide=val_hide,
             perm=perm, ntr=ntr, nva=nva, n=n, d=d, mn=mn, scale=scale, y=y, cols=cols,
             actual_mr=float(1 - M.mean()), info=info)

    # Export mask/split/scaling once, so FCM-GAN can be run on identical data
    mdir = os.path.join(args.out, 'masks'); os.makedirs(mdir, exist_ok=True)
    mpath = os.path.join(mdir, f'{name}_{mech}_{mr}.npz')
    if not os.path.exists(mpath):
        inv = np.argsort(perm)                         # back to original row order
        np.savez_compressed(mpath, M=M, val_hide=val_hide[inv], perm=perm, n_train=ntr,
                            n_val=nva, mn=mn, scale=scale, columns=np.array(cols))
    _COND_CACHE.clear(); _COND_CACHE[key] = C           # keep one condition in memory
    return C

# =============================================================================
# 5. K-MEDOIDS PRIOR  (distances cached; tau applied afterwards)
# =============================================================================
def partial_distances(A, MA, B, MB, chunk=2048):
    """Euclidean distance over co-observed features, rescaled by d / #co-observed.
    Pairs with no co-observed feature get the average distance (neutral)."""
    d = A.shape[1]
    A0 = (A * MA).astype(np.float32); MA = MA.astype(np.float32)
    B0 = (B * MB).astype(np.float32); MB = MB.astype(np.float32)
    B0sq = B0 ** 2
    out = np.empty((len(A), len(B)), dtype=np.float32)
    for s in range(0, len(A), chunk):
        a0, ma = A0[s:s + chunk], MA[s:s + chunk]
        sq = (a0 ** 2) @ MB.T + ma @ B0sq.T - 2 * a0 @ B0.T
        cnt = ma @ MB.T
        dist = np.sqrt(np.maximum(sq, 0) * d / np.maximum(cnt, 1))
        dist[cnt == 0] = np.nan
        out[s:s + chunk] = dist
    out[np.isnan(out)] = np.nanmean(out)
    return out

def softmax_tau(D, tau):
    return torch.softmax(torch.tensor(-np.asarray(D, dtype=np.float64) / tau), dim=1).numpy()

def flatness(P):
    """Normalised entropy of the affinities: 1 = uniform, 0 = one-hot."""
    Pc = np.clip(P, 1e-12, 1)
    return float((-(Pc * np.log(Pc)).sum(1)).mean() / np.log(P.shape[1]))

def prior_distances(C, k, dist, args):
    """Distances of every row to k medoids (training rows only fit the medoids;
    validation rows use M_in, so hidden validation entries stay hidden)."""
    cdir = os.path.join(args.out, 'cache'); os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, f"{C['name']}_{C['mech']}_{C['mr']}_{dist}_k{k}.npz")
    if os.path.exists(path):
        z = np.load(path); return z['D'], z['centers'], z['cmask']
    X, M, ntr = C['X'], C['M_in'], C['ntr']
    if dist == 'mean_proxy':
        col_means = np.nanmean(np.where(M[:ntr] == 1, X[:ntr], np.nan), axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.5)
        proxy = np.where(M == 1, X, col_means[None, :])      # observed values + training means
        fit = np.arange(ntr)
        if ntr > FIT_SUBSAMPLE:
            fit = np.random.default_rng(0).choice(ntr, FIT_SUBSAMPLE, replace=False)
        km = KMedoids(n_clusters=k, init='build', random_state=0).fit(proxy[fit])
        centers = km.cluster_centers_; cmask = np.ones_like(centers)
        D = distance.cdist(proxy, centers, 'euclidean')
    else:
        n_obs = M[:ntr].sum(1)
        eligible = np.where(n_obs >= np.median(n_obs))[0]     # avoid sparse rows as medoids
        if len(eligible) > FIT_SUBSAMPLE:
            eligible = np.random.default_rng(0).choice(eligible, FIT_SUBSAMPLE, replace=False)
        fit = np.sort(eligible)
        Dfit = partial_distances(X[fit], M[fit], X[fit], M[fit]).astype(np.float64)
        km = KMedoids(n_clusters=k, metric='precomputed', init='build', random_state=0).fit(Dfit)
        rows = fit[km.medoid_indices_]
        cmask = M[rows].astype(np.float64); centers = X[rows] * cmask
        D = partial_distances(X, M, centers, cmask)
    np.savez_compressed(path, D=D, centers=centers, cmask=cmask)
    return D, centers, cmask

# =============================================================================
# 6. GAIN + PRIOR: TRAIN ONE SEED-RUN
# =============================================================================
def _W(shape):
    return torch.tensor(np.random.normal(size=shape, scale=1. / np.sqrt(shape[0] / 2.)), requires_grad=True)

def _b(n):
    return torch.zeros(n, dtype=torch.float64, requires_grad=True)

def _net(P, x, m):
    """3-layer MLP used for both generator and discriminator (as in GAIN)."""
    h = F.relu(torch.cat([x, m], 1) @ P[0] + P[1])
    h = F.relu(h @ P[2] + P[3])
    return torch.sigmoid(h @ P[4] + P[5])

def train_unit(C, spec, args, want_imputed=False):
    """Train one seed for one configuration and return validation/test metrics.
    spec keys: variant, k, dist, tau, theta, beta, seed, refresh, shuffle."""
    t0 = time.time()
    np.random.seed(spec['seed']); torch.manual_seed(spec['seed'])
    d, ntr, nva = C['d'], C['ntr'], C['nva']
    tr, va, te = slice(0, ntr), slice(ntr, ntr + nva), slice(ntr + nva, C['n'])
    use_aff = spec['variant'] != 'V0'
    tau, theta, beta = spec['tau'], spec['theta'], spec['beta']

    X, M, M_in = C['X'].copy(), C['M'].copy(), C['M_in'].copy()
    perms, centers, cmask = None, None, None
    if use_aff:
        D, centers, cmask = prior_distances(C, spec['k'], spec['dist'], args)
        A = softmax_tau(D, tau)
        if spec['variant'] == 'U':   # capacity control: same K extra columns, no information
            A = np.full_like(A, 1.0 / A.shape[1])
        if spec['shuffle']:     # fixed within-split permutations of the affinities
            r = np.random.default_rng(123)
            perms = [r.permutation(ntr), r.permutation(nva), r.permutation(C['n'] - ntr - nva)]
            A = np.concatenate([A[tr][perms[0]], A[va][perms[1]], A[te][perms[2]]])
        ones = np.ones_like(A)
        X = np.concatenate([X, A], 1); M = np.concatenate([M, ones], 1); M_in = np.concatenate([M_in, ones], 1)
    Dim = X.shape[1]
    Xtr, Mtr = X[tr], M[tr]

    G = [_W([2 * Dim, Dim]), _b(Dim), _W([Dim, Dim]), _b(Dim), _W([Dim, Dim]), _b(Dim)]
    Dn = [_W([2 * Dim, Dim]), _b(Dim), _W([Dim, Dim]), _b(Dim), _W([Dim, Dim]), _b(Dim)]
    optG, optD = torch.optim.Adam(G), torch.optim.Adam(Dn)

    def Z(m):                                   # GAIN noise for missing entries
        return np.random.uniform(0., 0.01, size=[m, Dim])

    def impute(Xr, Mr):                         # fill missing entries with the generator
        NX = Mr * Xr + (1 - Mr) * Z(len(Xr))
        with torch.no_grad():
            out = _net(G, torch.tensor(NX), torch.tensor(Mr)).numpy()
        return out

    def cluster_loss(hat_x, prior):             # affinity of the imputed row vs its prior
        c, cm = torch.tensor(centers), torch.tensor(cmask)
        sq = (hat_x ** 2) @ cm.T - 2 * hat_x @ (c * cm).T + ((c * cm) ** 2).sum(1)
        dd = torch.sqrt(torch.clamp(sq, min=0) * cm.shape[1] / cm.sum(1).clamp(min=1) + 1e-12)
        return torch.mean(1 - F.cosine_similarity(prior, F.softmax(-dd / tau, 1), dim=1))

    def refresh():                              # Option 2: re-cluster the imputed data
        nonlocal centers, cmask
        imp = {}
        for s, Mm in ((tr, M), (va, M_in), (te, M)):
            g = impute(X[s], Mm[s])[:, :d]
            imp[s.start] = Mm[s][:, :d] * X[s][:, :d] + (1 - Mm[s][:, :d]) * g
        itr = imp[0]
        fit = np.arange(ntr) if ntr <= FIT_SUBSAMPLE else np.random.default_rng(0).choice(ntr, FIT_SUBSAMPLE, replace=False)
        new_c = KMedoids(n_clusters=spec['k'], init='build', random_state=0).fit(itr[fit]).cluster_centers_
        rows, cols_ = linear_sum_assignment(partial_distances(new_c, np.ones_like(new_c), centers, cmask))
        ordered = np.empty_like(new_c); ordered[cols_] = new_c[rows]
        centers, cmask = ordered, np.ones_like(ordered)
        for i, s in enumerate((tr, va, te)):
            P = softmax_tau(distance.cdist(imp[s.start], centers, 'euclidean'), tau)
            if perms is not None:
                P = P[perms[i]]
            X[s, d:] = P

    def val_rmse():
        g = impute(X[va], M_in[va])
        err = (X[va][:, :d] - g[:, :d])[C['val_hide'][va]]
        return float(np.sqrt(np.mean(err ** 2)))

    best = (np.inf, 0, None, None)
    for it in range(args.iters):
        if use_aff and spec['refresh'] and it > 0 and it % REFRESH_EVERY == 0:
            refresh()
            Xtr = X[tr]
        mb = np.random.permutation(ntr)[:BATCH]
        Xm, Mm = Xtr[mb], Mtr[mb]
        Hm = Mm * (np.random.uniform(size=Mm.shape) < HINT)
        NX = Mm * Xm + (1 - Mm) * Z(len(mb))
        Mt, Ht, NXt = torch.tensor(Mm), torch.tensor(Hm), torch.tensor(NX)

        # Discriminator step
        Gs = _net(G, NXt, Mt).detach()
        Dp = _net(Dn, NXt * Mt + Gs * (1 - Mt), Ht)
        lossD = -torch.mean(Mt * torch.log(Dp + 1e-8) + (1 - Mt) * torch.log(1 - Dp + 1e-8))
        optD.zero_grad(); lossD.backward(); optD.step()

        # Generator step: adversarial + reconstruction (+ alignment) (+ clustering)
        Gs = _net(G, NXt, Mt)
        hat = NXt * Mt + Gs * (1 - Mt)
        Dp = _net(Dn, hat, Ht)
        Mf, Xo, Gf = Mt[:, :d], NXt[:, :d], Gs[:, :d]
        lossG = -torch.mean((1 - Mt) * torch.log(Dp + 1e-8))
        lossG = lossG + ALPHA * torch.sum((Mf * (Xo - Gf)) ** 2) / torch.sum(Mf)
        if theta > 0:   # alignment: cosine between OBSERVED values and their reconstructions
            lossG = lossG + theta * torch.mean(1 - F.cosine_similarity(Mf * Xo, Mf * Gf, dim=1, eps=1e-8))
        if use_aff and beta > 0:
            lossG = lossG + beta * cluster_loss(hat[:, :d], NXt[:, d:])
        optG.zero_grad(); lossG.backward(); optG.step()

        if it % EVAL_EVERY == 0:
            v = val_rmse()
            if v < best[0]:
                best = (v, it, [p.detach().clone() for p in G],
                        (X[:, d:].copy(), None if centers is None else centers.copy(),
                         None if cmask is None else cmask.copy()))

    # Restore best generator weights and the prior that belonged to them
    with torch.no_grad():
        for p, s in zip(G, best[2]):
            p.copy_(s)
    X[:, d:] = best[3][0]
    if use_aff:
        centers, cmask = best[3][1], best[3][2]

    g = impute(X[te], M[te])[:, :d]
    miss = M[te][:, :d] == 0
    err = (X[te][:, :d] - g)[miss]
    rec = dict(val_rmse=round(best[0], 6), test_rmse=round(float(np.sqrt(np.mean(err ** 2))), 6),
               test_mae=round(float(np.mean(np.abs(err))), 6), best_it=best[1],
               flatness=round(flatness(X[tr, d:]), 4) if use_aff else None,
               minutes=round((time.time() - t0) / 60, 2))

    imputed = None
    if want_imputed:   # all rows, all observed entries kept, original scale and row order
        full = np.empty((C['n'], d))
        for s in (tr, va, te):
            gg = impute(X[s], M[s])[:, :d]
            full[s] = M[s][:, :d] * X[s][:, :d] + (1 - M[s][:, :d]) * gg
        full = full * C['scale'] + C['mn']
        imputed = full[np.argsort(C['perm'])]
    return rec, imputed

# =============================================================================
# 7. CHECKPOINT LOG: every finished seed-run is one JSON line
# =============================================================================
class UnitLog:
    def __init__(self, path):
        self.path = path; self.done = {}
        if os.path.exists(path):
            for line in open(path):
                try:
                    r = json.loads(line); self.done[r['uid']] = r
                except json.JSONDecodeError:
                    pass                      # a line cut off by a disconnect is ignored

    @staticmethod
    def uid(spec):
        return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]

    def get(self, spec):
        return self.done.get(self.uid(spec))

    def add(self, spec, rec):
        r = dict(uid=self.uid(spec), **spec, **rec)
        with open(self.path, 'a') as f:
            f.write(json.dumps(r) + '\n'); f.flush(); os.fsync(f.fileno())
        self.done[r['uid']] = r
        return r

def make_spec(exp, name, mech, mr, variant, seed, k=None, dist=None, tau=None,
              theta=0.0, beta=0.0, refresh=False, shuffle=False, iters=ITERS):
    if variant == 'V0':
        k, dist, tau, beta, refresh, shuffle = None, None, None, 0.0, False, False
    return dict(exp=exp, data=name, mech=mech, mr=mr, variant=variant, k=k, dist=dist,
                tau=tau, theta=float(theta), beta=float(beta), refresh=refresh,
                shuffle=shuffle, seed=seed, iters=iters)

def run_specs(specs, log, args, save_dir=None):
    """Run every spec that is not in the log yet; return all records."""
    out = []
    for sp in specs:
        r = log.get(sp)
        if r is None:
            C = make_condition(sp['data'], sp['mech'], sp['mr'], args)
            rec, imp = train_unit(C, sp, args, want_imputed=save_dir is not None)
            if imp is not None:
                os.makedirs(save_dir, exist_ok=True)
                np.savez_compressed(os.path.join(save_dir, f'{UnitLog.uid(sp)}.npz'),
                                    X_imputed=imp, M=C['M'][np.argsort(C['perm'])],
                                    y=C['y'] if C['y'] is not None else np.array([]),
                                    perm=C['perm'], n_train=C['ntr'], n_val=C['nva'],
                                    columns=np.array(C['cols']))
            rec['actual_mr'] = round(C['actual_mr'], 4)
            r = log.add(sp, rec)
            print(f"  {sp['exp']:8s} {sp['mech']} {sp['mr']} {sp['variant']:7s} k={sp['k']} "
                  f"{sp['dist']} tau={sp['tau']} th={sp['theta']} b={sp['beta']} s={sp['seed']} "
                  f"-> val {rec['val_rmse']:.4f} test {rec['test_rmse']:.4f} ({rec['minutes']} min)", flush=True)
        out.append(r)
    return out

def mean_val(recs):
    return float(np.mean([r['val_rmse'] for r in recs]))

def select_beta(recs_by_beta):
    """Pick the beta with the lowest mean validation RMSE over seeds."""
    return min(recs_by_beta, key=lambda b: mean_val(recs_by_beta[b]))

# =============================================================================
# 8. STAGES
# =============================================================================
def stage_tune(name, log, args):
    path = os.path.join(args.out, 'results', f'{name}_tuned.json')
    if os.path.exists(path):
        return json.load(open(path))
    seeds = TUNE_SEEDS[:1] if args.smoke else TUNE_SEEDS
    kgrid = DATASETS[name]['k_grid'][:2] if args.smoke else DATASETS[name]['k_grid']
    taus = TAU_GRID[-2:] if args.smoke else TAU_GRID
    thetas = THETA_GRID[:2] if args.smoke else THETA_GRID

    def score(variant, k, dist, tau, theta, step):
        by_b = {b: run_specs([make_spec('tune_' + step, name, TUNE_MECH, TUNE_MR, variant, s, k, dist,
                                        tau, theta, b, iters=args.iters) for s in seeds], log, args)
                for b in TUNE_BETAS}
        return min(mean_val(v) for v in by_b.values())

    print(f'[{name}] T1: k x distance')
    t1 = {(k, dist): score('P' if dist == 'partial' else 'S', k, dist, 1.0, 0.0, 'T1')
          for k in kgrid for dist in DISTANCES}
    k_best, d_best = min(t1, key=t1.get)
    v_best = 'P' if d_best == 'partial' else 'S'
    print(f'[{name}] T2: tau  (k={k_best}, {d_best})')
    t2 = {tau: score(v_best, k_best, d_best, tau, 0.0, 'T2') for tau in taus}
    tau_best = min(t2, key=t2.get)
    print(f'[{name}] T3: theta (tau={tau_best})')
    t3 = {th: score(v_best, k_best, d_best, tau_best, th, 'T3') for th in thetas}
    th_best = min(t3, key=t3.get)
    tuned = dict(k=int(k_best), dist=d_best, tau=float(tau_best), theta=float(th_best),
                 T1={f'{k}|{dd}': round(v, 5) for (k, dd), v in t1.items()},
                 T2={str(t): round(v, 5) for t, v in t2.items()},
                 T3={str(t): round(v, 5) for t, v in t3.items()})
    json.dump(tuned, open(path, 'w'), indent=1)
    print(f'[{name}] tuned: {tuned}')
    return tuned

def stage_main(name, tuned, log, args):
    seeds = FINAL_SEEDS[:2] if args.smoke else FINAL_SEEDS
    mrs = [0.2] if args.smoke else MR_GRID
    mechs = MECHS
    v = 'P' if tuned['dist'] == 'partial' else 'S'
    save = DATASETS[name]['save_imputed']
    for mech in mechs:
        for mr in mrs:
            sdir = os.path.join(args.out, 'imputed', name, f'{mech}_{mr}') if save else None
            run_specs([make_spec('main', name, mech, mr, 'V0', s, theta=0.0, iters=args.iters)
                       for s in seeds], log, args, sdir)
            by_b = {b: run_specs([make_spec('main', name, mech, mr, v, s, tuned['k'], tuned['dist'],
                                            tuned['tau'], tuned['theta'], b, iters=args.iters)
                                  for s in seeds], log, args, sdir) for b in BETA_GRID}
            if save:   # keep only the imputed files of the selected beta (and V0)
                b_sel = select_beta(by_b)
                for b, recs in by_b.items():
                    if b != b_sel:
                        for r in recs:
                            f = os.path.join(sdir, r['uid'] + '.npz')
                            if os.path.exists(f):
                                os.remove(f)

def stage_abl_bt(name, tuned, log, args):
    seeds = (FINAL_SEEDS[:2] if args.smoke else FINAL_SEEDS)[:args.abl_seeds]
    v = 'P' if tuned['dist'] == 'partial' else 'S'
    for mr in ([0.2] if args.smoke else ABL_MRS):
        for th in THETA_GRID:
            # V0 + theta: alignment loss alone, no prior (control)
            run_specs([make_spec('abl_bt', name, 'MCAR', mr, 'V0', s, theta=th, iters=args.iters)
                       for s in seeds], log, args)
            for b in ABL_BETAS:
                run_specs([make_spec('abl_bt', name, 'MCAR', mr, v, s, tuned['k'], tuned['dist'],
                                     tuned['tau'], th, b, iters=args.iters) for s in seeds], log, args)

def stage_abl_var(name, tuned, log, args):
    seeds = FINAL_SEEDS[:2] if args.smoke else FINAL_SEEDS
    main_v = 'P' if tuned['dist'] == 'partial' else 'S'
    variants = {'S': ('mean_proxy', False), 'P': ('partial', False),
                'R': ('mean_proxy', True), 'PR': ('partial', True)}
    for mr in ([0.2] if args.smoke else ABL_MRS):
        for vn, (dist, refresh) in variants.items():
            for b in BETA_GRID:
                # the static variant equal to KSCGAIN reuses the main-experiment runs
                exp = 'main' if (vn == main_v) else 'abl_var'
                run_specs([make_spec(exp, name, 'MCAR', mr, vn, s, tuned['k'], dist, tuned['tau'],
                                     tuned['theta'], b, refresh=refresh, iters=args.iters)
                           for s in seeds], log, args)
        # shuffled affinities at the beta KSCGAIN selected in the main experiment
        by_b = {b: [log.get(make_spec('main', name, 'MCAR', mr, main_v, s, tuned['k'], tuned['dist'],
                                      tuned['tau'], tuned['theta'], b, iters=args.iters)) for s in seeds]
                for b in BETA_GRID}
        b_sel = select_beta(by_b)
        run_specs([make_spec('abl_var', name, 'MCAR', mr, main_v, s, tuned['k'], tuned['dist'],
                             tuned['tau'], tuned['theta'], b_sel, shuffle=True, iters=args.iters)
                   for s in seeds], log, args)

# =============================================================================
# 9. REPORT: one summary CSV for all datasets
# =============================================================================
def report(args):
    rows = []
    for path in sorted(glob.glob(os.path.join(args.out, 'results', '*_units.jsonl'))):
        recs = list(UnitLog(path).done.values())
        if not recs:
            continue
        df = pd.DataFrame(recs)
        name = df['data'].iloc[0]
        tp = os.path.join(args.out, 'results', f'{name}_tuned.json')
        tuned = json.load(open(tp)) if os.path.exists(tp) else {}
        cfg_cols = ['exp', 'mech', 'mr', 'variant', 'k', 'dist', 'tau', 'theta', 'refresh', 'shuffle']
        df = df.fillna({'k': -1, 'dist': '-', 'tau': -1})
        # one row per (configuration, beta): aggregate over seeds
        g = df.groupby(cfg_cols + ['beta'], dropna=False)
        agg = g.agg(val_rmse=('val_rmse', 'mean'), test_rmse=('test_rmse', 'mean'),
                    test_rmse_std=('test_rmse', 'std'), test_mae=('test_mae', 'mean'),
                    actual_mr=('actual_mr', 'mean'), n_seeds=('seed', 'nunique'),
                    seeds=('seed', lambda s: list(s)),
                    test_per_seed=('test_rmse', lambda s: [round(x, 5) for x in s]),
                    flatness=('flatness', 'mean'), minutes=('minutes', 'sum')).reset_index()
        agg['data'] = name
        # beta selection: within each configuration keep the beta with the lowest validation RMSE
        agg['selected'] = False
        for _, grp in agg.groupby(cfg_cols, dropna=False):
            agg.loc[grp['val_rmse'].idxmin(), 'selected'] = True
        # paired t-test vs V0 for the main experiment (same seeds, same mask)
        agg['p_vs_V0'] = np.nan
        for i, r in agg[(agg['exp'] == 'main') & (agg['variant'] != 'V0')].iterrows():
            base = df[(df.exp == 'main') & (df.variant == 'V0') & (df.mech == r.mech) & (df.mr == r.mr)]
            mine = df[(df.exp == 'main') & (df.variant == r.variant) & (df.mech == r.mech) &
                      (df.mr == r.mr) & (df.beta == r.beta)]
            m = base.merge(mine, on='seed', suffixes=('_b', '_m'))
            if len(m) >= 2:
                agg.loc[i, 'p_vs_V0'] = stats.ttest_rel(m['test_rmse_m'], m['test_rmse_b']).pvalue
        agg['tuned_k'], agg['tuned_dist'] = tuned.get('k'), tuned.get('dist')
        agg['tuned_tau'], agg['tuned_theta'] = tuned.get('tau'), tuned.get('theta')
        rows.append(agg)
    if not rows:
        print('no results yet'); return
    out = pd.concat(rows, ignore_index=True)
    out['mechanism'] = out['mech']
    first = ['data', 'exp', 'mechanism', 'mr', 'actual_mr', 'variant', 'selected', 'beta', 'theta', 'tau',
             'k', 'dist', 'refresh', 'shuffle', 'val_rmse', 'test_rmse', 'test_rmse_std', 'test_mae',
             'p_vs_V0', 'n_seeds', 'test_per_seed', 'flatness', 'minutes']
    out = out[first + [c for c in out.columns if c not in first + ['mech', 'seeds']]]
    out = out.round(5)
    path = os.path.join(args.out, 'kscgain_final_results.csv')
    out.to_csv(path, index=False)
    print(f'wrote {path} ({len(out)} rows)')
    # quick view: main experiment, selected beta only
    view = out[(out.exp == 'main') & ((out.variant == 'V0') & (out.theta == 0) | out.selected)]
    if len(view):
        print(view.pivot_table(index=['data', 'mechanism', 'mr'], columns='variant',
                               values='test_rmse').round(4).to_string())

# =============================================================================
# 10. CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'report'])
    ap.add_argument('--data', help='dataset name from DATASETS')
    ap.add_argument('--stages', default='tune,main,abl_bt,abl_var')
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='kscgain_final_out')
    ap.add_argument('--iters', type=int, default=ITERS)
    ap.add_argument('--abl-seeds', type=int, default=5, help='seeds for the (beta, theta) grid')
    ap.add_argument('--smoke', action='store_true', help='tiny grids, for testing the pipeline')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'results'), exist_ok=True)
    if args.cmd == 'report':
        report(args); return
    name = args.data
    log = UnitLog(os.path.join(args.out, 'results', f'{name}_units.jsonl'))
    stages = args.stages.split(',')
    tuned = stage_tune(name, log, args)          # cached in <name>_tuned.json after the first run
    if 'main' in stages:
        stage_main(name, tuned, log, args)
    if 'abl_var' in stages:
        stage_abl_var(name, tuned, log, args)
    if 'abl_bt' in stages:
        stage_abl_bt(name, tuned, log, args)
    report(args)

if __name__ == '__main__':
    main()
