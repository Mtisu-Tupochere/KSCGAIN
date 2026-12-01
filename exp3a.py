"""
Experiment 3A: does KSCGAIN's gain at high missingness come from the prior's
information or from the cluster-consistency term acting as a regulariser?

Component chain at MCAR, MR 0.6 and 0.8 (paired: same split, mask and seeds 0-4
as the main experiment, so every variant is compared seed by seed):

  GAIN                 V0, no alignment loss                (main experiment)
  GAIN + align         V0 + alignment loss (tuned theta)    (abl_bt spec)
  Conditioning only    affinities as input, theta, beta = 0 (abl_bt spec)
  Shuffled             KSCGAIN with affinities permuted across rows,
                       at the beta KSCGAIN selected         (abl_var spec)
  KSCGAIN              tuned model, beta selected on validation (main)

Reading the results (per condition):
  Shuffled ~ KSCGAIN and Conditioning-only ~ GAIN(+align)
      -> the gain comes from the cluster-consistency term as a regulariser,
         not from sample-specific information in the prior
  Shuffled clearly worse than KSCGAIN
      -> the affinities still carry useful sample-specific information
  Conditioning-only ~ KSCGAIN
      -> the gain comes from the extra input columns / width, not the loss

The specs are IDENTICAL to those of stage_abl_bt / stage_abl_var in
kscgain_final.py, so runs that already exist (e.g. MR 0.6 from the ablation
stages) are reused, not repeated, and new runs are appended to the same
results/<data>_units.jsonl (report() includes them as usual). Resumable.

Usage (kscgain_final folder; the main experiment must be finished):
  python exp3a.py --data credit stock lendingclub     # run, then summarise
  python exp3a.py --summary
Outputs: kscgain_final_out/exp3a.csv  (+ a LaTeX table printed to the console)
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy import stats
import kscgain_final as K

ORDER = ['GAIN', 'GAIN + align', 'Conditioning only', 'Shuffled', 'KSCGAIN']


def tuned_of(name, out):
    return json.load(open(os.path.join(out, 'results', f'{name}_tuned.json')))


def selected_beta(log, name, mr, tuned, seeds, iters):
    """beta that KSCGAIN selected on validation in the main experiment (None if
    the main runs of this condition are not all available)."""
    v = 'P' if tuned['dist'] == 'partial' else 'S'
    by_b = {}
    for b in K.BETA_GRID:
        recs = [log.get(K.make_spec('main', name, 'MCAR', mr, v, s, tuned['k'], tuned['dist'],
                                    tuned['tau'], tuned['theta'], b, iters=iters)) for s in seeds]
        if any(r is None for r in recs):
            return None
        by_b[b] = recs
    return K.select_beta(by_b)


def variant_specs(name, mr, tuned, b_sel, seeds, iters):
    """Seed-run specs of every variant, written exactly as the pipeline writes them."""
    v = 'P' if tuned['dist'] == 'partial' else 'S'
    k, dist, tau, th = tuned['k'], tuned['dist'], tuned['tau'], tuned['theta']
    specs = {
        'GAIN': [K.make_spec('main', name, 'MCAR', mr, 'V0', s, theta=0.0, iters=iters) for s in seeds],
        'Conditioning only': [K.make_spec('abl_bt', name, 'MCAR', mr, v, s, k, dist, tau, th, 0.0, iters=iters)
                              for s in seeds],
        'Shuffled': [K.make_spec('abl_var', name, 'MCAR', mr, v, s, k, dist, tau, th, b_sel, shuffle=True,
                                 iters=iters) for s in seeds],
        'KSCGAIN': [K.make_spec('main', name, 'MCAR', mr, v, s, k, dist, tau, th, b_sel, iters=iters)
                    for s in seeds],
    }
    if th > 0:   # with theta = 0 this variant is identical to GAIN
        specs['GAIN + align'] = [K.make_spec('abl_bt', name, 'MCAR', mr, 'V0', s, theta=th, iters=iters)
                                 for s in seeds]
    return specs


def run(args):
    for name in args.data:
        tuned = tuned_of(name, args.out)
        log = K.UnitLog(os.path.join(args.out, 'results', f'{name}_units.jsonl'))
        for mr in args.mrs:
            b_sel = selected_beta(log, name, mr, tuned, args.seeds, args.iters)
            if b_sel is None:
                print(f'[{name}] MR {mr}: main-experiment runs incomplete, skipped'); continue
            specs = variant_specs(name, mr, tuned, b_sel, args.seeds, args.iters)
            todo = {vn: sum(log.get(s) is None for s in sp) for vn, sp in specs.items()}
            print(f'[{name}] MR {mr}: beta={b_sel}, runs still needed: {todo}', flush=True)
            for vn in ('Shuffled', 'Conditioning only', 'GAIN + align'):   # main runs already exist
                if vn in specs:
                    K.run_specs(specs[vn], log, args)


def summary(args):
    rows = []
    for name in args.data or sorted(DATA_DEFAULT):
        path = os.path.join(args.out, 'results', f'{name}_units.jsonl')
        if not os.path.exists(path):
            continue
        tuned, log = tuned_of(name, args.out), K.UnitLog(path)
        for mr in args.mrs:
            b_sel = selected_beta(log, name, mr, tuned, args.seeds, args.iters)
            if b_sel is None:
                continue
            specs = variant_specs(name, mr, tuned, b_sel, args.seeds, args.iters)
            res = {vn: [log.get(s) for s in sp] for vn, sp in specs.items()}
            if any(r is None for r in res['KSCGAIN']):
                continue
            ks = np.array([r['test_rmse'] for r in res['KSCGAIN']])
            row = dict(data=name, mr=mr, dist=tuned['dist'], beta=b_sel, theta=tuned['theta'],
                       flatness=np.mean([r['flatness'] for r in res['KSCGAIN']]))
            for vn in ORDER:
                recs = res.get(vn)
                if not recs or any(r is None for r in recs):
                    continue
                t = np.array([r['test_rmse'] for r in recs])
                row[f'{vn}'] = t.mean()
                row[f'{vn}_sd'] = t.std(ddof=1)
                if vn != 'KSCGAIN':
                    row[f'{vn}_minus_KSC'] = (t - ks).mean()          # > 0: KSCGAIN better
                    row[f'{vn}_p'] = stats.ttest_rel(t, ks).pvalue
            if 'GAIN' in row:
                row['KSC_gain_vs_GAIN_%'] = 100 * (row['GAIN'] - row['KSCGAIN']) / row['GAIN']
            if 'Shuffled' in row and 'GAIN' in row and row['GAIN'] != row['KSCGAIN']:
                # share of KSCGAIN's improvement over GAIN that shuffled affinities also achieve
                row['share_kept_by_shuffled'] = (row['GAIN'] - row['Shuffled']) / (row['GAIN'] - row['KSCGAIN'])
            rows.append(row)
    if not rows:
        print('no results yet'); return
    s = pd.DataFrame(rows).round(5)
    s.to_csv(os.path.join(args.out, 'exp3a.csv'), index=False)
    show = ['data', 'mr', 'beta', 'flatness'] + [c for c in ORDER if c in s] + \
           [c for c in s if c.endswith('_p') or c in ('KSC_gain_vs_GAIN_%', 'share_kept_by_shuffled')]
    print(s[show].round(4).to_string(index=False))

    # LaTeX rows: mean (sd); best per row in bold
    names = {'credit': 'Credit', 'stock': 'Stock', 'lendingclub': 'Lending Club', 'letter': 'Letter',
             'wine': 'Wine Quality', 'airquality': 'Air Quality', 'news': 'News'}
    cols = [c for c in ORDER if c in s]
    print('\n% LaTeX (columns: ' + ', '.join(cols) + ')')
    for _, r in s.iterrows():
        vals = {c: r[c] for c in cols if pd.notna(r.get(c))}
        best = min(vals.values())
        cells = []
        for c in cols:
            if c not in vals:
                cells.append('--'); continue
            txt = f'{r[c]:.4f} $\\pm$ {r[c + "_sd"]:.3f}'
            cells.append(f'\\textbf{{{txt}}}' if r[c] == best else txt)
        print(f'{names.get(r.data, r.data)} & {r.mr} & ' + ' & '.join(cells) + ' \\\\')
    print(f'\nwrote {args.out}/exp3a.csv')


DATA_DEFAULT = ['credit', 'stock', 'lendingclub']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='*', default=None)
    ap.add_argument('--mrs', nargs='+', type=float, default=[0.6, 0.8])
    ap.add_argument('--seeds', nargs='+', type=int, default=K.FINAL_SEEDS)
    ap.add_argument('--iters', type=int, default=K.ITERS)
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--out', default='kscgain_final_out')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    if not args.summary:
        args.data = args.data or DATA_DEFAULT
        run(args)
    summary(args)
