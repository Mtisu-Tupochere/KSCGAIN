"""
Rebuild the structural-conditioning table (No cluster / Shuffled / Mean proxy /
Partial) straight from the run log, so every column carries the right label.

For each dataset and MR: beta is chosen per variant on validation (as in the
pipeline); the column of the distance KSCGAIN was tuned with therefore equals
the main KSCGAIN result. Shuffled uses the beta selected for KSCGAIN.

Usage (kscgain_final folder):
  python rebuild_conditioning_table.py --data credit wine airquality news stock
"""
import argparse, json, os
import numpy as np
import kscgain_final as K


def pick(log, specs_by_beta):
    """Lowest mean validation RMSE over beta; returns (test mean, test sd, beta)."""
    best = None
    for b, specs in specs_by_beta.items():
        recs = [log.get(s) for s in specs]
        if any(r is None for r in recs):
            continue
        v = np.mean([r['val_rmse'] for r in recs])
        if best is None or v < best[0]:
            t = [r['test_rmse'] for r in recs]
            best = (v, np.mean(t), np.std(t, ddof=1), b)
    return None if best is None else best[1:]


ap = argparse.ArgumentParser()
ap.add_argument('--data', nargs='+', required=True)
ap.add_argument('--mrs', nargs='+', type=float, default=[0.2, 0.6])
ap.add_argument('--seeds', nargs='+', type=int, default=K.FINAL_SEEDS)
ap.add_argument('--iters', type=int, default=K.ITERS)
ap.add_argument('--out', default='kscgain_final_out')
args = ap.parse_args()

names = {'credit': 'Credit', 'wine': 'Wine Quality', 'airquality': 'Air Quality', 'news': 'News',
         'stock': 'Stock', 'letter': 'Letter', 'lendingclub': 'Lending Club'}
for name in args.data:
    t = json.load(open(os.path.join(args.out, 'results', f'{name}_tuned.json')))
    log = K.UnitLog(os.path.join(args.out, 'results', f'{name}_units.jsonl'))
    main_v = 'P' if t['dist'] == 'partial' else 'S'
    sp = lambda exp, v, dist, b, s, sh=False: K.make_spec(exp, name, 'MCAR', mr, v, s, t['k'], dist, t['tau'],
                                                         t['theta'], b, shuffle=sh, iters=args.iters)
    print(f"% {names.get(name, name)}: tuned distance = {t['dist']}")
    for mr in args.mrs:
        cells = {}
        # no cluster = plain GAIN of the main experiment
        recs = [log.get(K.make_spec('main', name, 'MCAR', mr, 'V0', s, theta=0.0, iters=args.iters)) for s in args.seeds]
        cells['No cluster'] = None if any(r is None for r in recs) else \
            (np.mean([r['test_rmse'] for r in recs]), np.std([r['test_rmse'] for r in recs], ddof=1), None)
        # the two distances (the tuned one is logged under exp='main', the other under 'abl_var')
        for col, v, dist in [('Mean proxy', 'S', 'mean_proxy'), ('Partial', 'P', 'partial')]:
            exp = 'main' if v == main_v else 'abl_var'
            cells[col] = pick(log, {b: [sp(exp, v, dist, b, s) for s in args.seeds] for b in K.BETA_GRID})
        # shuffled: KSCGAIN's own distance, at the beta KSCGAIN selected
        main_col = 'Mean proxy' if main_v == 'S' else 'Partial'
        b_sel = cells[main_col][2] if cells[main_col] else None
        if b_sel is not None:
            recs = [log.get(sp('abl_var', main_v, t['dist'], b_sel, s, True)) for s in args.seeds]
            cells['Shuffled'] = None if any(r is None for r in recs) else \
                (np.mean([r['test_rmse'] for r in recs]), np.std([r['test_rmse'] for r in recs], ddof=1), b_sel)
        order = ['No cluster', 'Shuffled', 'Mean proxy', 'Partial']
        vals = {c: cells.get(c) for c in order}
        best = min(v[0] for v in vals.values() if v)
        txt = []
        for c in order:
            v = vals[c]
            if v is None:
                txt.append('--'); continue
            m = f'{v[0]:.4f}'
            txt.append((f'\\textbf{{{m}}}' if v[0] == best else m) + f' $\\pm$ {v[1]:.3f}')
        print(f'  & {mr} & ' + ' & '.join(txt) + r' \\' + f'   % KSCGAIN = {main_col}')
