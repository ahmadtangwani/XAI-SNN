#!/usr/bin/env python3
"""E7b: shortcut check for E7. Same kidney-side units and the same patient-level folds as E7,
but classifiers see only (a) geometry: kidney size and crop shape, no image content; and
(b) global intensity statistics of the whole crop. If (a) is high, E7 could exploit kidney size.
Run from the project folder:  python results_revision_v2/e7b_shortcut_check.py
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_experiments as R
import e7_kidney as E


def features(df):
    rows = []
    for _, r in df.iterrows():
        a = np.asarray(Image.open(r.path).convert('L')).astype(np.float32)
        m = np.load(r['mask']); kid, cy = m['kidney'], m['cyst']
        W = a.shape[1]
        for side, sl in (('image-left kidney', slice(0, W // 2)), ('image-right kidney', slice(W // 2, W))):
            k = np.zeros_like(kid); k[:, sl] = kid[:, sl]
            c = np.zeros_like(cy); c[:, sl] = cy[:, sl]
            if k.sum() < E.SET['min_kidney_px']:
                continue
            cpx = int(c.sum())
            if not (cpx >= E.SET['min_cyst_px'] or cpx == 0 or cpx >= E.SET['tiny_min_px']):
                continue
            ys, xs = np.where(k)
            h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
            crop, box = R.kidney_crop(a.astype(np.uint8), k, E.SET['margin'])
            a_rm = R.remove_cyst(a.astype(np.uint8), c, k) if cpx > 0 else a.astype(np.uint8)
            crop_rm, _ = R.kidney_crop(a_rm, k, E.SET['margin'])
            geo = [k.sum(), h, w, h * w, k.sum() / (h * w), h / w, ys.mean(), xs.mean() % (W // 2)]
            cf = crop.astype(np.float32)
            inten = [cf.mean(), cf.std()] + list(np.percentile(cf, [5, 25, 50, 75, 95])) + \
                list(np.histogram(cf, bins=16, range=(0, 255))[0] / cf.size)
            cr = crop_rm.astype(np.float32)
            inten_rm = [cr.mean(), cr.std()] + list(np.percentile(cr, [5, 25, 50, 75, 95])) + \
                list(np.histogram(cr, bins=16, range=(0, 255))[0] / cr.size)
            rows.append(dict(case=r.case, geo=geo, inten=inten, inten_rm=inten_rm))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kits-out', default='results_revision_v2/kits_slices')
    ap.add_argument('--out', default='results_revision_v2/outputs')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--debug', action='store_true')
    a = ap.parse_args()
    if a.debug:
        E.SET.update(min_cyst_px=10, tiny_min_px=3, min_kidney_px=5)
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    df = pd.read_csv(os.path.join(a.kits_out, 'index.csv'))
    meta = pd.read_csv(os.path.join(a.out, 'E7_kidney_crops_index.csv'))
    feats = features(df)
    assert len(feats) == len(meta) and all(f['case'] == c for f, c in zip(feats, meta.case)), 'unit order differs from E7'
    y = meta.label.values; groups = pd.factorize(meta.case)[0]
    main_idx = np.where(y < 2)[0]
    fm = R.folds_for(y[main_idx], groups[main_idx], E.SET['split_seed'], E.SET['folds'])
    sets = {'geometry only (kidney size and crop shape)': np.array([f['geo'] for f in feats], dtype=float),
            'global crop intensity statistics': np.array([f['inten'] for f in feats], dtype=float)}
    models = {'logistic regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
              'gradient boosting': lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)}
    out = []
    for fname, F in sets.items():
        Fm = F[main_idx]; ym = y[main_idx]
        for mname, mk in models.items():
            oof = np.zeros(len(main_idx))
            for k in range(E.SET['folds']):
                te = fm == k; tr = (fm != k) & (fm != (k + 1) % E.SET['folds'])
                oof[te] = mk().fit(Fm[tr], ym[tr]).predict_proba(Fm[te])[:, 1]
            d = pd.DataFrame(dict(y=ym, score=oof, case=meta.case.values[main_idx]))
            ci = R.group_bootstrap(d, lambda q: R.binary_metrics(q.y.values, q.score.values, 0.5), 'case', a.boot)
            out.append(dict(features=fname, model=mname, **ci)); R.log(fname, '|', mname, '|', ci)
    pd.DataFrame(out).to_csv(os.path.join(a.out, 'E7b_shortcut_check.csv'), index=False)
    # counterfactual: train on original crops, test on crops whose cyst was filled with kidney parenchyma
    Fo = np.array([f['inten'] for f in feats], dtype=float)[main_idx]
    Fr = np.array([f['inten_rm'] for f in feats], dtype=float)[main_idx]
    ym = y[main_idx]; cf = []
    for mname, mk in models.items():
        o1 = np.zeros(len(ym)); o2 = np.zeros(len(ym))
        for k in range(E.SET['folds']):
            te = fm == k; tr = (fm != k) & (fm != (k + 1) % E.SET['folds'])
            clf = mk().fit(Fo[tr], ym[tr]); o1[te] = clf.predict_proba(Fo[te])[:, 1]; o2[te] = clf.predict_proba(Fr[te])[:, 1]
        cf.append(dict(features='global crop intensity statistics', model=mname,
                       auc_original=R.roc_auc_score(ym, o1), auc_cyst_removed=R.roc_auc_score(ym, o2),
                       mean_p_cyst_original=o1[ym == 1].mean(), mean_p_cyst_removed=o2[ym == 1].mean()))
        R.log('counterfactual', cf[-1])
    pd.DataFrame(cf).to_csv(os.path.join(a.out, 'E7b_intensity_counterfactual.csv'), index=False)
    print('E7b DONE', flush=True)


if __name__ == '__main__':
    main()
