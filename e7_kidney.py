#!/usr/bin/env python3
"""E7: lesion-focused per-kidney model on KiTS23 with patient-level 5-fold CV.

All settings are fixed in SET below and written to E7_settings_fixed_before_run.json before training.
Unit of analysis: one crop per kidney side per slice (image split at the midline).
  label 1 = that kidney contains a clearly visible cyst (>= min_cyst_px pixels on the 224x224 slice)
  label 0 = that kidney has no cyst on the slice
  label 2 = tiny cyst (tiny_min_px .. min_cyst_px-1): never used for training, evaluated separately
Folds are built over patients, so no patient is in more than one of train / validation / test.
Run from the project folder:  python results_revision_v2/e7_kidney.py
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_experiments as R

SET = dict(min_cyst_px=100, tiny_min_px=14, min_kidney_px=150, margin=0.25,
           epochs=20, patience=5, lr=1e-4, wd=0.01, bs=32, folds=5, split_seed=42,
           pairs=3000, val_pairs=1000, refs=30, xai_n=60,
           backbone='ResNet18 ImageNet-1k, all layers trained',
           augmentation='h/v flip, affine 15deg/8%/0.9-1.1, brightness/contrast 0.2, random erasing p=0.2',
           plain_loss='class-weighted cross-entropy, label smoothing 0.05',
           siamese_loss='binary cross-entropy on balanced same/different pairs')


def side_crops(df):
    X, K, C, rows = [], [], [], []
    for _, r in df.iterrows():
        a = np.asarray(Image.open(r.path).convert('L'))
        m = np.load(r['mask'])
        kid, cy = m['kidney'], m['cyst']
        W = a.shape[1]
        for side, sl in (('image-left kidney', slice(0, W // 2)), ('image-right kidney', slice(W // 2, W))):
            k = np.zeros_like(kid); k[:, sl] = kid[:, sl]
            c = np.zeros_like(cy); c[:, sl] = cy[:, sl]
            if k.sum() < SET['min_kidney_px']:
                continue
            cpx = int(c.sum())
            if cpx >= SET['min_cyst_px']:
                lab = 1
            elif cpx == 0:
                lab = 0
            elif cpx >= SET['tiny_min_px']:
                lab = 2
            else:
                continue
            crop, box = R.kidney_crop(a, k, SET['margin'])
            y0, y1, x0, x1 = box

            def padm(mm):
                return np.asarray(ImageOps.pad(Image.fromarray(mm[y0:y1, x0:x1].astype(np.uint8) * 255),
                                               (R.IMG, R.IMG), method=Image.NEAREST, color=0)) > 127
            X.append(crop); K.append(padm(k)); C.append(padm(c))
            rows.append(dict(case=r.case, slice=r['slice'], side=side, label=lab, cyst_px=cpx))
    return pd.DataFrame(rows), np.stack(X), np.stack(K), np.stack(C)


def parts():
    import torch
    import torch.nn as nn
    import torchvision
    from torchvision.transforms import v2 as T
    geo = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                     T.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                     T.ColorJitter(brightness=0.2, contrast=0.2)])
    erase = T.RandomErasing(p=0.2, scale=(0.02, 0.06), value=0)

    def std(x):
        x = x.float()
        return (x - x.mean()) / (x.std() + 1e-6)

    def to_in(a, train=False):
        x = torch.from_numpy(a)[None]
        x = erase(std(geo(x))) if train else std(x)
        return x.expand(3, -1, -1).contiguous()

    def enc():
        m = torchvision.models.resnet18(weights=None if DEBUG else torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        return m

    class Plain(nn.Module):
        def __init__(s):
            super().__init__(); s.enc = enc(); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 2))

        def forward(s, x):
            return s.head(s.enc(x))

    class Siam(nn.Module):
        def __init__(s):
            super().__init__(); s.enc = enc()
            s.head = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1))

        def compare(s, e1, e2):
            return s.head(torch.cat([(e1 - e2).abs(), e1 * e2], 1)).squeeze(1)

        def forward(s, a, b):
            return s.compare(s.enc(a), s.enc(b))
    return torch, nn, to_in, Plain, Siam


def train(kind, X, y, tr, va, seed):
    torch, nn, to_in, Plain, Siam = parts()
    dev = R.device(); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    st = lambda ids, t=False: torch.stack([to_in(X[i], t) for i in ids]).to(dev)
    bs = SET['bs']
    if kind == 'plain':
        model = Plain().to(dev)
        cnt = np.bincount(y[tr], minlength=2).astype(float)
        w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
        lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    else:
        model = Siam().to(dev); lossf = nn.BCEWithLogitsLoss()
        pool = {c: tr[y[tr] == c] for c in (0, 1)}
        pool_va = {c: va[y[va] == c] for c in (0, 1)}

        def pairs(p, n, r):
            ac = r.integers(0, 2, n); same = r.random(n) < 0.5
            a = np.array([r.choice(p[c]) for c in ac])
            b = np.array([r.choice(p[c if s else 1 - c]) for c, s in zip(ac, same)])
            return a, b, same.astype(np.float32)
        vp = pairs(pool_va, SET['val_pairs'], np.random.default_rng(1234))
    opt = torch.optim.AdamW(model.parameters(), lr=SET['lr'], weight_decay=SET['wd'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SET['epochs'])
    best, state, wait, ep_used = np.inf, None, 0, 0
    for ep in range(SET['epochs']):
        model.train(); tl = []
        if kind == 'plain':
            for b in R.batches(rng.permutation(tr), bs):
                loss = lossf(model(st(b, True)), torch.tensor(y[b], device=dev))
                opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        else:
            a, b2, t = pairs(pool, SET['pairs'], rng)
            for s in range(0, len(a), bs):
                loss = lossf(model(st(a[s:s + bs], True), st(b2[s:s + bs], True)), torch.tensor(t[s:s + bs], device=dev))
                opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        sch.step(); model.eval(); vl = []
        with torch.no_grad():
            if kind == 'plain':
                for b in R.batches(va, 64):
                    vl.append(lossf(model(st(b)), torch.tensor(y[b], device=dev)).item() * len(b))
                vloss = sum(vl) / len(va)
            else:
                a, b2, t = vp
                for s in range(0, len(a), 64):
                    out = model(st(a[s:s + 64]), st(b2[s:s + 64]))
                    vl.append(lossf(out, torch.tensor(t[s:s + 64], device=dev)).item() * len(out))
                vloss = sum(vl) / len(a)
        ep_used = ep + 1
        R.log(f'  {kind} ep{ep} train {np.mean(tl):.4f} val {vloss:.4f}')
        if vloss < best - 1e-6:
            best, wait = vloss, 0
            state = {k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= SET['patience']:
                break
    model.load_state_dict(state); model.eval()
    if kind == 'plain':
        return model, ep_used
    with torch.no_grad():
        refs = [model.enc(st(np.random.default_rng(seed).choice(pool[c], min(SET['refs'], len(pool[c])), replace=False)))
                for c in (0, 1)]
    return R.torch_parts()['SiameseClassifier'](model, refs).to(dev).eval(), ep_used


DEBUG = False


def main():
    global DEBUG
    ap = argparse.ArgumentParser()
    ap.add_argument('--kits-out', default='results_revision_v2/kits_slices')
    ap.add_argument('--out', default='results_revision_v2/outputs')
    ap.add_argument('--models', nargs='+', default=['plain', 'siamese'])
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--debug', action='store_true', help='synthetic smoke test only')
    a = ap.parse_args()
    if a.debug:
        DEBUG = True
        SET.update(min_cyst_px=10, tiny_min_px=3, min_kidney_px=5, epochs=1, pairs=32, val_pairs=16, refs=3, xai_n=2)
    os.makedirs(a.out, exist_ok=True)
    json.dump(SET, open(os.path.join(a.out, 'E7_settings_fixed_before_run.json'), 'w'), indent=1)
    meta, X, K, C = side_crops(pd.read_csv(os.path.join(a.kits_out, 'index.csv')))
    meta.to_csv(os.path.join(a.out, 'E7_kidney_crops_index.csv'), index=False)
    R.log('crops per label', meta.label.value_counts().to_dict(), '| patients', meta.case.nunique(),
          '| cyst patients', meta[meta.label == 1].case.nunique())
    y = meta.label.values.copy()
    groups = pd.factorize(meta.case)[0]
    main_idx = np.where(y < 2)[0]; tiny_idx = np.where(y == 2)[0]
    fm = R.folds_for(y[main_idx], groups[main_idx], SET['split_seed'], SET['folds'])
    case_fold = dict(zip(meta.case.values[main_idx], fm))
    tiny_fold = np.array([case_fold.get(c, -1) for c in meta.case.values[tiny_idx]])
    rows, preds, xai = [], [], []
    for kind in a.models:
        for k in range(SET['folds']):
            te = main_idx[fm == k]; va = main_idx[fm == (k + 1) % SET['folds']]
            tr = main_idx[(fm != k) & (fm != (k + 1) % SET['folds'])]
            R.log(f'E7 {kind} fold {k}: train {len(tr)} (cyst {int(y[tr].sum())}) val {len(va)} test {len(te)} (cyst {int(y[te].sum())})')
            clf, ep_used = train(kind, X, y, tr, va, 42 + k)
            s = R.predict(clf, X, te); sc = s[:, 1] - s[:, 0]
            m = R.binary_metrics(y[te], sc)
            rows.append(dict(model=kind, fold=k, epochs=ep_used, **m)); R.log('   ->', {k_: round(v, 4) for k_, v in m.items()})
            preds.append(pd.DataFrame(dict(model=kind, fold=k, idx=te, y=y[te], score=sc, case=meta.case.values[te], tiny=0)))
            tt = tiny_idx[tiny_fold == k]
            if len(tt):
                s2 = R.predict(clf, X, tt)
                preds.append(pd.DataFrame(dict(model=kind, fold=k, idx=tt, y=1, score=s2[:, 1] - s2[:, 0],
                                               case=meta.case.values[tt], tiny=1)))
            if k == 0:
                d2 = meta.copy(); d2['label'] = np.where(y == 1, 'Cyst', 'Normal')
                xai.append(R.xai_and_counterfactual(clf, X, K, C, d2, te, f'E7 kidney-side crop {kind}',
                                                    argparse.Namespace(xai_n=SET['xai_n'])))
            pd.DataFrame(rows).to_csv(os.path.join(a.out, 'E7_per_fold.csv'), index=False)
            pd.concat(preds).to_csv(os.path.join(a.out, 'E7_predictions.csv'), index=False)
            if xai:
                pd.concat(xai).to_csv(os.path.join(a.out, 'E7_xai_localisation.csv'), index=False)
    P = pd.concat(preds); summ = []
    for kind, d in P.groupby('model'):
        main = d[d.tiny == 0].reset_index(drop=True)
        ci = R.group_bootstrap(main, lambda q: R.binary_metrics(q.y.values, q.score.values), 'case', a.boot)
        tiny = d[d.tiny == 1]
        neg = main[main.y == 0]
        tiny_auc = R.roc_auc_score(np.r_[np.ones(len(tiny)), np.zeros(len(neg))], np.r_[tiny.score, neg.score]) if len(tiny) else np.nan
        summ.append(dict(model=kind, **{f'pooled_{k_}': v for k_, v in ci.items()},
                         tiny_cyst_crops=len(tiny), tiny_cyst_sensitivity=float((tiny.score > 0).mean()) if len(tiny) else np.nan,
                         tiny_cyst_auc_vs_normal=tiny_auc))
    S = pd.DataFrame(summ); S.to_csv(os.path.join(a.out, 'E7_summary.csv'), index=False)
    F = pd.DataFrame(rows).drop(columns='fold').groupby('model').agg(['mean', 'std']).round(3)
    F.to_csv(os.path.join(a.out, 'E7_fold_mean_sd.csv'))
    R.summarise_xai(pd.concat(xai), os.path.join(a.out, 'E7_xai_summary.csv'))
    print(S.T); print(F); print('E7 DONE', flush=True)


if __name__ == '__main__':
    main()
