#!/usr/bin/env python3
"""
Revision experiments for the kidney-cyst paper (answers the editor's open comments).

Run on the machine that has the data (Apple-silicon MPS, CUDA or CPU). Every experiment
writes CSV files to --out (default: results_revision/). Nothing here overwrites the
files used by Paper1_Cyst.ipynb.

    E1  intensity   Intensity/contrast-only baselines (no CNN) on the SAME scan-grouped folds.
                    -> "a model using image intensity only"           (CPU, ~5 min)
    E2  repeatcv    Plain ResNet18 vs Siamese, 5-fold scan-grouped CV repeated with 3 split
                    seeds (15 runs per model). -> "one split, one training run" (~4-6 h MPS)
    E3  fourclass   Normal/Cyst/Stone/Tumor with scan-grouped 5-fold CV, plain vs Siamese.
                    -> "task too simple; no stones/tumours"            (~3-4 h MPS)
    E4  kits-prep   Builds an external slice set from KiTS23 (real patient IDs + kidney and
                    cyst masks).                                          (~20 min, CPU)
    E5  kits-external  Kaggle-trained models tested on KiTS23 + XAI localisation against
                    cyst masks + cyst-removal counterfactual.
                    -> "no external validation"; "XAI does not focus on the cysts"
    E6  kits-cv     Patient-level 5-fold CV inside KiTS23: whole slice vs kidney-cropped
                    input, plain vs Siamese, with XAI localisation.
                    -> "no kidney-focused model"; "no patient-level split"

Examples
    python revision_experiments.py intensity  --split dataset_224/split.csv --root .
    python revision_experiments.py repeatcv   --split dataset_224/split.csv --root .
    python revision_experiments.py fourclass  --raw dataset
    python revision_experiments.py kits-prep  --kits kits23/dataset --kits-out kits_slices
    python revision_experiments.py kits-external --split dataset_224/split.csv --root . --kits-out kits_slices
    python revision_experiments.py kits-cv    --kits-out kits_slices

Settings reproduce Paper1_Cyst.ipynb Section 3 (preprocessing, augmentation, partly frozen
ResNet18, Siamese head, AdamW 1e-4 / wd 0.01, cosine over 12 epochs, early stopping
patience 3, StratifiedGroupKFold(5, shuffle, seed 42), test = fold k, val = fold k+1).
"""
import argparse, glob, hashlib, json, os, re, time
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (balanced_accuracy_score, f1_score, recall_score,
                             roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedGroupKFold

IMG = 224
CLASSES2 = ['Normal', 'Cyst']
CLASSES4 = ['Normal', 'Cyst', 'Stone', 'Tumor']


# ----------------------------------------------------------------------------- utils
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def pad224(img, size=IMG):
    """Grayscale, pad to square with black (aspect kept), resize bicubic -> uint8 array."""
    img = img.convert('L')
    return np.asarray(ImageOps.pad(img, (size, size), method=Image.BICUBIC, color=0), dtype=np.uint8)


def file_number(path):
    m = re.search(r'\((\d+)\)', os.path.basename(path))
    return int(m.group(1)) if m else -1


def folds_for(y, groups, seed, k=5):
    """Fold id per sample, exactly as in the notebook (StratifiedGroupKFold, shuffle)."""
    fold = np.full(len(y), -1)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[te] = f
    return fold


def binary_metrics(y, score, thr=0.0):
    pred = (score > thr).astype(int)
    out = dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
               sens=recall_score(y, pred, pos_label=1, zero_division=0),
               spec=recall_score(y, pred, pos_label=0, zero_division=0),
               f1=f1_score(y, pred, zero_division=0))
    out['auc'] = roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan
    return out


def multiclass_metrics(y, prob, classes):
    pred = prob.argmax(1)
    out = dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, average='macro', zero_division=0))
    rec = recall_score(y, pred, average=None, labels=range(len(classes)), zero_division=0)
    for c, r in zip(classes, rec):
        out[f'recall_{c}'] = r
    try:
        out['macro_auc_ovr'] = roc_auc_score(y, prob, multi_class='ovr', labels=range(len(classes)))
    except ValueError:
        out['macro_auc_ovr'] = np.nan
    return out


def group_bootstrap(df, fn, group='scan', n=1000, seed=0):
    """95% CI by resampling whole groups (scans or patients). fn(df) -> dict of metrics."""
    rng = np.random.default_rng(seed)
    gids = df[group].unique()
    idx = {g: np.where(df[group].values == g)[0] for g in gids}
    point = fn(df)
    boots = defaultdict(list)
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(gids, len(gids), replace=True)])
        try:
            for k_, v in fn(df.iloc[take]).items():
                boots[k_].append(v)
        except ValueError:
            continue
    return {k_: f'{point[k_]:.3f} ({np.nanpercentile(boots[k_], 2.5):.3f}-{np.nanpercentile(boots[k_], 97.5):.3f})'
            for k_ in point}


# ----------------------------------------------------------------------------- data
def load_split(split_csv, root):
    df = pd.read_csv(split_csv)
    need = {'path', 'label', 'scan'}
    if not need.issubset(df.columns):
        raise SystemExit(f'{split_csv} must contain columns {need}; found {list(df.columns)}')

    def resolve(p):
        for cand in (p, os.path.join(root, p), os.path.join(os.path.dirname(split_csv), p)):
            if os.path.exists(cand):
                return cand
        raise FileNotFoundError(p)
    df['path'] = df.path.map(resolve)
    return df.reset_index(drop=True)


def cache_images(paths, cache_file):
    if cache_file and os.path.exists(cache_file):
        arr = np.load(cache_file)
        if len(arr) == len(paths):
            return arr
    log(f'caching {len(paths)} images at {IMG}x{IMG}')
    arr = np.stack([pad224(Image.open(p)) for p in paths])
    if cache_file:
        os.makedirs(os.path.dirname(cache_file) or '.', exist_ok=True)
        np.save(cache_file, arr)
    return arr


def build_scan_groups(raw_dir, classes=CLASSES4, thr=0.8):
    """Notebook Section 3.1 for any set of classes: MD5 de-duplication, consecutive-file
    correlation < thr starts a new scan, identical 16x16 average hash links images,
    groups = connected components. Returns DataFrame(path, label, num, scan)."""
    rows, seen = [], {}
    for c in classes:
        files = sorted(glob.glob(os.path.join(raw_dir, c, '*.jpg')), key=file_number)
        for f in files:
            h = hashlib.md5(open(f, 'rb').read()).hexdigest()
            if h in seen:
                continue
            seen[h] = f
            rows.append(dict(path=f, label=c, num=file_number(f)))
    df = pd.DataFrame(rows)
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    small, ahash = [], {}
    for i, p in enumerate(df.path):
        im = Image.open(p).convert('L')
        v = np.asarray(im.resize((64, 64), Image.BILINEAR), dtype=np.float32).ravel()
        small.append((v - v.mean()) / (v.std() + 1e-6))
        a = np.asarray(im.resize((16, 16), Image.BILINEAR), dtype=np.float32)
        key = (a > a.mean()).tobytes()
        if key in ahash:
            union(i, ahash[key])
        else:
            ahash[key] = i
    for i in range(1, len(df)):
        if df.label[i] == df.label[i - 1]:
            r = float(np.dot(small[i], small[i - 1]) / len(small[i]))
            if r >= thr:
                union(i, i - 1)
    roots = [find(i) for i in range(len(df))]
    df['scan'] = pd.factorize(pd.Series(roots))[0]
    mixed = (df.groupby('scan').label.nunique() > 1).sum()
    log(f'grouping: {len(df)} unique images, {df.scan.nunique()} groups, {mixed} mixed-label groups')
    return df


# ----------------------------------------------------------------------------- torch parts
def torch_parts():
    import torch
    import torch.nn as nn
    import torchvision
    from torchvision.transforms import v2 as T

    class TrainAug:
        def __init__(self):
            self.geo = T.Compose([
                T.RandomAffine(degrees=15, translate=(0.10, 0.10), scale=(0.85, 1.15)),
                T.ColorJitter(brightness=0.3, contrast=0.3),
                T.RandomApply([T.GaussianBlur(5)], p=0.2)])
            self.erase = T.RandomErasing(p=0.3, scale=(0.02, 0.08), value=0)

        def __call__(self, x):          # x: uint8 tensor [1,H,W]
            return self.erase(standardise(self.geo(x)))

    def standardise(x):
        x = x.float()
        return (x - x.mean()) / (x.std() + 1e-6)

    def to_input(arr_u8, aug=None):
        x = torch.from_numpy(arr_u8)[None]                       # [1,H,W] uint8
        x = aug(x) if aug is not None else standardise(x)
        return x.expand(3, -1, -1).contiguous()

    def backbone(pretrained=True):
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=w)
        for mod in (m.conv1, m.bn1, m.layer1, m.layer2):
            for p in mod.parameters():
                p.requires_grad = False
        m.fc = nn.Identity()
        return m

    class Frozen(nn.Module):
        """Keeps BatchNorm of frozen blocks in eval mode during training."""
        def train(self, mode=True):
            super().train(mode)
            for mod in (self.enc.conv1, self.enc.bn1, self.enc.layer1, self.enc.layer2):
                mod.eval()
            return self

    class Plain(Frozen):
        def __init__(self, n_classes, pretrained=True):
            super().__init__()
            self.enc = backbone(pretrained)
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, n_classes))

        def forward(self, x):
            return self.head(self.enc(x))

    class Siamese(Frozen):
        def __init__(self, pretrained=True):
            super().__init__()
            self.enc = backbone(pretrained)
            self.head = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1))

        def compare(self, e1, e2):
            return self.head(torch.cat([(e1 - e2).abs(), e1 * e2], 1)).squeeze(1)

        def forward(self, x1, x2):
            return self.compare(self.enc(x1), self.enc(x2))

    class SiameseClassifier(nn.Module):
        """Image -> one score per class = mean 'same' logit against fixed references."""
        def __init__(self, siam, refs):            # refs: list (per class) of [K,512] tensors
            super().__init__()
            self.siam = siam
            self.refs = [r.detach() for r in refs]

        def forward(self, x):
            e = self.siam.enc(x)
            out = []
            for r in self.refs:
                s = self.siam.compare(e.repeat_interleave(len(r), 0), r.repeat(len(e), 1))
                out.append(s.view(len(e), len(r)).mean(1))
            return torch.stack(out, 1)

    return dict(torch=torch, nn=nn, TrainAug=TrainAug, to_input=to_input, Plain=Plain,
                Siamese=Siamese, SiameseClassifier=SiameseClassifier)


def batches(idx, bs):
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def train_model(kind, X, y, tr, va, n_classes, args, seed):
    """Train 'plain' or 'siamese' on indices tr with early stopping on va.
    Returns a classifier module mapping images -> class scores, and the history."""
    P = torch_parts(); torch = P['torch']; nn = P['nn']
    dev = device(); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    aug = P['TrainAug']()
    stack = lambda ids, a=None: torch.stack([P['to_input'](X[i], a) for i in ids]).to(dev)

    if kind == 'plain':
        model = P['Plain'](n_classes, not args.no_pretrained).to(dev)
        counts = np.bincount(y[tr], minlength=n_classes).astype(float)
        w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
        lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    else:
        model = P['Siamese'](not args.no_pretrained).to(dev)
        lossf = nn.BCEWithLogitsLoss()
        by_c = {c: tr[y[tr] == c] for c in range(n_classes)}
        by_c_va = {c: va[y[va] == c] for c in range(n_classes)}

        def make_pairs(pool, n, r):
            a = r.choice(np.concatenate(list(pool.values())), n)
            same = r.random(n) < 0.5
            b = np.empty(n, dtype=int)
            for i in range(n):
                c = y[a[i]]
                if same[i]:
                    b[i] = r.choice(pool[c])
                else:
                    others = [k for k in pool if k != c and len(pool[k])]
                    b[i] = r.choice(pool[r.choice(others)])
            return a, b, same.astype(np.float32)
        va_pairs = make_pairs(by_c_va, args.val_pairs, np.random.default_rng(1234))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, wait, hist = np.inf, None, 0, []

    for ep in range(args.epochs):
        model.train(); tl = []
        if kind == 'plain':
            order = rng.permutation(tr)[:args.max_train or None]
            for b in batches(order, args.bs):
                out = model(stack(b, aug))
                loss = lossf(out, torch.tensor(y[b], device=dev))
                opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        else:
            a, b2, t = make_pairs(by_c, args.pairs, rng)
            for s in range(0, len(a), args.bs):
                out = model(stack(a[s:s + args.bs], aug), stack(b2[s:s + args.bs], aug))
                loss = lossf(out, torch.tensor(t[s:s + args.bs], device=dev))
                opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
        sched.step()
        model.eval(); vl = []
        with torch.no_grad():
            if kind == 'plain':
                for b in batches(va, args.bs):
                    vl.append(lossf(model(stack(b)), torch.tensor(y[b], device=dev)).item() * len(b))
                vloss = sum(vl) / len(va)
            else:
                a, b2, t = va_pairs
                for s in range(0, len(a), args.bs):
                    out = model(stack(a[s:s + args.bs]), stack(b2[s:s + args.bs]))
                    vl.append(lossf(out, torch.tensor(t[s:s + args.bs], device=dev)).item() * len(out))
                vloss = sum(vl) / len(a)
        hist.append(dict(epoch=ep, train_loss=float(np.mean(tl)), val_loss=vloss))
        log(f'  {kind} ep{ep} train {np.mean(tl):.4f} val {vloss:.4f}')
        if vloss < best - 1e-6:
            best, wait = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state); model.eval()

    if kind == 'plain':
        clf = model
    else:
        refs = []
        with torch.no_grad():
            for c in range(n_classes):
                ids = np.random.default_rng(seed).choice(by_c[c], min(args.refs, len(by_c[c])), replace=False)
                refs.append(model.enc(stack(ids)))
        clf = P['SiameseClassifier'](model, refs).to(dev).eval()
    return clf, hist


def predict(clf, X, idx, bs=64):
    P = torch_parts(); torch = P['torch']; dev = device()
    out = []
    with torch.no_grad():
        for b in batches(np.asarray(idx), bs):
            x = torch.stack([P['to_input'](X[i]) for i in b]).to(dev)
            out.append(clf(x).float().cpu().numpy())
    return np.concatenate(out)


def run_grouped_cv(kind, X, y, groups, n_classes, args, split_seed, train_seed, tag):
    """test = fold k, validation = fold k+1, training = the other three folds."""
    fold = folds_for(y, groups, split_seed)
    rows, preds = [], []
    for k in range(5):
        te, va = np.where(fold == k)[0], np.where(fold == (k + 1) % 5)[0]
        tr = np.where((fold != k) & (fold != (k + 1) % 5))[0]
        if args.max_train:
            tr = np.random.default_rng(0).choice(tr, min(len(tr), args.max_train), replace=False)
        log(f'{tag} {kind} split_seed={split_seed} fold {k}: train {len(tr)} val {len(va)} test {len(te)}')
        clf, hist = train_model(kind, X, y, tr, va, n_classes, args, train_seed + k)
        s = predict(clf, X, te)
        if n_classes == 2:
            score = s[:, 1] - s[:, 0]
            m = binary_metrics(y[te], score)
            preds.append(pd.DataFrame(dict(idx=te, y=y[te], score=score, fold=k)))
        else:
            prob = np.exp(s - s.max(1, keepdims=True)); prob /= prob.sum(1, keepdims=True)
            m = multiclass_metrics(y[te], prob, CLASSES4)
            p = pd.DataFrame(prob, columns=[f'p_{c}' for c in CLASSES4]); p['idx'] = te; p['y'] = y[te]; p['fold'] = k
            preds.append(p)
        rows.append(dict(model=kind, split_seed=split_seed, fold=k, epochs=len(hist), **m))
        log(f'   -> {m}')
    return pd.DataFrame(rows), pd.concat(preds)


# ----------------------------------------------------------------------------- E1 intensity-only
def intensity_features(arr_u8):
    x = arr_u8.astype(np.float32)
    body = x[x > 10]
    if body.size == 0:
        body = np.array([0.0])
    f = [x.mean(), x.std(), body.mean(), body.std(), (x > 10).mean(), (x > 200).mean()]
    f += list(np.percentile(x, [1, 5, 25, 50, 75, 95, 99]))
    f += list(np.percentile(body, [5, 25, 50, 75, 95]))
    f += list(np.histogram(x, bins=32, range=(0, 255))[0] / x.size)
    return np.array(f, dtype=np.float32)


def standardised_features(arr_u8):
    """Same idea after the per-image z-scoring that the CNN actually sees."""
    x = arr_u8.astype(np.float32)
    z = (x - x.mean()) / (x.std() + 1e-6)
    f = list(np.percentile(z, [1, 5, 25, 50, 75, 95, 99]))
    f += list(np.histogram(z, bins=32, range=(-3, 5))[0] / z.size)
    return np.array(f, dtype=np.float32)


def thumbnail_features(arr_u8, s=16):
    im = Image.fromarray(arr_u8).resize((s, s), Image.BILINEAR)
    v = np.asarray(im, dtype=np.float32).ravel()
    return (v - v.mean()) / (v.std() + 1e-6)


def exp_intensity(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    df = load_split(args.split, args.root)
    df = df[df.label.isin(CLASSES2)].reset_index(drop=True)
    y = (df.label == 'Cyst').astype(int).values
    X = cache_images(df.path.tolist(), os.path.join(args.out, 'cache_binary.npy'))
    feats = {'raw intensity statistics': np.stack([intensity_features(a) for a in X]),
             'intensity statistics after per-image z-score': np.stack([standardised_features(a) for a in X]),
             '16x16 thumbnail (global layout)': np.stack([thumbnail_features(a) for a in X])}
    models = {'logistic regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
              'gradient boosting': lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)}
    fold = folds_for(y, df.scan.values, 42)
    rows, pooled = [], []
    for fname, F in feats.items():
        for mname, mk in models.items():
            oof = np.zeros(len(y))
            for k in range(5):
                te = fold == k
                tr = (fold != k) & (fold != (k + 1) % 5)       # same training folds as the CNNs
                clf = mk().fit(F[tr], y[tr])
                p = clf.predict_proba(F[te])[:, 1]
                oof[te] = p
                rows.append(dict(features=fname, model=mname, fold=k, **binary_metrics(y[te], p, 0.5)))
            d = pd.DataFrame(dict(y=y, score=oof, scan=df.scan.values))
            ci = group_bootstrap(d, lambda q: binary_metrics(q.y.values, q.score.values, 0.5), 'scan', args.boot)
            pooled.append(dict(features=fname, model=mname, **ci))
            log(fname, '|', mname, '|', ci)
    os.makedirs(args.out, exist_ok=True)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(args.out, 'E1_intensity_per_fold.csv'), index=False)
    summ = per.groupby(['features', 'model']).agg(['mean', 'std']).round(3)
    summ.to_csv(os.path.join(args.out, 'E1_intensity_mean_sd.csv'))
    pd.DataFrame(pooled).to_csv(os.path.join(args.out, 'E1_intensity_pooled_ci.csv'), index=False)
    print(summ.drop(columns='fold', level=0))


# ----------------------------------------------------------------------------- E2 repeated CV
def exp_repeatcv(args):
    df = load_split(args.split, args.root)
    df = df[df.label.isin(CLASSES2)].reset_index(drop=True)
    y = (df.label == 'Cyst').astype(int).values
    X = cache_images(df.path.tolist(), os.path.join(args.out, 'cache_binary.npy'))
    os.makedirs(args.out, exist_ok=True)
    allrows, allpreds = [], []
    for split_seed in args.split_seeds:
        for kind in args.models:
            r, p = run_grouped_cv(kind, X, y, df.scan.values, 2, args, split_seed, train_seed=split_seed, tag='E2')
            p['model'] = kind; p['split_seed'] = split_seed; p['scan'] = df.scan.values[p.idx]
            allrows.append(r); allpreds.append(p)
            pd.concat(allrows).to_csv(os.path.join(args.out, 'E2_repeatcv_per_fold.csv'), index=False)
            pd.concat(allpreds).to_csv(os.path.join(args.out, 'E2_repeatcv_predictions.csv'), index=False)
    R = pd.concat(allrows); M = ['acc', 'bal_acc', 'sens', 'spec', 'f1', 'auc']
    over_all = R.groupby('model')[M].agg(['mean', 'std']).round(3)
    per_repeat = R.groupby(['model', 'split_seed'])[M].mean()
    between = per_repeat.groupby('model').agg(['mean', 'std']).round(3)
    over_all.to_csv(os.path.join(args.out, 'E2_repeatcv_summary_all_runs.csv'))
    between.to_csv(os.path.join(args.out, 'E2_repeatcv_summary_between_repeats.csv'))
    # paired comparison per (split_seed, fold): plain - siamese
    if set(args.models) >= {'plain', 'siamese'}:
        piv = R.pivot_table(index=['split_seed', 'fold'], columns='model', values=['auc', 'bal_acc'])
        diff = pd.DataFrame({m: piv[m]['plain'] - piv[m]['siamese'] for m in ['auc', 'bal_acc']})
        from scipy.stats import wilcoxon
        tests = {m: dict(mean_diff=diff[m].mean(), sd=diff[m].std(),
                         wilcoxon_p=wilcoxon(diff[m]).pvalue if (diff[m] != 0).any() else 1.0) for m in diff}
        pd.DataFrame(tests).T.to_csv(os.path.join(args.out, 'E2_plain_minus_siamese.csv'))
        print(pd.DataFrame(tests).T)
    print(over_all); print(between)


# ----------------------------------------------------------------------------- E3 four classes
def exp_fourclass(args):
    gfile = os.path.join(args.out, 'E3_scan_groups_4class.csv')
    if os.path.exists(gfile):
        df = pd.read_csv(gfile)
    else:
        df = build_scan_groups(args.raw, CLASSES4)
        os.makedirs(args.out, exist_ok=True); df.to_csv(gfile, index=False)
    y = df.label.map({c: i for i, c in enumerate(CLASSES4)}).values
    X = cache_images(df.path.tolist(), os.path.join(args.out, 'cache_4class.npy'))
    rows, preds = [], []
    for kind in args.models:
        r, p = run_grouped_cv(kind, X, y, df.scan.values, 4, args, 42, 42, 'E3')
        p['model'] = kind; p['scan'] = df.scan.values[p.idx]
        rows.append(r); preds.append(p)
        pd.concat(rows).to_csv(os.path.join(args.out, 'E3_fourclass_per_fold.csv'), index=False)
        pd.concat(preds).to_csv(os.path.join(args.out, 'E3_fourclass_predictions.csv'), index=False)
    R = pd.concat(rows)
    summ = R.drop(columns=['split_seed', 'fold']).groupby('model').agg(['mean', 'std']).round(3)
    summ.to_csv(os.path.join(args.out, 'E3_fourclass_summary.csv'))
    pc = []
    for kind, d in pd.concat(preds).groupby('model'):
        prob_cols = [f'p_{c}' for c in CLASSES4]
        fn = lambda q: multiclass_metrics(q.y.values, q[prob_cols].values, CLASSES4)
        pc.append(dict(model=kind, **group_bootstrap(d.reset_index(drop=True), fn, 'scan', args.boot)))
    pd.DataFrame(pc).to_csv(os.path.join(args.out, 'E3_fourclass_pooled_ci.csv'), index=False)
    print(summ)


# ----------------------------------------------------------------------------- KiTS23
def window_u8(hu, level=40, width=400):
    lo, hi = level - width / 2, level + width / 2
    return (np.clip((hu - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def orient(sl, rot90, flip):
    sl = np.rot90(sl, rot90)
    if flip == 'lr':
        sl = sl[:, ::-1]
    elif flip == 'ud':
        sl = sl[::-1, :]
    return np.ascontiguousarray(sl)


def exp_kits_prep(args):
    """Axial slices from KiTS23 (labels: 1 kidney, 2 tumour, 3 cyst).
    Cyst slice   : cyst area >= --min-cyst px and no tumour on the slice.
    Normal slice : kidney area >= --min-kidney px, no tumour and no cyst on the slice.
    Every --stride-th qualifying slice, at most --per-case per class per case.
    CHECK kits_orientation_check.png against a Kaggle image before using the data."""
    import nibabel as nib
    out = args.kits_out; os.makedirs(os.path.join(out, 'img'), exist_ok=True)
    os.makedirs(os.path.join(out, 'mask'), exist_ok=True)
    cases = sorted(glob.glob(os.path.join(args.kits, 'case_*')))
    rows = []
    for ci, cdir in enumerate(cases):
        segf, imf = os.path.join(cdir, 'segmentation.nii.gz'), os.path.join(cdir, 'imaging.nii.gz')
        if not (os.path.exists(segf) and os.path.exists(imf)):
            continue
        seg = np.asarray(nib.load(segf).dataobj).astype(np.uint8)
        if (seg == 3).sum() == 0 and not args.keep_cystless:
            continue                                   # only cases that contain a cyst somewhere
        img = np.asarray(nib.load(imf).dataobj).astype(np.float32)
        ax = args.axis
        n = img.shape[ax]
        take = lambda a, i: np.take(a, i, axis=ax)
        cyst_sl, norm_sl = [], []
        for i in range(n):
            s = take(seg, i)
            if (s == 2).any():
                continue
            if (s == 3).sum() >= args.min_cyst:
                cyst_sl.append(i)
            elif (s == 1).sum() >= args.min_kidney and not (s == 3).any():
                norm_sl.append(i)
        case = os.path.basename(cdir)
        for lab, sls in (('Cyst', cyst_sl), ('Normal', norm_sl)):
            sls = sls[::args.stride]
            if len(sls) > args.per_case:
                sls = list(np.array(sls)[np.linspace(0, len(sls) - 1, args.per_case).astype(int)])
            for i in sls:
                im = orient(window_u8(take(img, i)), args.rot90, args.flip)
                s = orient(take(seg, i), args.rot90, args.flip)
                u8 = pad224(Image.fromarray(im))
                kid = np.asarray(ImageOps.pad(Image.fromarray(((s == 1) | (s == 3)).astype(np.uint8) * 255),
                                              (IMG, IMG), method=Image.NEAREST, color=0)) > 127
                cy = np.asarray(ImageOps.pad(Image.fromarray((s == 3).astype(np.uint8) * 255),
                                             (IMG, IMG), method=Image.NEAREST, color=0)) > 127
                p = os.path.join(out, 'img', f'{case}_{i:04d}.png')
                Image.fromarray(u8).save(p)
                mp = os.path.join(out, 'mask', f'{case}_{i:04d}.npz')
                np.savez_compressed(mp, kidney=kid, cyst=cy)
                rows.append(dict(case=case, slice=i, label=lab, path=p, mask=mp,
                                 cyst_px=int(cy.sum()), kidney_px=int(kid.sum())))
        log(f'{ci + 1}/{len(cases)} {case}: cyst {len(cyst_sl)} normal {len(norm_sl)} slices qualify')
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'index.csv'), index=False)
    log(df.groupby('label').agg(slices=('path', 'size'), cases=('case', 'nunique')))
    # orientation check figure
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ex = df.groupby('label').head(4)
    fig, axs = plt.subplots(1, len(ex), figsize=(3 * len(ex), 3))
    for a, (_, r) in zip(np.atleast_1d(axs), ex.iterrows()):
        a.imshow(np.asarray(Image.open(r.path)), cmap='gray')
        m = np.load(r['mask']); a.contour(m['cyst'], colors='r', linewidths=0.8)
        a.set_title(f'{r.case} {r.label}', fontsize=7); a.axis('off')
    fig.savefig(os.path.join(out, 'kits_orientation_check.png'), dpi=120, bbox_inches='tight')


def kidney_crop(arr_u8, kid_mask, margin=0.15):
    ys, xs = np.where(kid_mask)
    if len(ys) == 0:
        return arr_u8, kid_mask
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = y1 - y0 + 1, x1 - x0 + 1
    y0, y1 = max(0, int(y0 - margin * h)), min(arr_u8.shape[0], int(y1 + margin * h) + 1)
    x0, x1 = max(0, int(x0 - margin * w)), min(arr_u8.shape[1], int(x1 + margin * w) + 1)
    crop = pad224(Image.fromarray(arr_u8[y0:y1, x0:x1]))
    return crop, (y0, y1, x0, x1)


def load_kits(kits_out, crop=False):
    df = pd.read_csv(os.path.join(kits_out, 'index.csv'))
    X, K, C = [], [], []
    for _, r in df.iterrows():
        a = np.asarray(Image.open(r.path).convert('L'))
        m = np.load(r['mask']); kid, cy = m['kidney'], m['cyst']
        if crop:
            a2, box = kidney_crop(a, kid)
            if isinstance(box, tuple):
                y0, y1, x0, x1 = box
                kid = np.asarray(ImageOps.pad(Image.fromarray(kid[y0:y1, x0:x1].astype(np.uint8) * 255),
                                              (IMG, IMG), method=Image.NEAREST, color=0)) > 127
                cy = np.asarray(ImageOps.pad(Image.fromarray(cy[y0:y1, x0:x1].astype(np.uint8) * 255),
                                             (IMG, IMG), method=Image.NEAREST, color=0)) > 127
            a = a2
        X.append(a); K.append(kid); C.append(cy)
    return df, np.stack(X), np.stack(K), np.stack(C)


def dilate(mask, r):
    if r <= 0:
        return mask
    from scipy.ndimage import binary_dilation
    return binary_dilation(mask, iterations=r)


def attribution_maps(clf, x, target, methods):
    """x: [1,3,H,W] tensor on device. Returns dict method -> HxW non-negative numpy map."""
    import torch
    from captum.attr import IntegratedGradients, GradientShap
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    out = {}
    enc = clf.siam.enc if hasattr(clf, 'siam') else clf.enc
    if 'Grad-CAM++' in methods:
        with GradCAMPlusPlus(model=clf, target_layers=[enc.layer4]) as cam:
            out['Grad-CAM++'] = cam(input_tensor=x, targets=[ClassifierOutputTarget(target)])[0]
    if 'Integrated Gradients' in methods:
        a = IntegratedGradients(clf).attribute(x, target=target, n_steps=32, internal_batch_size=8)
        out['Integrated Gradients'] = a.abs().sum(1)[0].detach().cpu().numpy()
    if 'GradientSHAP' in methods:
        base = torch.zeros_like(x).repeat(10, 1, 1, 1)
        a = GradientShap(clf).attribute(x, baselines=base, target=target, n_samples=16, stdevs=0.1)
        out['GradientSHAP'] = a.abs().sum(1)[0].detach().cpu().numpy()
    if 'Random' in methods:
        out['Random'] = np.random.default_rng(0).random(x.shape[-2:])
    return out


def localisation_scores(amap, cyst, kidney, body):
    """Pointing game (max inside dilated mask), relevance mass inside mask, and its lift
    (mass share / area share within the body; 1 = no better than uniform)."""
    from scipy.ndimage import uniform_filter
    sm = uniform_filter(amap.astype(np.float32), 9)
    pk = np.unravel_index(np.argmax(sm), sm.shape)
    a = np.clip(amap, 0, None) * body
    tot = a.sum() + 1e-12
    res = {}
    for name, m in (('cyst', cyst), ('kidney', kidney)):
        res[f'point_{name}'] = float(dilate(m, 5)[pk])
        share = a[m].sum() / tot
        res[f'mass_{name}'] = float(share)
        res[f'lift_{name}'] = float(share / max(m.sum() / max(body.sum(), 1), 1e-6))
    return res


def remove_cyst(arr_u8, cyst, kidney):
    """Counterfactual: fill cyst pixels with the median of the remaining kidney parenchyma."""
    a = arr_u8.copy()
    par = kidney & ~dilate(cyst, 2)
    fill = np.median(a[par]) if par.any() else np.median(a[a > 10])
    a[dilate(cyst, 1)] = np.uint8(fill)
    return a


def control_patch(arr_u8, cyst, kidney, rng):
    """Control: move the cyst-shaped mask to a body region outside the kidneys and fill it the same way."""
    body = arr_u8 > 10
    ys, xs = np.where(cyst)
    if len(ys) == 0:
        return arr_u8
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    for _ in range(200):
        dy = rng.integers(0, IMG - h); dx = rng.integers(0, IMG - w)
        m = np.zeros_like(cyst); m[ys - ys.min() + dy, xs - xs.min() + dx] = True
        if (m & dilate(kidney, 5)).any() or not body[m].all():
            continue
        a = arr_u8.copy(); fill = np.median(arr_u8[kidney & ~cyst]) if (kidney & ~cyst).any() else 128
        a[m] = np.uint8(fill)
        return a
    return arr_u8


def xai_and_counterfactual(clf, X, K, C, df, idx, tag, args):
    P = torch_parts(); torch = P['torch']; dev = device()
    rng = np.random.default_rng(0)
    cyst_idx = [i for i in idx if df.label.iloc[i] == 'Cyst']
    sel = rng.choice(cyst_idx, min(args.xai_n, len(cyst_idx)), replace=False) if cyst_idx else []
    rows = []
    methods = ['Grad-CAM++', 'Integrated Gradients', 'GradientSHAP', 'Random']
    for i in sel:
        x = P['to_input'](X[i])[None].to(dev)
        maps = attribution_maps(clf, x, 1, methods)
        body = X[i] > 10
        with torch.no_grad():
            def pc(a):
                s = clf(P['to_input'](a)[None].to(dev)).float().cpu().numpy()[0]
                e = np.exp(s - s.max()); return float((e / e.sum())[1])
            p0 = pc(X[i]); p_rm = pc(remove_cyst(X[i], C[i], K[i])); p_ctrl = pc(control_patch(X[i], C[i], K[i], rng))
        for mth, amap in maps.items():
            rows.append(dict(setting=tag, case=df.case.iloc[i], idx=int(i), method=mth,
                             p_cyst=p0, p_cyst_removed=p_rm, p_cyst_control=p_ctrl,
                             cyst_area_frac=float(C[i].sum() / max(body.sum(), 1)),
                             **localisation_scores(amap, C[i], K[i], body)))
    return pd.DataFrame(rows)


def kits_external_eval(clfs, Xk, yk, dfk, Kk, Ck, tag, args):
    scores = np.mean([predict(c, Xk, np.arange(len(yk))) for c in clfs], axis=0)
    score = scores[:, 1] - scores[:, 0]
    d = pd.DataFrame(dict(y=yk, score=score, case=dfk.case.values))
    ci = group_bootstrap(d, lambda q: binary_metrics(q.y.values, q.score.values), 'case', args.boot)
    d['setting'] = tag
    return ci, d


def exp_kits_external(args):
    df = load_split(args.split, args.root)
    df = df[df.label.isin(CLASSES2)].reset_index(drop=True)
    y = (df.label == 'Cyst').astype(int).values
    X = cache_images(df.path.tolist(), os.path.join(args.out, 'cache_binary.npy'))
    dfk, Xk, Kk, Ck = load_kits(args.kits_out, crop=False)
    yk = (dfk.label == 'Cyst').astype(int).values
    fold = folds_for(y, df.scan.values, 42)
    os.makedirs(args.out, exist_ok=True)
    res, xai, preds = [], [], []
    for kind in args.models:
        clfs = []
        for k in range(5):                     # 5 Kaggle models (train 4 folds, early-stop on 1)
            va = np.where(fold == k)[0]; tr = np.where(fold != k)[0]
            clf, _ = train_model(kind, X, y, tr, va, 2, args, 100 + k)
            clfs.append(clf)
        ci, d = kits_external_eval(clfs, Xk, yk, dfk, Kk, Ck, f'kaggle->kits {kind}', args)
        res.append(dict(model=kind, **ci)); preds.append(d)
        log('external', kind, ci)
        xai.append(xai_and_counterfactual(clfs[0], Xk, Kk, Ck, dfk, np.arange(len(yk)), f'external {kind}', args))
        pd.DataFrame(res).to_csv(os.path.join(args.out, 'E5_external_kits_ci.csv'), index=False)
        pd.concat(preds).to_csv(os.path.join(args.out, 'E5_external_kits_predictions.csv'), index=False)
        X_ = pd.concat(xai); X_.to_csv(os.path.join(args.out, 'E5_external_xai_localisation.csv'), index=False)
    summarise_xai(pd.concat(xai), os.path.join(args.out, 'E5_external_xai_summary.csv'))


def summarise_xai(X_, path):
    s = X_.groupby(['setting', 'method'])[['point_cyst', 'point_kidney', 'mass_cyst', 'lift_cyst',
                                           'mass_kidney', 'lift_kidney']].mean().round(3)
    cf = X_.drop_duplicates(['setting', 'idx']).groupby('setting').agg(
        n=('idx', 'size'), p_cyst=('p_cyst', 'mean'), p_cyst_removed=('p_cyst_removed', 'mean'),
        p_cyst_control=('p_cyst_control', 'mean')).round(3)
    s.to_csv(path); cf.to_csv(path.replace('.csv', '_counterfactual.csv'))
    print(s); print(cf)


def exp_kits_cv(args):
    """Patient-level 5-fold CV inside KiTS23: whole slice vs kidney crop (crop box from the
    reference kidney mask = upper bound for an automatic kidney segmenter)."""
    os.makedirs(args.out, exist_ok=True)
    allrows, xai = [], []
    for crop in (False, True):
        dfk, Xk, Kk, Ck = load_kits(args.kits_out, crop=crop)
        yk = (dfk.label == 'Cyst').astype(int).values
        groups = pd.factorize(dfk.case)[0]
        for kind in args.models:
            tag = f'KiTS {"kidney crop" if crop else "whole slice"} {kind}'
            r, p = run_grouped_cv(kind, Xk, yk, groups, 2, args, 42, 42, 'E6')
            r['input'] = 'kidney crop' if crop else 'whole slice'
            p['case'] = dfk.case.values[p.idx]
            ci = group_bootstrap(p.reset_index(drop=True),
                                 lambda q: binary_metrics(q.y.values, q.score.values), 'case', args.boot)
            r2 = dict(model=kind, input=r.input.iloc[0], **{f'pooled_{k}': v for k, v in ci.items()},
                      **{f'{m}_mean': r[m].mean() for m in ['acc', 'bal_acc', 'sens', 'spec', 'auc']},
                      **{f'{m}_sd': r[m].std() for m in ['acc', 'bal_acc', 'sens', 'spec', 'auc']})
            allrows.append(r2); log(tag, ci)
            # XAI on fold-0 test cases: retrain fold 0 model once more for explanation
            fold = folds_for(yk, groups, 42)
            te, va = np.where(fold == 0)[0], np.where(fold == 1)[0]
            tr = np.where(fold > 1)[0]
            clf, _ = train_model(kind, Xk, yk, tr, va, 2, args, 42)
            xai.append(xai_and_counterfactual(clf, Xk, Kk, Ck, dfk, te, tag, args))
            pd.DataFrame(allrows).to_csv(os.path.join(args.out, 'E6_kits_cv_summary.csv'), index=False)
            pd.concat(xai).to_csv(os.path.join(args.out, 'E6_kits_xai_localisation.csv'), index=False)
    summarise_xai(pd.concat(xai), os.path.join(args.out, 'E6_kits_xai_summary.csv'))
    print(pd.DataFrame(allrows).T)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('exp', choices=['intensity', 'repeatcv', 'fourclass', 'kits-prep', 'kits-external', 'kits-cv'])
    ap.add_argument('--split', default='dataset_224/split.csv')
    ap.add_argument('--root', default='.')
    ap.add_argument('--raw', default='dataset', help='raw Kaggle folder with Cyst/Normal/Stone/Tumor')
    ap.add_argument('--out', default='results_revision')
    ap.add_argument('--models', nargs='+', default=['plain', 'siamese'])
    ap.add_argument('--split-seeds', nargs='+', type=int, default=[42, 7, 2024])
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--pairs', type=int, default=3000)
    ap.add_argument('--val-pairs', type=int, default=1000)
    ap.add_argument('--refs', type=int, default=30)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--xai-n', type=int, default=60)
    ap.add_argument('--max-train', type=int, default=0, help='debug: cap training images per fold')
    ap.add_argument('--no-pretrained', action='store_true', help='debug only')
    # KiTS
    ap.add_argument('--kits', default='kits23/dataset')
    ap.add_argument('--kits-out', default='kits_slices')
    ap.add_argument('--axis', type=int, default=0, help='axial axis of the KiTS arrays (0 for KiTS23)')
    ap.add_argument('--rot90', type=int, default=0)
    ap.add_argument('--flip', choices=['none', 'lr', 'ud'], default='none')
    ap.add_argument('--min-cyst', type=int, default=80)
    ap.add_argument('--min-kidney', type=int, default=800)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--per-case', type=int, default=20)
    ap.add_argument('--keep-cystless', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, f'args_{args.exp}.json'), 'w'), indent=1)
    {'intensity': exp_intensity, 'repeatcv': exp_repeatcv, 'fourclass': exp_fourclass,
     'kits-prep': exp_kits_prep, 'kits-external': exp_kits_external, 'kits-cv': exp_kits_cv}[args.exp](args)


if __name__ == '__main__':
    main()
