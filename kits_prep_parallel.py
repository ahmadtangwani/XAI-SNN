"""Build the KiTS23 slice set (E4) in 5 parallel workers; identical output to
`revision_experiments.py kits-prep`, written to results_revision_v2/kits_shards/out_*
and merged into results_revision_v2/kits_slices/index.csv.
Run from the project folder after kits_download_cyst_cases.py.
"""
import os, sys, glob, argparse
import pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_experiments as R
N = 5
cases = sorted(glob.glob('kits23/dataset/case_*'))
cyst = set(open('results_revision_v2/outputs/kits_cyst_cases.txt').read().split())
cases = [c for c in cases if os.path.basename(c) in cyst and os.path.exists(c + '/imaging.nii.gz')]
def run(i):
    sd = 'results_revision_v2/kits_shards/in_' + str(i)
    os.makedirs(sd, exist_ok=True)
    for c in cases[i::N]:
        l = os.path.join(sd, os.path.basename(c))
        if not os.path.exists(l):
            os.symlink(os.path.abspath(c), l)
    a = argparse.Namespace(kits=sd, kits_out='results_revision_v2/kits_shards/out_' + str(i), axis=0, rot90=0, flip='none',
                           min_cyst=80, min_kidney=800, stride=2, per_case=20, keep_cystless=False)
    R.exp_kits_prep(a)
    return i
if __name__ == '__main__':
    print('cases', len(cases), flush=True)
    with Pool(N) as p:
        print(p.map(run, range(N)), flush=True)
    df = pd.concat([pd.read_csv('results_revision_v2/kits_shards/out_' + str(i) + '/index.csv') for i in range(N)])
    os.makedirs('results_revision_v2/kits_slices', exist_ok=True)
    df.to_csv('results_revision_v2/kits_slices/index.csv', index=False)
    print(df.groupby('label').agg(slices=('path', 'size'), cases=('case', 'nunique')), flush=True)
    print('PREP DONE', flush=True)
