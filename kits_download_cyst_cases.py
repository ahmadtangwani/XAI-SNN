"""Download only the KiTS23 cases that contain a cyst (label 3).
Requires the cloned KiTS23 repository (with segmentations) in ./kits23.
Run from the project folder:  python code/kits_download_cyst_cases.py
"""
import glob, os, time, urllib.request, shutil
import numpy as np, nibabel as nib
D = 'kits23/dataset'
os.makedirs('results_revision_v2/outputs', exist_ok=True)
log = open('results_revision_v2/outputs/log_kits_download.txt', 'a')
def P(*a):
    print(time.strftime('%H:%M:%S'), *a, file=log, flush=True)
cases = sorted(glob.glob(D + '/case_*'))
lst = 'results_revision_v2/outputs/kits_cyst_cases.txt'
if os.path.exists(lst):
    cyst = open(lst).read().split()
else:
    cyst = []
    for i, c in enumerate(cases):
        seg = np.asarray(nib.load(c + '/segmentation.nii.gz').dataobj)
        if (seg == 3).any():
            cyst.append(os.path.basename(c))
        if i % 50 == 0:
            P('scanned', i, 'of', len(cases), 'cyst cases so far', len(cyst))
    open(lst, 'w').write(chr(10).join(cyst))
P('cyst cases', len(cyst), 'of', len(cases))
base = 'https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/'
for k, c in enumerate(cyst):
    dst = D + '/' + c + '/imaging.nii.gz'
    if os.path.exists(dst):
        continue
    tmp = D + '/' + c + '/.partial.imaging.nii.gz'
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(base + c + '.nii.gz', tmp)
            shutil.move(tmp, dst)
            break
        except Exception as e:
            P('retry', c, repr(e))
            time.sleep(10)
    P('downloaded', k + 1, '/', len(cyst), c, round(os.path.getsize(dst) / 1e6, 1) if os.path.exists(dst) else 'FAILED', 'MB')
P('done')
