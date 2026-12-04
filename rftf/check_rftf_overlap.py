"""Checks that no pulse of the 21 test sequences of RFTF appears in train/normal.npy or train/fault.npy (exact
fingerprint).
Usage: python -I rftf/check_rftf_overlap.py <raw RFTF dir>
"""
import sys, os, hashlib, numpy as np
raw = sys.argv[1]


def hashes(path):
    X = np.load(path, mmap_mode='r'); return [hashlib.sha1(np.ascontiguousarray(X[i]).tobytes()).hexdigest() for i in range(X.shape[0])]


hn = hashes(os.path.join(raw, 'train', 'normal.npy')); hf = hashes(os.path.join(raw, 'train', 'fault.npy'))
sn, sf = set(hn), set(hf)
print('train normal', len(hn), 'únicos', len(sn), '| train fault', len(hf), 'únicos', len(sf), '| comunes normal-fault', len(sn & sf), flush=True)
tot = 0; seen = {}
for k in range(1, 22):
    ht = hashes(os.path.join(raw, 'test', f'test{k}.npy')); a, b = sum(h in sn for h in ht), sum(h in sf for h in ht); tot += a + b
    for h in ht: seen.setdefault(h, set()).add(k)
    print(f'test{k}: pulsos {len(ht)} en train normal {a} en train fault {b}', flush=True)
print('pulsos de prueba repetidos entre secuencias', sum(len(v) > 1 for v in seen.values()), '| total en train', tot, flush=True)
