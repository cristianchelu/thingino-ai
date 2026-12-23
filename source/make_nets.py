#!/usr/bin/env python3
"""The nets of the page: exported nets (NET.json + NET-HASH.bin) and what was measured on them -> public/nets/index.json + the .bin files.
  make_nets.py NETS_DIR RUNS_DIR NET ...      (first net = the one the page starts with is the best score)"""
import json, os, shutil, sys
src, runs, names = sys.argv[1], sys.argv[2], sys.argv[3:]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'public', 'nets')
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
L = []
for n in names:
    g = json.load(open(os.path.join(src, n + '.json')))
    r = json.load(open(os.path.join(runs, g['run'], 'rescore.json')))
    big = r['facets']['combo']['big+clear'].values()
    shutil.copy(os.path.join(src, g['weights']['file']), out)
    L.append(dict(net=n, score=round(100 * r['float']['kept']['two_look_floor']['mean'], 1), big=round(100 * sum(big) / len(big), 1), ms=g['camera_ms'], suggest=g['suggest'],
                  file=g['weights']['file'], bytes=g['weights']['bytes'], sha256=g['weights']['sha256'],
                  graph={k: g[k] for k in ('steps', 'outputs', 'strides', 'classes', 'inputs', 'params', 'dtype')}))
L.sort(key=lambda x: -x['score'])
json.dump({'nets': L}, open(os.path.join(out, 'index.json'), 'w'), separators=(',', ':'))
print([(x['net'], x['big'], x['score'], x['ms']) for x in L])
