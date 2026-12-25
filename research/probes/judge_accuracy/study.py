"""Run the judge hill climb or replay the locked scoring rules."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import calibration, clear
from .climb import search
from .metrics import report
from .panels import file_hash
from .ranking import Panels, Rule, fit, read_rows


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+'\n')


def predictions_csv(path, d, pred, mask, thresholds=None):
    with path.open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['panel','item','reference',*pred,*['cut_'+k for k in thresholds or {}]])
        for i in np.flatnonzero(mask[d.idx]):
            r = d.rows[i]
            out.writerow([r['panel'],r['item'],r['reference'],
                          *[round(float(v[i]),10) for v in pred.values()],
                          *[v[i] for v in (thresholds or {}).values()]])


def native(data, labels):
    """Each held-out seed block (or concept) gets its own independent search."""
    scores = {'control':data.control()}
    logs = {}
    for key in np.unique(labels):
        test = labels == key
        leaders, log = search(data, ~test)
        logs[str(key)] = log
        for name, rule in leaders.items():
            s = fit(data, ~test, rule).score(data)
            scores.setdefault(name,np.full(len(s),np.nan))[test[data.idx]] = s[test[data.idx]]
        selected = scores[log['selected']]
        scores.setdefault('selected',np.full(len(selected),np.nan))[test[data.idx]] = selected[test[data.idx]]
    return scores, logs


def run_native(path, output):
    d = Panels(read_rows(path))
    if not d.native or d.n!=56 or len(d.rows)!=336:
        raise ValueError('expected the complete native evidence')
    all_rows = np.ones(d.n, bool)
    ref = dict(data_sha256=file_hash(path))
    cal, cuts = calibration.evaluate(d)
    ref['clear'] = cal
    ref['followup'], probabilities = clear.comparison(d)
    predictions_csv(output / 'native-clear-probabilities.csv', d, probabilities, all_rows)
    for mode, labels in [('scene',d.folds),('transfer',d.vibes)]:
        preds, trace = native(d, labels)
        ref[mode] = report(d,preds,all_rows)
        ref[mode]['winners'] = {k:v['selected'] for k,v in trace.items()}
        ref[mode]['visits'] = {k:len(v['trials']) for k,v in trace.items()}
        write_json(output / f'native-{mode}-trace.json',trace)
        predictions_csv(output / f'native-{mode}-predictions.csv',d,preds,all_rows,
                        thresholds=cuts if mode=='scene' else None)
    write_json(output / 'native-results.json',ref)
    return ref['scene']


def development(path):
    rows = read_rows(path)
    d = Panels(rows)
    if d.native or d.n!=286 or len(set(d.groups))!=272:
        raise ValueError('unexpected human development groups')
    arms, trace = search(d, np.ones(d.n, bool))
    packed = json.dumps(rows,sort_keys=True).encode()
    return dict(development_sha256=hashlib.sha256(packed).hexdigest(),
                arms={k:v.to_dict() for k,v in arms.items()}, selected=trace['selected'],
                scores={k:v[-1]['score'] for k,v in trace['paths'].items()}), trace


def test_human(path, output, lock):
    frozen = json.loads(lock.read_text())
    config, _ = development(path)
    if json.loads(json.dumps(config)) != frozen:
        raise ValueError('development replay differs from the signed-off settings')
    d = Panels(read_rows(path,include_test=True))
    test = d.folds == -1
    if (d.n, len(d.rows), test.sum(), len(set(d.groups[test]))) != (431,1308,145,140):
        raise ValueError('unexpected reference denominators')
    preds = {'control':d.control()}
    for name, rule in frozen['arms'].items():
        preds[name] = fit(d, ~test, Rule.from_dict(rule)).score(d)
    preds['selected'] = preds[frozen['selected']]
    result = report(d,preds,test)
    delta = result['contrasts']['selected-control']
    result['meets_screen'] = bool(delta['agreement']['delta'] >= .02
                                   and delta['agreement']['interval'][0] > 0
                                   and delta['top']['delta'] >= -.02)
    result.update(selected=frozen['selected'], data_sha256=file_hash(path), lock_sha256=file_hash(lock))
    write_json(output/'editreward-results.json',result)
    predictions_csv(output/'editreward-predictions.csv',d,preds,test)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['native','develop','test'])
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--lock',type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if args.mode=='develop':
        result, trace = development(args.data)
        write_json(args.output/'editreward-trace.json',trace)
        write_json(args.output/'selection.json',result)
        print(result)
        return
    if args.mode=='native':
        result = run_native(args.data,args.output)
    else:
        if not args.lock:
            p.error('test requires a development --lock')
        result = test_human(args.data,args.output,args.lock)
    for name, row in result['scores'].items():
        print(name, 'pair', round(row['agreement'],4), 'top', round(row['top'],4))


if __name__=='__main__':
    main()
