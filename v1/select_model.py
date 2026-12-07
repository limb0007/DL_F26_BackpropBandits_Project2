"""Validation-only model selection and strict CSV checks. No test labels are used."""
import csv
import json
from pathlib import Path
from reward import INVALID


def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def score(path):
    truth = read('validation.csv')
    pred = read(path)
    assert len(truth) == len(pred) == 300
    assert [r['id'] for r in truth] == [r['id'] for r in pred]
    out = {}
    for level in ('all', 'easy', 'medium', 'hard'):
        pairs = [(r,p) for r,p in zip(truth,pred) if level=='all' or r['difficulty']==level]
        out[level] = sum(int(r['answer']) == int(p['answer']) for r,p in pairs)/len(pairs)
    out['format_valid'] = sum(int(p['answer']) != INVALID for p in pred)/len(pred)
    return out


def select(entries):
    results = []
    for name, adapter, eligible, pred_path in entries:
        results.append(dict(name=name, adapter=adapter, eligible=eligible, predictions=str(pred_path), **score(pred_path)))
    # Select only GRPO-trained checkpoints; frozen and SFT-only are comparisons.
    # Stable tie-break: earliest candidate listed (less training if ordered by step).
    best = max((r for r in results if r['eligible']), key=lambda r:r['all'])
    Path('results.json').write_text(json.dumps(results,indent=2))
    Path('selected_model.json').write_text(json.dumps(best,indent=2))
    return results, best


def check_submission(path='submission.csv'):
    sample = read('sample_submission.csv')
    with open(path,newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['id','answer']
        rows = list(reader)
    assert len(rows)==len(sample)==600
    assert [r['id'] for r in rows]==[r['id'] for r in sample]
    assert len({r['id'] for r in rows})==600
    valid = sum(int(r['answer']) != INVALID for r in rows)
    print(f'Submission verified: 600 rows; {valid}/600 parseable predictions.')
