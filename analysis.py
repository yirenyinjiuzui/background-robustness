"""Recompute paired losses, percentile intervals and normalized masking scores."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from math import isclose, isfinite
import csv

ROOT = Path(__file__).resolve().parent
MODELS = {'resnet': 'ResNet-50', 'convnext': 'ConvNeXt-Tiny'}
STATES = {'both_correct', 'lost', 'recovered', 'both_wrong'}
METHODS = ('Grad-CAM', 'Integrated Gradients', 'Occlusion', 'Score-CAM')
BUDGETS = (5, 10, 15, 20, 24)


def read(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def pairs(rows):
    """Each foreground contributes one joint outcome. Drop is positive for a loss."""
    grouped = defaultdict(Counter)
    seen = set()
    for row in rows:
        name = row['category'].strip()
        key = (name, row['resnet'], row['convnext'])
        n = int(row['count'])
        if not name or name == 'All' or key in seen or n <= 0:
            raise ValueError('Invalid category, duplicate row or nonpositive count')
        seen.add(key)
        for model in MODELS:
            if row[model] not in STATES:
                raise ValueError('Unknown paired outcome')
            for group in (name, 'All'):
                grouped[group, model][row[model]] += n
    if not grouped:
        raise ValueError('Empty pairs table')
    result = {}
    for (name, model), counts in grouped.items():
        total = counts.total()
        same = counts['both_correct'] + counts['lost']
        rand = counts['both_correct'] + counts['recovered']
        result.setdefault(name, {})[model] = dict(
            n=total, same=same, random=rand, lost=counts['lost'],
            recovered=counts['recovered'], drop=100*(same-rand)/total)
    return result


def quantile(ordered, p):
    if not ordered or not 0 <= p <= 1:
        raise ValueError('Invalid distribution or percentile')
    pos = p * (len(ordered)-1)
    i = int(pos)
    return ordered[i] + (pos-i)*(ordered[min(i+1, len(ordered)-1)]-ordered[i])


def intervals(rows, n):
    """Use marginal histograms of the paired draws, including the direct contrast."""
    draws = {k: [] for k in (*MODELS, 'difference')}
    seen = set()
    for r in rows:
        k, net, freq = r['series'], int(r['net']), int(r['frequency'])
        if k not in draws or (k, net) in seen or not 0 < freq <= 2000:
            raise ValueError('Invalid bootstrap histogram')
        if abs(net) > n*(2 if k=='difference' else 1):
            raise ValueError('Impossible count')
        seen.add((k,net))
        draws[k].extend([net]*freq)
    if any(len(d)!=2000 for d in draws.values()):
        raise ValueError('Expected 2,000 draws per statistic')
    return {k: [100*quantile(sorted(d), p)/n for p in (.025, .975)] for k,d in draws.items()}


def integrate(ys):
    """Average a piecewise linear curve over the observed span, in percentage points."""
    if len(ys) != len(BUDGETS) or any(not isfinite(x) or abs(x)>100 for x in ys):
        raise ValueError('Expected five finite probability changes')
    area = sum((ys[i]+ys[i+1])*(b-a)/2 for i,(a,b) in enumerate(zip(BUDGETS,BUDGETS[1:])))
    return area/(BUDGETS[-1]-BUDGETS[0])


def masking(rows):
    curves = defaultdict(dict)
    for row in rows:
        model, stage, fill, method = (row[k] for k in ('model','split','fill','method'))
        if model not in MODELS.values() or stage not in ('selection','heldout'):
            raise ValueError('Unrecognized checkpoint or split')
        if fill not in ('image_mean','blur') or method not in (*METHODS,'Random'):
            raise ValueError('Unrecognized fill or method')
        tiles = int(row['tiles'])
        series = curves[model,stage,fill,method]
        if tiles not in BUDGETS or tiles in series:
            raise ValueError('Invalid or duplicate budget')
        series[tiles] = (float(row['removed_pp']), float(row['retained_pp']))
    result = []
    for (model,stage,fill,method),points in curves.items():
        if set(points) != set(BUDGETS):
            raise ValueError('Incomplete curve')
        removed, retained = zip(*(points[t] for t in BUDGETS))
        removal = integrate(removed)
        retention = integrate(retained)
        result.append(dict(model=model, stage=stage, fill=fill, method=method,
                           removed=removed, retained=retained, score=removal-retention,
                           removeMean=removal, keepMean=retention))
    return result


def study():
    summary = pairs(read(ROOT/'pairs.csv'))
    if len(summary)!=10 or any(v['resnet']['n']!=450 for k,v in summary.items() if k!='All'):
        raise ValueError('Expected nine equally sized categories')
    band = intervals(read(ROOT/'bootstrap.csv'), summary['All']['resnet']['n'])
    curves = masking(read(ROOT/'masking.csv'))
    held = read(ROOT/'heldout.csv')
    if len(held)!=4 or len(curves)!=28:
        raise ValueError('Incomplete attribution summaries')
    for model in MODELS.values():
        def scores(stage, fill):
            return {r['method']: r['score'] for r in curves if
                    (r['model'],r['stage'],r['fill']) == (model,stage,fill)}
        primary = scores('selection','image_mean')
        chosen = max(METHODS, key=primary.get)
        for fill in ('image_mean','blur'):
            if set(scores('selection',fill)) != {*METHODS,'Random'}:
                raise ValueError('Incomplete selection')
            actual = scores('heldout',fill)
            if set(actual) != {chosen, 'Random'}:
                raise ValueError('The held-out method must be fixed before testing')
            found = [r for r in held if (r['model'],r['fill'],r['method']) == (model,fill,chosen)]
            if len(found)!=1:
                raise ValueError('Missing held-out contrast')
            r = found[0]
            delta = actual[chosen] - actual['Random']
            if not isclose(delta, float(r['advantage_pp']), abs_tol=.00001):
                raise ValueError('Held-out contrast disagrees with curves')
            if not float(r['low_pp']) <= delta <= float(r['high_pp']):
                raise ValueError('Check reported interval')
    return dict(summary=summary, band=band, curves=curves, held=held, budgets=BUDGETS)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--pairs', type=Path, help='Analyze a new joint count table only')
    args = cli.parse_args()
    data = {'summary': pairs(read(args.pairs))} if args.pairs else study()
    for group, models in sorted(data['summary'].items()):
        print(f"{group:20}", *(f"{MODELS[key]} {v['drop']:.2f} pp" for key,v in models.items()))
    if not args.pairs:
        all_rows = data['summary']['All']
        difference = all_rows['convnext']['drop'] - all_rows['resnet']['drop']
        lo,hi = data['band']['difference']
        print(f"Difference {difference:.2f} pp (95% interval {lo:.2f} to {hi:.2f})")
        for r in data['held']:
            print(r['model'], r['method'], r['fill'], f"{float(r['advantage_pp']):+.2f} pp vs Random")
