"""Rebuild paired accuracy changes and scene-bootstrap intervals from frame records."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from misc.metric_util import surroundocc_scores
from misc.nuscenes_study import write_json


def paired_delta(learned, pseudo, scope, samples=2000, seed=42, return_draws=False):
    if len(learned) != len(pseudo) or not learned or samples < 1:
        raise ValueError('Matched, nonempty validation and bootstrap samples are required')
    metric_names = ('semantic_miou', 'occupancy_iou')
    blocks = defaultdict(lambda: np.zeros((2, 18, 18), dtype=np.int64))
    keys = set()
    for a, b in zip(learned, pseudo):
        key = a['scene_token'], a['sample_idx']
        if key != (b['scene_token'], b['sample_idx']) or key in keys:
            raise ValueError('Mismatched or duplicate ordered validation frame keys')
        keys.add(key)
        blocks[key[0]] += np.asarray([a[scope], b[scope]], dtype=np.int64)

    def difference(matrices):
        a, b = map(surroundocc_scores, matrices)
        return [100 * (b[name] - a[name]) if a[name] is not None and b[name] is not None
                else np.nan for name in metric_names]

    blocks = np.stack(list(blocks.values()))
    point = difference(blocks.sum(0))
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=samples)
    bootstrap = np.asarray([difference(np.einsum('s,sijk->ijk', draw, blocks)) for draw in draws])
    output = {}
    for i, name in enumerate(metric_names):
        valid = bootstrap[np.isfinite(bootstrap[:, i]), i]
        interval = np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) and len(blocks) > 1 else None
        output[name] = dict(delta_pp=float(point[i]) if np.isfinite(point[i]) else None,
                            interval_95_pp=interval, valid_bootstrap_draws=len(valid))
    return (output, bootstrap, len(blocks)) if return_draws else output


def read_records(path):
    with open(path) as stream:
        return [json.loads(row) for row in stream]


def check_pair(learned, pseudo, count, allow_pilot):
    runs = []
    for mode, path in (('learned', learned), ('pseudo_lidar', pseudo)):
        with Path(path).with_name('evaluation.json').open() as stream:
            evaluation = json.load(stream)
        identity = evaluation['identity']
        cfg = identity['config']
        study = cfg['study']
        if study['center_init'] != mode or study['num_anchor'] != int(count):
            raise ValueError(f'Evaluation metadata does not match {mode} at {count}')
        if evaluation['epoch'] != cfg['max_epochs']:
            raise ValueError(f'Evaluation used an intermediate checkpoint: {path}')
        if len(read_records(path)) != evaluation['validation_frames']:
            raise ValueError(f'Evaluation frame statistics are incomplete: {path}')
        if not allow_pilot and (study['max_train_steps'] is not None or not evaluation['full_validation']):
            raise ValueError('Pilot comparisons require --allow-pilot')
        model = deepcopy(cfg['model'])
        for key in ('center_init', 'num_anchor'):
            model['lifter'].pop(key)
        settings = {key: cfg.get(key) for key in ('loss', 'optimizer', 'max_epochs', 'amp',
                    'warmup_iters', 'grad_max_norm', 'train_loader', 'val_loader', 'min_lr_ratio',
                    'multisteplr', 'multisteplr_config')}
        runs.append(dict(
            model=model, settings=settings, steps=study['max_train_steps'],
            checkpoint_interval=study.get('checkpoint_interval', 0),
            gpu=evaluation['environment']['gpu'],
            **{key: identity[key] for key in ('seed', 'revision', 'source_sha256',
               'train_manifest_sha256', 'val_manifest_sha256', 'initial_checkpoint_sha256',
               'train_frames', 'train_source_size')}))
    if runs[0] != runs[1]:
        raise ValueError(f'Paired study settings or data differ at {count} Gaussians')
    return runs[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', nargs=3, action='append', required=True,
                        metavar=('COUNT', 'LEARNED_JSONL', 'PSEUDO_JSONL'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--allow-pilot', action='store_true')
    args = parser.parse_args()
    output = {}
    draws = {}
    pair_signatures = {}
    pair_keys = {}
    for count, learned, pseudo in args.pair:
        pair_signatures[count] = check_pair(learned, pseudo, count, args.allow_pilot)
        a, b = read_records(learned), read_records(pseudo)
        pair_keys[count] = [(row['scene_token'], row['sample_idx']) for row in a]
        full, draws[count], blocks = paired_delta(a, b, 'full', return_draws=True)
        signature = pair_signatures[count]
        output[count] = dict(full=full, in_frustum=paired_delta(a, b, 'in_frustum'),
                             training_frames=signature['train_frames'],
                             training_subset=signature['train_frames'] < signature['train_source_size'],
                             seed=signature['seed'], epochs=signature['settings']['max_epochs'])
    if '12800' in output and '38400' in output:
        if pair_signatures['12800'] != pair_signatures['38400'] or pair_keys['12800'] != pair_keys['38400']:
            raise ValueError('Across-count comparisons require the same settings and ordered validation frames')
        difference = {}
        for index, metric in enumerate(('semantic_miou', 'occupancy_iou')):
            small, large = (output[count]['full'][metric]['delta_pp'] for count in ('12800', '38400'))
            sample = draws['38400'][:, index] - draws['12800'][:, index]
            valid = sample[np.isfinite(sample)]
            difference[metric] = dict(
                delta_pp=large - small if small is not None and large is not None else None,
                interval_95_pp=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) and blocks > 1 else None)
        output['difference_38400_minus_12800_pp'] = difference
    write_json(args.output, output)


if __name__ == '__main__':
    main()
