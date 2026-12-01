"""Validate nuScenes study artifacts and export a poster brief and figures."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from dataset.nuscenes_depth import DEPTH_SETTINGS, sha256_file
from misc.gaussian_metrics import summarize_records
from misc.nuscenes_study import write_json
from tools.compare_nuscenes_study import check_pair, paired_delta, read_records


EXPERIMENTS = Path('out/nuscenes_experiments')
POSTER = EXPERIMENTS / 'poster'
PILOTS = {12800: 'pilot-12800-66881434', 38400: 'pilot-38400-66881435'}
ARMS = {'learned': ('Learned', '#31658a'), 'pseudo_lidar': ('Depth-guided', '#c15b36')}
METRICS = {'semantic_miou': 'Semantic mIoU', 'occupancy_iou': 'Occupancy IoU'}
PANEL_INDICES = (0, 3009, 6018)


def read_json(path):
    return json.loads(Path(path).read_text())


def load_main_arm(run, profile_name, mode, frame_keys, manifest_hashes):
    evaluation_path = run / 'eval/evaluation.json'
    if not evaluation_path.is_file():
        return None, None
    evaluation = read_json(evaluation_path)
    identity = evaluation['identity']
    study = identity['config']['study']
    if (study['num_anchor'] != 12800 or study['center_init'] != mode or identity['seed'] != 42
            or identity['train_frames'] != 28130 or evaluation['epoch'] != 1
            or not evaluation['full_validation'] or evaluation['validation_frames'] != len(frame_keys)
            or any(identity[f'{split}_manifest_sha256'] != digest for split, digest in manifest_hashes.items())):
        raise ValueError(f'Unexpected full evaluation metadata: {evaluation_path}')

    checkpoint = run / 'train/epoch_1.pth'
    checkpoint_hash = sha256_file(checkpoint)
    if (checkpoint_hash != evaluation['checkpoint_sha256']
            or checkpoint_hash != read_json(checkpoint.with_suffix('.pth.json'))['sha256']):
        raise ValueError(f'Checkpoint signature differs from evaluation: {checkpoint}')
    frames_path = evaluation_path.with_name('frames.jsonl')
    records = read_records(frames_path)
    if [(row['scene_token'], row['sample_idx']) for row in records] != frame_keys:
        raise ValueError(f'Evaluation did not score the complete ordered manifest: {frames_path}')
    summary = summarize_records(records)
    if any(evaluation[key] != value for key, value in summary.items()):
        raise ValueError(f'Evaluation summary differs from frame records: {evaluation_path}')
    for metric, native_key in (('semantic_miou', 'native_miou_percent'),
                               ('occupancy_iou', 'native_occupancy_percent')):
        if not np.isclose(summary['full'][metric] * 100, evaluation[native_key], rtol=0, atol=0.002):
            raise ValueError(f'Native {metric} and integer-count score disagree: {evaluation_path}')

    profile = read_json(run / 'train/training_profile.json')['full_run_summary']
    resources = [read_json(path) for path in sorted(run.glob('train-resources-*.json'))]
    if (profile['frames'] != 28130 or not resources
            or any(row['status'] != 'completed' or row['gpu'] != 'NVIDIA A40' for row in resources)):
        raise ValueError(f'Incomplete training measurements: {run}')
    inference_path = run / profile_name
    inference = read_json(inference_path) if inference_path.is_file() else None
    if inference:
        expected_mode = 'fresh' if mode == 'pseudo_lidar' else None
        indices = np.linspace(0, len(frame_keys) - 1, 120, dtype=int)
        expected = [frame_keys[i][1] for i in indices]
        observed = inference['warmup_frames'] + [row['sample_idx'] for row in inference['records']]
        if (inference['depth_mode'] != expected_mode or inference['environment']['gpu'] != 'NVIDIA A40'
                or inference['checkpoint_sha256'] != checkpoint_hash or observed != expected
                or inference['validation_manifest_sha256'] != manifest_hashes['val']
                or inference['summary']['frames'] != 100):
            raise ValueError(f'Inference profile does not match the locked protocol: {inference_path}')

    return dict(metrics=summary, native_scores={key: evaluation[key] for key in (
                'native_miou_percent', 'native_occupancy_percent')}, checkpoint=str(checkpoint),
                checkpoint_sha256=checkpoint_hash, frame_records=str(frames_path),
                evaluation=str(evaluation_path), evaluation_seconds=evaluation['seconds'],
                training=profile, training_gpu_hours=sum(row['elapsed_seconds'] for row in resources) / 3600,
                training_jobs=[row['slurm_job_id'] for row in resources],
                evaluation_job=evaluation['environment']['slurm_job_id'],
                inference=inference['summary'] if inference else None,
                inference_profile=str(inference_path) if inference else None), records


def load_results():
    pilot = read_json(EXPERIMENTS / 'pilot_analysis.json')
    for count, name in PILOTS.items():
        folder = EXPERIMENTS / name
        paths = [folder / mode / 'epoch_1_validation.jsonl' for mode in ARMS]
        records = [read_records(path) for path in paths]
        saved = pilot['paired_results'][str(count)]
        if (any(len(rows) != 128 for rows in records)
                or paired_delta(*records, 'full') != saved['scopes']['full']
                or any(summarize_records(rows) != saved['arms'][mode] for mode, rows in zip(ARMS, records))
                or len({(folder / mode / 'epoch_1_sample_order.json').read_bytes() for mode in ARMS}) != 1):
            raise ValueError(f'Unable to reproduce pilot: {folder}')
        saved['frame_records'] = [str(path) for path in paths]

    root = Path('data/nuscenes_study_manifests/full')
    paths = {split: root / f'{split}.json' for split in ('train', 'val')}
    hashes = {split: sha256_file(path) for split, path in paths.items()}
    val = read_json(paths['val'])['frames']
    frame_keys = [(frame['scene_token'], frame['sample_idx']) for frame in val]
    if len(frame_keys) != 6019 or len({scene for scene, _ in frame_keys}) != 150:
        raise ValueError('Expected the official 6,019-frame, 150-scene validation split')
    paths = {mode: EXPERIMENTS / folder for mode, folder in (
        ('learned', 'main-12800-learned'), ('pseudo_lidar', 'main-12800-pseudo-lidar'))}
    evaluations, rows = {}, {}
    for mode, run in paths.items():
        profile_name = 'fresh_depth_profile.json' if mode == 'pseudo_lidar' else 'inference_profile.json'
        evaluations[mode], rows[mode] = load_main_arm(run, profile_name, mode, frame_keys, hashes)
    pair = None
    if all(evaluations.values()):
        check_pair(*(evaluations[mode]['frame_records'] for mode in ARMS), 12800, False)
        orders = [run / 'train/epoch_1_sample_order.json' for run in paths.values()]
        order = orders[0].read_bytes()
        train_keys = {row['sample_idx'] for row in read_json(root / 'train.json')['frames']}
        if order != orders[1].read_bytes() or set(json.loads(order)) != train_keys or len(json.loads(order)) != 28130:
            raise ValueError('Main run sample orders differ from each other or the full training split')
        pair = {scope: paired_delta(rows['learned'], rows['pseudo_lidar'], scope)
                for scope in ('full', 'in_frustum')}
        pair['sample_order_sha256'] = sha256_file(orders[0])
    cache_runs = [read_json(path) for path in paths['pseudo_lidar'].glob('cache-resources-*.json')]
    reference_path = Path('out/paper-baseline/release-66953988/full/evaluation.json')
    reference = read_json(reference_path)
    return dict(pilot=pilot, main=evaluations, main_pair=pair, manifest_sha256=hashes,
                depth_settings=DEPTH_SETTINGS, cache=dict(
                    gpu_hours=sum(row['elapsed_seconds'] for row in cache_runs) / 3600,
                    bytes=(paths['pseudo_lidar'] / 'centers.sqlite').stat().st_size),
                reference={key: reference[key] for key in ('semantic_miou_percent', 'occupancy_iou_percent',
                           'frames', 'git_revision', 'checkpoint_sha256', 'slurm_job_id')},
                reference_source=str(reference_path),
                qualitative_frames=[dict(index=i, scene=frame_keys[i][0], sample=frame_keys[i][1])
                                    for i in PANEL_INDICES])


def save_figure(fig, name):
    with TemporaryDirectory(dir=POSTER) as temporary:
        for extension in ('png', 'pdf'):
            path = Path(temporary) / f'{name}.{extension}'
            fig.savefig(path, dpi=240, bbox_inches='tight')
            path.replace(POSTER / path.name)
    plt.close(fig)


def plot_results(results):
    groups = [(f'{int(count):,}\n120-step pilot', row['scopes']['full'], row['arms'])
              for count, row in results['pilot']['paired_results'].items()]
    if results['main_pair']:
        groups.insert(0, ('12,800\nFull epoch', results['main_pair']['full'],
                          {mode: row['metrics'] for mode, row in results['main'].items()}))
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.7), sharey=True, layout='constrained')
    for ax, (metric, title) in zip(axes, METRICS.items()):
        ax.axvline(0, color='0.55', linewidth=1)
        for i, (_, estimates, _) in enumerate(groups):
            estimate = estimates[metric]
            low, high = estimate['interval_95_pp']
            ax.hlines(i, low, high, color='#c15b36', linewidth=2)
            ax.scatter(estimate['delta_pp'], i, color='#c15b36', zorder=2)
        ax.set(title=title, yticks=range(len(groups)), yticklabels=[label for label, _, _ in groups])
        ax.grid(axis='x', alpha=.18)
    axes[0].set_ylim(len(groups) - .65, -.35)
    fig.supxlabel('Depth-guided − learned (percentage points)', fontsize=11)
    save_figure(fig, 'paired_accuracy')

    fig, axes = plt.subplots(2, len(groups), figsize=(3.25 * len(groups), 5.1),
                             squeeze=False, sharey='row', layout='constrained')
    for column, (label, _, arms) in enumerate(groups):
        axes[0, column].set_title(label.replace('\n', ' · '))
        for ax, (field, scale) in zip(axes[:, column], (('hit_rate', 100), ('mean_nearest_l1_m', 1))):
            for mode, (legend, color) in ARMS.items():
                values = arms[mode]['centers']
                ax.plot((0, 1), [scale * values[stage][field] for stage in ('initial', 'final')],
                        label=legend, marker='o', color=color, linewidth=2)
            ax.set(xticks=(0, 1), xticklabels=('Initial', 'Refined'))
            ax.grid(axis='y', alpha=.18)
    axes[0, 0].set_ylabel('Occupied-voxel hit rate (%)')
    axes[1, 0].set_ylabel('Nearest occupied voxel L¹ (m)')
    axes[0, 0].legend(loc='best', frameon=False, fontsize=9)
    save_figure(fig, 'center_refinement')


def interval(row):
    low, high = row['interval_95_pp']
    return f"{row['delta_pp']:+.3f} [{low:+.3f}, {high:+.3f}]"


def render_brief(results, panels):
    pair = results['main_pair']
    if pair:
        semantic, occupancy = (pair['full'][key]['delta_pp'] for key in METRICS)
        conclusion = ('The point estimates meet both parts of the hypothesis at 12,800 centers.'
                      if semantic > 0 and occupancy >= 0 else
                      'The point estimates fail the joint mIoU and occupancy IoU criterion at 12,800 centers.')
        headline = (f'The matched 12,800-center full epoch changed semantic mIoU by **{semantic:+.2f} pp** '
                    f'and occupancy IoU by **{occupancy:+.2f} pp**. {conclusion}')
    else:
        headline = ('The paired pilots showed different effects at the two counts. At 12,800 centers, '
                    'depth guidance improved both accuracy metrics. At 38,400, both fell even though '
                    'refined centers hit occupied voxels more often. The full-epoch comparison is in progress.')

    lines = ['# Does depth-guided initialization help GaussianFormer on nuScenes?', '', '## Headline', '',
             headline, '', '## Problem and method', '',
             'Original GaussianFormer refines a shared, learned table of 3D Gaussian centers using camera features. '
             'We ask whether putting the centers near visible surfaces helps when the model has fewer centers. '
             'The original nuScenes ablation at 51,200 centers reported +2.58 percentage points of semantic mIoU '
             'and −0.53 points of occupancy IoU with predicted points. Our test asks whether semantic mIoU rises '
             'while occupancy IoU stays at least as high. '
             '[GaussianFormer supplementary Table 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03958-supp.pdf)', '',
             'We use images from six nuScenes cameras and the official SurroundOcc labels. Frozen outdoor metric '
             'Depth Anything V2 Small predicts depth independently in each camera. We back-project valid pixels '
             'into the shared keyframe LiDAR coordinates, filter points to the model range, and sample or repeat '
             'them deterministically to fill the Gaussian XYZ slots. Training reuses cached centers at the original '
             'metric scale. Both arms use the same original GaussianFormer refinement and splatting, data order, '
             'seed 42, FP32, and batch size one. '
             '[Depth Anything V2 metric models](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md)', '',
             '## Accuracy', '',
             '| Experiment | Centers | Train steps | Validation frames | Δ semantic mIoU (pp) | Δ occupancy IoU (pp) |',
             '|---|---:|---:|---:|---:|---:|']
    if pair:
        lines.append(f"| Full epoch | 12,800 | 28,130 | 6,019 | {interval(pair['full']['semantic_miou'])} | {interval(pair['full']['occupancy_iou'])} |")
    for count, data in results['pilot']['paired_results'].items():
        scope = data['scopes']['full']
        lines.append(f"| Pilot | {int(count):,} | 120 | 128 | {interval(scope['semantic_miou'])} | {interval(scope['occupancy_iou'])} |")
    lines.extend(['', 'Deltas are depth-guided minus learned over all valid voxels. Brackets give 95% intervals '
                  'from 2,000 paired bootstrap draws over validation scenes. The intervals describe scene variation '
                  'at seed 42. The full study uses 150 validation scenes.', '',
                  '## Full-epoch scores and resource use', '',
                  '| Initialization | Semantic mIoU (%) | Occupancy IoU (%) | Train A40-hours | Train peak reserved (GiB) | Inference median / p95 (ms) | Inference peak allocated / reserved (GiB) |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for mode, (label, _) in ARMS.items():
        arm = results['main'][mode]
        if arm is None:
            lines.append(f'| {label} | Pending | Pending | Pending | Pending | Pending | Pending |')
            continue
        score, profile = arm['metrics']['full'], arm['inference']
        latency = f"{profile['median_seconds']*1000:.0f} / {profile['p95_seconds']*1000:.0f}" if profile else 'Pending'
        memory = f"{profile['allocated_peak_bytes']/2**30:.2f} / {profile['reserved_peak_bytes']/2**30:.2f}" if profile else 'Pending'
        lines.append(f"| {label} | {score['semantic_miou']*100:.2f} | {score['occupancy_iou']*100:.2f} | "
                     f"{arm['training_gpu_hours']:.2f} | {arm['training']['reserved_peak_bytes']/2**30:.2f} | {latency} | {memory} |")
    cache = results['cache']
    reference = results['reference']
    lines.extend(['', f"The packed depth-guided center cache used {cache['gpu_hours']:.2f} A40-hours and {cache['bytes']/2**30:.2f} GiB. "
                  'Batch-one inference uses the same A40 and 100 validation frames after 20 warm-up frames. '
                  'Depth-guided latency includes fresh depth inference and center sampling.', '',
                  f"The separately reproduced 144,000-center published checkpoint scored {reference['semantic_miou_percent']:.2f}% mIoU "
                  f"and {reference['occupancy_iou_percent']:.2f}% occupancy IoU on the same validation split.", '',
                  '## Where the centers move', ''])
    for mode, (label, _) in ARMS.items():
        arm = results['main'][mode]
        if arm:
            centers = arm['metrics']['centers']
            initial, final = centers['initial'], centers['final']
            lines.append(f"- **{label}, full epoch.** Occupied-voxel hit rate moved from {initial['hit_rate']*100:.2f}% "
                         f"to {final['hit_rate']*100:.2f}%. Mean nearest-occupied-voxel L¹ distance moved from "
                         f"{initial['mean_nearest_l1_m']:.2f} to {final['mean_nearest_l1_m']:.2f} m.")
    lines.extend(['- **Paired pilot observation.** The refined depth-guided centers had higher occupied-voxel hit '
                  'rates at both counts. The 38,400-center pilot still lost accuracy on both metrics.', '',
                  '## Figures and captions', '',
                  '- **Accuracy.** Points show paired changes in semantic mIoU and occupancy IoU. Horizontal bars show '
                  'paired scene-bootstrap intervals. [PDF](out/nuscenes_experiments/poster/paired_accuracy.pdf)',
                  '- **Center quality.** Lines show occupied-voxel hit rate and mean Manhattan distance to the nearest '
                  'occupied voxel center before and after refinement, using the same frames for both arms. '
                  '[PDF](out/nuscenes_experiments/poster/center_refinement.pdf)'])
    if panels:
        lines.append('- **Qualitative examples.** Compare image views, metric depth, initial and refined centers, and '
                     'predicted and labeled occupancy on three fixed scenes. [Panels](out/nuscenes_experiments/poster/panels)')
    else:
        lines.append('- **Qualitative geometry check.** Recorded LiDAR and occupied-voxel projections on three fixed '
                     'scenes verify the coordinate alignment. [Calibration overlays](out/nuscenes_experiments/calibration)')
    lines.extend(['', '## Limits', '',
                  'The experiment measures the effect of adding a frozen pretrained depth prior to the six-camera system. '
                  'Surface-only coverage, depth bias and occlusion can separate center quality from voxel accuracy. '
                  'Training-seed variation, monocular KITTI-360, and full-budget tests of the remaining counts and '
                  'initializations remain open.', '',
                  '[Per-class scores, center diagnostics, sampling statistics, and provenance](out/nuscenes_experiments/poster/results.json)', ''])
    with TemporaryDirectory(dir=POSTER) as temporary:
        path = Path(temporary) / 'POSTER_BRIEF.md'
        path.write_text('\n'.join(lines), encoding='utf-8')
        path.replace('POSTER_BRIEF.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-pair', action='store_true')
    parser.add_argument('--require-panels', action='store_true')
    args = parser.parse_args()
    results = load_results()
    if args.require_pair and (results['main_pair'] is None or not all(
            arm['inference'] for arm in results['main'].values())):
        raise ValueError('Both full-epoch evaluations and matched inference profiles are required')
    panel_paths = [POSTER / 'panels' / f'{index}_{name}.png' for index in PANEL_INDICES
                   for name in ('Learned_views', 'Depth_guided_views', 'occupancy')]
    panels = all(path.is_file() and path.stat().st_size > 0 for path in panel_paths)
    if args.require_panels and not panels:
        raise ValueError('Missing one or more fixed-frame panels')
    results['panels'] = [str(path) for path in panel_paths] if panels else []
    POSTER.mkdir(parents=True, exist_ok=True)
    plot_results(results)
    write_json(POSTER / 'results.json', results)
    render_brief(results, panels)
    print('Wrote POSTER_BRIEF.md and poster evidence.', flush=True)


if __name__ == '__main__':
    main()
