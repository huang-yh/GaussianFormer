# Reproduce the nuScenes initialization study

Run the commands from the repository root. The main comparison uses original GaussianFormer, the released 25,600-center recipe as the architecture template, 12,800 centers per arm, seed 42, one full training epoch, and the same pretrained image backbone. Set `mode` independently for each arm and keep the other options fixed.

## Environment and data

Use the [installation guide](../installation.md) for Python 3.8.16, PyTorch 2.0.0 with CUDA 11.8, MMCV 2.0.1, and the original deformable aggregation and additive splatting extensions. The measured environment also used MMEngine 0.10.7, spconv 2.3.6, NumPy 1.24.4 and SciPy 1.10.1. The study tools need OpenCV, `pyquaternion`, `einops`, `timm`, and Matplotlib. The production jobs used one A40, batch size one and FP32.

Obtain the assets under their respective terms. Use the nuScenes v1.0 train/validation keyframe images, official `v1.0-trainval` metadata, and the `LIDAR_TOP` keyframe scans alongside the SurroundOcc labels and the two GaussianFormer info pickles. Follow the upstream [data layout](../../readme.md#data-preparation). Place `r101_dcn_fcos3d_pretrain.pth` in `ckpts/`. Use the pinned [Depth Anything V2 metric source](https://github.com/DepthAnything/Depth-Anything-V2/tree/82782f58a65958dc33461d11444019576ce27237/metric_depth) and [outdoor Small weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small) for the depth-guided run. The expected backbone and depth weight hashes are in [the results](results.json).

Freeze and verify the split manifests. Their hashes will depend on the local asset paths. The tool should report 28,130 train and 6,019 validation keyframes.

```bash
python -m tools.prepare_nuscenes_study \
  --data-root data/nuscenes \
  --occ-root data/surroundocc/samples \
  --train-infos data/nuscenes_cam/nuscenes_infos_train_sweeps_occ.pkl \
  --val-infos data/nuscenes_cam/nuscenes_infos_val_sweeps_occ.pkl \
  --lidar-metadata data/nuscenes/v1.0-trainval \
  --output-dir out/study/manifests --workers 4
```

## Cache, train, and evaluate

Set `mode=learned` for the learned baseline. Use `mode=pseudo_lidar` and generate the packed cache for the depth-guided arm. Generate the cache once per count and seed. Each invocation can resume from validated cache entries by using the same settings. On systems with short job limits, add `--max-new-frames 6000` to the cache command and repeat until both splits are complete.

```bash
mode=learned
# Use mode=pseudo_lidar for the matched depth-guided arm.
cfg=config/nuscenes_gaussianformer_study.py
run="out/study/$mode"
common=(
  max_epochs=1 eval_every_epochs=2 warmup_iters=500
  train_loader.num_workers=4 val_loader.num_workers=2
  "study.center_init=$mode" study.num_anchor=12800
  study.data_root=data/nuscenes study.occ_path=data/surroundocc/samples
  study.train_infos=data/nuscenes_cam/nuscenes_infos_train_sweeps_occ.pkl
  study.val_infos=data/nuscenes_cam/nuscenes_infos_val_sweeps_occ.pkl
  study.train_manifest=out/study/manifests/train.json
  study.val_manifest=out/study/manifests/val.json
  study.checkpoint_interval=500 study.measure_iterations=True
  study.collect_frame_stats=True
)
depth_args=(
  --depth-source ckpts/Depth-Anything-V2
  --depth-checkpoint ckpts/depth_anything_v2_metric_vkitti_vits.pth
)
if [[ "$mode" == pseudo_lidar ]]; then
  common+=("study.center_cache=$run/centers.sqlite")
  python -m tools.cache_nuscenes_centers --py-config "$cfg" --seed 42 \
    "${depth_args[@]}" --center-workers 3 --cfg-options "${common[@]}"
else
  depth_args=()
fi

python train.py --py-config "$cfg" --work-dir "$run/train" --seed 42 \
  --cfg-options "${common[@]}"
python eval.py --py-config "$cfg" --work-dir "$run/eval" --seed 42 \
  --resume-from "$run/train/epoch_1.pth" --cfg-options "${common[@]}"
python -m tools.profile_nuscenes --py-config "$cfg" --seed 42 \
  --checkpoint "$run/train/epoch_1.pth" --warmup 20 --frames 100 \
  --output "$run/inference_profile.json" "${depth_args[@]}" --cfg-options "${common[@]}"
```

For segmented training, add `--stop-after-steps 8000` to the training command. Repeat that command with the same work directory and settings until `epoch_1.pth` is saved. The resumed job loads `latest.pth` and continues the same data permutation and learning-rate schedule. Evaluate only after the final checkpoint is present. Use the same GPU and software build for both arms.

## Check and compare the outputs

Verify that the recorded sample order is identical and generate paired accuracy estimates using the full per-frame evaluation records. The comparison command checks that the runs use matching data, implementation and training settings and uses 2,000 paired scene-bootstrap draws for each metric.

```bash
cmp out/study/learned/train/epoch_1_sample_order.json \
    out/study/pseudo_lidar/train/epoch_1_sample_order.json
python -m tools.compare_nuscenes_study \
  --pair 12800 out/study/learned/eval/frames.jsonl out/study/pseudo_lidar/eval/frames.jsonl \
  --output out/study/paired_12800.json
```

Run the small data, geometry, lifter, and metric checks with `python -m pytest -q tests`. CUDA tests require the built extensions and a visible GPU. Real-frame integration cases use the inputs documented in `tests/test_nuscenes_cuda.py`.
