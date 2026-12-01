_base_ = ['./nuscenes_gs25600_solid.py']

# Set max_epochs after timing the matched pilots.
max_epochs = None
warmup_iters = 500
amp = False

study = dict(
    center_init='learned',
    num_anchor=12800,
    data_root=None,
    occ_path=None,
    train_infos=None,
    val_infos=None,
    train_manifest=None,
    val_manifest=None,
    depth_cache=None,
    cache_manifest=None,
    center_cache=None,
    max_train_steps=None,
    checkpoint_interval=0,
    measure_iterations=False,
    collect_frame_stats=False,
)

model = dict(
    lifter=dict(num_anchor=study['num_anchor'], center_init=study['center_init']),
    encoder=dict(spconv_layer=dict(average_duplicates=True)),
)
