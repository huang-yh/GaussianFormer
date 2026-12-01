# try:
#     from vis import save_occ
# except:
#     print('Load Occupancy Visualization Tools Failed.')
import time, argparse, os.path as osp, os
from contextlib import nullcontext
import torch, numpy as np
import torch.distributed as dist

from mmengine import Config, DictAction
from mmengine.runner import set_random_seed
from mmengine.logging import MMLogger
from mmseg.models import build_segmentor

import warnings
warnings.filterwarnings("ignore")


def pass_print(*args, **kwargs):
    pass

def main(local_rank, args):
    # global settings
    set_random_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    # load config
    cfg = Config.fromfile(args.py_config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    cfg.work_dir = args.work_dir
    study = cfg.get('study')
    if study is not None:
        from dataset.nuscenes_depth import sha256_file
        from misc.nuscenes_study import (configure_study, environment, read_manifest,
                                         verify_study_inputs, write_json)
        if args.gpus != 1 or cfg.val_loader.batch_size != 1 or cfg.amp:
            raise ValueError('Study evaluation requires one GPU, FP32 and batch size one')
        if not args.resume_from or not osp.isfile(args.resume_from):
            raise ValueError('Study evaluation requires an explicit existing --resume-from checkpoint')
        configure_study(cfg, args.seed)
        verify_study_inputs(cfg, ('val',))
        checkpoint_model_config = cfg.to_dict()['model']
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        os.makedirs(args.work_dir, exist_ok=True)
        cfg.dump(osp.join(args.work_dir, 'resolved_eval.py'))

    # init DDP
    if args.gpus > 1:
        distributed = True
        ip = os.environ.get("MASTER_ADDR", "127.0.0.1")
        port = os.environ.get("MASTER_PORT", "20507")
        hosts = int(os.environ.get("WORLD_SIZE", 1))  # number of nodes
        rank = int(os.environ.get("RANK", 0))  # node id
        gpus = torch.cuda.device_count()  # gpus per node
        print(f"tcp://{ip}:{port}")
        dist.init_process_group(
            backend="nccl", init_method=f"tcp://{ip}:{port}", 
            world_size=hosts * gpus, rank=rank * gpus + local_rank)
        world_size = dist.get_world_size()
        cfg.gpu_ids = range(world_size)
        torch.cuda.set_device(local_rank)

        if local_rank != 0:
            import builtins
            builtins.print = pass_print
    else:
        distributed = False
        world_size = 1
    
    writer = None
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(args.work_dir, f'{timestamp}.log')
    logger = MMLogger('selfocc', log_file=log_file)
    MMLogger._instance_dict['selfocc'] = logger
    logger.info(f'Config:\n{cfg.pretty_text}')

    # build model
    import model
    from dataset import get_dataloader

    my_model = build_segmentor(cfg.model)
    my_model.init_weights()
    n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    logger.info(f'Number of params: {n_parameters}')
    if distributed:
        if cfg.get('syncBN', True):
            my_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(my_model)
            logger.info('converted sync bn.')

        find_unused_parameters = cfg.get('find_unused_parameters', False)
        ddp_model_module = torch.nn.parallel.DistributedDataParallel
        my_model = ddp_model_module(
            my_model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
        raw_model = my_model.module
    else:
        my_model = my_model.cuda()
        raw_model = my_model
    logger.info('done ddp model')

    train_dataset_loader, val_dataset_loader = get_dataloader(
        cfg.train_dataset_config,
        cfg.val_dataset_config,
        cfg.train_loader,
        cfg.val_loader,
        dist=distributed,
        val_only=True,
        seed=args.seed if study is not None else None)
    
    # resume and load
    cfg.resume_from = ''
    if osp.exists(osp.join(args.work_dir, 'latest.pth')):
        cfg.resume_from = osp.join(args.work_dir, 'latest.pth')
    if args.resume_from:
        cfg.resume_from = args.resume_from
    
    logger.info('resume from: ' + cfg.resume_from)
    logger.info('work dir: ' + args.work_dir)

    if cfg.resume_from and osp.exists(cfg.resume_from):
        map_location = 'cpu'
        ckpt = torch.load(cfg.resume_from, map_location=map_location)
        if study is not None:
            checkpoint_identity = ckpt.get('run_identity')
            val_hash = sha256_file(cfg.study.val_manifest)
            if (not checkpoint_identity or checkpoint_identity['val_manifest_sha256'] != val_hash
                    or checkpoint_identity['config']['model'] != checkpoint_model_config
                    or checkpoint_identity['seed'] != args.seed):
                raise ValueError('Checkpoint model, seed or validation manifest differs from the run')
        raw_model.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
        print(f'successfully resumed.')
    elif cfg.load_from:
        ckpt = torch.load(cfg.load_from, map_location='cpu')
        if 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        else:
            state_dict = ckpt
        try:
            print(raw_model.load_state_dict(state_dict, strict=False))
        except:
            from misc.checkpoint_util import refine_load_from_sd
            print(raw_model.load_state_dict(
                refine_load_from_sd(state_dict), strict=False))
        
    print_freq = cfg.print_freq
    from misc.metric_util import surroundocc_metric
    miou_metric = surroundocc_metric()
    miou_metric.reset()

    my_model.eval()
    os.environ['eval'] = 'true'

    recorder = nullcontext()
    if study is not None and study.collect_frame_stats:
        from misc.gaussian_metrics import FrameRecorder, summarize_records
        recorder = FrameRecorder(osp.join(args.work_dir, 'frames.jsonl'))
    start = time.perf_counter()
    with torch.no_grad(), recorder as frame_recorder:
        for i_iter_val, data in enumerate(val_dataset_loader):
            
            for k in list(data.keys()):
                if isinstance(data[k], torch.Tensor):
                    data[k] = data[k].cuda()
            input_imgs = data.pop('img')
            result_dict = my_model(imgs=input_imgs, metas=data,
                                   center_diagnostics=frame_recorder is not None)
            if 'final_occ' in result_dict:
                for idx, pred in enumerate(result_dict['final_occ']):
                    pred_occ = pred
                    gt_occ = result_dict['sampled_label'][idx]
                    occ_mask = result_dict['occ_mask'][idx].flatten()
                    # if args.vis_occ:
                    #     os.makedirs(os.path.join(args.work_dir, 'vis'), exist_ok=True)
                    #     save_occ(
                    #         os.path.join(args.work_dir, 'vis'),
                    #         pred_occ.reshape(1, 200, 200, 16),
                    #         f'val_{i_iter_val}_pred',
                    #         True, 0)
                    #     save_occ(
                    #         os.path.join(args.work_dir, 'vis'),
                    #         gt_occ.reshape(1, 200, 200, 16),
                    #         f'val_{i_iter_val}_gt',
                    #         True, 0)
                    miou_metric._after_step(pred_occ, gt_occ, occ_mask)
                    # breakpoint()
                if frame_recorder is not None:
                    frame_recorder.update(result_dict, data)
            
            if i_iter_val % print_freq == 0 and local_rank == 0:
                logger.info('[EVAL] Iter %5d'%(i_iter_val))
                    
    miou, iou2 = miou_metric._after_epoch()
    logger.info(f'mIoU: {miou}, iou2: {iou2}')
    if study is not None:
        manifest = read_manifest(cfg.study.val_manifest)
        validation = dict(native_miou_percent=float(miou), native_occupancy_percent=float(iou2),
                          seconds=time.perf_counter() - start, checkpoint=osp.abspath(cfg.resume_from),
                          checkpoint_sha256=sha256_file(cfg.resume_from),
                          epoch=ckpt['epoch'], identity=checkpoint_identity, environment=environment(),
                          full_validation=len(manifest['frames']) == manifest['source_size'],
                          validation_frames=len(manifest['frames']))
        if frame_recorder is not None:
            validation.update(summarize_records(frame_recorder.records))
        write_json(osp.join(args.work_dir, 'evaluation.json'), validation)
    miou_metric.reset()
    
    if writer is not None:
        writer.close()
        

if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--py-config', default='config/tpv_lidarseg.py')
    parser.add_argument('--work-dir', type=str, default='./out/tpv_lidarseg')
    parser.add_argument('--resume-from', type=str, default='')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--vis-occ', action='store_true', default=False)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()
    
    ngpus = torch.cuda.device_count()
    args.gpus = ngpus
    print(args)

    if ngpus > 1:
        torch.multiprocessing.spawn(main, args=(args,), nprocs=args.gpus)
    else:
        main(0, args)
