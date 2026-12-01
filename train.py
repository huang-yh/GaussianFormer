import time, argparse, os.path as osp, os
from contextlib import ExitStack, nullcontext
import torch, numpy as np
import torch.distributed as dist
from copy import deepcopy

import mmcv
from mmengine import Config, DictAction
from mmengine.runner import set_random_seed
from mmengine.optim import build_optim_wrapper
from mmengine.logging import MMLogger
from mmengine.utils import symlink
from mmseg.models import build_segmentor
from timm.scheduler import CosineLRScheduler, MultiStepLRScheduler

import warnings
warnings.filterwarnings("ignore")


def pass_print(*args, **kwargs):
    pass

def main(local_rank, args):
    with ExitStack() as resources:
        _train(local_rank, args, resources)


def _train(local_rank, args, resources):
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
    checkpoint_interval = study.get('checkpoint_interval', 0) if study is not None else 0
    stop_after = getattr(args, 'stop_after_steps', None)
    if stop_after is not None and (stop_after <= 0 or not checkpoint_interval):
        raise ValueError('--stop-after-steps requires a positive step count and study.checkpoint_interval')
    if study is not None:
        from misc.nuscenes_study import (configure_study, environment, profile_summary,
                                        restore_rng, rng_state, run_identity, save_study_checkpoint,
                                        verify_study_inputs, verify_work_directory, write_json)
        if args.gpus != 1 or args.gradient_accumulation != 1 or args.iter_resume:
            raise ValueError('Study runs require one GPU, no accumulation and the study checkpoint path')
        if not cfg.max_epochs or cfg.max_epochs < 1:
            raise ValueError('Set max_epochs to the locked schedule or pilot length')
        if cfg.train_loader.batch_size != 1 or cfg.val_loader.batch_size != 1 or cfg.amp:
            raise ValueError('Study runs require FP32 and batch size one')
        if study.max_train_steps is not None and not (
                cfg.max_epochs == 1 and study.measure_iterations and study.max_train_steps > 0):
            raise ValueError('Step limits are for one-epoch timing pilots')
        if not isinstance(checkpoint_interval, int) or checkpoint_interval < 0:
            raise ValueError('study.checkpoint_interval must be a nonnegative integer')
        if checkpoint_interval:
            import fcntl
            os.makedirs(args.work_dir, exist_ok=True)
            lock = resources.enter_context(open(osp.join(args.work_dir, '.training.lock'), 'a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'Another training job is using {args.work_dir}') from error
        configure_study(cfg, args.seed)
        verify_study_inputs(cfg, ('train', 'val'))
        identity = run_identity(cfg, args.seed)
        verify_work_directory(args.work_dir, identity)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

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
    
    if local_rank == 0:
        os.makedirs(args.work_dir, exist_ok=True)
        cfg.dump(osp.join(args.work_dir, osp.basename(args.py_config)))
        from misc.tb_wrapper import WrappedTBWriter
        writer = WrappedTBWriter('selfocc', log_dir=osp.join(args.work_dir, 'tf'))
        WrappedTBWriter._instance_dict['selfocc'] = writer
    else:
        writer = None
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(args.work_dir, f'{timestamp}.log')
    logger = MMLogger('selfocc', log_file=log_file)
    MMLogger._instance_dict['selfocc'] = logger
    logger.info(f'Config:\n{cfg.pretty_text}')

    # build model
    import model
    from dataset import get_dataloader
    from loss import OPENOCC_LOSS

    my_model = build_segmentor(cfg.model)
    my_model.init_weights()
    n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    logger.info(f'Number of params: {n_parameters}')

    logger.info(f'Params require grad: {[n for n, p in my_model.named_parameters() if p.requires_grad]}')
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
    if study is not None:
        run_environment = environment()

    train_dataset_loader, val_dataset_loader = get_dataloader(
        cfg.train_dataset_config,
        cfg.val_dataset_config,
        cfg.train_loader,
        cfg.val_loader,
        dist=distributed,
        iter_resume=args.iter_resume,
        seed=args.seed if study is not None else None,
        resumable_study=bool(checkpoint_interval))

    # get optimizer, loss, scheduler
    optimizer = build_optim_wrapper(my_model, cfg.optimizer)
    loss_func = OPENOCC_LOSS.build(cfg.loss).cuda()
    max_num_epochs = cfg.max_epochs
    iterations_per_epoch = len(train_dataset_loader)
    if study is not None and study.max_train_steps is not None:
        iterations_per_epoch = min(iterations_per_epoch, study.max_train_steps)
    if cfg.get('multisteplr', False):
        scheduler = MultiStepLRScheduler(
            optimizer,
            **cfg.multisteplr_config
        )
    else:
        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=iterations_per_epoch * max_num_epochs,
            lr_min=cfg.optimizer["optimizer"]["lr"] * cfg.get("min_lr_ratio", 0.1), #1e-6,
            warmup_t=cfg.get('warmup_iters', 500),
            warmup_lr_init=1e-6,
            t_in_epochs=False)
    amp = cfg.get('amp', False)
    if amp:
        scaler = torch.cuda.amp.GradScaler()
        os.environ['amp'] = 'true'
    else:
        os.environ['amp'] = 'false'
    
    # resume and load
    epoch = 0
    global_iter = 0
    last_iter = 0
    resume_sample_order = []
    iteration_records = []

    cfg.resume_from = ''
    latest = osp.join(args.work_dir, 'latest.pth')
    if osp.exists(latest):
        cfg.resume_from = latest
    elif checkpoint_interval and osp.lexists(latest) and not args.resume_from:
        raise FileNotFoundError(f'Broken study checkpoint link: {latest}')
    if args.resume_from:
        cfg.resume_from = args.resume_from
        if study is not None and not osp.isfile(cfg.resume_from):
            raise FileNotFoundError(cfg.resume_from)
    
    logger.info('resume from: ' + cfg.resume_from)
    logger.info('work dir: ' + args.work_dir)

    if cfg.resume_from and osp.exists(cfg.resume_from):
        map_location = 'cpu'
        ckpt = torch.load(cfg.resume_from, map_location=map_location)
        if study is not None:
            if ckpt.get('run_identity') != identity:
                raise ValueError('Checkpoint does not match this study configuration, code and assets')
            if ckpt.get('gpu') != run_environment['gpu']:
                raise ValueError('Study resume requires the same GPU model')
        print(raw_model.load_state_dict(ckpt['state_dict'], strict=study is not None))
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        epoch = ckpt['epoch']
        global_iter = ckpt['global_iter']
        last_iter = ckpt['last_iter'] if 'last_iter' in ckpt else 0
        if study is not None:
            if checkpoint_interval:
                resume_sample_order = ckpt.get('sample_order', [])
                if not (0 <= epoch <= max_num_epochs and 0 <= last_iter < iterations_per_epoch
                        and (epoch < max_num_epochs or last_iter == 0)
                        and global_iter == epoch * iterations_per_epoch + last_iter
                        and len(resume_sample_order) == last_iter):
                    raise ValueError('Study checkpoint has inconsistent epoch and iteration progress')
                iteration_records = ckpt.get('iteration_records', [])
            elif last_iter:
                raise ValueError('Mid-epoch study resume requires study.checkpoint_interval')
            restore_rng(ckpt['rng_state'])
        if hasattr(train_dataset_loader.sampler, 'set_last_iter'):
            train_dataset_loader.sampler.set_last_iter(last_iter)
        print(f'successfully resumed from epoch {epoch}')
        del ckpt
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
        
    if study is not None:
        job = run_environment['slurm_job_id'] or str(os.getpid())
        order_policy = ('epoch permutation from seed + epoch, NumPy augmentations from seed, epoch and frame index'
                        if checkpoint_interval else 'seed + epoch, PyTorch worker seeding')
        run_record = dict(identity=identity, environment=run_environment,
                          order_policy=order_policy)
        write_json(osp.join(args.work_dir, 'run.json'), run_record)
        write_json(osp.join(args.work_dir, f'job_{job}.json'), run_record)

    # training
    print_freq = cfg.print_freq
    first_run = True
    grad_accumulation = args.gradient_accumulation
    grad_norm = 0
    from misc.metric_util import surroundocc_metric
    miou_metric = surroundocc_metric()
    miou_metric.reset()
    profile_train = study is not None and study.measure_iterations
    iteration_seconds = sum(record['seconds'] for record in iteration_records)
    iteration_peaks = {field: max((row[field] for row in iteration_records), default=0)
                       for field in ('forward_peak_bytes', 'backward_peak_bytes',
                                     'optimizer_peak_bytes', 'reserved_peak_bytes')}
    start_iter = global_iter
    stop_requested = False

    def study_state(epoch_number):
        return dict(state_dict=raw_model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), epoch=epoch_number, global_iter=global_iter,
                    run_identity=identity, rng_state=rng_state(), gpu=run_environment['gpu'])

    while epoch < max_num_epochs:
        my_model.train()
        os.environ['eval'] = 'false'
        completed_steps = last_iter if first_run else 0
        if checkpoint_interval:
            train_dataset_loader.sampler.set_epoch(epoch, completed_steps)
        elif hasattr(train_dataset_loader.sampler, 'set_epoch'):
            train_dataset_loader.sampler.set_epoch(epoch)
        if study is not None:
            train_dataset_loader.generator.manual_seed(args.seed + epoch)
            val_dataset_loader.generator.manual_seed(args.seed + 1)
        loss_list = []
        sample_order = (resume_sample_order.copy() if first_run else []) if study is not None else None
        if study is None:
            time.sleep(10)
        data_time_s = time.time()
        time_s = time.time()
        for i_iter, data in enumerate(train_dataset_loader):
            if first_run:
                i_iter = i_iter + last_iter
            if study is not None and i_iter >= iterations_per_epoch:
                break
            if sample_order is not None:
                sample_order.extend(data['sample_idx'])
            if profile_train:
                profile_row = dict(sample_idx=data['sample_idx'][0],
                                   data_seconds=time.time() - data_time_s,
                                   **data['center_stats'][0])
                torch.cuda.reset_peak_memory_stats()

            for k in list(data.keys()):
                if isinstance(data[k], torch.Tensor):
                    data[k] = data[k].cuda()
            input_imgs = data.pop('img')            
            data_time_e = time.time()

            with torch.cuda.amp.autocast(amp):
                # forward + backward + optimize
                result_dict = my_model(imgs=input_imgs, metas=data, global_iter=global_iter)

                loss_input = {
                    'metas': data,
                    'global_iter': global_iter
                }
                for loss_input_key, loss_input_val in cfg.loss_input_convertion.items():
                    loss_input.update({
                        loss_input_key: result_dict[loss_input_val]})
                loss, loss_dict = loss_func(loss_input)
                loss = loss / grad_accumulation
            if profile_train:
                profile_row['forward_peak_bytes'] = torch.cuda.max_memory_allocated()
                profile_row['reserved_peak_bytes'] = torch.cuda.max_memory_reserved()
                torch.cuda.reset_peak_memory_stats()
            if not amp:
                loss.backward()
                if profile_train:
                    profile_row['backward_peak_bytes'] = torch.cuda.max_memory_allocated()
                    profile_row['reserved_peak_bytes'] = max(
                        profile_row['reserved_peak_bytes'], torch.cuda.max_memory_reserved())
                    torch.cuda.reset_peak_memory_stats()
                if (global_iter + 1) % grad_accumulation == 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(my_model.parameters(), cfg.grad_max_norm)
                    optimizer.step()
                    optimizer.zero_grad()
            else:
                scaler.scale(loss).backward()
                if (global_iter + 1) % grad_accumulation == 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(my_model.parameters(), cfg.grad_max_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

            loss_list.append(loss.detach().cpu().item())
            scheduler.step_update(global_iter)
            time_e = time.time()
            if profile_train:
                profile_row.update(seconds=time_e - time_s,
                                   optimizer_peak_bytes=torch.cuda.max_memory_allocated(),
                                   reserved_peak_bytes=max(profile_row['reserved_peak_bytes'],
                                                           torch.cuda.max_memory_reserved()))
                iteration_records.append(profile_row)
                iteration_seconds += profile_row['seconds']
                for field in iteration_peaks:
                    iteration_peaks[field] = max(iteration_peaks[field], profile_row[field])

            global_iter += 1
            completed_steps = i_iter + 1
            stop_requested = stop_after is not None and global_iter - start_iter >= stop_after
            if i_iter % print_freq == 0 and local_rank == 0:
                lr = max([p['lr'] for p in optimizer.param_groups])
                # lr = optimizer.param_groups[0]['lr']
                logger.info('[TRAIN] Epoch %d Iter %5d/%d: Loss: %.3f (%.3f), grad_norm: %.3f, lr: %.7f, time: %.3f (%.3f)'%(
                    epoch, i_iter, iterations_per_epoch if study is not None else len(train_dataset_loader),
                    loss.item(), np.mean(loss_list), grad_norm, lr,
                    time_e - time_s, data_time_e - data_time_s))
                detailed_loss = []
                for loss_name, loss_value in loss_dict.items():
                    detailed_loss.append(f'{loss_name}: {loss_value:.5f}')
                detailed_loss = ', '.join(detailed_loss)
                logger.info(detailed_loss)
                if profile_train and study.max_train_steps is None:
                    write_json(osp.join(args.work_dir, 'training_progress.json'),
                               dict(steps=global_iter, total_steps=max_num_epochs * iterations_per_epoch,
                                    iteration_seconds=iteration_seconds, **iteration_peaks))
                loss_list = []
            data_time_s = time.time()
            time_s = time.time()

            if args.iter_resume:
                if (i_iter + 1) % 50 == 0 and local_rank == 0:
                    dict_to_save = {
                        'state_dict': raw_model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'epoch': epoch,
                        'global_iter': global_iter,
                        'last_iter': i_iter + 1,
                    }
                    save_file_name = os.path.join(os.path.abspath(args.work_dir), 'iter.pth')
                    torch.save(dict_to_save, save_file_name)
                    dst_file = osp.join(args.work_dir, 'latest.pth')
                    symlink(save_file_name, dst_file)
                    logger.info(f'iter ckpt {i_iter + 1} saved!')
            if (checkpoint_interval and completed_steps < iterations_per_epoch
                    and (stop_requested or global_iter % checkpoint_interval == 0)):
                state = study_state(epoch)
                state.update(last_iter=completed_steps, sample_order=sample_order,
                             iteration_records=iteration_records)
                save_study_checkpoint(args.work_dir, 'iter.pth', state)
                del state
                logger.info(f'Saved study checkpoint at epoch {epoch}, step {completed_steps}')
                time_s = data_time_s = time.time()
            if stop_requested:
                break

        if stop_requested and completed_steps < iterations_per_epoch:
            break
        
        # save checkpoint
        if local_rank == 0 and study is not None:
            state = study_state(epoch + 1)
            if checkpoint_interval:
                state.update(iteration_records=iteration_records)
            save_study_checkpoint(args.work_dir, f'epoch_{epoch+1}.pth', state, sample_order)
            del state
        elif local_rank == 0:
            dict_to_save = {
                'state_dict': raw_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'epoch': epoch + 1,
                'global_iter': global_iter,
            }
            save_file_name = os.path.join(os.path.abspath(args.work_dir), f'epoch_{epoch+1}.pth')
            torch.save(dict_to_save, save_file_name)
            dst_file = osp.join(args.work_dir, 'latest.pth')
            symlink(save_file_name, dst_file)

        epoch += 1
        first_run = False
        if stop_requested:
            break
        
        # eval
        if epoch % cfg.get('eval_every_epochs', 1) != 0:
            continue
        my_model.eval()
        os.environ['eval'] = 'true'
        val_loss_list = []
        validation_start = time.perf_counter()

        recorder = nullcontext()
        if study is not None and study.collect_frame_stats:
            from misc.gaussian_metrics import FrameRecorder, summarize_records
            recorder = FrameRecorder(osp.join(args.work_dir, f'epoch_{epoch}_validation.jsonl'))
        with torch.no_grad(), recorder as frame_recorder:
            for i_iter_val, data in enumerate(val_dataset_loader):
                for k in list(data.keys()):
                    if isinstance(data[k], torch.Tensor):
                        data[k] = data[k].cuda()
                input_imgs = data.pop('img')
                
                with torch.cuda.amp.autocast(amp):
                    result_dict = my_model(imgs=input_imgs, metas=data,
                                           center_diagnostics=frame_recorder is not None)

                    loss_input = {
                        'metas': data,
                        'global_iter': global_iter
                    }
                    for loss_input_key, loss_input_val in cfg.loss_input_convertion.items():
                        loss_input.update({
                            loss_input_key: result_dict[loss_input_val]})
                    loss, loss_dict = loss_func(loss_input)
                
                if 'final_occ' in result_dict:
                    for idx, pred in enumerate(result_dict['final_occ']):
                        pred_occ = pred
                        gt_occ = result_dict['sampled_label'][idx]
                        occ_mask = result_dict['occ_mask'][idx].flatten()
                        miou_metric._after_step(pred_occ, gt_occ, occ_mask)
                    if frame_recorder is not None:
                        frame_recorder.update(result_dict, data)
                
                val_loss_list.append(loss.detach().cpu().numpy())
                if i_iter_val % print_freq == 0 and local_rank == 0:
                    logger.info('[EVAL] Epoch %d Iter %5d: Loss: %.3f (%.3f)'%(
                        epoch, i_iter_val, loss.item(), np.mean(val_loss_list)))
                    detailed_loss = []
                    for loss_name, loss_value in loss_dict.items():
                        detailed_loss.append(f'{loss_name}: {loss_value:.5f}')
                    detailed_loss = ', '.join(detailed_loss)
                    logger.info(detailed_loss)
                        
        miou, iou2 = miou_metric._after_epoch()
        logger.info(f'mIoU: {miou}, iou2: {iou2}')
        logger.info('Current val loss is %.3f' % (np.mean(val_loss_list)))
        if study is not None:
            validation = dict(native_miou_percent=float(miou), native_occupancy_percent=float(iou2),
                              seconds=time.perf_counter() - validation_start)
            if frame_recorder is not None:
                validation.update(summarize_records(frame_recorder.records))
            write_json(osp.join(args.work_dir, f'epoch_{epoch}_validation.json'), validation)
        miou_metric.reset()
    if profile_train and iteration_records:
        measured = iteration_records[20:120]
        summary = profile_summary(measured) if measured else None
        write_json(osp.join(args.work_dir, 'training_profile.json'),
                   dict(warmup_frames=20, summary=summary,
                        full_run_summary=dict(**profile_summary(iteration_records),
                                              iteration_seconds=iteration_seconds),
                        iterations=iteration_records))
        if study.max_train_steps is None:
            write_json(osp.join(args.work_dir, 'training_progress.json'),
                       dict(steps=global_iter, total_steps=max_num_epochs * iterations_per_epoch,
                            iteration_seconds=iteration_seconds, **iteration_peaks))
    
    if writer is not None:
        writer.close()
        

if __name__ == '__main__':
    # Training settings
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--py-config', default='config/tpv_lidarseg.py')
    parser.add_argument('--work-dir', type=str, default='./out/tpv_lidarseg')
    parser.add_argument('--resume-from', type=str, default='')
    parser.add_argument('--iter-resume', action='store_true', default=False)
    parser.add_argument('--stop-after-steps', type=int, help='Save and stop after this many new study steps')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gradient-accumulation', type=int, default=1)
    parser.add_argument('--dataset', type=str, default='nuscenes')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()
    
    ngpus = torch.cuda.device_count()
    args.gpus = ngpus
    print(args)

    if ngpus > 1:
        torch.multiprocessing.spawn(main, args=(args,), nprocs=args.gpus)
    else:
        main(0, args)
