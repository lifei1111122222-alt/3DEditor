import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.pointcloud_autoencoder import PointCloudAutoencoder, DetailPointCloudAutoencoder, reconstruction_loss, detail_reconstruction_loss, chamfer_values, coverage_values, nearest_indices, point_distance
from src.pointcloud_autoencoder import AdaptiveDetailPointCloudAutoencoder, LocalLatentResidual, CoverageTokenAllocator, LocalPatchDistribution, CooperativePatches
DETAIL_E7_SHA = '2c5f0a3b4b979c11387a7ec600c78efeabceabd489ae90985d1442d797c55514'
ADAPTIVE_SHA = 'e6cf4fe8a340ca99ef8f28107ef2e897bdb1cf8081913e45cd5e7347039f439f'
GEOMETRY_GATE = 'pointcloud_ae_detail_e007_gate_geometry.pt'
RESIDUAL_ADAPTER = 'pointcloud_ae_detail_e007_adaptive_residual.pt'
RESIDUAL_PROTOCOL = 'adaptive_patch_cross_attention_v1'
RESIDUAL_SHA = 'e8c2337ca2aee9c881290f9bdb54280afcea39e9869b13ba558729aa4da97f4c'
ALLOCATION_ADAPTER = 'pointcloud_ae_detail_e007_token_allocation.pt'
ALLOCATION_PROTOCOL = 'adaptive_missing_patch_allocation_v1'
ALLOCATION_SHA = '44e37946bbb6f9d3268ab7d5b5ab9045576b1c32e395dc7975aa14aae3ee710b'
DISTRIBUTION_ADAPTER = 'pointcloud_ae_detail_e007_local_distribution.pt'
DISTRIBUTION_PROTOCOL = 'multicandidate_local_distribution_v1'
DISTRIBUTION_SHA = '3f06878b462e939f2062545a5481ce52a7e0b4f33605ea10773ccad105e55387'
CONNECTED_ADAPTER = 'pointcloud_ae_detail_e007_connected.pt'
CONNECTED_PROTOCOL = 'coherent_neighborhood_rayleigh_v1'
CONNECTED_SHA = '0a8df4b430f8fb396b15b70722794668e4d142dadf1469fb1221c9b33e25cbc4'
COOPERATIVE_ADAPTER = 'pointcloud_ae_detail_e007_cooperative.pt'
COOPERATIVE_PROTOCOL = 'cooperative_connected_128_v1'
SEARCH_FIELDS = ('initial_assigned_tokens', 'alternatives_tested', 'alternatives_feasible',
                 'selected_candidate', 'coverage_gain', 'geometry_penalty', 'net_gain')
PROTOCOL = 'stage0_voxel_query_folding_256x96_v1'
DATA_PROTOCOL = 'stage0_surface_8192_detail2048_v1'
ARCHITECTURE = {'tokens': 256, 'latent_dim': 96, 'hidden_dim': 192, 'heads': 6, 'grid_size': 8, 'encoder_layers': 2, 'decoder_layers': 3}
BASE_PROTOCOL = PROTOCOL
BASE_ARCHITECTURE = dict(ARCHITECTURE)
MODEL_CLASS = PointCloudAutoencoder
LOSS_FUNCTION = reconstruction_loss
CHECKPOINT_STEM = 'pointcloud_ae'
PREVIEW_STEM = 'pointcloud_autoencoder'
def configure_architecture(args):
    global PROTOCOL, ARCHITECTURE, MODEL_CLASS, LOSS_FUNCTION, CHECKPOINT_STEM, PREVIEW_STEM
    PROTOCOL = BASE_PROTOCOL
    ARCHITECTURE = dict(BASE_ARCHITECTURE)
    MODEL_CLASS = PointCloudAutoencoder
    LOSS_FUNCTION = reconstruction_loss
    CHECKPOINT_STEM = 'pointcloud_ae'
    PREVIEW_STEM = 'pointcloud_autoencoder'
    if args.architecture == 'detail':
        PROTOCOL = 'stage0_multiscale_residual_detail_256x96'
        ARCHITECTURE['fine_grid_size'] = 16
        MODEL_CLASS = DetailPointCloudAutoencoder
        LOSS_FUNCTION = detail_reconstruction_loss
        CHECKPOINT_STEM = 'pointcloud_ae_detail'
        PREVIEW_STEM = 'pointcloud_autoencoder_detail'
class CloudDataset(Dataset):
    def __init__(self, folder, frame):
        self.folder = Path(folder)
        self.frame = frame.reset_index(drop=True).copy()
        self.rows = [(str(row.shard).replace('\\', '/'), int(row.row), str(row.source), str(row.model_id)) for row in self.frame.itertuples(index=False)]
        self.cache = OrderedDict()
        self.shard_indices = [indices.tolist() for indices in self.frame.groupby('shard', sort=True).indices.values()]
    def __len__(self):
        return len(self.rows)
    def get_shard(self, shard, source):
        if shard not in self.cache:
            path = self.folder / shard
            metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
            if metadata['protocol'] != DATA_PROTOCOL:
                raise RuntimeError(f'Data protocol mismatch: {path}')
            points = np.load(path / 'points.npy', mmap_mode='r', allow_pickle=False)
            detail = np.load(path / 'detail_points.npy', mmap_mode='r', allow_pickle=False) if source == 'partnet' else None
            if points.shape != (len(metadata['samples']), 8192, 3) or (detail is not None and detail.shape != (len(points), 2048, 3)):
                raise ValueError(f'Invalid shard dimensions: {path}')
            self.cache[shard] = (points, detail)
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(shard)
        return self.cache[shard]
    def __getitem__(self, index):
        shard, row, source, uid = self.rows[index]
        points, detail = self.get_shard(shard, source)
        return {'points': torch.from_numpy(np.array(points[row], dtype=np.float32, copy=True)), 'detail': torch.from_numpy(np.array(detail[row], dtype=np.float32, copy=True)) if detail is not None else torch.empty(0, 3), 'source': source, 'model_id': uid}
class ShardBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, seed=2026, epoch=0, shuffle=True, start=0):
        self.groups = dataset.shard_indices
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = epoch
        self.shuffle = shuffle
        self.start = start
        self.total = sum(math.ceil(len(group) / batch_size) for group in self.groups)
    def __len__(self):
        return max(0, self.total - self.start)
    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.groups)) if self.shuffle else range(len(self.groups))
        current = 0
        for group_id in order:
            group = np.asarray(self.groups[group_id], dtype=np.int64)
            if self.shuffle:
                group = rng.permutation(group)
            for offset in range(0, len(group), self.batch_size):
                if current >= self.start:
                    yield group[offset:offset + self.batch_size].tolist()
                current += 1
def make_loader(dataset, args, epoch=0, shuffle=True, start=0):
    sampler = ShardBatchSampler(dataset, args.batch_size, epoch=epoch, shuffle=shuffle, start=start)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=args.workers, pin_memory=args.device.startswith('cuda'), generator=torch.Generator().manual_seed(90210 + epoch))
def load_manifest(folder):
    manifest = folder / 'manifest.csv'
    frame = pd.read_csv(manifest, dtype={'model_id': str}, keep_default_na=False)
    required = {'model_id', 'source', 'split', 'shard', 'row'}
    if not required.issubset(frame.columns) or frame.duplicated(['source', 'model_id']).any() or not set(frame['source']).issubset({'partnet', 'cap3d'}) or not set(frame['split']).issubset({'train', 'val', 'test'}):
        raise ValueError('Invalid point cloud manifest')
    return frame, hashlib.sha256(manifest.read_bytes()).hexdigest()
def atomic_save(value, path):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)
def save_history(history, path):
    temporary = path.with_suffix('.tmp')
    pd.DataFrame(history).to_csv(temporary, index=False, encoding='utf-8-sig')
    temporary.replace(path)
def checkpoint_paths(root):
    folder = root / 'checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{CHECKPOINT_STEM}_best.pt', folder / f'{CHECKPOINT_STEM}_last.pt'
def choose_validation(frame, n):
    selected = []
    for source, group in frame[frame['split'] == 'val'].groupby('source', sort=True):
        selected.append(group.sample(n=min(n, len(group)), random_state=2026) if n else group)
    if not selected:
        raise ValueError('Missing validation data')
    return pd.concat(selected, ignore_index=True)
@torch.inference_mode()
def validate(model, dataset, args, amp):
    model.eval()
    statistics = {}
    for batch in tqdm(make_loader(dataset, args, shuffle=False), desc='Validation', mininterval=5):
        source = batch['source'][0]
        points = batch['points'].to(args.device, non_blocking=True)
        detail = batch['detail'].to(args.device, non_blocking=True)
        with torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp):
            predicted = model.decode(model.encode(points))
        ia, ib = nearest_indices(predicted, points, args.distance_chunk, both=True)
        d1 = point_distance(predicted, points, ia, squared=False)
        d2 = point_distance(points, predicted, ib, squared=False)
        cd2 = 0.5 * (d1.square().mean(dim=1) + d2.square().mean(dim=1))
        cd1 = 0.5 * (d1.mean(dim=1) + d2.mean(dim=1))
        p90 = 0.5 * (torch.quantile(d1, 0.9, dim=1) + torch.quantile(d2, 0.9, dim=1))
        precision = (d1 <= 0.01).float().mean(dim=1)
        recall = (d2 <= 0.01).float().mean(dim=1)
        fscore = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
        details = coverage_values(detail, predicted, args.distance_chunk, squared=False) if detail.shape[1] else None
        values = statistics.setdefault(source, {'count': 0, 'cd': 0.0, 'cd_squared': 0.0, 'detail': 0.0, 'p90': 0.0, 'fscore_01': 0.0})
        values['p90'] += p90.sum().item()
        values['fscore_01'] += fscore.sum().item()
        values['count'] += len(points)
        values['cd'] += cd1.sum().item()
        values['cd_squared'] += cd2.sum().item()
        if details is not None:
            values['detail'] += details.sum().item()
    result = {}
    for source, values in statistics.items():
        count = values['count']
        result[source] = {'samples': count, 'cd': values['cd'] / count, 'cd_squared': values['cd_squared'] / count, 'detail': values['detail'] / count if source == 'partnet' else None, 'p90': values['p90'] / count, 'fscore_01': values['fscore_01'] / count}
    score = float(np.mean([value['cd'] for value in result.values()]) + 0.25 * result.get('partnet', {}).get('detail', 0.0))
    return result, score
def train(args, folder, frame, fingerprint):
    torch.manual_seed(2026)
    device = torch.device(args.device)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    model = MODEL_CLASS(**ARCHITECTURE).to(device)
    train_data = CloudDataset(folder, frame[frame['split'] == 'train'])
    val_data = CloudDataset(folder, choose_validation(frame, args.val_per_source))
    if not len(train_data):
        raise ValueError('Empty training set')
    best_path, last_path = checkpoint_paths(args.data_root)
    logs = args.data_root / 'outputs/logs' / f'{CHECKPOINT_STEM}_history.csv'
    logs.parent.mkdir(parents=True, exist_ok=True)
    if args.architecture == 'detail':
        inherited = [param for name, param in model.named_parameters() if not name.startswith(('fine_', 'detail_'))]
        added = [param for name, param in model.named_parameters() if name.startswith(('fine_', 'detail_'))]
        optimizer = torch.optim.AdamW([{'params': inherited, 'lr': args.lr * (1.0 if args.from_scratch else 0.25)}, {'params': added, 'lr': args.lr}], lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(e, args.epochs) / args.epochs)))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    configuration = {'architecture': ARCHITECTURE, 'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr, 'loss_points': args.loss_points, 'val_per_source': args.val_per_source, 'consistency_every': args.consistency_every, 'consistency_weight': args.consistency_weight, 'amp': amp, 'protocol': PROTOCOL}
    if args.architecture == 'detail':
        configuration.update({'from_scratch': args.from_scratch, 'loss_protocol': 'full_cd_tail_density_detail', 'tail_fraction': 0.1, 'tail_weight': 0.2, 'detail_tail_weight': 0.125, 'density_weight': 0.002, 'density_alpha': 500.0, 'density_exponent': 0.5, 'inherited_lr_multiplier': 1.0 if args.from_scratch else 0.25})
    next_epoch, next_batch, best_score, best_epoch = 1, 0, float('inf'), 0
    init_info = None
    history, running = [], {}
    bad_epochs = 0
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved['configuration'] != configuration or saved['manifest_sha256'] != fingerprint:
            raise RuntimeError('Existing Stage 0 checkpoint has a different configuration or dataset; retain it and use the original options')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        next_epoch, next_batch = saved['next_epoch'], saved['next_batch']
        best_score, best_epoch = saved['best_score'], saved['best_epoch']
        history, running = saved['history'], saved['running']
        bad_epochs = saved.get('bad_epochs', 0)
        init_info = saved.get('initialization')
        torch.set_rng_state(saved['torch_rng_state'].cpu())
        if device.type == 'cuda' and saved['cuda_rng_state']:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng_state']])
    elif best_path.exists():
        raise RuntimeError('Best checkpoint exists without a last checkpoint; refusing to overwrite it')
    elif args.architecture == 'detail' and not args.from_scratch:
        source_path = args.data_root / 'checkpoints/pointcloud_ae_best.pt'
        source = torch.load(source_path, map_location='cpu', weights_only=True)
        if source['configuration']['protocol'] != BASE_PROTOCOL or source['configuration']['architecture'] != BASE_ARCHITECTURE or source['manifest_sha256'] != fingerprint:
            raise RuntimeError('Baseline checkpoint architecture or dataset mismatch')
        if args.expected_source_epoch is not None and int(source['epoch']) != args.expected_source_epoch:
            raise RuntimeError(f'Expected baseline epoch {args.expected_source_epoch}, got {source["epoch"]}')
        incompatible = model.load_state_dict(source['model_state_dict'], strict=False)
        expected_missing = {name for name in model.state_dict() if name.startswith(('fine_', 'detail_'))}
        if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
            raise RuntimeError('Unexpected missing or extra keys in warm-start checkpoint')
        init_info = {'source_epoch': int(source['epoch']), 'source_file': str(source_path), 'source_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest()}
        print('Warm start:', init_info, '| Added tensors:', len(expected_missing), flush=True)
        del source
    elif args.architecture == 'detail':
        init_info = {'source_epoch': None, 'source_file': None}
    def checkpoint(epoch, batch, current_running):
        return {'configuration': configuration, 'manifest_sha256': fingerprint, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'next_epoch': epoch, 'next_batch': batch, 'epoch': epoch - 1 if batch == 0 else epoch, 'best_epoch': best_epoch, 'best_score': best_score, 'bad_epochs': bad_epochs, 'history': history, 'running': current_running, 'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [], 'initialization': init_info}
    print('Protocol:', PROTOCOL, '| Device:', device, '| BF16:', amp, flush=True)
    print('Trainable parameters:', sum(p.numel() for p in model.parameters()), '| Latent:', (ARCHITECTURE['tokens'], ARCHITECTURE['latent_dim']), '| Output points:', ARCHITECTURE['tokens'] * 32, flush=True)
    print('Train:', train_data.frame.groupby('source').size().to_dict(), '| Validation subset:', val_data.frame.groupby('source').size().to_dict(), flush=True)
    print('Resume epoch:', next_epoch, '| Next batch:', next_batch, '| Stop after:', args.stop_after_epoch, flush=True)
    stop = min(args.epochs, args.stop_after_epoch or args.epochs)
    for epoch in range(next_epoch, stop + 1):
        if bad_epochs >= args.patience:
            print('Early stopping: patience reached', flush=True)
            break
        start = next_batch if epoch == next_epoch else 0
        stats = dict(running) if start else {'count': 0, 'loss': 0.0, 'cd': 0.0, 'cd_squared': 0.0, 'coarse': 0.0, 'detail': 0.0, 'detail_count': 0, 'consistency': 0.0, 'consistency_count': 0, 'seconds': 0.0}
        if args.architecture == 'detail':
            for key in ('tail', 'detail_tail', 'density'):
                stats.setdefault(key, 0.0)
        model.train()
        loader = make_loader(train_data, args, epoch=epoch, start=start)
        started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        progress = tqdm(loader, total=len(loader.batch_sampler), desc=f'Stage 0 epoch {epoch}/{args.epochs}', mininterval=5)
        for step, batch in enumerate(progress, start=start + 1):
            points = batch['points'].to(device, non_blocking=True)
            detail = batch['detail'].to(device, non_blocking=True)
            generator = torch.Generator(device=device).manual_seed(2026 + epoch * 1000000 + step)
            permutation = torch.randperm(points.shape[1], device=device, generator=generator)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                predicted, coarse, latent = model(points[:, permutation])
                second_latent = model.encode(points[:, permutation[:points.shape[1] // 2]]) if args.consistency_every > 0 and step % args.consistency_every == 0 else None
            loss, terms = LOSS_FUNCTION(predicted, coarse, points, detail, points=args.loss_points, chunk=args.distance_chunk, generator=generator)
            consistency = (second_latent.float() - latent.detach().float()).square().mean() / latent.detach().float().square().mean().clamp_min(0.1) if second_latent is not None else loss.new_zeros(())
            total = loss + args.consistency_weight * consistency
            if not torch.isfinite(total).item():
                raise RuntimeError(f'Non-finite loss at epoch {epoch}, batch {step}')
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            count = len(points)
            stats['count'] += count
            stats['loss'] += total.item() * count
            for key in ('cd', 'cd_squared', 'coarse'):
                stats[key] += terms[key].item() * count
            if detail.shape[1]:
                stats['detail'] += terms['detail'].item() * count
                stats['detail_count'] += count
            if args.architecture == 'detail':
                stats['tail'] += terms['tail'].item() * count
                stats['density'] += terms['density'].item() * count
                if detail.shape[1]:
                    stats['detail_tail'] += terms['detail_tail'].item() * count
            if second_latent is not None:
                stats['consistency'] += consistency.item() * count
                stats['consistency_count'] += count
            if step % 100 == 0:
                progress.set_postfix(loss=f"{stats['loss'] / stats['count']:.5f}", cd=f"{stats['cd'] / stats['count']:.5f}", detail=f"{stats['detail'] / max(stats['detail_count'], 1):.5f}")
            if step == 100:
                print('First 100 batches seconds:', round(time.perf_counter() - started, 2), '| Peak allocated GiB:', round(torch.cuda.max_memory_allocated(device) / 1024 ** 3, 2) if device.type == 'cuda' else 'CPU', flush=True)
            if step % args.save_every == 0:
                current = dict(stats, seconds=stats['seconds'] + time.perf_counter() - started)
                atomic_save(checkpoint(epoch, step, current), last_path)
        stats['seconds'] += time.perf_counter() - started
        val_metrics, score = validate(model, val_data, args, amp)
        if not math.isfinite(score):
            raise RuntimeError('Non-finite validation score')
        entry = {'epoch': epoch, 'train_loss': stats['loss'] / stats['count'], 'train_cd': stats['cd'] / stats['count'], 'train_cd_squared': stats['cd_squared'] / stats['count'], 'train_coarse': stats['coarse'] / stats['count'], 'train_detail': stats['detail'] / max(stats['detail_count'], 1), 'train_consistency': stats['consistency'] / max(stats['consistency_count'], 1), 'selection_score': score, 'train_seconds': stats['seconds'], 'lr': optimizer.param_groups[0]['lr']}
        if args.architecture == 'detail':
            entry.update({'train_tail': stats['tail'] / stats['count'], 'train_density': stats['density'] / stats['count'], 'train_detail_tail': stats['detail_tail'] / max(stats['detail_count'], 1), 'lr_new': optimizer.param_groups[1]['lr']})
        for source, metrics in val_metrics.items():
            entry.update({f'val_{source}_{key}': value for key, value in metrics.items()})
        history.append(entry)
        improved = score < best_score
        best_score, best_epoch = (score, epoch) if improved else (best_score, best_epoch)
        bad_epochs = 0 if improved else bad_epochs + 1
        scheduler.step()
        state = checkpoint(epoch + 1, 0, {})
        atomic_save(state, last_path)
        if improved:
            atomic_save({'configuration': configuration, 'manifest_sha256': fingerprint, 'model_state_dict': model.state_dict(), 'epoch': epoch, 'selection_score': score, 'initialization': init_info}, best_path)
        save_history(history, logs)
        print('VALIDATION BY SOURCE:', val_metrics, flush=True)
        print('EPOCH SUMMARY:', entry, flush=True)
        print('Best epoch:', best_epoch, '| Best score:', best_score, '| Bad epochs:', bad_epochs, flush=True)
        next_batch, running = 0, {}
    print('Stage 0 checkpoint:', last_path, flush=True)
@torch.inference_mode()
def preview(args, folder, frame, fingerprint):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    best, last = checkpoint_paths(args.data_root)
    saved = torch.load(best if args.checkpoint == 'best' else last, map_location='cpu', weights_only=True)
    if saved['configuration']['protocol'] != PROTOCOL or saved['manifest_sha256'] != fingerprint:
        raise RuntimeError('Checkpoint incompatible with dataset or code')
    if args.checkpoint == 'last' and saved.get('next_batch', 0):
        raise RuntimeError('Last checkpoint is mid-epoch; use best or complete the epoch first')
    model = MODEL_CLASS(**saved['configuration']['architecture']).to(args.device)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.eval()
    val = frame[frame['split'] == 'val']
    pn = val[val['source'] == 'partnet']
    known = ['15845', '1145', '11140', '45427', '770', '31840']
    ordered = pn[pn['model_id'].isin(known)].assign(order=lambda df: df['model_id'].map({uid: i for i, uid in enumerate(known)})).sort_values('order')
    remaining = pn[~pn['model_id'].isin(ordered['model_id'])]
    if len(remaining):
        ordered = pd.concat([ordered, remaining.sample(frac=1, random_state=2026)], ignore_index=True)
    cap = val[val['source'] == 'cap3d']
    chosen = pd.concat([ordered.head(args.preview_partnet), cap.sample(n=min(args.preview_cap3d, len(cap)), random_state=2027)], ignore_index=True)
    dataset = CloudDataset(folder, chosen)
    output = args.output or args.data_root / 'outputs' / f'{PREVIEW_STEM}_preview' / f"epoch_{saved['epoch']:03d}"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(len(dataset)):
        item = dataset[i]
        points = item['points'].unsqueeze(0).to(args.device)
        detail = item['detail'].unsqueeze(0).to(args.device)
        latent = model.encode(points)
        prediction = model.decode(latent)
        cd2, cd1 = chamfer_values(prediction, points, args.distance_chunk)
        detail_error = coverage_values(detail, prediction, args.distance_chunk, squared=False).item() if detail.shape[1] else None
        original = points[0].cpu().numpy()
        reconstructed = prediction[0].float().cpu().numpy()
        limit = max(1e-5, float(np.abs(np.concatenate([original, reconstructed])).max()) * 1.08)
        fig = plt.figure(figsize=(12, 7), dpi=120)
        for j, cloud in enumerate([original, reconstructed]):
            ax = fig.add_subplot(2, 3, j * 3 + 1, projection='3d')
            ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], s=0.8, c=cloud[:, 1], cmap='viridis', vmin=-limit, vmax=limit, depthshade=False)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
            ax.set_box_aspect((1, 1, 1), zoom=1.5)
            ax.set_proj_type('ortho')
            ax.view_init(elev=20, azim=35)
            ax.set_title('Original' if j == 0 else 'Reconstruction')
            ax.set_axis_off()
            for k, axis in enumerate([1, 2]):
                ax = fig.add_subplot(2, 3, j * 3 + k + 2)
                ax.scatter(cloud[:, 0], cloud[:, axis], s=0.8, c=cloud[:, 1], cmap='viridis', vmin=-limit, vmax=limit)
                ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel='X', ylabel='XYZ'[axis], title='X' + 'XYZ'[axis])
                ax.set_aspect('equal')
        fig.suptitle(f"{item['source']} | {item['model_id']} | CD={cd1.item():.6f} | epoch={saved['epoch']}")
        fig.tight_layout()
        filename = f"{item['source']}_{item['model_id']}"
        fig.savefig(output / f'{filename}.png', bbox_inches='tight')
        plt.close(fig)
        records.append({'source': item['source'], 'model_id': item['model_id'], 'cd': cd1.item(), 'cd_squared': cd2.item(), 'detail': detail_error})
        print(records[-1], flush=True)
    save_history(records, output / 'preview_summary.csv')
    print('Preview checkpoint epoch:', saved['epoch'], '| Output:', output, flush=True)
@torch.inference_mode()
def edit_preview(args, folder, frame, fingerprint):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    best, last = checkpoint_paths(args.data_root)
    saved = torch.load(best if args.checkpoint == 'best' else last, map_location='cpu', weights_only=True)
    if saved['configuration']['protocol'] != PROTOCOL or saved['manifest_sha256'] != fingerprint or saved.get('next_batch', 0):
        raise RuntimeError('Incompatible or mid-epoch checkpoint')
    model = MODEL_CLASS(**saved['configuration']['architecture']).to(args.device).eval()
    model.load_state_dict(saved['model_state_dict'], strict=True)
    pn = frame[(frame['source'] == 'partnet') & (frame['split'] == 'val')].set_index('model_id')
    edits = pd.read_csv(args.data_root / 'outputs/partnet_four_operations/training_manifest.csv', dtype={'model_id': str}, keep_default_na=False)
    variants = ['enlarge', 'shrink', 'rotate_positive', 'rotate_negative', 'translate_positive', 'translate_negative', 'remove']
    edits = edits[(edits['split'] == 'val') & edits['model_id'].isin(pn.index)].copy()
    edits['base_pair_id'] = [p[:-(len(v) + 1)] for p, v in zip(edits['pair_id'], edits['variant'])]
    edits = edits[edits.groupby('base_pair_id')['variant'].transform('nunique') == len(variants)]
    bases = edits[edits['variant'] == 'remove'].sample(frac=1, random_state=2026).drop_duplicates('model_id').head(args.edit_models)
    if bases.empty:
        raise ValueError('No complete validation edit groups')
    groups = edits.groupby('base_pair_id', sort=False)
    output = args.output or args.data_root / 'outputs' / f'{PREVIEW_STEM}_edit_preview' / f"epoch_{saved['epoch']:03d}"
    output.mkdir(parents=True, exist_ok=True)
    def reconstruct(points):
        tensor = torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)).unsqueeze(0).to(args.device)
        return model.decode(model.encode(tensor))[0].float().cpu().numpy()
    def transform(points, mask, row, pivot):
        result = points.copy()
        if row.operation == 'remove':
            return result[~mask]
        if row.operation == 'scale':
            result[mask] = pivot + float(row.amount) * (result[mask] - pivot)
        elif row.operation == 'rotate':
            rotvec = np.eye(3)[int(row.axis)] * np.deg2rad(float(row.amount))
            result[mask] = pivot + Rotation.from_rotvec(rotvec).apply(result[mask] - pivot)
        elif row.operation == 'translate':
            result[mask, int(row.axis)] += float(row.amount)
        else:
            raise ValueError(row.operation)
        return result
    def cd(cloud, reference, tree=None):
        tree = cKDTree(cloud) if tree is None else tree
        return float(0.5 * (tree.query(reference)[0].mean() + cKDTree(reference).query(cloud)[0].mean()))
    def draw(ax, cloud, title, limit):
        ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], s=0.7, c=cloud[:, 1], cmap='viridis', vmin=-limit, vmax=limit, depthshade=False)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
        ax.set_box_aspect((1, 1, 1), zoom=1.65)
        ax.set_proj_type('ortho')
        ax.view_init(elev=20, azim=35)
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    records = []
    skipped = []
    plotted = 0
    for base in tqdm(bases.itertuples(index=False), total=len(bases), desc='Edited shape reconstruction'):
        loc = pn.loc[str(base.model_id)]
        path = folder / str(loc['shard']).replace('\\', '/')
        index = int(loc['row'])
        meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))['samples'][index]
        if str(meta['model_id']) != str(base.model_id):
            raise RuntimeError('Shard row/model mismatch')
        points = np.array(np.load(path / 'points.npy', mmap_mode='r', allow_pickle=False)[index], dtype=np.float32)
        labels = np.array(np.load(path / 'labels.npy', mmap_mode='r', allow_pickle=False)[index])
        detail = np.array(np.load(path / 'detail_points.npy', mmap_mode='r', allow_pickle=False)[index], dtype=np.float32)
        detail_labels = np.array(np.load(path / 'detail_labels.npy', mmap_mode='r', allow_pickle=False)[index])
        target_ids = set(map(str, json.loads(base.target_obj_ids)))
        part_ids = list(map(str, meta['part_ids']))
        selected = [i for i, part_id in enumerate(part_ids) if part_id in target_ids]
        mask = np.isin(labels, selected)
        detail_mask = np.isin(detail_labels, selected)
        if not target_ids or not target_ids.issubset(set(part_ids)) or not mask.any() or mask.all():
            skipped.append({'model_id': str(base.model_id), 'base_pair_id': base.base_pair_id, 'reason': 'target_or_context_missing_from_input'})
            continue
        bounds = np.asarray(meta['part_bounds'], dtype=np.float32)[selected]
        pivot = (bounds[:, 0].min(axis=0) + bounds[:, 1].max(axis=0)) / 2
        old_target = np.concatenate([points[mask], detail[detail_mask]], axis=0)
        other = np.concatenate([points[~mask], detail[~detail_mask]], axis=0)
        exclusive = old_target[cKDTree(other).query(old_target)[0] > 0.02]
        original_prediction = reconstruct(points)
        original_tree = cKDTree(original_prediction)
        group = groups.get_group(base.base_pair_id).set_index('variant')
        if not group.index.is_unique or set(group.index) != set(variants):
            raise RuntimeError('Invalid edit group')
        show = plotted < args.edit_previews
        if show:
            fig, axes = plt.subplots(len(variants), 4, figsize=(14, 20), subplot_kw={'projection': '3d'}, dpi=110)
        for i, variant in enumerate(variants):
            row = group.loc[variant]
            edited = transform(points, mask, row, pivot)
            prediction = reconstruct(edited)
            tree = cKDTree(prediction)
            removal = row.operation == 'remove'
            target_eval = exclusive if removal else transform(old_target, np.ones(len(old_target), dtype=bool), row, pivot)
            before = original_tree.query(target_eval)[0] if len(target_eval) else np.empty(0)
            after = tree.query(target_eval)[0] if len(target_eval) else np.empty(0)
            record = {'model_id': str(base.model_id), 'category': base.category, 'target_part': base.target_part, 'pair_id': row.pair_id, 'operation': row.operation, 'variant': variant, 'original_cd': cd(original_prediction, points, original_tree), 'unedited_cd': cd(original_prediction, edited, original_tree), 'edited_ae_cd': cd(prediction, edited, tree), 'other_before': float(original_tree.query(other)[0].mean()), 'other_after': float(tree.query(other)[0].mean()), 'target_before': float(before.mean()) if len(before) and not removal else np.nan, 'target_after': float(after.mean()) if len(after) and not removal else np.nan, 'residual_before': float((before < 0.01).mean()) if len(before) and removal else np.nan, 'residual_after': float((after < 0.01).mean()) if len(after) and removal else np.nan, 'target_input_fraction': float(mask.mean())}
            records.append(record)
            if show:
                limit = float(max(np.abs(cloud).max() for cloud in (points, edited, original_prediction, prediction))) * 1.08
                for ax, cloud, title in zip(axes[i], [points, original_prediction, edited, prediction], ['Original GT', 'Original AE', variant + ' GT', f"Edited AE | CD={record['edited_ae_cd']:.4f}"]):
                    draw(ax, cloud, title, limit)
        if show:
            fig.suptitle(f'{base.category} | {base.target_part} | {base.model_id} | Epoch {saved["epoch"]}')
            fig.subplots_adjust(wspace=0.02, hspace=0.07)
            fig.savefig(output / f'{base.model_id}_{plotted:02d}.png', bbox_inches='tight')
            plt.close(fig)
            plotted += 1
    if not records:
        raise RuntimeError('No usable validation edit samples')
    results = pd.DataFrame(records)
    save_history(records, output / 'edit_summary.csv')
    save_history(skipped, output / 'skipped_models.csv')
    columns = ['unedited_cd', 'edited_ae_cd', 'other_before', 'other_after', 'target_before', 'target_after', 'residual_before', 'residual_after']
    print('========== EDITED SHAPE RECONSTRUCTION SUMMARY ==========', flush=True)
    print('Checkpoint epoch:', saved['epoch'], '| Evaluated models:', results['model_id'].nunique(), '| Skipped models:', len(skipped), '| Edit pairs:', len(results), flush=True)
    print(results.groupby('operation')[columns].mean().to_string(), flush=True)
    print('Edit CD improved over unedited AE:', int((results['edited_ae_cd'] < results['unedited_cd']).sum()), '/', len(results), flush=True)
    print('Output:', output, flush=True)
def translation_groups(root, folder, frame, validation_count, pair_ids=None):
    """Use the remaining validation shapes with at least one target at or below 1% of input points."""
    outputs = root / 'outputs'
    pn = frame[(frame.source == 'partnet') & (frame.split == 'val')]
    excluded = set(choose_validation(pn, validation_count).model_id)
    for epoch in ('epoch_003', 'epoch_007'):
        for suffix, filename in [('preview', 'preview_summary.csv'), ('edit_preview', 'edit_summary.csv')]:
            preview_path = outputs / f'pointcloud_autoencoder_detail_{suffix}' / epoch / filename
            excluded.update(pd.read_csv(preview_path, dtype=str, usecols=['model_id']).model_id)
    pn = pn[~pn.model_id.isin(excluded)]
    columns = ['pair_id', 'model_id', 'category', 'target_part', 'target_obj_ids', 'split', 'operation', 'axis', 'amount', 'variant']
    manifest = outputs / 'partnet_four_operations/training_manifest.csv'
    edits = pd.read_csv(manifest, usecols=columns, dtype={'model_id': str}, keep_default_na=False)
    edits = edits[(edits.split == 'val') & (edits.operation == 'translate') & edits.model_id.isin(pn.model_id)]
    if pair_ids is not None:
        edits = edits[edits.pair_id.isin(pair_ids)]
        if set(edits.pair_id) != set(pair_ids):
            raise ValueError('Missing validation translations from the fixed cohort')
        pn = pn[pn.model_id.isin(edits.model_id)]
    if edits.empty or edits.pair_id.duplicated().any():
        raise ValueError('Empty or duplicate validation translations')
    print('Candidate models:', len(pn), '| Translation pairs:', len(edits), flush=True)
    groups = edits.groupby('model_id', sort=False)
    for shard, rows in pn.groupby('shard', sort=True):
        path = folder / shard
        meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        if meta['protocol'] != DATA_PROTOCOL:
            raise ValueError(f'Invalid point cloud protocol: {path}')
        arrays = {key: np.load(path / f'{key}.npy', mmap_mode='r', allow_pickle=False)
                  for key in ['points', 'detail_points', 'labels', 'detail_labels']}
        for loc in rows.itertuples(index=False):
            if loc.model_id not in groups.groups:
                continue
            index = int(loc.row)
            item = meta['samples'][index]
            if str(item['model_id']) != loc.model_id or item['split'] != 'val':
                raise ValueError(f'Invalid validation shard row: {loc.model_id}')
            part_ids = {str(uid): i for i, uid in enumerate(item['part_ids'])}
            labels = np.concatenate([arrays['labels'][index], arrays['detail_labels'][index]])
            n = len(arrays['points'][index])
            targets = []
            for row in groups.get_group(loc.model_id).itertuples(index=False):
                ids = [part_ids[str(uid)] for uid in json.loads(row.target_obj_ids)]
                if not ids or int(row.axis) not in (0, 1, 2):
                    raise ValueError(f'Invalid translation: {row.pair_id}')
                mask = np.isin(labels, ids)
                targets.append((row, mask))
            if min(mask[:n].mean() for _, mask in targets) <= 0.01:
                reference = np.concatenate([arrays['points'][index], arrays['detail_points'][index]])
                yield reference, n, targets


def translation_metrics(reference, n, mask, offset, original_tree, original_dist, prediction, novel, vacated):
    """Reference combines input samples and held-out detail probes. Only input samples enter the AE and CD."""
    from scipy.spatial import cKDTree
    edited = reference.copy()
    edited[mask] += offset
    metrics = translation_after_metrics(edited, n, mask, prediction, novel, reference[mask][vacated], cKDTree(edited[:n]))
    metrics['target_before'] = original_tree.query(edited[mask])[0].mean()
    metrics['other_before'] = original_dist[~mask].mean()
    metrics['other_p90_before'] = np.quantile(original_dist[~mask], 0.9)
    metrics['residual_before'] = (original_dist[mask][vacated] < 0.01).mean() if vacated.any() else np.nan
    return metrics


def translation_after_metrics(edited, n, mask, prediction, novel, vacated_points, reference_tree):
    """Always score against the original fixed GT, even if the AE input was resampled."""
    from scipy.spatial import cKDTree
    tree = cKDTree(prediction)
    distances = tree.query(edited)[0]
    reverse = reference_tree.query(prediction)[0]
    target = distances[mask]
    other = distances[~mask]
    detail = distances[n:][mask[n:]]
    return {
        'edited_ae_cd': 0.5 * (distances[:n].mean() + reverse.mean()),
        'target_after': target.mean(),
        'target_p90': np.quantile(target, 0.9),
        'other_after': other.mean(),
        'other_p90_after': np.quantile(other, 0.9),
        'detail_coverage_01': (detail < 0.01).mean() if len(detail) else np.nan,
        'novel_error': target[novel].mean() if novel.any() else np.nan,
        'novel_coverage_01': (target[novel] < 0.01).mean() if novel.any() else np.nan,
        'novel_miss_02': int(target[novel].min() >= 0.02) if novel.any() else np.nan,
        'residual_after': (tree.query(vacated_points)[0] < 0.01).mean() if len(vacated_points) else np.nan,
    }


def summarize_translations(results):
    """Keep edit-weighted means and resample whole models so both directions stay paired."""
    print(results.groupby(['ae', 'status']).size().to_string(), flush=True)
    ok = results[results.status.eq('ok')].copy()
    paired = ok[ok.groupby('pair_id').ae.transform('nunique').eq(2)].copy()
    if paired.empty:
        raise ValueError('No successful paired translations')
    paired['size'] = pd.cut(paired.target_input_fraction, [0, 0.001, 0.005, 0.01, 0.05, 1.0])
    paired['other_change'] = paired.other_after - paired.other_before
    columns = ['edited_ae_cd', 'target_after', 'detail_coverage_01', 'novel_miss_02', 'other_after', 'other_p90_after', 'other_change', 'residual_after']
    groups = paired.groupby(['size', 'ae'], observed=True)
    summary = groups.agg(models=('model_id', 'nunique'), edits=('pair_id', 'size'), novel_edits=('novel_miss_02', 'count'))
    print(summary.join(groups[columns].mean()).to_string(), flush=True)
    small = paired[paired.target_input_fraction <= 0.01]
    if small.empty:
        return
    wide = small.pivot(index=['model_id', 'pair_id'], columns='ae', values=columns)
    base = wide.xs('baseline', axis=1, level='ae')
    detail = wide.xs('detail', axis=1, level='ae')
    print('Target <= 1% | Models:', small.model_id.nunique(), '| Detail minus baseline, paired model bootstrap 95% CI', flush=True)
    print(paired_model_intervals(base, detail).to_string(index=False), flush=True)


def paired_model_intervals(base, detail):
    """Use one row per edit and draw all edits of each sampled shape together."""
    delta = detail - base
    by_model = delta.groupby(level='model_id')
    sums = by_model.sum()
    counts = by_model.count()
    draws = np.random.default_rng(2026).integers(len(sums), size=(5000, len(sums)))
    rows = []
    for key in delta.columns:
        if not counts[key].sum():
            continue
        total = sums[key].to_numpy()[draws].sum(axis=1)
        weight = counts[key].to_numpy()[draws].sum(axis=1)
        low, high = np.quantile(total[weight > 0] / weight[weight > 0], [0.025, 0.975])
        valid = delta[key].dropna().index
        rows.append(dict(metric=key, edits=len(valid), baseline=base.loc[valid, key].mean(), detail=detail.loc[valid, key].mean(),
                         difference=delta[key].mean(), ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


@torch.inference_mode()
def translation_eval(args, folder, frame, fingerprint):
    """Paired FP32 reconstruction of GT translations, with larger targets on the same shapes as controls."""
    from scipy.spatial import cKDTree
    models = {}
    epochs = {}
    counts = set()
    for name, cls, protocol, stem in [
        ('baseline', PointCloudAutoencoder, BASE_PROTOCOL, 'pointcloud_ae'),
        ('detail', DetailPointCloudAutoencoder, 'stage0_multiscale_residual_detail_256x96', 'pointcloud_ae_detail'),
    ]:
        path = args.data_root / 'checkpoints' / f'{stem}_best.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        config = saved['configuration']
        if config['protocol'] != protocol or saved['manifest_sha256'] != fingerprint:
            raise ValueError(f'Incompatible checkpoint: {path}')
        counts.add(config['val_per_source'])
        model = cls(**config['architecture'])
        model.load_state_dict(saved['model_state_dict'], strict=True)
        models[name] = model.to(args.device).eval()
        epochs[name] = int(saved['epoch'])
    if len(counts) != 1:
        raise ValueError('The two validation subsets differ')
    output_dir = args.output or args.data_root / 'outputs'
    output = output_dir / f"pointcloud_ae_translation_val_b{epochs['baseline']:03d}_d{epochs['detail']:03d}.csv"
    if output.exists():
        print('Reading existing results without decoding:', output, flush=True)
        summarize_translations(pd.read_csv(output, dtype={'model_id': str}))
        return
    groups = translation_groups(args.data_root, folder, frame, counts.pop())
    results = evaluate_translation_models(args, groups, models, epochs)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_history(results, output)
    summarize_translations(results)
    print('Output:', output, flush=True)


def distribution_geometry(target, parent, prediction, slots):
    """Compare identical token IDs chosen by parent overlap only, never by the new output."""
    from scipy.spatial import cKDTree
    if not len(target) or not len(slots):
        return {'patch_count': 0}
    parent_patches = parent.reshape(256, 32, 3)[slots]
    matches = (cKDTree(target).query(parent_patches)[0] < 0.02).any(axis=1)
    fixed = slots[matches]
    if not len(fixed):
        return {'patch_count': 0}

    def moments(xyz):
        centered = xyz.astype(np.float64) - xyz.mean(axis=0, dtype=np.float64)
        cov = centered.T @ centered / len(xyz)
        values, vectors = np.linalg.eigh(cov)
        return centered, np.sqrt(np.trace(cov)), values, vectors

    gt, radius, eigenvalues, axes = moments(target)
    axis = 2 if eigenvalues[2] - eigenvalues[1] >= eigenvalues[1] - eigenvalues[0] else 0
    gap = abs(eigenvalues[axis] - eigenvalues[1])
    identifiable = len(gt) >= 6 and radius > 1e-6 and gap >= 0.2 * eigenvalues[-1]
    result = dict(patch_count=len(fixed), patch_gt_radius=radius,
                  patch_axis=('major' if axis == 2 else 'normal') if identifiable else 'undefined')
    for prefix, xyz in [("parent_", parent), ("", prediction)]:
        patch = xyz.reshape(256, 32, 3)[fixed].reshape(-1, 3)
        centered, scale, values, vectors = moments(patch)
        gt_to_pred = cKDTree(centered).query(gt)[0]
        pred_to_gt = cKDTree(gt).query(centered)[0]
        result[prefix + 'patch_centered_cd'] = 0.5 * (gt_to_pred.mean() + pred_to_gt.mean())
        result[prefix + 'patch_radius_error'] = abs(scale - radius)
        result[prefix + 'patch_center_error'] = np.linalg.norm(patch.mean(axis=0) - target.mean(axis=0))
        if radius > 1e-6 and scale > 1e-6:
            normalized = centered / scale
            normalized_gt = gt / radius
            result[prefix + 'patch_unit_cd'] = 0.5 * (cKDTree(normalized).query(normalized_gt)[0].mean()
                                                      + cKDTree(normalized_gt).query(normalized)[0].mean())
        if identifiable:
            cosine = np.clip(abs(vectors[:, axis] @ axes[:, axis]), 0.0, 1.0)
            result[prefix + 'patch_angle_deg'] = np.degrees(np.arccos(cosine))
            result[prefix + 'patch_axis_gap'] = abs(values[axis] - values[1]) / max(values[-1], 1e-10)
    return result


@torch.inference_mode()
def evaluate_translation_models(args, groups, models, epochs):
    from scipy.spatial import cKDTree
    print('Best epochs:', epochs, '| FP32 | Device:', args.device, flush=True)
    records = []
    for index, (reference, n, targets) in enumerate(groups, start=1):
        source = cKDTree(reference)
        clouds = [reference[:n]]
        tasks = []
        for row, mask in targets:
            count = int(mask[:n].sum())
            info = {'pair_id': row.pair_id, 'model_id': row.model_id, 'category': row.category,
                    'target_part': row.target_part, 'variant': row.variant, 'axis': row.axis, 'amount': row.amount,
                    'target_input_points': count, 'target_input_fraction': count / n, 'target_detail_points': int(mask[n:].sum())}
            if count == 0 or count == n:
                for name in models:
                    records.append(dict(info, ae=name, epoch=epochs[name], status='missing_target' if count == 0 else 'missing_context'))
                continue
            offset = np.eye(3, dtype=np.float32)[int(row.axis)] * float(row.amount)
            edited = reference.copy()
            edited[mask] += offset
            novel = source.query(edited[mask])[0] > 0.02
            vacated = cKDTree(edited).query(reference[mask])[0] > 0.02
            info.update(novel_points=int(novel.sum()), vacated_points=int(vacated.sum()))
            clouds.append(edited[:n])
            tasks.append((info, mask, offset, novel, vacated))
        if not tasks:
            continue
        inputs = torch.from_numpy(np.stack(clouds)).to(args.device)
        for name, model in models.items():
            predictions = []
            allocation = []
            paired_clouds = []
            paired_slots = []
            for batch in inputs.split(args.batch_size):
                if name in ('distribution', 'connected'):
                    latent, routing, control, slots, active = model.encode(batch, return_pair=True)
                    paired_clouds.append(control.cpu())
                    paired_slots.extend([ids[mask] for ids, mask in zip(slots.cpu().numpy(), active.cpu().numpy())])
                    allocation.extend(routing.cpu().tolist())
                elif getattr(model, 'token_allocator', None) is not None:
                    latent, routing = model.encode(batch, return_allocation=True)
                    allocation.extend(routing.cpu().tolist())
                else:
                    latent = model.encode(batch)
                predictions.append(model.decode(latent).float().cpu())
            predictions = torch.cat(predictions).numpy()
            valid = np.isfinite(predictions).all(axis=(1, 2))
            if paired_clouds:
                parent = torch.cat(paired_clouds).numpy()
                valid &= np.isfinite(parent).all(axis=(1, 2))
                if valid[0]:
                    parent_tree = cKDTree(parent[0])
                    parent_dist = parent_tree.query(reference)[0]
            if valid[0]:
                original_tree = cKDTree(predictions[0])
                original_dist = original_tree.query(reference)[0]
            for j, (info, mask, offset, novel, vacated) in enumerate(tasks, start=1):
                record = dict(info, ae=name, epoch=epochs[name], status='ok')
                if allocation:
                    requested, assigned, error, shift = allocation[j][:4]
                    record.update(requested_tokens=int(requested), assigned_tokens=int(assigned),
                                  source_assigned_tokens=int(allocation[0][1]),
                                  proposal_error=error if requested else np.nan,
                                  proposal_other_shift=shift if requested else np.nan)
                    if len(allocation[j]) >= 8:
                        risk, locked, available, holes = allocation[j][4:8]
                        record.update(prior_at_risk_points=int(risk), protected_tokens=int(locked) if requested else np.nan,
                                      safe_slots=int(available), proposal_new_holes=int(holes))
                    if len(allocation[j]) >= 15:
                        record.update(zip(SEARCH_FIELDS, allocation[j][8:15]))
                    if len(allocation[j]) == 19:
                        record.update(zip(['eligible_patches', 'refined_patches', 'fit_gain', 'refine_other_shift'], allocation[j][15:]))
                if not valid[0] or not valid[j]:
                    record['status'] = 'nonfinite_original' if not valid[0] else 'nonfinite_edited'
                else:
                    metrics = translation_metrics(reference, n, mask, offset, original_tree, original_dist, predictions[j], novel, vacated)
                    record.update(metrics)
                    if paired_clouds:
                        same = np.array_equal(parent[j], predictions[j]) and np.array_equal(parent[0], predictions[0])
                        control = metrics if same else translation_metrics(reference, n, mask, offset, parent_tree, parent_dist, parent[j], novel, vacated)
                        record.update({'parent_' + k: v for k, v in control.items()})
                        region = (reference[mask] + offset)[novel]
                        record.update(distribution_geometry(region, parent[j], predictions[j], paired_slots[j]))
                        if getattr(args, 'observe_pair', None) is not None:
                            args.observe_pair(record, reference, mask, parent[j], predictions[j], paired_slots[j])
                records.append(record)
        if index % 50 == 0 or (index == 1 and ('distribution' in models or 'connected' in models)):
            print('Models processed:', index, '| Rows:', len(records), flush=True)
            if 'distribution' in models or 'connected' in models:
                progress = pd.DataFrame(records)
                valid_rows = progress[progress.status.eq('ok')]
                if len(valid_rows):
                    print('Refined edits:', int(valid_rows.refined_patches.gt(0).sum()),
                          '| Matched target error:', valid_rows.parent_target_after.mean(), valid_rows.target_after.mean(),
                          '| Misses:', valid_rows.parent_novel_miss_02.sum(), valid_rows.novel_miss_02.sum(), flush=True)
    results = pd.DataFrame(records)
    if results.empty or results.duplicated(['ae', 'pair_id']).any() or not results.groupby('pair_id').size().eq(len(models)).all():
        raise ValueError('Invalid paired translation results')
    return results


def tiny_part_samples(folder, loc, row, mask, n):
    """Nested area samples and matched replacement slots shared by both directions."""
    from scripts.prepare_pointclouds import valid_mesh, sample_components, stable_seed
    from src.partnet import parse_obj
    path = folder / loc.shard
    center = np.load(path / 'centers.npy', mmap_mode='r', allow_pickle=False)[int(loc.row)]
    scale = float(np.load(path / 'scales.npy', mmap_mode='r', allow_pickle=False)[int(loc.row)])
    meshes = []
    for obj in sorted(json.loads(row.target_obj_ids)):
        vertices, faces = parse_obj(Path(loc.source_model_dir) / 'objs' / f'{obj}.obj')
        meshes.append(valid_mesh((vertices - center) / scale, faces))
    areas = np.array([mesh.area for mesh in meshes])
    part = np.flatnonzero(mask[:n])
    context = np.flatnonzero(~mask[:n])
    samples = []
    for repeat in range(1, 6):
        seed = stable_seed(f'tiny-part-v1:{row.model_id}:{row.target_part}:{repeat}')
        rng = np.random.default_rng(seed)
        slots = rng.permutation(context)
        counts = rng.multinomial(128 - len(part), areas / areas.sum())
        points, _ = sample_components(meshes, counts, rng)
        copies = np.resize(rng.permutation(part), 64 - len(part))
        samples.append((repeat, seed, slots, points, copies))
    return samples


def tiny_part_inputs(edited, n, mask, offset, samples):
    """All arms retain every original target point. Each replacement consumes one context slot."""
    original = edited[:n]
    count = int(mask[:n].sum())
    for repeat, seed, slots, extra, copies in samples:
        for size in (16, 32, 64, 128):
            indices = slots[:size - count]
            cloud = original.copy()
            cloud[indices] = extra[:size - count] + offset
            yield 'surface', size, repeat, seed, cloud, indices
        indices = slots[:64 - count]
        cloud = original.copy()
        cloud[indices] = original[copies]
        yield 'repeat_target', 64, repeat, seed, cloud, indices
        cloud = original.copy()
        cloud[indices] = original[slots[-len(indices):]]
        yield 'repeat_context', count, repeat, seed, cloud, indices[:0]


@torch.inference_mode()
def tiny_part_eval(args, folder, frame, fingerprint):
    from scipy.spatial import cKDTree
    outputs = args.data_root / 'outputs'
    output = (args.output or outputs) / 'pointcloud_ae_tiny_translation_d007.csv'
    if output.exists():
        print('Reading existing intervention results:', output, flush=True)
        summarize_tiny_parts(pd.read_csv(output, dtype={'model_id': str}))
        return
    path = args.data_root / 'checkpoints/pointcloud_ae_detail_best.pt'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DETAIL_E7_SHA:
        raise ValueError('The original epoch 7 Detail AE weights are required for this paired study')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    config = saved['configuration']
    if saved['epoch'] != 7 or saved['manifest_sha256'] != fingerprint or config['protocol'] != 'stage0_multiscale_residual_detail_256x96':
        raise ValueError('Incompatible epoch, point cloud manifest or architecture')
    model = DetailPointCloudAutoencoder(**config['architecture'])
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.to(args.device).eval().requires_grad_(False)
    previous = pd.read_csv(outputs / 'pointcloud_ae_translation_val_b019_d007.csv', dtype={'model_id': str})
    cohort = previous[(previous.ae == 'detail') & (previous.epoch == 7) & previous.target_input_points.between(1, 8)]
    cohort = cohort.set_index('pair_id', verify_integrity=True)
    if len(cohort) != 112 or not cohort.status.eq('ok').all():
        raise ValueError('Expected the 112 original tiny-part translations')
    print('Frozen Detail AE epoch 7 | FP32 |', args.device, '| Paired translations:', len(cohort), flush=True)
    locations = frame[(frame.source == 'partnet') & (frame.split == 'val')].set_index('model_id')
    records = []
    completed = 0
    groups = translation_groups(args.data_root, folder, frame, config['val_per_source'], cohort.index)
    for reference, n, targets in groups:
        source_tree = cKDTree(reference)
        samples = {}
        for row, mask in targets:
            baseline = cohort.loc[row.pair_id]
            native = int(mask[:n].sum())
            if n != 8192 or native != baseline.target_input_points or baseline.axis != row.axis or baseline.amount != row.amount:
                raise ValueError(f'Input differs from the original validation: {row.pair_id}')
            if row.target_obj_ids not in samples:
                samples[row.target_obj_ids] = tiny_part_samples(folder, locations.loc[row.model_id], row, mask, n)
            offset = np.eye(3, dtype=np.float32)[int(row.axis)] * float(row.amount)
            edited = reference.copy()
            edited[mask] += offset
            target = edited[mask]
            novel = source_tree.query(target)[0] > 0.02
            old = reference[mask]
            vacated = old[cKDTree(edited).query(old)[0] > 0.02]
            if novel.sum() != baseline.novel_points or len(vacated) != baseline.vacated_points:
                raise ValueError(f'Changed evaluation regions: {row.pair_id}')
            reference_tree = cKDTree(edited[:n])
            info = dict(baseline.to_dict(), pair_id=row.pair_id, native_target_points=native, input_points=n)
            def input_metrics(points):
                distances = cKDTree(points).query(target)[0]
                detail = distances[native:]
                novel_detail = detail[novel[native:]]
                return {
                    'input_detail_coverage_01': (detail < 0.01).mean() if len(detail) else np.nan,
                    'input_novel_detail_coverage_02': (novel_detail < 0.02).mean() if len(novel_detail) else np.nan,
                }
            records.append(dict(info, sampling='native', repeat=0, seed=0, **input_metrics(target[:native])))
            tasks = list(tiny_part_inputs(edited, n, mask, offset, samples[row.target_obj_ids]))
            for start in range(0, len(tasks), args.batch_size):
                batch = tasks[start:start + args.batch_size]
                inputs = torch.from_numpy(np.stack([task[4] for task in batch])).to(args.device)
                predictions = model.decode(model.encode(inputs)).float().cpu().numpy()
                for (kind, size, repeat, seed, cloud, added), prediction in zip(batch, predictions):
                    part = np.concatenate([target[:native], cloud[added]])
                    if len(part) != size or len(cloud) != 8192:
                        raise ValueError('Unexpected target or input point budget')
                    record = dict(info, sampling=kind, repeat=repeat, seed=seed, target_input_points=size,
                                  target_input_fraction=size / n, **input_metrics(part))
                    if np.isfinite(prediction).all():
                        record.update(translation_after_metrics(edited, n, mask, prediction, novel, vacated, reference_tree))
                    else:
                        record['status'] = 'nonfinite_edited'
                        for key in ('edited_ae_cd', 'target_after', 'target_p90', 'other_after', 'other_p90_after',
                                    'detail_coverage_01', 'novel_error', 'novel_coverage_01', 'novel_miss_02', 'residual_after'):
                            record[key] = np.nan
                    records.append(record)
            completed += 1
            if completed % 16 == 0:
                print('Translations:', completed, '/', len(cohort), '| New reconstructions:', len(records) - completed, flush=True)
    results = pd.DataFrame(records)
    if set(results.pair_id) != set(cohort.index) or not results.groupby('pair_id').size().eq(31).all():
        raise ValueError('Incomplete intervention cohort')
    output.parent.mkdir(parents=True, exist_ok=True)
    save_history(records, output)
    print('Output:', output, flush=True)
    summarize_tiny_parts(results)


def summarize_tiny_parts(results):
    data = results.copy()
    data['arm'] = data.sampling
    surface = data.sampling.eq('surface')
    data.loc[surface, 'arm'] = data.loc[surface, 'target_input_points'].map(lambda n: f'surface_{n:03d}')
    print(data.groupby(['arm', 'status']).size().to_string(), flush=True)
    fields = ['edited_ae_cd', 'target_after', 'detail_coverage_01', 'input_detail_coverage_01', 'novel_miss_02',
              'other_after', 'other_p90_after', 'residual_after', 'novel_coverage_01', 'input_novel_detail_coverage_02']
    per_edit = data[data.status.eq('ok')].groupby(['arm', 'model_id', 'pair_id'])[fields].mean()
    print(per_edit.groupby(level='arm').mean().to_string(), flush=True)
    print('Paired differences with model bootstrap 95% CI, after averaging repeats within each edit', flush=True)
    comparisons = []
    for name, control in [('surface_064', 'native'), ('surface_064', 'repeat_target'),
                          ('repeat_target', 'repeat_context'), ('surface_128', 'native'), ('surface_128', 'surface_064')]:
        if name not in per_edit.index.levels[0] or control not in per_edit.index.levels[0]:
            continue
        stats = paired_model_intervals(per_edit.loc[control], per_edit.loc[name])
        stats['comparison'] = f'{name} - {control}'
        comparisons.append(stats)
    if comparisons:
        columns = ['comparison', 'metric', 'edits', 'difference', 'ci_low', 'ci_high']
        print(pd.concat(comparisons, ignore_index=True)[columns].to_string(index=False), flush=True)


def adaptive_model(root, fingerprint, device, fitted=True, geometry=False):
    source = root / 'checkpoints/pointcloud_ae_detail_best.pt'
    if hashlib.sha256(source.read_bytes()).hexdigest() != DETAIL_E7_SHA:
        raise ValueError('Expected the frozen Detail AE epoch 7 checkpoint')
    saved = torch.load(source, map_location='cpu', weights_only=True)
    if saved['epoch'] != 7 or saved['manifest_sha256'] != fingerprint:
        raise ValueError('Wrong dataset or base checkpoint')
    model = AdaptiveDetailPointCloudAutoencoder(**saved['configuration']['architecture'])
    missing, unexpected = model.load_state_dict(saved['model_state_dict'], strict=False)
    if unexpected or set(missing) != {f'density_gate.{key}' for key in model.density_gate.state_dict()}:
        raise ValueError('Incompatible frozen model')
    if fitted:
        filename = GEOMETRY_GATE if geometry else 'pointcloud_ae_detail_e007_gate.pt'
        state = torch.load(root / 'checkpoints' / filename, map_location='cpu', weights_only=True)
        config = state['configuration']
        if geometry and config.get('parent_sha256') != ADAPTIVE_SHA:
            raise ValueError('Unexpected adaptive parent')
        if config['source_sha256'] != DETAIL_E7_SHA or config['manifest_sha256'] != fingerprint or state['step'] != config['steps']:
            raise ValueError('Incomplete or incompatible gate')
        model.density_gate.load_state_dict(state['gate'], strict=True)
        model.requires_grad_(False)
    return model.to(device).eval()


def synthetic_sparse_queries(points, step):
    """Displace a thinned local patch. Only XYZ is read from the train split."""
    batch, n, _ = points.shape
    device = points.device
    rng = torch.Generator(device=device).manual_seed(250001 + step)
    rows = torch.arange(batch, device=device)
    anchors = points[rows, torch.randint(n, (batch,), device=device, generator=rng)]
    near = (points - anchors[:, None]).square().sum(-1).topk(128, largest=False).indices
    span = 8 * 2 ** torch.randint(5, (batch, 1), device=device, generator=rng)
    order = torch.rand(batch, 128, generator=rng, device=device)
    order.masked_fill_(torch.arange(128, device=device) >= span, 2.0)
    patch = near.gather(1, order.topk(8, largest=False).indices)
    size = torch.randint(1, 9, (batch, 1), device=device, generator=rng)
    selected = torch.arange(8, device=device) < size
    moved = torch.zeros(batch, n, dtype=torch.bool, device=device).scatter_(1, patch, selected)
    direction = torch.nn.functional.normalize(torch.randn(batch, 3, generator=rng, device=device), dim=-1)
    shift = direction * (0.08 + 0.20 * torch.rand(batch, 1, generator=rng, device=device))
    cloud = points + moved.unsqueeze(-1) * shift.unsqueeze(1)
    negatives = torch.rand(batch, n, generator=rng, device=device).scatter_(1, patch, 2.0)
    query = torch.cat([patch, negatives.topk(504, largest=False).indices], dim=1)
    labels = moved.gather(1, query).long() * size
    return cloud, query, labels


def fit_adaptive(args, folder, frame, fingerprint):
    torch.manual_seed(2026)
    model = adaptive_model(args.data_root, fingerprint, args.device, fitted=False)
    gate = model.density_gate.train()
    path = args.data_root / 'checkpoints/pointcloud_ae_detail_e007_gate.pt'
    train = frame[(frame.source == 'partnet') & (frame.split == 'train')]
    sizes = train.groupby('shard').size()
    rng = np.random.default_rng(2026)
    shards = rng.choice(sizes[sizes == 256].index.to_numpy(), size=48, replace=False)
    if 256 % args.batch_size:
        raise ValueError('Use a batch size dividing 256 for the adaptive pass')
    batches = 256 // args.batch_size
    steps = len(shards) * batches
    config = dict(protocol='detail_e007_density_gate_v1', source_sha256=DETAIL_E7_SHA, manifest_sha256=fingerprint,
                  shards=shards.tolist(), steps=steps, batch_size=args.batch_size, seed=2026, lr=0.004, positive_weight=6.0)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=config['lr'], weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0003)
    start = 0
    history = []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['configuration'] != config:
            raise ValueError('Gate training configuration changed')
        gate.load_state_dict(state['gate'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start = state['step']
        history = state['history']
    print('Trainable gate parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad),
          '| Train shapes:', len(shards) * 256, '| Resume step:', start, '/', steps, flush=True)
    weights = torch.full((9,), config['positive_weight'], device=args.device)
    weights[0] = 1.0
    for shard_id in range(start // batches, len(shards)):
        directory = folder / shards[shard_id]
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if meta['protocol'] != DATA_PROTOCOL or any(s['split'] != 'train' for s in meta['samples']):
            raise ValueError('Invalid training shard')
        points = torch.from_numpy(np.load(directory / 'points.npy', allow_pickle=False)).to(args.device)
        if points.shape != (256, 8192, 3):
            raise ValueError('Unexpected training cloud shape')
        losses = []
        for j, batch in enumerate(points.split(args.batch_size)):
            step = shard_id * batches + j + 1
            cloud, queries, labels = synthetic_sparse_queries(batch, step)
            logits = model.density_logits(cloud, queries)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        history.append(dict(step=step, loss=torch.stack(losses).mean().item()))
        atomic_save(dict(configuration=config, step=step, gate=gate.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), history=history), path)
        if (shard_id + 1) % 8 == 0 or shard_id == 0:
            print('Adaptive training:', history[-1], flush=True)
    print('Gate checkpoint:', path, flush=True)


@torch.no_grad()
def geometry_pair(points, detail, step):
    """Move local XYZ patches. No semantic labels or part IDs enter the training set."""
    batch, n, _ = points.shape
    device = points.device
    rng = torch.Generator(device=device).manual_seed(404000 + step)
    rows = torch.arange(batch, device=device)
    candidates = torch.randint(n, (batch, 48), device=device, generator=rng)
    seeds = points[rows[:, None], candidates]
    distances = torch.cdist(seeds, points)
    radii, ids = distances.topk(65, largest=False)
    sizes = torch.randint(1, 9, (batch,), generator=rng, device=device)
    sizes[::4] = torch.randint(9, 65, (len(sizes[::4]),), generator=rng, device=device)
    endpoint = sizes[:, None, None].expand(-1, 48, 1)
    outer = radii.gather(2, endpoint)
    inner = radii.gather(2, endpoint - 1)
    # Prefer naturally separated groups while retaining some surface-attached patches.
    chosen = (outer - inner).squeeze(-1).argmax(dim=1)
    chosen[1::3] = 0
    patch = ids[rows, chosen, :64]
    active = torch.arange(64, device=device) < sizes[:, None]
    mask = torch.zeros(batch, n, dtype=torch.bool, device=device).scatter_(1, patch, active)
    axis = torch.randint(3, (batch,), device=device, generator=rng)
    sign = torch.randint(2, (batch, 1), device=device, generator=rng) * 2 - 1
    offset = torch.eye(3, device=device)[axis] * sign * 0.2
    edited = points + mask.unsqueeze(-1) * offset[:, None]
    # Extra probes are associated by nearest input point, never used as encoder input.
    owners, _ = nearest_indices(detail, points, both=False)
    detail_mask = mask.gather(1, owners) & (point_distance(detail, points, owners) < 0.02 ** 2)
    edited_detail = detail + detail_mask.unsqueeze(-1) * offset[:, None]
    probe_ids = detail_mask.float().topk(64, dim=1).indices
    old = torch.cat([points[rows[:, None], patch], detail[rows[:, None], probe_ids]], dim=1)
    probes = torch.cat([active, detail_mask.gather(1, probe_ids)], dim=1)
    gt = torch.cat([edited, edited_detail], dim=1)
    vacated = probes & (torch.cdist(old, gt).amin(dim=2) > 0.02)
    novel = torch.cdist(edited[rows[:, None], patch], points).amin(dim=2) > 0.04
    return edited, old, old + offset[:, None], probes, vacated, mask, patch, novel & active & (sizes[:, None] <= 8)


def residual_model(root, fingerprint, device, fitted=True):
    parent = root / 'checkpoints/pointcloud_ae_detail_e007_gate.pt'
    if hashlib.sha256(parent.read_bytes()).hexdigest() != ADAPTIVE_SHA:
        raise ValueError('Unexpected adaptive parent for residual injection')
    model = adaptive_model(root, fingerprint, device)
    model.local_residual = LocalLatentResidual().to(device)
    if fitted:
        state = torch.load(parent.with_name(RESIDUAL_ADAPTER), map_location='cpu', weights_only=True)
        config = state['configuration']
        if (config['protocol'] != RESIDUAL_PROTOCOL or config['parent_sha256'] != ADAPTIVE_SHA
                or config['source_sha256'] != DETAIL_E7_SHA or config['manifest_sha256'] != fingerprint
                or state['step'] != config['steps']):
            raise ValueError('Incomplete or incompatible residual adapter')
        model.local_residual.load_state_dict(state['adapter'], strict=True)
        model.requires_grad_(False)
    return model.eval()


def geometry_gate_loss(model, teacher, points, detail, step):
    edited, old, target, valid, vacated, mask, patch, detached = geometry_pair(points, detail, step)
    if model.local_residual is not None:
        # Preserve coverage relative to the parent on the very same edited input.
        with torch.no_grad():
            weights = model.aggregation_weights(edited)
            base = DetailPointCloudAutoencoder.encode(model, edited, weights)
            reference = model.decode(base)
            indices = nearest_indices(reference, edited)
            source_dist = point_distance(edited, reference, indices[1], squared=False)
        delta = model.local_residual(edited, reference, base, weights, indices)
        latent = base + delta
        if step == 1:
            if not torch.equal(latent, base):
                raise RuntimeError('Nonzero correction at initialization')
            print('Exact zero initialization | latent:', tuple(latent.shape), flush=True)
    else:
        with torch.no_grad():
            reference = teacher.decode(teacher.encode(points))
            source_idx, _ = nearest_indices(points, reference, both=False)
            source_dist = point_distance(points, reference, source_idx, squared=False)
            features = model.density_features(edited)
            initial = teacher.weights_from_logits(teacher.density_gate(features))
        logits = model.density_gate(features)
        weights = model.weights_from_logits(logits)
        latent = DetailPointCloudAutoencoder.encode(model, edited, weights)
    prediction = model.decode(latent)
    if latent.shape[1:] != (256, 96) or prediction.shape != points.shape:
        raise ValueError('Unexpected latent or reconstruction shape')
    ids, reverse = nearest_indices(edited, prediction)
    after = point_distance(edited, prediction, ids, squared=False)
    cd = 0.5 * (after.mean() + point_distance(prediction, edited, reverse, squared=False).mean())
    harm = (after - source_dist).relu().masked_fill(mask, 0.0)
    preserve = harm.mean() + 0.25 * harm.topk(410, dim=1).values.mean()
    probes = torch.cat([target, old], dim=1)
    matches, _ = nearest_indices(probes, prediction, both=False)
    goal, residue = point_distance(probes, prediction, matches, squared=False).chunk(2, dim=1)
    def masked_mean(values, selected):
        return ((values * selected).sum(1) / selected.sum(1).clamp_min(1)).mean()
    coverage = masked_mean(goal, valid)
    empty = masked_mean((0.015 - residue).relu(), vacated)
    if model.local_residual is not None:
        relative = delta.abs().mean() / base.abs().mean().clamp_min(1.0)
        loss = 0.4 * coverage + preserve + empty + 2.0 * cd + 0.01 * relative
        stats = torch.stack([loss, coverage, preserve, empty, cd, vacated.float().sum(1).mean(), relative]).detach()
        return loss, stats, prediction
    # The hard classifier has zero slope on missed patches. Supply an auxiliary
    # gradient only when a sparse, separated target remains poorly reconstructed.
    log_odds = logits[..., 0] - logits[..., 1:].logsumexp(dim=2)
    miss = (goal[:, :64].detach() / 0.04).clamp(max=1.0)
    recover = masked_mean(torch.nn.functional.softplus(log_odds.gather(1, patch)) * miss, detached)
    anchor = (weights.log() - initial.log()).square().sum(dim=1).mean()
    loss = coverage + 2.0 * preserve + 2.0 * empty + 0.5 * cd + 0.001 * recover + 0.0001 * anchor
    stats = torch.stack([loss, coverage, preserve, empty, cd, vacated.float().sum(1).mean()]).detach()
    return loss, stats, prediction


def fit_geometry_gate(args, folder, frame, fingerprint):
    inject = args.mode == 'residual-fit'
    parent = args.data_root / 'checkpoints/pointcloud_ae_detail_e007_gate.pt'
    if hashlib.sha256(parent.read_bytes()).hexdigest() != ADAPTIVE_SHA:
        raise ValueError('Adaptive checkpoint differs from the evaluated baseline')
    prior = torch.load(parent, map_location='cpu', weights_only=True)
    train = frame[(frame.source == 'partnet') & (frame.split == 'train')]
    counts = train.groupby('shard').size()
    unused = counts[counts == 256].index.difference(prior['configuration']['shards'])
    shards = np.random.default_rng(404).choice(unused.to_numpy(), 32 if inject else 16, replace=False).tolist()
    if 256 % args.batch_size:
        raise ValueError('Batch size must divide 256')
    steps = 256 * len(shards) // args.batch_size
    config = dict(protocol='adaptive_geometry_v1', source_sha256=DETAIL_E7_SHA, parent_sha256=ADAPTIVE_SHA,
                  manifest_sha256=fingerprint, shards=shards, batch_size=args.batch_size, steps=steps, lr=0.00035)
    path = parent.with_name(RESIDUAL_ADAPTER if inject else GEOMETRY_GATE)
    state_key = 'adapter' if inject else 'gate'
    torch.manual_seed(404)
    if inject:
        config.update(protocol=RESIDUAL_PROTOCOL, lr=0.0015)
        model = residual_model(args.data_root, fingerprint, args.device, fitted=False)
        teacher = None
        gate = model.local_residual.train()
    else:
        model = adaptive_model(args.data_root, fingerprint, args.device)
        teacher = adaptive_model(args.data_root, fingerprint, args.device)
        gate = model.density_gate.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=config['lr'], weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.000075 if inject else 0.000035)
    history = []
    start = 0
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['configuration'] != config:
            raise ValueError('Geometry gate configuration changed')
        gate.load_state_dict(state[state_key], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history = state['history']
        start = state['step']
    print(config['protocol'], '| trainable:', sum(p.numel() for p in model.parameters() if p.requires_grad),
          '| frozen AE | shapes:', len(shards)*256, '| start:', start, '/', steps, flush=True)
    if start == steps:
        return
    names = ['loss', 'target', 'preserve', 'vacated_hinge', 'cd', 'vacated_probes']
    if inject:
        names.append('relative_update')
    running = []
    batches = 256 // args.batch_size
    for shard_id in range(start // batches, len(shards)):
        directory = folder / shards[shard_id]
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if meta['protocol'] != DATA_PROTOCOL or any(s['split'] != 'train' for s in meta['samples']):
            raise ValueError('Invalid training shard')
        xyz = torch.from_numpy(np.load(directory / 'points.npy', allow_pickle=False)).to(args.device)
        probes = torch.from_numpy(np.load(directory / 'detail_points.npy', allow_pickle=False)).to(args.device)
        if xyz.shape != (256, 8192, 3) or probes.shape != (256, 2048, 3):
            raise ValueError('Unexpected geometry input dimensions')
        for j, (points, detail) in enumerate(zip(xyz.split(args.batch_size), probes.split(args.batch_size))):
            step = shard_id * batches + j + 1
            if step <= start:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, values, prediction = geometry_gate_loss(model, teacher, points, detail, step)
            if step == start + 1:
                prediction.retain_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(gate.parameters(), 0.5, error_if_nonfinite=True)
            if step == start + 1:
                print('Decoded gradient norm:', prediction.grad.norm().item(), '|', state_key, 'gradient norm:', norm.item(), flush=True)
            optimizer.step()
            scheduler.step()
            running.append(values)
            if step % 32 == 0 or step == steps:
                entry = dict(zip(names, torch.stack(running).mean(dim=0).tolist()))
                history.append(dict(step=step, **entry))
                running.clear()
                state = dict(configuration=config, step=step, optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), history=history)
                state[state_key] = gate.state_dict()
                atomic_save(state, path)
                if step % 128 == 0 or step == steps or step == 32:
                    print(state_key, history[-1], flush=True)
    if inject:
        teacher = adaptive_model(args.data_root, fingerprint, args.device)
    trained = model.state_dict()
    if any(not torch.equal(v, trained[k]) for k, v in teacher.state_dict().items() if inject or not k.startswith('density_gate.')):
        raise RuntimeError('Frozen AE state changed')
    print('Frozen parameters unchanged | Checkpoint:', path, flush=True)


def allocation_parent(root, fingerprint, device):
    path = root / 'checkpoints' / RESIDUAL_ADAPTER
    if hashlib.sha256(path.read_bytes()).hexdigest() != RESIDUAL_SHA:
        raise ValueError('Unexpected residual injection parent')
    return residual_model(root, fingerprint, device)


@torch.no_grad()
def allocation_memory(model, folder, shards, args):
    # Only the training subset lives in RAM/VRAM. Never store a second latent dataset.
    memory = []
    for shard in shards:
        directory = folder / shard
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if meta['protocol'] != DATA_PROTOCOL or any(s['split'] != 'train' for s in meta['samples']):
            raise ValueError('Invalid allocation training shard')
        xyz = torch.from_numpy(np.load(directory / 'points.npy', allow_pickle=False)).to(args.device)
        if xyz.shape != (256, 8192, 3):
            raise ValueError('Unexpected allocation training input')
        for points in xyz.split(8):
            weights = model.aggregation_weights(points)
            initial = DetailPointCloudAutoencoder.encode(model, points, weights)
            latent = initial + model.local_residual(points, model.decode(initial), initial, weights)
            prediction = model.decode(latent)
            owners, _ = nearest_indices(points, prediction, both=False)
            cost = CoverageTokenAllocator.importance(model, latent, owners, weights)
            memory.append((points, latent, prediction, cost.argsort(dim=1)[:, :64]))
        print('Cached training shapes:', len(memory) * 8, flush=True)
    return tuple(torch.cat(items) for items in zip(*memory))


@torch.no_grad()
def distribution_targets(points, anchors, rng):
    """Combine real PartNet neighbourhoods with thin rod and plate augmentations."""
    batch, count, _ = anchors.shape
    device = anchors.device
    def random(*shape):
        return torch.rand(*shape, device=device, generator=rng)

    rows = torch.arange(batch, device=device)[:, None, None]
    nearest = torch.cdist(anchors, points).topk(32, largest=False).indices
    local = points[rows, nearest]
    local = local - local.mean(dim=2, keepdim=True)
    # Half of the patches are real. Synthetic patches include oblique and
    # axis-aligned thin structures with continuously varying aspect ratios.
    frame = torch.randn(batch, count, 3, 3, device=device, generator=rng)
    basis = torch.linalg.qr(frame).Q
    permutation = random(batch, count, 3).argsort(dim=-1)
    aligned = torch.eye(3, device=device)[permutation]
    basis = torch.where(random(batch, count, 1, 1) < 0.5, basis, aligned)
    shape = random(batch, count, 32, 3) * 2.0 - 1.0
    shape[..., 0] = torch.linspace(-1, 1, 32, device=device)
    shape[..., 1] *= random(batch, count, 1).square().clamp_min(0.04)
    shape[..., 2] *= 0.15 * random(batch, count, 1)
    shape = (shape - shape.mean(2, keepdim=True)) @ basis
    local = torch.where(random(batch, count, 1, 1) < 0.5, local, shape)
    rms = local.square().sum(-1).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    scale = 0.012 + 0.083 * random(batch, count, 1)
    return local * (scale / rms).unsqueeze(-1)


def distribution_loss(patches, target, anchors, preserve):
    centered = patches - patches.mean(dim=2, keepdim=True)
    center = (patches.mean(2) - anchors).norm(dim=-1)
    pred_cov = centered.transpose(-1, -2) @ centered / 32.0
    gt_cov = target.transpose(-1, -2) @ target / 32.0
    pred_scale = centered.square().sum(-1).mean(-1).clamp_min(1e-10).sqrt()
    gt_scale = target.square().sum(-1).mean(-1).clamp_min(1e-10).sqrt()
    scale_error = (pred_scale - gt_scale).abs()
    covariance = (pred_cov - gt_cov).flatten(-2).norm(dim=-1) / (pred_scale + gt_scale).clamp_min(0.01)
    distances = torch.cdist(centered, target, compute_mode='donot_use_mm_for_euclid_dist')
    coverage = distances.amin(dim=-2)
    chamfer = 0.5 * (coverage.mean() + distances.amin(dim=-1).mean())
    loss = 0.8 * center.mean() + chamfer + covariance.mean() + 0.35 * scale_error.mean() + 0.25 * preserve
    return loss, [center.mean(), chamfer, covariance.mean(), scale_error.mean(), (coverage < 0.01).float().mean()]


def fit_allocation(args, folder, frame, fingerprint):
    distributed_patch = args.mode == 'distribution-fit'
    seed = 1327 if distributed_patch else 721
    torch.manual_seed(seed)
    if distributed_patch:
        model = allocation_model(args.data_root, fingerprint, args.device, protect_coverage='multicandidate')
        gate = LocalPatchDistribution().to(args.device).train()
    else:
        model = allocation_parent(args.data_root, fingerprint, args.device)
        gate = CoverageTokenAllocator(model).to(args.device).train()
    train = frame[(frame.source == 'partnet') & (frame.split == 'train')]
    counts = train.groupby('shard').size()
    parent = torch.load(args.data_root / 'checkpoints' / RESIDUAL_ADAPTER, map_location='cpu', weights_only=True)
    used = parent['configuration']['shards']
    if distributed_patch:
        allocation = torch.load(args.data_root / 'checkpoints' / ALLOCATION_ADAPTER, map_location='cpu', weights_only=True)
        used = used + allocation['configuration']['shards']
    candidates = counts[counts == 256].index.difference(used)
    shards = np.random.default_rng(seed).choice(candidates.to_numpy(), 4, replace=False).tolist()
    config = dict(protocol=ALLOCATION_PROTOCOL, parent_sha256=RESIDUAL_SHA, manifest_sha256=fingerprint,
                  batch_size=args.batch_size, steps=2048, lr=0.0015, shards=shards, proposals=16, seed=721)
    path = args.data_root / 'checkpoints' / ALLOCATION_ADAPTER
    key = 'allocator'
    if distributed_patch:
        config.update(protocol=DISTRIBUTION_PROTOCOL, parent_sha256=ALLOCATION_SHA, steps=3072, seed=seed, lr=0.0012)
        path = path.with_name(DISTRIBUTION_ADAPTER)
        key = 'distribution'
    optimizer = torch.optim.AdamW(gate.parameters(), lr=config['lr'], weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['steps'], eta_min=0.000025)
    start = 0
    history = []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['configuration'] != config:
            raise ValueError('Allocation training configuration changed')
        gate.load_state_dict(state[key], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start = state['step']
        history = state['history']
    print('Frozen parent |', key, 'parameters:', sum(p.numel() for p in gate.parameters()),
          '| start:', start, '/', config['steps'], flush=True)
    if start == config['steps']:
        return
    points, latents, decoded, donors = allocation_memory(model, folder, shards, args)
    batch = args.batch_size
    proposals = config['proposals']
    rows = torch.arange(batch, device=args.device)[:, None]
    names = ['loss', 'center_error', 'anchor_nn', 'anchor_miss_02', 'spread', 'other_shift']
    if distributed_patch:
        names = ['loss', 'center_error', 'centered_cd', 'covariance_error', 'radius_error', 'centered_coverage_01', 'other_shift']
    running = []
    for step in range(start + 1, config['steps'] + 1):
        rng = torch.Generator(device=args.device).manual_seed(seed * 1000 + step)
        shape = torch.randint(len(points), (batch,), generator=rng, device=args.device)
        slots = torch.rand(batch, 64, device=args.device, generator=rng).argsort(dim=1)[:, :proposals]
        chosen = donors[shape[:, None], slots]
        samples = torch.randint(8192, (batch, proposals), device=args.device, generator=rng)
        anchors = points[shape[:, None], samples]
        if distributed_patch:
            target = distribution_targets(points[shape], anchors, rng)
        # Displaced surface sites cover separated small features without any segmentation.
        axis = torch.randint(3, (batch, proposals), device=args.device, generator=rng)
        offsets = torch.rand(batch, proposals, 1, device=args.device, generator=rng) * 0.44 - 0.22
        anchors = anchors + torch.eye(3, device=args.device)[axis] * offsets
        optimizer.zero_grad(set_to_none=True)
        if distributed_patch:
            descriptor = gate.describe(target.transpose(-1, -2) @ target / 32.0)
            replacement = gate(model.token_allocator, anchors, descriptor)
        else:
            replacement = gate(anchors)
        latent = latents[shape].scatter(1, chosen.unsqueeze(-1).expand(-1, -1, 96), replacement)
        prediction = model.decode(latent).reshape(batch, 256, 32, 3)
        patches = prediction[rows, chosen]
        centers = patches.mean(2)
        center_error = (centers - anchors).norm(dim=-1)
        anchor_nn = (patches - anchors.unsqueeze(2)).norm(dim=-1).amin(dim=-1)
        spread = (patches - centers.unsqueeze(2)).norm(dim=-1).mean(dim=2)
        displacement = (prediction - decoded[shape].reshape_as(prediction)).norm(dim=-1).mean(dim=-1)
        other = displacement.scatter(1, chosen, 0.0)
        other_shift = other.sum() / (batch * (256 - proposals))
        preserve = other_shift + 0.1 * other.topk(12, dim=1).values.mean()
        if distributed_patch:
            loss, local_stats = distribution_loss(patches, target, anchors, preserve)
            stats = [loss, *local_stats, other_shift]
        else:
            placement = center_error.mean() + 0.4 * anchor_nn.mean() + (anchor_nn - 0.014).relu().mean()
            loss = placement + 0.6 * (spread - 0.010).abs().mean() + 0.8 * preserve
            stats = [loss, center_error.mean(), anchor_nn.mean(), (anchor_nn >= 0.02).float().mean(), spread.mean(), other_shift]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        running.append(torch.stack(stats).detach())
        if step % 64 == 0 or step == config['steps']:
            entry = dict(zip(names, torch.stack(running).mean(0).tolist()))
            history.append(dict(step=step, **entry))
            running.clear()
            state = dict(configuration=config, step=step, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), history=history)
            state[key] = gate.state_dict()
            atomic_save(state, path)
            if step % 256 == 0 or step == 64 or step == config['steps']:
                print(key, history[-1], flush=True)
    if distributed_patch:
        reference = allocation_model(args.data_root, fingerprint, args.device, protect_coverage='multicandidate').state_dict()
    else:
        reference = residual_model(args.data_root, fingerprint, args.device).state_dict()
    if any(not torch.equal(v, reference[k]) for k, v in model.state_dict().items()):
        raise RuntimeError('Frozen residual AE changed')
    print('Frozen parent unchanged | Checkpoint:', path, flush=True)


def cooperative_targets(cloud, rng):
    """Partition one real 128-point neighbourhood into four adjacent balanced leaves."""
    n = len(cloud)
    device = cloud.device
    rows = torch.arange(n, device=device)
    indices = torch.randint(8192, (n,), generator=rng, device=device)
    seed = cloud[rows, indices]
    nearest = (cloud - seed[:, None]).square().sum(-1).topk(128, largest=False).indices
    region = cloud[rows[:, None], nearest]
    origin = region.mean(1, keepdim=True)
    local = region - origin
    radius = local.square().sum(-1).mean(-1).sqrt().clamp_min(1e-6)
    size = 0.025 + 0.105 * torch.rand(n, generator=rng, device=device)
    local = local * (size / radius)[:, None, None]
    rotation = torch.linalg.qr(torch.randn(n, 3, 3, device=device, generator=rng)).Q
    oblique = torch.rand(n, 1, 1, generator=rng, device=device) < 0.4
    local = torch.where(oblique, local @ rotation, local)
    for divisions in (2, 4):
        centered = local - local.mean(1, keepdim=True)
        _, axes = torch.linalg.eigh(centered.transpose(1, 2) @ centered)
        order = (centered @ axes[..., -1:]).squeeze(-1).argsort(1)
        local = local.gather(1, order[..., None].expand(-1, -1, 3)).reshape(n * divisions, -1, 3)
    leaves = local.reshape(n, 4, 32, 3)
    shift = torch.rand(n, 1, 3, device=device, generator=rng) * 0.32 - 0.16
    centers = leaves.mean(dim=2)
    return origin + shift + centers, leaves - centers.unsqueeze(2)


def joint_patch_loss(patches, target, anchors):
    region = (target + anchors.unsqueeze(2)).flatten(1, 2)
    union = patches.flatten(1, 2)
    distances = torch.cdist(region, union, compute_mode='donot_use_mm_for_euclid_dist')
    forward = distances.amin(2)
    reverse = distances.amin(1)
    cd = 0.5 * (forward.mean() + reverse.mean())
    tail = forward.topk(16, dim=1).values.mean()
    # Preserve spacing of patch centres even when their local surfaces overlap.
    predicted = patches.mean(2)
    span = (torch.cdist(predicted, predicted) - torch.cdist(anchors, anchors)).abs().mean()
    return cd + 0.45 * tail + 0.25 * span, [cd, tail, (forward < 0.01).float().mean()]



def fit_connected(args, folder, frame, fingerprint):
    """One pass over every training cloud. Only the local code generator is trainable."""
    joint = args.mode == 'cooperative-fit'
    seed = 6479 if joint else 4301
    torch.manual_seed(seed)
    train = frame.loc[frame.split.eq('train')]
    grouped = train.groupby('shard', sort=True)
    counts = grouped.size()
    shards = np.random.default_rng(seed).permutation(counts.index).tolist()
    banks = []
    for source in ('partnet', 'cap3d'):
        group = train.loc[train.source.eq(source)].groupby('shard').size()
        banks.append(group[group.eq(256)].index[0])
    if hashlib.sha256((args.data_root / 'checkpoints' / DISTRIBUTION_ADAPTER).read_bytes()).hexdigest() != DISTRIBUTION_SHA:
        raise ValueError('Unexpected local patch parent')
    path = args.data_root / 'checkpoints' / CONNECTED_ADAPTER
    batch = args.batch_size
    crops = 4
    proposals = 16
    block = batch * proposals // crops
    steps = sum(math.ceil(count / block) for count in counts)
    config = dict(protocol=CONNECTED_PROTOCOL, parent_sha256=DISTRIBUTION_SHA, manifest_sha256=fingerprint,
                  seed=seed, contexts=banks, shards=shards, batch_size=batch, proposals=proposals,
                  crops=crops, steps=steps, lr=0.00025, samples=len(train))
    if joint:
        if hashlib.sha256((args.data_root / 'checkpoints' / CONNECTED_ADAPTER).read_bytes()).hexdigest() != CONNECTED_SHA:
            raise ValueError('Unexpected cooperative parent')
        path = path.with_name(COOPERATIVE_ADAPTER)
        config.update(protocol=COOPERATIVE_PROTOCOL, parent_sha256=CONNECTED_SHA, lr=0.00016)
        model = connected_model(args.data_root, fingerprint, args.device)
    else:
        model = distribution_model(args.data_root, fingerprint, args.device)
    allocator = model.token_allocator
    gate = (CooperativePatches() if joint else LocalPatchDistribution()).to(args.device).train()
    gate.residual.load_state_dict(allocator.distribution.residual.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=config['lr'], weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.000015)
    start = 0
    step = 0
    seen = 0
    history = []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['configuration'] != config:
            raise ValueError('Incompatible connected training checkpoint')
        gate.load_state_dict(state['distribution'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history = state['history']
        start = state['shards_done']
        step = state['step']
        seen = state['seen']
        if seen != sum(counts[s] for s in shards[:start]) or step != sum(math.ceil(counts[s] / block) for s in shards[:start]):
            raise ValueError('Connected checkpoint cursor mismatch')
    stop = min(len(shards), args.stop_after_shards or len(shards))
    print('Full patch training | shapes', len(train), '| steps', steps, '| resume', seen, step, '| through shard', stop, flush=True)
    if start >= stop:
        return
    pilot = state.get('pilot') if start else None
    if start == 24:
        pilot = state['distribution']
    # Local targets are independent of the context, just like displaced training
    # proposals. Draw real frozen decoder contexts from both training sources.
    _, latents, decoded, donors = allocation_memory(model, folder, banks, args)
    device = args.device
    started = time.monotonic()
    initial_seen = seen
    for number in range(start, stop):
        key = shards[number]
        directory = folder / key
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        rows = grouped.get_group(key).sort_values('row')
        if (meta['protocol'] != DATA_PROTOCOL or any(s['split'] != 'train' for s in meta['samples'])
                or [str(s['model_id']) for s in meta['samples']] != rows.model_id.tolist()):
            raise ValueError(f'Training shard mismatch: {key}')
        full = torch.from_numpy(np.load(directory / 'points.npy', allow_pickle=False)).to(device)
        if full.shape != (len(rows), 8192, 3):
            raise ValueError(f'Invalid XYZ batch: {key}')
        running = []
        for cloud in full.split(block):
            step += 1
            rng = torch.Generator(device=device).manual_seed(seed * 100000 + step)
            n = len(cloud)
            ncontexts = math.ceil(n * crops / proposals)
            shape = torch.randint(len(latents), (ncontexts,), generator=rng, device=device)
            row = torch.arange(ncontexts, device=device)[:, None]
            pick = torch.rand(ncontexts, 64, generator=rng, device=device).argsort(dim=1)
            selected = donors[shape[:, None], pick[:, :proposals]]
            sentinels = donors[shape[:, None], pick[:, proposals:2 * proposals]]
            if joint:
                anchors, target = cooperative_targets(cloud, rng)
            else:
                index = torch.randint(8192, (n, crops), generator=rng, device=device)
                centers = cloud.gather(1, index.unsqueeze(-1).expand(-1, -1, 3))
                near = torch.cdist(centers, cloud).topk(32, largest=False).indices
                target = cloud[torch.arange(n, device=device)[:, None, None], near]
                mean = target.mean(dim=2)
                target = target - mean.unsqueeze(2)
                rot = torch.linalg.qr(torch.randn(n, crops, 3, 3, generator=rng, device=device)).Q
                oblique = torch.rand(n, crops, 1, 1, generator=rng, device=device) < 0.4
                target = torch.where(oblique, target @ rot, target)
                rms = target.square().sum(-1).mean(-1).sqrt().clamp_min(1e-6)
                size = 0.012 + 0.077 * torch.rand(n, crops, generator=rng, device=device)
                target = target * (size / rms)[..., None, None]
                shift = torch.rand(n, crops, 3, generator=rng, device=device) * 0.32 - 0.16
                anchors = (mean + shift).clamp(-1.15, 1.15)
            # Keep spare slots in short batches untouched and out of the loss.
            active = torch.arange(ncontexts * proposals, device=device) < n * crops
            active = active.reshape(ncontexts, proposals)
            cov = target.transpose(-1, -2) @ target / 32
            eig, axes = torch.linalg.eigh(cov)
            major = eig[..., 2] - eig[..., 1] >= eig[..., 1] - eig[..., 0]
            axis = torch.where(major.unsqueeze(-1), axes[..., 2], axes[..., 0])
            confidence = (eig[..., 2] - eig[..., 1]).maximum(eig[..., 1] - eig[..., 0]) / eig[..., -1].clamp_min(1e-8)
            optimizer.zero_grad(set_to_none=True)
            codes = gate(allocator, anchors, gate.describe(cov))
            replacements = latents[shape][row, selected].clone()
            replacements[active] = codes.reshape(-1, 96)
            z = latents[shape].scatter(1, selected.unsqueeze(-1).expand(-1, -1, 96), replacements)
            observed = model.decode(z, patch_ids=torch.cat([selected, sentinels], dim=1)).reshape(ncontexts, -1, 32, 3)
            patches, unchanged = observed.split(proposals, dim=1)
            patches = patches[active].reshape(n, crops, 32, 3)
            reference = decoded[shape].reshape(ncontexts, 256, 32, 3)[row, sentinels]
            drift = (unchanged - reference).norm(dim=-1).mean(-1)
            preserve = drift.mean() + 0.1 * drift.max(dim=1).values.mean()
            loss, stats = distribution_loss(patches, target, anchors, preserve)
            # A normalized Rayleigh quotient avoids differentiating through
            # eigenvectors at repeated eigenvalues of near-isotropic predictions.
            delta = patches - patches.mean(2, keepdim=True)
            axial = (delta * axis.unsqueeze(2)).sum(-1).square().mean(-1)
            variance = delta.square().sum(-1).mean(-1).clamp_min(1e-8)
            ratio = torch.where(major, eig[..., 2], eig[..., 0]) / eig.sum(-1).clamp_min(1e-8)
            pose = (confidence * (axial / variance - ratio).abs()).mean()
            objective = loss + 0.06 * pose
            extra = []
            if joint:
                region_loss, extra = joint_patch_loss(patches, target, anchors)
                objective = objective + 1.4 * region_loss
            objective.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            running.append(torch.stack([objective, *stats, pose, preserve, *extra]).detach())
            seen += n
        names = ['loss', 'center', 'cd', 'covariance', 'radius', 'coverage', 'axis_ratio', 'drift']
        if joint:
            names.extend(['union_cd', 'union_tail', 'union_coverage'])
        entry = dict(zip(names, torch.stack(running).mean(0).tolist()))
        history.append(dict(shard=key, step=step, seen=seen, **entry))
        done = number + 1
        if done == stop or done % 8 == 0:
            state = dict(configuration=config, step=step, shards_done=done, seen=seen, history=history,
                         distribution=gate.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
            if done == 24:
                pilot = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
            if pilot is not None:
                state['pilot'] = pilot
            atomic_save(state, path)
            if done == stop or done % 32 == 0 or done == 8:
                rate = (seen - initial_seen) / max(time.monotonic() - started, 0.01)
                print('Shard', done, '/', len(shards), '| step', step, 'shapes', seen,
                      '| shapes/s', round(rate, 1), '| cd', round(entry['cd'], 5), '| pose', round(entry['axis_ratio'], 4), flush=True)
    if stop == len(shards) and (step != steps or seen != len(train)):
        raise RuntimeError('Incomplete full training traversal')
    parent_loader = connected_model if joint else distribution_model
    reference = parent_loader(args.data_root, fingerprint, args.device).state_dict()
    if any(not torch.equal(v, reference[k]) for k, v in model.state_dict().items()):
        raise RuntimeError('Frozen model changed during connected training')
    print('Frozen stack verified. Saved:', path, flush=True)



def allocation_model(root, fingerprint, device, protect_coverage=False):
    model = allocation_parent(root, fingerprint, device)
    path = root / 'checkpoints' / ALLOCATION_ADAPTER
    if protect_coverage and hashlib.sha256(path.read_bytes()).hexdigest() != ALLOCATION_SHA:
        raise ValueError('Unexpected allocation checkpoint for coverage protection')
    state = torch.load(path, map_location='cpu', weights_only=True)
    config = state['configuration']
    if (config['protocol'] != ALLOCATION_PROTOCOL or config['parent_sha256'] != RESIDUAL_SHA
            or config['manifest_sha256'] != fingerprint or state['step'] != config['steps']):
        raise ValueError('Incomplete or incompatible allocation adapter')
    model.token_allocator = CoverageTokenAllocator(model, protect_coverage=protect_coverage).to(device)
    model.token_allocator.load_state_dict(state['allocator'], strict=True)
    return model.requires_grad_(False).eval()


def distribution_model(root, fingerprint, device):
    model = allocation_model(root, fingerprint, device, protect_coverage='multicandidate')
    state = torch.load(root / 'checkpoints' / DISTRIBUTION_ADAPTER, map_location='cpu', weights_only=True)
    config = state['configuration']
    if (config['protocol'] != DISTRIBUTION_PROTOCOL or config['parent_sha256'] != ALLOCATION_SHA
            or config['manifest_sha256'] != fingerprint or state['step'] != config['steps']):
        raise ValueError('Incomplete or incompatible local distribution model')
    module = LocalPatchDistribution().to(device)
    module.load_state_dict(state['distribution'], strict=True)
    model.token_allocator.distribution = module
    return model.requires_grad_(False).eval()


def connected_model(root, fingerprint, device, routed=True):
    folder = root / 'checkpoints'
    if hashlib.sha256((folder / DISTRIBUTION_ADAPTER).read_bytes()).hexdigest() != DISTRIBUTION_SHA:
        raise ValueError('Local distribution parent changed')
    model = distribution_model(root, fingerprint, device)
    state = torch.load(folder / CONNECTED_ADAPTER, map_location='cpu', weights_only=True)
    config = state['configuration']
    if (config['protocol'] != CONNECTED_PROTOCOL or config['parent_sha256'] != DISTRIBUTION_SHA
            or config['manifest_sha256'] != fingerprint or state['step'] != config['steps']
            or state['shards_done'] != len(config['shards']) or state['seen'] != config['samples']):
        raise ValueError('Incomplete or incompatible connected training')
    module = LocalPatchDistribution().to(device)
    module.load_state_dict(state['distribution'], strict=True)
    module.policy = 'full'
    module.route = routed
    module.reference = model.token_allocator.distribution
    model.token_allocator.distribution = module
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def route_translation(args, folder, frame, model, source):
    """Route the two exact predictions already measured in the paired run."""
    from scipy.spatial import cKDTree
    results = pd.read_csv(source, dtype={'model_id': str}).set_index('pair_id')
    if not results.index.is_unique or not results.ae.eq('connected').all():
        raise ValueError('Invalid connected pair cache')
    results['ae'] = 'routed'
    results['used_connected'] = False
    after = [k[7:] for k in results if k.startswith('parent_') and not k.endswith('_before')]
    sources = []
    count = 0
    for reference, n, targets in translation_groups(args.data_root, folder, frame, 512, results.index):
        pending = []
        for row, mask in targets:
            key = row.pair_id
            record = results.loc[key]
            if record.status != 'ok':
                continue
            if (record.model_id != row.model_id or int(mask[:n].sum()) != record.target_input_points
                    or row.axis != record.axis or row.amount != record.amount):
                raise ValueError(f'Incompatible routed record: {key}')
            edited = reference.copy()
            edited[mask, int(row.axis)] += float(row.amount)
            take = LocalPatchDistribution.use_connected(edited[:n], record.assigned_tokens, record.refined_patches)
            results.at[key, 'used_connected'] = take
            if not take:
                for field in after:
                    results.at[key, field] = record['parent_' + field]
            pending.append((key, mask, edited))
            count += 1
        sources.append((reference, n, pending))
    if count != results.status.eq('ok').sum():
        raise RuntimeError('Unrouted valid samples')
    print('Routed edits:', count, '| new policy:', int(results.used_connected.sum()), flush=True)
    # The unedited source must be routed once per shape, independently of its edits.
    for start in range(0, len(sources), args.batch_size):
        group = sources[start:start + args.batch_size]
        batch = torch.from_numpy(np.stack([ref[:n] for ref, n, _ in group])).to(args.device)
        latent, _, parent, _, _ = model.encode(batch, return_pair=True)
        new = model.decode(latent).float()
        if not torch.isfinite(new).all() or not torch.isfinite(parent).all():
            raise RuntimeError('Invalid original reconstruction')
        for prefix, xyz in [('parent_', parent), ('', new)]:
            for cloud, (ref, n, tasks) in zip(xyz.cpu().numpy(), group):
                tree = cKDTree(cloud)
                distances = tree.query(ref)[0]
                for key, mask, edited in tasks:
                    vacant = cKDTree(edited).query(ref[mask])[0] > 0.02
                    results.at[key, prefix + 'target_before'] = tree.query(edited[mask])[0].mean()
                    results.at[key, prefix + 'other_before'] = distances[~mask].mean()
                    results.at[key, prefix + 'other_p90_before'] = np.quantile(distances[~mask], 0.90)
                    rate = (distances[mask][vacant] < 0.01).mean() if vacant.any() else np.nan
                    results.at[key, prefix + 'residual_before'] = rate
        if start % 80 == 0:
            print('Routed original shapes:', start + len(group), '/', len(sources), flush=True)
    return results.reset_index()



@torch.inference_mode()
def evaluate_adaptive(args, folder, frame, fingerprint):
    outputs = args.data_root / 'outputs'
    geometry = args.mode == 'geometry-eval'
    inject = args.mode == 'residual-eval'
    routes = {
        'adaptive-eval': ('detail', 'adaptive', 'pointcloud_ae_detail_e007_gate.pt'),
        'geometry-eval': ('adaptive', 'geometry', GEOMETRY_GATE),
        'residual-eval': ('adaptive', 'residual', RESIDUAL_ADAPTER),
        'allocation-eval': ('residual', 'allocation', ALLOCATION_ADAPTER),
        'protected-eval': ('allocation', 'protected', ALLOCATION_ADAPTER),
        'neighborhood-eval': ('allocation', 'neighborhood', ALLOCATION_ADAPTER),
        'multicandidate-eval': ('neighborhood', 'multicandidate', ALLOCATION_ADAPTER),
        'distribution-eval': ('multicandidate', 'distribution', DISTRIBUTION_ADAPTER),
        'connected-eval': ('distribution', 'connected', CONNECTED_ADAPTER),
        'routed-eval': ('distribution', 'routed', CONNECTED_ADAPTER),
    }
    base_name, new_name, filename = routes[args.mode]
    base_file = f'pointcloud_ae_translation_val_d007_{base_name}.csv'
    if base_name == 'detail':
        base_file = 'pointcloud_ae_translation_val_b019_d007.csv'
    prior = pd.read_csv(outputs / base_file, dtype={'model_id': str})
    prior = prior[(prior.ae == base_name) & (prior.epoch == 7)].copy()
    output = (args.output or outputs) / f'pointcloud_ae_translation_val_d007_{new_name}.csv'
    protection = {'allocation': False, 'protected': True, 'neighborhood': 'neighborhood', 'multicandidate': 'multicandidate'}
    if new_name in ('connected', 'routed'):
        model = connected_model(args.data_root, fingerprint, args.device, routed=new_name == 'routed')
    elif new_name == 'distribution':
        model = distribution_model(args.data_root, fingerprint, args.device)
    elif new_name in protection:
        model = allocation_model(args.data_root, fingerprint, args.device, protect_coverage=protection[new_name])
    elif inject:
        model = residual_model(args.data_root, fingerprint, args.device)
    else:
        model = adaptive_model(args.data_root, fingerprint, args.device, geometry=geometry)
    if output.exists():
        results = pd.read_csv(output, dtype={'model_id': str})
    elif new_name == 'routed':
        source = outputs / 'pointcloud_ae_translation_val_d007_connected.csv'
        results = route_translation(args, folder, frame, model, source)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_history(results, output)
    else:
        pair_ids = prior.pair_id
        unchanged = None
        if new_name == 'neighborhood':
            # Relaxing only the post-decode veto cannot change a previously
            # accepted source or edits with zero veto points. Keep whole model
            # groups together so batch composition and source metrics match.
            cached = output.with_name('pointcloud_ae_translation_val_d007_protected.csv')
            if cached.exists():
                previous = pd.read_csv(cached, dtype={'model_id': str})
                if set(previous.pair_id) != set(pair_ids) or not previous.ae.eq('protected').all():
                    raise ValueError('Incompatible protected validation cohort')
                affected = previous.source_assigned_tokens.eq(0) | previous.proposal_new_holes.gt(0)
                affected |= ~previous.status.isin(['ok', 'missing_target', 'missing_context'])
                groups_to_run = previous.model_id.isin(previous.loc[affected, 'model_id'])
                pair_ids = previous.loc[groups_to_run, 'pair_id']
                unchanged = previous[~groups_to_run].copy()
                unchanged['ae'] = new_name
                unchanged['reused_protected'] = True
                print('Reusing unchanged model groups:', unchanged.model_id.nunique(), '| rows:', len(unchanged), flush=True)
        if new_name == 'multicandidate':
            # Re-evaluate the complete model if the unedited source might need a
            # second plan, or if any of its edits had a rejected neighborhood plan.
            affected = prior.source_assigned_tokens.eq(0) | (prior.assigned_tokens.eq(0) & prior.requested_tokens.gt(0))
            affected |= ~prior.status.isin(['ok', 'missing_target', 'missing_context'])
            groups_to_run = prior.model_id.isin(prior.loc[affected, 'model_id'])
            pair_ids = prior.loc[groups_to_run, 'pair_id']
            unchanged = prior[~groups_to_run].drop(columns=['reused_protected'], errors='ignore').copy()
            unchanged['ae'] = new_name
            unchanged['initial_assigned_tokens'] = unchanged.assigned_tokens
            for column in SEARCH_FIELDS[1:]:
                unchanged[column] = np.where(unchanged.status.eq('ok'), 0.0, np.nan)
            unchanged['reused_neighborhood'] = True
            print('Reusing unchanged neighborhood model groups:', unchanged.model_id.nunique(), '| rows:', len(unchanged), flush=True)
        groups = translation_groups(args.data_root, folder, frame, 512, pair_ids)
        results = evaluate_translation_models(args, groups, {new_name: model}, {new_name: 7})
        if unchanged is not None:
            results['reused_neighborhood' if new_name == 'multicandidate' else 'reused_protected'] = False
            results = pd.concat([results, unchanged], ignore_index=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_history(results, output)
    print('Adaptive results:', output, flush=True)
    if new_name in ('distribution', 'connected', 'routed'):
        # Use the exact matched parent rather than an independent CUDA replay.
        prior = results.drop(columns=[k for k in results.columns if k.startswith('parent_')]).copy()
        prior['ae'] = base_name
        for key in results.columns:
            if key.startswith('parent_'):
                prior[key[7:]] = results[key]
        print('Distribution refinements:', results.refined_patches.value_counts(dropna=False).to_dict(), flush=True)
    comparison = pd.concat([prior, results], ignore_index=True)
    if comparison.duplicated(['pair_id', 'ae']).any() or not comparison.groupby('pair_id').size().eq(2).all():
        raise ValueError('Edit IDs do not match')
    print(comparison.groupby(['ae', 'status']).size().to_string(), flush=True)
    comparison['size'] = pd.cut(comparison.target_input_points, [0, 8, 81, 409, 8192])
    comparison['other_change'] = comparison.other_after - comparison.other_before
    comparison['other_abs_change'] = comparison.other_change.abs()
    ok = comparison[comparison.status.eq('ok')]
    paired = ok[ok.groupby('pair_id').ae.transform('nunique').eq(2)]
    fields = ['target_after', 'detail_coverage_01', 'novel_miss_02', 'edited_ae_cd', 'other_after', 'other_p90_after', 'other_change', 'other_abs_change', 'residual_after']
    print(paired.groupby(['size', 'ae'], observed=True)[fields].mean().to_string(), flush=True)
    tiny = paired[paired.target_input_points <= 8].set_index(['ae', 'model_id', 'pair_id'])[fields]
    print(f'1-8 target points | {new_name} minus {base_name}, paired model bootstrap 95% CI', flush=True)
    print(paired_model_intervals(tiny.loc[base_name], tiny.loc[new_name]).to_string(index=False), flush=True)
    if new_name in protection:
        print('Allocated tokens per edited shape:', results.assigned_tokens.value_counts(dropna=False).to_dict(), flush=True)
        old = tiny.loc[base_name].novel_miss_02
        new = tiny.loc[new_name].novel_miss_02
        print('Tiny-part misses, rows=prior and columns=current:', pd.crosstab(old, new).to_string(), flush=True)
    gate_path = args.data_root / 'checkpoints' / filename
    state = torch.load(gate_path, map_location='cpu', weights_only=True)
    if new_name in ('protected', 'neighborhood', 'multicandidate', 'distribution', 'connected', 'routed'):
        # Keep each policy's validation separate from its parent checkpoint.
        # The distribution adapter also has its own trained weights.
        val_path = output.with_name(f'pointcloud_ae_d007_{new_name}_validation.csv')
        if val_path.exists():
            table = pd.read_csv(val_path)
        else:
            if not args.device.startswith('cuda') or not torch.cuda.is_bf16_supported():
                raise RuntimeError('Paired original reconstruction validation requires CUDA BF16')
            val_data = CloudDataset(folder, choose_validation(frame, 512))
            metrics, score = validate(model, val_data, args, amp=True)
            previous_validation = None
            if new_name in ('multicandidate', 'distribution', 'connected', 'routed'):
                previous_validation = pd.read_csv(outputs / f'pointcloud_ae_d007_{base_name}_validation.csv')
                previous_validation = previous_validation[previous_validation.ae.eq(base_name)].set_index('source')
            records = []
            for name, stats in metrics.items():
                if previous_validation is not None:
                    reference = previous_validation.loc[name, list(stats)].to_dict()
                    ref_score = previous_validation.at[name, 'score']
                else:
                    reference = state['validation']['metrics'][name]
                    ref_score = state['validation']['selection_score']
                if stats['samples'] != reference['samples']:
                    raise ValueError('Original reconstruction validation count changed')
                records.append(dict(ae=base_name, source=name, score=ref_score, **reference))
                records.append(dict(ae=new_name, source=name, score=score, **stats))
            table = pd.DataFrame(records)
            save_history(table, val_path)
        print('Paired original reconstruction validation:', table.to_string(index=False), flush=True)
        return
    if 'validation' not in state and args.device.startswith('cuda') and torch.cuda.is_bf16_supported():
        val_data = CloudDataset(folder, choose_validation(frame, 512))
        metrics, score = validate(model, val_data, args, amp=True)
        state['validation'] = dict(metrics=metrics, selection_score=score, amp=True)
        atomic_save(state, gate_path)
    print('Matched original reconstruction validation:', state.get('validation'), flush=True)


def cooperative_model(root, fingerprint, device):
    folder = root / 'checkpoints'
    if hashlib.sha256((folder / CONNECTED_ADAPTER).read_bytes()).hexdigest() != CONNECTED_SHA:
        raise ValueError('Connected checkpoint changed')
    saved = torch.load(folder / COOPERATIVE_ADAPTER, map_location='cpu', weights_only=True)
    cfg = saved['configuration']
    if (cfg['protocol'] != COOPERATIVE_PROTOCOL or cfg['manifest_sha256'] != fingerprint
            or cfg['parent_sha256'] != CONNECTED_SHA or saved['seen'] != cfg['samples']
            or saved['step'] != cfg['steps'] or saved['shards_done'] != len(cfg['shards'])):
        raise ValueError('Incomplete or incompatible cooperative checkpoint')
    model = connected_model(root, fingerprint, device)
    model.cooperation = CooperativePatches().to(device)
    model.cooperation.load_state_dict(saved['distribution'], strict=True)
    return model.requires_grad_(False).eval()


def cooperative_metrics(task):
    """Fixed moved GT for both predictions. Segmentation is only used here and to build the input."""
    from scipy.spatial import cKDTree
    record, ref, edited, mask, source, old, new, donor, n = task
    displaced = edited[mask]
    region = cKDTree(ref).query(displaced)[0] > 0.02
    vacated = cKDTree(edited).query(ref[mask])[0] > 0.02
    voxel = np.floor((displaced.astype(np.float64) + 1.0) / 0.05).astype(np.int32)
    volume = len(np.unique(voxel, axis=0))
    centered = displaced - displaced.mean(axis=0, dtype=np.float64)
    eig = np.linalg.eigvalsh(centered.T @ centered)
    ratio = eig[0] / max(eig.sum(), 1e-12)
    record.update(target_cells=volume, axis_fraction=ratio, complex_part=volume >= 12 and ratio >= 0.02,
                  novel_points=int(region.sum()), vacated_points=int(vacated.sum()))
    _, cells, counts = np.unique(voxel[region], axis=0, return_inverse=True, return_counts=True)
    cells = cells.ravel()
    reference = cKDTree(edited[:n])
    for index, (prefix, pred) in enumerate([('parent_', old), ('', new)]):
        tree = cKDTree(pred)
        dist = tree.query(edited)[0]
        target = dist[mask]
        detail = dist[n:][mask[n:]]
        novel = target[region]
        other = dist[~mask]
        original, baseline = source[index]
        covered = np.bincount(cells, weights=(novel < 0.02).astype(np.float64)) if len(novel) else None
        values = dict(
            edited_ae_cd=0.5 * (dist[:n].mean() + reference.query(pred)[0].mean()),
            target_after=target.mean(), target_p90=np.quantile(target, 0.90),
            target_coverage_02=(target < 0.02).mean(),
            other_after=other.mean(), other_p90_after=np.quantile(other, 0.90),
            detail_coverage_01=(detail < 0.01).mean() if len(detail) else np.nan,
            detail_coverage_02=(detail < 0.02).mean() if len(detail) else np.nan,
            novel_error=novel.mean() if len(novel) else np.nan,
            novel_coverage_01=(novel < 0.01).mean() if len(novel) else np.nan,
            novel_coverage_02=(novel < 0.02).mean() if len(novel) else np.nan,
            novel_cell_coverage_02=(covered * 2 >= counts).mean() if len(novel) else np.nan,
            novel_empty_cells_02=(covered == 0).mean() if len(novel) else np.nan,
            novel_miss_02=int(novel.min() >= 0.02) if len(novel) else np.nan,
            residual_after=(tree.query(ref[mask][vacated])[0] < 0.01).mean() if vacated.any() else np.nan,
            target_before=original.query(displaced)[0].mean(), other_before=baseline[~mask].mean(),
            other_p90_before=np.quantile(baseline[~mask], 0.90),
            residual_before=(baseline[mask][vacated] < 0.01).mean() if vacated.any() else np.nan)
        record.update({prefix + key: val for key, val in values.items()})
    # Do not equate the number of new slots with how many actually landed on the part.
    record['target_patches'] = 0
    if region.any() and len(donor):
        extra = new.reshape(256, 32, 3)[donor]
        hit = cKDTree(displaced[region]).query(extra)[0] < 0.02
        record['target_patches'] = int(hit.any(axis=1).sum())
    return record


@torch.inference_mode()
def cooperative_groups(args, folder, frame, model, prior):
    """Build the routed parent once; tests can supply the exact cached latent pairs."""
    for ref, n, targets in translation_groups(args.data_root, folder, frame, 512, prior.index):
        names = []
        masks = []
        clouds = [ref[:n]]
        for row, mask in targets:
            if not mask[:n].any() or mask[:n].all():
                continue
            edited = ref[:n].copy()
            edited[mask[:n], int(row.axis)] += float(row.amount)
            names.append(row.pair_id)
            masks.append(torch.from_numpy(mask.copy()))
            clouds.append(edited)
        blocks = []
        for batch in torch.from_numpy(np.stack(clouds)).to(args.device).split(args.batch_size):
            weights = model.aggregation_weights(batch)
            initial = DetailPointCloudAutoencoder.encode(model, batch, weights)
            latent = initial + model.local_residual(batch, model.decode(initial), initial, weights)
            z, _, _, slots, active = model.token_allocator.reallocate(model, batch, latent, weights, return_pair=True)
            blocks.append((z.cpu(), model.decode(z).float().cpu(), slots.cpu(), active.cpu()))
        data = [torch.cat(items) for items in zip(*blocks)]
        yield targets[0][0].model_id, torch.from_numpy(ref), names, masks, *data


@torch.inference_mode()
def evaluate_cooperative(args, folder, frame, fingerprint, cached=None, observer=None):
    from concurrent.futures import ThreadPoolExecutor
    from scipy.spatial import cKDTree
    outputs = args.data_root / 'outputs'
    parent = outputs / 'pointcloud_ae_translation_val_d007_routed.csv'
    prior = pd.read_csv(parent, dtype={'model_id': str}).set_index('pair_id')
    if not prior.index.is_unique or not prior.ae.eq('routed').all():
        raise ValueError('Unknown validation cohort')
    model = cooperative_model(args.data_root, fingerprint, args.device)
    output = (args.output or outputs) / 'pointcloud_ae_translation_val_d007_cooperative.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        groups = cooperative_groups(args, folder, frame, model, prior) if cached is None else cached
        records = []
        fields = ['model_id', 'category', 'target_part', 'variant', 'axis', 'amount',
                  'target_input_points', 'target_input_fraction', 'target_detail_points', 'epoch', 'status']
        for key, meta in prior[~prior.status.eq('ok')].iterrows():
            records.append(dict(meta[fields].to_dict(), pair_id=key, ae='cooperative'))
        pending = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for number, (uid, reference, names, masks, z, original, slots, active) in enumerate(groups, 1):
                ref = reference.numpy()
                n = 8192
                entries = prior.loc[names, fields]
                if not entries.model_id.eq(uid).all() or len(z) != len(names) + 1:
                    raise ValueError('Invalid paired state')
                edited = [ref]
                for key, m in zip(names, masks):
                    row = entries.loc[key]
                    x = ref.copy()
                    x[m.numpy(), int(row.axis)] += float(row.amount)
                    edited.append(x)
                inputs = torch.from_numpy(np.stack([x[:n] for x in edited]))
                chunks = []
                for start in range(0, len(z), args.batch_size):
                    s = slice(start, start + args.batch_size)
                    batch = [item[s].to(args.device) for item in (inputs, z, original, slots, active)]
                    result, log, ids, used = model.cooperation.complete(model, *batch)
                    pred = model.decode(result).float()
                    chunks.append([v.cpu() for v in (pred, log, ids, used)])
                pred, logs, donors, selected = [torch.cat(items).numpy() for items in zip(*chunks)]
                base = original.numpy()
                valid = np.isfinite(base).all((1, 2)) & np.isfinite(pred).all((1, 2))
                source = []
                if valid[0]:
                    for cloud in [base[0], pred[0]]:
                        tree = cKDTree(cloud)
                        source.append((tree, tree.query(ref)[0]))
                for j, (name, m) in enumerate(zip(names, masks), 1):
                    record = dict(entries.loc[name].to_dict(), pair_id=name, ae='cooperative')
                    if not valid[0] or not valid[j]:
                        record['status'] = 'nonfinite_original' if not valid[0] else 'nonfinite_edited'
                        records.append(record)
                        continue
                    ids = donors[j, selected[j]]
                    record.update(zip(('requested_patches', 'extra_patches', 'residual_gain', 'proposal_cd_delta',
                                       'proposal_drift', 'proposal_disconnected'), logs[j].tolist()))
                    if observer is not None:
                        observer(name, ref, m.numpy(), base[j], pred[j], ids)
                    task = (record, ref, edited[j], m.numpy(), source, base[j], pred[j], ids, n)
                    pending.append(pool.submit(cooperative_metrics, task))
                if len(pending) > 48 or number % 50 == 0 or number == 1:
                    records.extend(task.result() for task in pending)
                    pending.clear()
                if number % 50 == 0 or number == 1:
                    progress = pd.DataFrame(records)
                    print('Models', number, '| edits', len(records), '| multi', progress.extra_patches.ge(2).sum(),
                          '| missed', progress.parent_novel_miss_02.sum(), progress.novel_miss_02.sum(),
                          '| coverage', progress.parent_novel_coverage_01.mean(), progress.novel_coverage_01.mean(), flush=True)
            records.extend(task.result() for task in pending)
        results = pd.DataFrame(records)
        if results.pair_id.duplicated().any() or set(results.pair_id) != set(prior.index):
            raise ValueError('Incomplete paired validation')
        save_history(results, output)
    else:
        results = pd.read_csv(output, dtype={'model_id': str})
    print('Paired translation evaluation:', output, results.status.value_counts().to_dict(), flush=True)
    keys = ['target_after', 'target_p90', 'detail_coverage_01', 'novel_coverage_01', 'novel_cell_coverage_02',
            'novel_miss_02', 'edited_ae_cd', 'other_after', 'other_p90_after', 'residual_after']
    for title, test in [('all', results.status.eq('ok')), ('complex', results.complex_part.eq(True))]:
        subset = results[test].set_index(['model_id', 'pair_id'])
        old = subset[['parent_' + k for k in keys]].rename(columns=lambda k: k[7:])
        print(title, paired_model_intervals(old, subset[keys]).to_string(index=False), flush=True)
    validation = output.with_name('pointcloud_ae_d007_cooperative_validation.csv')
    if not validation.exists():
        if not args.device.startswith('cuda') or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Use the same BF16 validation protocol as the parent')
        previous = pd.read_csv(outputs / 'pointcloud_ae_d007_routed_validation.csv')
        previous = previous[previous.ae.eq('routed')]
        metrics, score = validate(model, CloudDataset(folder, choose_validation(frame, 512)), args, amp=True)
        rows = previous.to_dict('records')
        for name, stats in metrics.items():
            if previous.set_index('source').at[name, 'samples'] != stats['samples']:
                raise ValueError('Validation split changed')
            rows.append(dict(ae='cooperative', source=name, score=score, **stats))
        save_history(rows, validation)
    print('Originals:', pd.read_csv(validation).to_string(index=False), flush=True)



def main():
    parser = argparse.ArgumentParser(description='Stage 0 point cloud autoencoder')
    parser.add_argument('--mode', choices=['train', 'preview', 'edit-preview', 'translation-eval', 'tiny-part-eval', 'adaptive-fit', 'adaptive-eval', 'geometry-fit', 'geometry-eval', 'residual-fit', 'residual-eval', 'allocation-fit', 'allocation-eval', 'protected-eval', 'neighborhood-eval', 'multicandidate-eval', 'distribution-fit', 'distribution-eval', 'connected-fit', 'connected-eval', 'routed-eval', 'cooperative-fit', 'cooperative-eval', 'check'], required=True)
    parser.add_argument('--stop-after-shards', type=int, default=None)
    parser.add_argument('--data-root', type=Path, default=Path(r'F:\LatentFieldEditor'))
    parser.add_argument('--architecture', choices=['baseline', 'detail'], default='baseline')
    parser.add_argument('--from-scratch', action='store_true')
    parser.add_argument('--expected-source-epoch', type=int, default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--stop-after-epoch', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--loss-points', type=int, default=4096)
    parser.add_argument('--distance-chunk', type=int, default=512)
    parser.add_argument('--val-per-source', type=int, default=512)
    parser.add_argument('--consistency-every', type=int, default=4)
    parser.add_argument('--consistency-weight', type=float, default=0.02)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--checkpoint', choices=['best', 'last'], default='best')
    parser.add_argument('--preview-partnet', type=int, default=4)
    parser.add_argument('--preview-cap3d', type=int, default=2)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--edit-models', type=int, default=64)
    parser.add_argument('--edit-previews', type=int, default=2)
    args = parser.parse_args()
    configure_architecture(args)
    if args.from_scratch and args.architecture != 'detail':
        parser.error('--from-scratch is only for the detail architecture')
    if args.edit_models < 1 or args.edit_previews < 0:
        parser.error('Invalid edited preview counts')
    if min(args.batch_size, args.epochs, args.loss_points, args.distance_chunk, args.save_every, args.patience) < 1 or args.workers < 0 or args.val_per_source < 0 or not 1 <= args.loss_points <= 8192 or args.lr <= 0 or args.consistency_every < 0 or args.consistency_weight < 0:
        parser.error('Invalid training options')
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs:
        parser.error('Invalid stop epoch')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    args.data_root = args.data_root.resolve()
    folder = args.data_root / 'outputs/pointcloud_autoencoder'
    frame, fingerprint = load_manifest(folder)
    print('Entry:', Path(__file__).resolve(), '| Mode:', args.mode, flush=True)
    print('Dataset:', folder, '| Counts:', frame.groupby(['source', 'split']).size().to_dict(), flush=True)
    torch.set_float32_matmul_precision('highest')
    if args.mode == 'train':
        train(args, folder, frame, fingerprint)
    elif args.mode == 'preview':
        preview(args, folder, frame, fingerprint)
    elif args.mode == 'edit-preview':
        edit_preview(args, folder, frame, fingerprint)
    elif args.mode == 'translation-eval':
        translation_eval(args, folder, frame, fingerprint)
    elif args.mode == 'tiny-part-eval':
        tiny_part_eval(args, folder, frame, fingerprint)
    elif args.mode == 'adaptive-fit':
        fit_adaptive(args, folder, frame, fingerprint)
    elif args.mode in ('connected-fit', 'cooperative-fit'):
        fit_connected(args, folder, frame, fingerprint)
    elif args.mode == 'cooperative-eval':
        evaluate_cooperative(args, folder, frame, fingerprint)
    elif args.mode in ('allocation-fit', 'distribution-fit'):
        fit_allocation(args, folder, frame, fingerprint)
    elif args.mode in ('geometry-fit', 'residual-fit'):
        fit_geometry_gate(args, folder, frame, fingerprint)
    elif args.mode in ('adaptive-eval', 'geometry-eval', 'residual-eval', 'allocation-eval', 'protected-eval', 'neighborhood-eval', 'multicandidate-eval', 'distribution-eval', 'connected-eval', 'routed-eval'):
        evaluate_adaptive(args, folder, frame, fingerprint)
    else:
        model = MODEL_CLASS(**ARCHITECTURE)
        print('Protocol:', PROTOCOL, '| Parameters:', sum(p.numel() for p in model.parameters()), flush=True)
        for source, group in frame.groupby('source'):
            item = CloudDataset(folder, group.head(1))[0]
            print(source, item['points'].shape, item['detail'].shape, flush=True)
if __name__ == '__main__':
    main()
