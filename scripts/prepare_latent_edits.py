import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.pointcloud_autoencoder import PointCloudAutoencoder
PROTOCOL = 'stage_a_pointcloud_latents_256x96_v1'
DATA_PROTOCOL = 'stage0_surface_8192_detail2048_v1'
AE_PROTOCOL = 'stage0_voxel_query_folding_256x96_v1'
VARIANTS = ('enlarge', 'shrink', 'rotate_positive', 'rotate_negative', 'translate_positive', 'translate_negative', 'remove')
OPERATIONS = dict(zip(VARIANTS, ('scale', 'scale', 'rotate', 'rotate', 'translate', 'translate', 'remove')))
FIELDS = ['pair_id', 'base_pair_id', 'model_id', 'category', 'target_part', 'instruction', 'instruction_alt', 'split', 'operation', 'variant', 'axis', 'amount', 'target_obj_ids', 'pivot_x', 'pivot_y', 'pivot_z', 'pc_shard', 'pc_row', 'latent_shard', 'original_row', 'edited_row', 'target_input_points', 'target_detail_points', 'edited_input_points', 'delta_l2', 'near_zero', 'field_status']
FAIL_FIELDS = ['pair_id', 'base_pair_id', 'model_id', 'split', 'operation', 'variant', 'reason']
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    tmp.replace(path)
def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
def transform_points(points, mask, operation, axis, amount, pivot):
    result = np.array(points, dtype=np.float32, copy=True)
    if operation == 'remove':
        return result[~mask]
    if operation == 'scale':
        result[mask] = pivot + amount * (result[mask] - pivot)
    elif operation == 'rotate':
        result[mask] = pivot + Rotation.from_rotvec(np.eye(3)[axis] * np.deg2rad(amount)).apply(result[mask] - pivot)
    elif operation == 'translate':
        result[mask, axis] += amount
    else:
        raise ValueError(operation)
    return result
def load_encoder(root, pc_hash, device, expected_epoch):
    source = root / 'checkpoints/pointcloud_ae_best.pt'
    frozen = root / 'checkpoints/pointcloud_ae_stage_a.pt'
    path = frozen if frozen.exists() else source
    saved = torch.load(path, map_location='cpu', weights_only=True)
    epoch = int(saved['epoch'])
    if saved['configuration']['protocol'] != AE_PROTOCOL or saved['manifest_sha256'] != pc_hash or saved.get('next_batch', 0) != 0:
        raise RuntimeError('Incompatible Stage 0 checkpoint or pointcloud manifest')
    if expected_epoch is not None and epoch != expected_epoch:
        raise RuntimeError(f'Expected epoch {expected_epoch}, found epoch {epoch}: {path}')
    arch = saved['configuration']['architecture']
    if (arch['tokens'], arch['latent_dim']) != (256, 96):
        raise ValueError(f'Unexpected latent architecture: {arch}')
    model = PointCloudAutoencoder(**arch)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    model.to(device).eval().requires_grad_(False)
    if not frozen.exists():
        tmp = frozen.with_suffix('.tmp')
        shutil.copyfile(source, tmp)
        if sha256(tmp) != sha256(source):
            raise RuntimeError('Stage 0 checkpoint changed during copy')
        tmp.replace(frozen)
    print('Frozen AE:', frozen, '| Epoch:', epoch, flush=True)
    return model, frozen, epoch
@torch.inference_mode()
def encode_clouds(model, clouds, device, batch_size):
    result = np.empty((len(clouds), model.tokens, model.latent_dim), dtype=np.float32)
    by_size = {}
    for i, cloud in enumerate(clouds):
        if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) == 0 or not np.isfinite(cloud).all():
            raise ValueError('Invalid input cloud')
        by_size.setdefault(len(cloud), []).append(i)
    for indices in by_size.values():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            tensor = torch.from_numpy(np.stack([clouds[i] for i in batch])).to(device)
            latent = model.encode(tensor).float().cpu().numpy()
            if not np.isfinite(latent).all():
                raise RuntimeError('Non-finite encoded latent')
            result[batch] = latent
    return result
def read_plans(root, folder):
    pc = pd.read_csv(folder / 'manifest.csv', dtype={'model_id': str}, keep_default_na=False)
    pc = pc[pc['source'] == 'partnet'].copy()
    pc['shard'] = pc['shard'].str.replace('\\', '/', regex=False)
    if pc.empty or pc['model_id'].duplicated().any():
        raise ValueError('Invalid PartNet pointcloud manifest')
    base = root / 'outputs/partnet_four_operations'
    edit_file = base / 'deformation_manifest.csv'
    alt_file = base / 'training_manifest.csv'
    cols = ['pair_id', 'model_id', 'category', 'target_part', 'instruction', 'operation', 'variant', 'axis', 'amount', 'split', 'target_obj_ids']
    edits = pd.read_csv(edit_file, usecols=cols, dtype={'pair_id': str, 'model_id': str}, keep_default_na=False)
    alt = pd.read_csv(alt_file, usecols=['pair_id', 'instruction_alt'], dtype=str, keep_default_na=False).set_index('pair_id')['instruction_alt']
    if not alt.index.is_unique or edits['pair_id'].duplicated().any():
        raise ValueError('Duplicate edit pair ID')
    edits['instruction_alt'] = edits['pair_id'].map(alt).fillna(edits['instruction'])
    edits.loc[edits['instruction_alt'].eq(''), 'instruction_alt'] = edits.loc[edits['instruction_alt'].eq(''), 'instruction']
    edits['base_pair_id'] = [p[:-(len(v) + 1)] for p, v in zip(edits['pair_id'], edits['variant'])]
    if any(v not in OPERATIONS or OPERATIONS[v] != op or not p.endswith('_' + v) for p, v, op in zip(edits['pair_id'], edits['variant'], edits['operation'])):
        raise ValueError('Invalid edit variants')
    if not edits['model_id'].isin(pc['model_id']).all():
        raise ValueError('Missing source model in Stage 0 pointcloud manifest')
    split_map = pc.set_index('model_id')['split']
    if not edits['split'].eq(edits['model_id'].map(split_map)).all():
        raise ValueError('Model split mismatch')
    if edits.groupby('base_pair_id')['variant'].nunique().ne(7).any() or edits.groupby('base_pair_id').size().ne(7).any():
        raise ValueError('Original edit manifest must contain complete seven-variant groups')
    return pc, edits, edit_file, alt_file
def build_shard(source, destination, shard_name, source_rows, groups, model, device, batch_size, configuration_hash):
    marker = destination / 'metadata.json'
    planned = sum(len(groups.get_group(uid)) for uid in source_rows['model_id'])
    if destination.exists():
        info = json.loads(marker.read_text(encoding='utf-8'))
        if info['configuration_hash'] != configuration_hash or info['planned'] != planned:
            raise RuntimeError(f'Shard protocol mismatch: {destination}')
        if any(not (destination / name).is_file() for name in ('z_original.npy', 'z_edited.npy', 'records.csv', 'failures.csv')):
            raise RuntimeError(f'Incomplete completed shard: {destination}')
        return info, True
    meta = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    if meta['protocol'] != DATA_PROTOCOL:
        raise ValueError(f'Pointcloud protocol mismatch: {source}')
    points = np.load(source / 'points.npy', mmap_mode='r', allow_pickle=False)
    labels = np.load(source / 'labels.npy', mmap_mode='r', allow_pickle=False)
    detail_labels = np.load(source / 'detail_labels.npy', mmap_mode='r', allow_pickle=False)
    if points.shape != (len(meta['samples']), 8192, 3) or labels.shape != points.shape[:2] or detail_labels.shape != (len(points), 2048):
        raise ValueError(f'Invalid shard arrays: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    original = np.lib.format.open_memmap(tmp / 'z_original.npy', mode='w+', dtype=np.float32, shape=(len(points), 256, 96))
    edited = np.lib.format.open_memmap(tmp / 'z_edited.npy', mode='w+', dtype=np.float32, shape=(planned, 256, 96))
    records, failures = [], []
    cursor = 0
    for loc in tqdm(source_rows.itertuples(index=False), total=len(source_rows), desc=shard_name, leave=False, mininterval=5):
        uid = str(loc.model_id)
        index = int(loc.row)
        item = meta['samples'][index]
        if str(item['model_id']) != uid or str(item['split']) != loc.split:
            raise ValueError(f'Model row mismatch: {uid}')
        p = np.array(points[index], dtype=np.float32, copy=True)
        label = np.asarray(labels[index])
        detail_label = np.asarray(detail_labels[index])
        part_ids = list(map(str, item['part_ids']))
        part_bounds = np.asarray(item['part_bounds'], dtype=np.float32)
        z0 = encode_clouds(model, [p], device, batch_size)[0]
        original[index] = z0
        for base_id, group in groups.get_group(uid).groupby('base_pair_id', sort=True):
            target_ids = set(map(str, json.loads(group.iloc[0]['target_obj_ids'])))
            if any(set(map(str, json.loads(value))) != target_ids for value in group['target_obj_ids']):
                raise ValueError(f'Inconsistent target IDs: {base_id}')
            selected = [i for i, value in enumerate(part_ids) if value in target_ids]
            mask = np.isin(label, selected)
            detail_mask = np.isin(detail_label, selected)
            reason = 'target_ids_missing' if not target_ids or not target_ids.issubset(set(part_ids)) else 'target_or_context_missing_from_input' if not mask.any() or mask.all() else ''
            if reason:
                for row in group.itertuples(index=False):
                    failures.append({'pair_id': row.pair_id, 'base_pair_id': base_id, 'model_id': uid, 'split': row.split, 'operation': row.operation, 'variant': row.variant, 'reason': reason})
                continue
            bounds = part_bounds[selected]
            pivot = (bounds[:, 0].min(axis=0) + bounds[:, 1].max(axis=0)) / 2
            rows = list(group.set_index('variant').loc[list(VARIANTS)].reset_index().itertuples(index=False))
            clouds = [transform_points(p, mask, row.operation, int(row.axis), float(row.amount), pivot) for row in rows]
            zs = encode_clouds(model, clouds, device, batch_size)
            for row, cloud, z_e in zip(rows, clouds, zs):
                edited[cursor] = z_e
                norm = float(np.linalg.norm(z_e - z0))
                records.append({'pair_id': row.pair_id, 'base_pair_id': base_id, 'model_id': uid, 'category': row.category, 'target_part': row.target_part, 'instruction': row.instruction, 'instruction_alt': row.instruction_alt, 'split': row.split, 'operation': row.operation, 'variant': row.variant, 'axis': int(row.axis), 'amount': float(row.amount), 'target_obj_ids': row.target_obj_ids, 'pivot_x': float(pivot[0]), 'pivot_y': float(pivot[1]), 'pivot_z': float(pivot[2]), 'pc_shard': shard_name, 'pc_row': index, 'latent_shard': shard_name, 'original_row': index, 'edited_row': cursor, 'target_input_points': int(mask.sum()), 'target_detail_points': int(detail_mask.sum()), 'edited_input_points': len(cloud), 'delta_l2': norm, 'near_zero': int(norm <= 1e-6), 'field_status': 'success'})
                cursor += 1
    original.flush()
    edited.flush()
    del original, edited
    write_csv(tmp / 'records.csv', records, FIELDS)
    write_csv(tmp / 'failures.csv', failures, FAIL_FIELDS)
    info = {'configuration_hash': configuration_hash, 'planned': planned, 'successful': len(records), 'failed': len(failures), 'models': len(source_rows)}
    if info['successful'] + info['failed'] != planned:
        raise RuntimeError(f'Unexpected record count: {shard_name}')
    atomic_json(tmp / 'metadata.json', info)
    tmp.replace(destination)
    return info, False
def collect(output, destinations):
    counts, zero, reasons = Counter(), Counter(), Counter()
    instructions = set()
    delta_min, delta_max, delta_sum, n = float('inf'), 0.0, 0.0, 0
    for filename, fields in [('training_manifest.csv', FIELDS), ('failures.csv', FAIL_FIELDS)]:
        tmp = output / (filename + '.tmp')
        local_name = 'records.csv' if filename == 'training_manifest.csv' else 'failures.csv'
        with tmp.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for destination in destinations:
                with (destination / local_name).open('r', newline='', encoding='utf-8-sig') as src:
                    for row in csv.DictReader(src):
                        writer.writerow(row)
                        if local_name == 'records.csv':
                            key = (row['split'], row['operation'])
                            counts[key] += 1
                            zero[key] += int(row['near_zero'])
                            instructions.update([row['instruction'], row['instruction_alt']])
                            value = float(row['delta_l2'])
                            delta_min, delta_max, delta_sum, n = min(delta_min, value), max(delta_max, value), delta_sum + value, n + 1
                        else:
                            reasons[row['reason']] += 1
        tmp.replace(output / filename)
    return counts, zero, reasons, instructions, {'min': delta_min, 'mean': delta_sum / max(n, 1), 'max': delta_max}

def acceptance_plan(root, frame, training):
    from scripts.train_autoencoder import choose_validation
    output = root / 'outputs'
    pc = frame[(frame.source == 'partnet') & (frame.split == 'val')].set_index('model_id')
    exclude = set(choose_validation(pc.reset_index(), 512).model_id)
    for epoch in ('epoch_003', 'epoch_007'):
        for stem, filename in [('preview', 'preview_summary.csv'), ('edit_preview', 'edit_summary.csv')]:
            path = output / f'pointcloud_autoencoder_detail_{stem}' / epoch / filename
            samples = pd.read_csv(path, dtype={'model_id': str})
            exclude.update(samples.model_id)
            if epoch == 'epoch_007' and stem == 'edit_preview':
                historical = samples.set_index('pair_id')
    prior = pd.read_csv(output / 'pointcloud_ae_translation_val_d007_cooperative.csv',
                        dtype={'model_id': str}).set_index('pair_id')
    exclude.update(prior.model_id)
    tiny = prior.loc[prior.target_input_points.between(1, 8) & prior.variant.eq('translate_positive')]
    columns = ['model_id', 'category', 'target_part', 'target_obj_ids', 'pair_id', 'split',
               'operation', 'variant', 'axis', 'amount']
    plans = pd.read_csv(training, usecols=columns, dtype={'model_id': str}, keep_default_na=False)
    plans = plans[plans.split.eq('val') & plans.model_id.isin(pc.index)].copy()
    plans['base'] = [k.removesuffix('_' + v) for k, v in zip(plans.pair_id, plans.variant)]
    pool = plans[plans.variant.eq('remove') & ~plans.model_id.isin(exclude)]
    held = pool.sample(frac=1, random_state=1214).drop_duplicates('model_id').head(256)
    cohorts = dict.fromkeys(held.base, 'heldout')
    cohorts.update(dict.fromkeys([p.removesuffix('_remove') for p in historical.index if p.endswith('_remove')], 'preview'))
    cohorts.update(dict.fromkeys([p.removesuffix('_translate_positive') for p in tiny.index], 'tiny'))
    chosen = plans[plans.base.isin(cohorts)].copy()
    chosen['cohort'] = chosen.base.map(cohorts)
    if (len(held) != 256 or len(chosen) != 7 * len(cohorts) or chosen.pair_id.duplicated().any()
            or set(chosen[chosen.cohort.eq('preview')].pair_id) != set(historical.index)
            or chosen.groupby('model_id').cohort.nunique().max() != 1):
        raise ValueError('Acceptance cohort mismatch')
    chosen = chosen.join(pc[['shard', 'row']], on='model_id')
    print(chosen.groupby('cohort').agg({'model_id': 'nunique', 'base': 'nunique', 'pair_id': 'size'}), flush=True)
    return chosen.sort_values(['shard', 'row', 'base']), prior


def acceptance_inputs(path, groups):
    meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    if meta['protocol'] != DATA_PROTOCOL:
        raise ValueError('Invalid shard protocol')
    arrays = [np.load(path / f'{key}.npy', mmap_mode='r', allow_pickle=False)
              for key in ('points', 'detail_points', 'labels', 'detail_labels')]
    for base, group in groups.groupby('base', sort=False):
        rows = list(group.set_index('variant').loc[list(VARIANTS)].reset_index().itertuples(index=False))
        first = rows[0]
        index = int(first.row)
        item = meta['samples'][index]
        ids = list(map(str, item['part_ids']))
        targets = set(map(str, json.loads(first.target_obj_ids)))
        if (str(item['model_id']) != first.model_id or item['split'] != 'val' or len(rows) != 7
                or any(r.operation != OPERATIONS[r.variant] or set(map(str, json.loads(r.target_obj_ids))) != targets
                       for r in rows)):
            raise ValueError(f'Inconsistent edit group: {base}')
        selected = [i for i, uid in enumerate(ids) if uid in targets]
        ref = np.concatenate([a[index] for a in arrays[:2]])
        mask = np.isin(np.concatenate([a[index] for a in arrays[2:]]), selected)
        n = len(arrays[0][index])
        if n != 8192 or len(ref) != 10240:
            raise ValueError('Unexpected point count')
        reason = ''
        if not targets or not targets.issubset(ids):
            reason = 'missing_ids'
        elif not mask[:n].any():
            reason = 'missing_target'
        elif mask[:n].all():
            reason = 'missing_context'
        if reason:
            yield rows, ref, mask, None, None, reason
            continue
        bounds = np.asarray(item['part_bounds'], dtype=np.float32)[selected]
        pivot = (bounds[:, 0].min(0) + bounds[:, 1].max(0)) / 2
        edited = [transform_points(ref, mask, r.operation, int(r.axis), float(r.amount), pivot) for r in rows]
        # Only the retained main points enter Remove. Keep the unpadded surface for CD.
        retained = ref[:n][~mask[:n]]
        seed = int(hashlib.sha256(base.encode()).hexdigest()[:8], 16)
        order = np.random.default_rng(seed).permutation(len(retained))
        removal = retained[np.resize(order, n)]
        inputs = np.stack([ref[:n]] + [x[:n] for x in edited[:-1]] + [removal])
        yield rows, ref, mask, edited, inputs, reason


def latent_stability(record, j, z, pre, assignments):
    def compare(latents):
        delta = latents[:, j] - latents[:, 0]
        magnitudes = np.linalg.norm(delta.reshape(2, -1), axis=1)
        scale = float(magnitudes[0])
        if magnitudes.min() < 1e-6:
            return scale, np.nan, np.nan
        cosine = np.sum(delta[0] * delta[1]) / np.prod(magnitudes)
        return scale, float(np.clip(cosine, -1, 1)), float(np.linalg.norm(delta[0] - delta[1]) / scale)
    norm, cosine, jitter = compare(z)
    first, stable, drift = compare(pre)
    changed = assignments[0] ^ assignments[1]
    reassigned = assignments[0, 0] ^ assignments[0, j]
    energy = np.square(z[0, j] - z[0, 0]).sum(axis=1)
    record.update(delta_l2=norm, delta_cos=cosine, relative_noise=jitter, pre_delta_l2=first,
                  pre_delta_cos=stable, pre_relative_noise=drift, source_slots=int(assignments[0, 0].sum()),
                  edited_slots=int(assignments[0, j].sum()), changed_slots=int(reassigned.sum()),
                  changed_energy=energy[reassigned].sum() / max(energy.sum(), 1e-12),
                  source_order_flips=int(changed[0].sum()), edited_order_flips=int(changed[j].sum()))


def acceptance_extent(record, ref, mask, edited):
    """Measure coordinates in the source frame, without clipping or rescaling."""
    from scipy.spatial import cKDTree
    record['source_max_abs'] = float(np.abs(ref).max())
    record['edited_max_abs'] = float(np.abs(edited).max())
    if record['operation'] != 'remove':
        radii = np.abs(edited[mask]).max(axis=1)
        record['target_max_abs'] = float(radii.max())
        record['target_outside_fraction'] = float((radii > 1.0).mean())
    if record['cohort'] == 'tiny' and record['operation'] == 'translate':
        src = ref[:8192]
        gt = edited[:8192]
        record['input_cd'] = 0.5 * (cKDTree(gt).query(src)[0].mean() + cKDTree(src).query(gt)[0].mean())


def acceptance_geometry(record, ref, edited, mask, source, parent, prediction, donors):
    from scipy.spatial import cKDTree
    from scripts.train_autoencoder import cooperative_metrics
    n = 8192
    src = ref[:n]
    removal = record['operation'] == 'remove'
    gt = src[~mask[:n]] if removal else edited[:n]
    gt_tree = cKDTree(gt)
    record['input_cd'] = 0.5 * (gt_tree.query(src)[0].mean() + cKDTree(src).query(gt)[0].mean())
    if not removal:
        return cooperative_metrics((record, ref, edited, mask, source, parent, prediction, donors, n))
    old = ref[mask]
    vacated = old[cKDTree(edited).query(old)[0] > 0.02]
    record['vacated_points'] = len(vacated)
    for (original, dist), prefix, pred in zip(source, ['parent_', ''], [parent, prediction]):
        tree = cKDTree(pred)
        other = tree.query(edited)[0]
        residual = (tree.query(vacated)[0] < 0.01).mean() if len(vacated) else np.nan
        before = (original.query(vacated)[0] < 0.01).mean() if len(vacated) else np.nan
        metrics = dict(edited_ae_cd=0.5 * (other[:len(gt)].mean() + gt_tree.query(pred)[0].mean()),
                       residual_before=before, residual_after=residual, other_before=dist[~mask].mean(),
                       other_after=other.mean(), other_p90_before=np.quantile(dist[~mask], 0.9),
                       other_p90_after=np.quantile(other, 0.9))
        record.update({prefix + key: value for key, value in metrics.items()})
    return record

@torch.inference_mode()
def acceptance_replay(model, folder, plan, results, device):
    """Targeted, outcome-selected diagnostic. This subset cannot estimate prevalence."""
    from scipy.spatial import cKDTree
    held = results[results.cohort.eq('heldout') & results.status.eq('ok')]
    worst = held.sort_values(['delta_cos', 'pair_id']).groupby('operation').head(5)
    chosen = plan[plan.base.isin(plan.loc[plan.pair_id.isin(worst.pair_id), 'base'])]
    def cd(a, b):
        return 0.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean())
    def similarity(a, b):
        return np.sum(a * b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    for shard, groups in chosen.groupby('shard', sort=True):
        for rows, ref, mask, edited, inputs, reason in acceptance_inputs(folder / shard, groups):
            if reason:
                raise ValueError('Previously valid replay group became unusable')
            x = torch.from_numpy(inputs).to(device)
            seed = int(hashlib.sha256(rows[0].base.encode()).hexdigest()[-8:], 16)
            perm = torch.from_numpy(np.random.default_rng(seed).permutation(8192)).to(device)
            latents = []
            predictions = []
            for batch in (x, x, x[:, perm]):
                z = model.encode(batch)
                latents.append((z[1:] - z[:1]).cpu().double().numpy())
                predictions.append(model.decode(z).float().cpu().numpy())
            for j, row in enumerate(rows):
                if row.pair_id not in set(worst.pair_id):
                    continue
                key = results.pair_id.eq(row.pair_id)
                a, b, c = [values[j] for values in latents]
                results.loc[key, 'replay_same_cos'] = similarity(a, b)
                results.loc[key, 'replay_shuffle_cos'] = similarity(a, c)
                pa, pb, pc = [values[j + 1] for values in predictions]
                results.loc[key, 'replay_same_output_cd'] = cd(pa, pb)
                results.loc[key, 'replay_shuffle_output_cd'] = cd(pa, pc)
                if row.operation == 'remove':
                    old = ref[mask]
                    probes = old[cKDTree(edited[j]).query(old)[0] > 0.02]
                else:
                    probes = edited[j][mask]
                if len(probes):
                    for cloud, label in [(pa, 'original'), (pb, 'same'), (pc, 'shuffle')]:
                        dist = cKDTree(cloud).query(probes)[0]
                        score = (dist < 0.01).mean() if row.operation == 'remove' else dist.mean()
                        results.loc[key, 'replay_' + label + '_metric'] = score
    print('Replayed five lowest-cosine edits per operation, held-out group only', flush=True)


@torch.inference_mode()
def accept_stage0(root, device, observer=None):
    from concurrent.futures import ThreadPoolExecutor
    from scipy.spatial import cKDTree
    from scripts import train_autoencoder as ae
    out = root / 'outputs'
    folder = out / 'pointcloud_autoencoder'
    frame, fingerprint = ae.load_manifest(folder)
    training = out / 'partnet_four_operations/deformation_manifest.csv'
    output = out / 'pointcloud_ae_d007_cooperative_acceptance.csv'
    sha = sha256(root / 'checkpoints' / ae.COOPERATIVE_ADAPTER)
    if sha != '3a479f97bd659b0aa35c91c93c79d4deff5d88892eb502bad08e138de8c2e425':
        raise RuntimeError('Acceptance needs the frozen full cooperative checkpoint')
    plan, prior = acceptance_plan(root, frame, training)
    complete_plan = plan
    replay_done = False
    protocol = 'acceptance_8192_balanced_remove_2orders'
    records = []
    if output.exists():
        saved = pd.read_csv(output, dtype={'model_id': str})
        if (not saved.protocol.eq(protocol).all() or not saved.adapter_sha256.eq(sha).all()
                or not saved.manifest_sha256.eq(fingerprint).all() or saved.pair_id.duplicated().any()
                or not saved.pair_id.isin(plan.pair_id).all()):
            raise RuntimeError('Incompatible acceptance results')
        records = saved.to_dict('records')
        replay_done = 'replay_same_cos' in saved and saved.replay_same_cos.notna().sum() == 20
        plan = plan[~plan.pair_id.isin(saved.pair_id)]
    if plan.empty and replay_done:
        print('Complete:', output)
        return
    model = ae.cooperative_model(root, fingerprint, device)
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('All parameters must be frozen')
    pre = []
    def capture_pre(module, inputs, residual):
        pre.append(inputs[2] + residual)
    handle = model.local_residual.register_forward_hook(capture_pre)
    pending = []
    def save():
        records.extend(f.result() for f in pending)
        pending.clear()
        ae.save_history(records, output)
    def compute(rows, ref, mask, edited, inputs, reason):
        group = [dict(model_id=r.model_id, category=r.category, pair_id=r.pair_id, cohort=r.cohort,
                      variant=r.variant, target_part=r.target_part, operation=r.operation, axis=r.axis,
                      amount=r.amount, target_input_points=int(mask[:8192].sum()), target_detail_points=int(mask[8192:].sum()),
                      status=reason or 'ok', protocol=protocol, adapter_sha256=sha, manifest_sha256=fingerprint)
                 for r in rows]
        if reason:
            records.extend(group)
            return
        x = torch.from_numpy(inputs).to(device)
        perm = np.random.default_rng(int(hashlib.sha256(rows[0].base.encode()).hexdigest()[-8:], 16)).permutation(8192)
        pre.clear()
        z, log, parent, donor, used = model.encode(x, return_pair=True)
        predicted = model.decode(z).float()
        repeated = model.encode(x[:, torch.from_numpy(perm).to(device)])
        codes = torch.stack([z, repeated])
        before = torch.stack(pre)
        if codes.shape != (2, 8, 256, 96) or codes.shape != before.shape:
            raise ValueError('Unexpected latent shape or hook output')
        parent, predicted, donor, used = [v.cpu().numpy() for v in (parent, predicted, donor, used)]
        changed = (before != codes).any(-1).cpu().numpy()
        z, before = [v.cpu().numpy().astype(np.float64) for v in (codes, before)]
        valid = np.isfinite(z).all((0, 2, 3)) & np.isfinite(before).all((0, 2, 3))
        valid &= np.isfinite(predicted).all((1, 2)) & np.isfinite(parent).all((1, 2))
        source = []
        if valid[0]:
            for cloud in [parent[0], predicted[0]]:
                tree = cKDTree(cloud)
                source.append((tree, tree.query(ref)[0]))
        for j, (record, gt) in enumerate(zip(group, edited), 1):
            if not valid[0] or not valid[j]:
                record['status'] = 'nonfinite'
                records.append(record)
                continue
            latent_stability(record, j, z, before, changed)
            acceptance_extent(record, ref, mask, gt)
            record['extra_patches'] = int(used[j].sum())
            record['geometry_source'] = 'acceptance'
            if record['cohort'] == 'tiny' and record['operation'] == 'translate':
                prior_row = prior.loc[record['pair_id']]
                if prior_row.status != 'ok' or prior_row.target_input_points != record['target_input_points']:
                    raise RuntimeError('Mismatched previous translation')
                record['geometry_source'] = 'previous_translation'
                for k, val in prior_row.loc['target_cells':].items():
                    record[k] = val
                records.append(record)
                continue
            if observer is not None:
                observer(record, ref, mask, gt, predicted[0], predicted[j])
            pending.append(pool.submit(acceptance_geometry, record, ref, gt, mask, source,
                                       parent[j], predicted[j], donor[j, used[j]]))
    start = time.monotonic()
    total = plan.base.nunique()
    number = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for shard, groups in plan.groupby('shard', sort=True):
            for data in acceptance_inputs(folder / shard, groups):
                compute(*data)
                number += 1
                if number == 1 or number % 10 == 0 or number == total:
                    save()
                    print(f'{number}/{total} groups | {len(records)} edits | {time.monotonic()-start:.1f}s', flush=True)
    handle.remove()
    results = pd.DataFrame(records)
    if set(results.pair_id) != set(complete_plan.pair_id):
        raise RuntimeError('Incomplete four-operation evaluation')
    acceptance_replay(model, folder, complete_plan, results, device)
    ae.save_history(results, output)
    print(results.groupby(['cohort', 'operation', 'status']).size())
    print(results.groupby(['cohort', 'operation'])[['target_after', 'residual_after', 'other_after',
                                                     'delta_cos', 'pre_delta_cos']].mean().to_string())
    print(output)



def primitive_ceiling(labels, target):
    """Exact best IoU and minimum false positives at 90% recall over whole pieces.

    Ground truth is used only here, after XYZ-only inference. All nonempty hard
    assignments are eligible, even when the existence score is below 0.5.
    """
    slots, inverse = np.unique(labels, return_inverse=True)
    n = int(target.sum())
    if not 0 < n < len(labels) or len(slots) > 16:
        raise ValueError('Expected a nonempty target and context, with at most 16 groups')
    tp = np.bincount(inverse[target], minlength=len(slots))
    fp = np.bincount(inverse[~target], minlength=len(slots))
    # A group with zero overlap cannot improve either optimum.
    keep = np.flatnonzero(tp)
    combinations = np.arange(1, 1 << len(keep), dtype=np.int32)[:, None]
    included = ((combinations >> np.arange(len(keep), dtype=np.int32)) & 1)
    hits = included @ tp[keep]
    spill = included @ fp[keep]
    iou = hits / (n + spill)
    best = int(np.argmax(iou))
    selected = slots[keep[included[best].astype(bool)]]
    floor = int(spill[hits * 10 >= n * 9].min())
    stats = dict(assigned_groups=len(slots), best_groups=json.dumps(selected.tolist()),
                 best_iou=iou[best], best_precision=hits[best] / (hits[best] + spill[best]),
                 best_recall=hits[best] / n, best_tp=hits[best], best_fp=spill[best],
                 min_other_at_recall90=floor, min_other_fraction90=floor / (len(target) - n))
    return selected, stats


def partition_cases(out, folder):
    """Use the same fixed validation models, targets and source indices for both backbones."""
    pc = pd.read_csv(folder / 'manifest.csv', dtype={'model_id': str}, keep_default_na=False)
    pc = pc[pc.source.eq('partnet') & pc.split.eq('val')].set_index('model_id')
    previous = pd.read_csv(out / 'pointcloud_ae_d007_cooperative_acceptance.csv', dtype={'model_id': str})
    cohort = previous[previous.variant.eq('remove')].set_index('pair_id')
    if not cohort.manifest_sha256.eq(sha256(folder / 'manifest.csv')).all():
        raise RuntimeError('Source point clouds changed since acceptance')
    fields = ['model_id', 'pair_id', 'target_obj_ids', 'split', 'instruction']
    edits = pd.read_csv(out / 'partnet_four_operations/deformation_manifest.csv',
                        usecols=fields, dtype={'model_id': str}, keep_default_na=False)
    edits = edits[edits.pair_id.isin(cohort.index) & edits.split.eq('val')].set_index('pair_id')
    if (not edits.index.is_unique or not cohort.index.is_unique or len(cohort) != 376
            or not edits.loc[cohort.index, 'model_id'].equals(cohort.model_id)):
        raise ValueError('Unexpected validation panel')
    plan = cohort.join(edits[['target_obj_ids', 'instruction']]).join(pc[['shard', 'row']], on='model_id')
    plan = plan.sort_values(['shard', 'row'])
    cases = list(plan.groupby('model_id', sort=False))
    return cases, cohort


def localization_metrics(score, chosen, target):
    """AP with ties grouped. Only fpr90 uses a retrospective GT recall cut."""
    n = int(target.sum())
    neg = len(score) - n
    hits = int((chosen & target).sum())
    fp = int(chosen.sum()) - hits
    values = dict(pred=int(chosen.sum()), tp=hits, fp=fp, fpr=fp / neg, peak=float(score.max()))
    if n == 0:
        return values
    order = np.argsort(-score, kind='stable')
    ranked = target[order]
    cumulative = np.cumsum(ranked)
    sorted_score = score[order]
    ends = np.flatnonzero(np.r_[sorted_score[:-1] != sorted_score[1:], True])
    total = ends + 1
    positives = cumulative[ends]
    average_precision = np.diff(np.r_[0, positives]) @ (positives / total) / n
    j = np.searchsorted(positives, (9 * n + 9) // 10)
    values.update(ap=average_precision, precision=hits / max(1, hits + fp), recall=hits / n,
                  iou=hits / (n + fp), fpr90=(total[j] - positives[j]) / neg,
                  hit8=int(score.max() > 0 and ranked[:8].any()), top8_tp=int(ranked[:8].sum()))
    return values


@torch.inference_mode()
def source_zero_crossing(model, z, xyz, original):
    """Axis probes at +/-0.02 are a source surface diagnostic, not a Mesh distance."""
    steps = torch.eye(3, device=xyz.device) * 0.02
    code = model.decode(z[None])
    low = original
    high = original
    for shift in torch.cat([steps, -steps]):
        field = model.query_geometry((xyz + shift)[None], latents=code)[0].float()
        low = torch.minimum(low, field)
        high = torch.maximum(high, field)
    if not torch.isfinite(low).all() or not torch.isfinite(high).all():
        raise RuntimeError('Invalid source geometry probes')
    return ((low <= 0) & (high >= 0)).cpu().numpy()


def evaluate_text_localization(root, device, observer=None):
    """Four-operation validation. True edits and part IDs are confined to scoring."""
    from types import SimpleNamespace
    from src.train import paths, load_baseline, make_encoder, geometry_gradients, atomic_csv
    from src.data import load_text_cache, latent_path
    from src.encoders import PartFieldEncoder
    from src.editor import localize_text_edits, source_field_logits
    out = root / 'outputs'
    folder = out / 'pointcloud_autoencoder'
    dest = out / 'four_operations_text_localization.csv'
    partial = dest.with_suffix('.partial.csv')
    protocol = 'michelangelo_39_fp32_abslogit_knn128_pf2_halfpeak_8192'
    editor_hash = sha256(paths(root)['baseline'])
    if editor_hash != '67d83c7fed8d09b188687925e36ced1b789675541e5d30d2cd2e166774489edc':
        raise RuntimeError('Expected the frozen four-operation epoch 39 checkpoint')
    cases, cohort = partition_cases(out, folder)
    keys = [pair.removesuffix('_remove') + '_' + variant for pair in cohort.index for variant in VARIANTS]
    cols = ['model_id', 'pair_id', 'variant', 'operation', 'instruction', 'deformation_path',
            'latent_key', 'split', 'field_status', 'target_obj_ids']
    plan = pd.read_csv(out / 'partnet_four_operations/deformation_manifest.csv',
                       usecols=cols, dtype={'model_id': str}, keep_default_na=False)
    plan = plan[plan.pair_id.isin(keys)].set_index('pair_id').loc[keys]
    if (not plan.index.is_unique or len(plan) != 2632 or not plan.split.eq('val').all()
            or not plan.field_status.eq('success').all()):
        raise RuntimeError('Invalid four-operation validation plan')
    records = []
    saved_path = dest if dest.exists() else partial
    if saved_path.exists():
        saved = pd.read_csv(saved_path, dtype={'model_id': str})
        if (not saved.protocol.eq(protocol).all() or not saved.editor_sha256.eq(editor_hash).all()
                or not saved.partfield_sha256.eq(PartFieldEncoder.weights_hash).all()
                or saved.pair_id.duplicated().any() or not saved.pair_id.isin(keys).all()):
            raise RuntimeError('Incompatible localization results')
        if dest.exists():
            if len(saved) != len(plan):
                raise RuntimeError('Incomplete final localization table')
            print('Complete:', dest)
            return saved
        records = saved.to_dict('records')
    complete = {r['pair_id'] for r in records}
    device = torch.device(device)
    editor = load_baseline(root).to(device).eval().requires_grad_(False)
    cache, lookup = load_text_cache(paths(root)['text'])
    ids = sorted({lookup[t] for t in plan.instruction})
    index = {cache['instructions'][i]: j for j, i in enumerate(ids)}
    tokens = cache['token_features'][ids].to(device)
    attention = cache['attention_masks'][ids].to(device)
    del cache
    print('Validation instructions:', len(plan), 'distinct strings:', len(index), flush=True)
    encoder = make_encoder(root, SimpleNamespace(shape_checkpoint=None, device=device))
    field = PartFieldEncoder(root / 'weights/PartField', device)
    print('Frozen editor / shape / point field:', [sum(p.numel() for p in m.parameters())
          for m in (editor, encoder.model, field.model)], flush=True)
    started = time.perf_counter()
    with torch.inference_mode(), geometry_gradients(encoder.model):
        for number, (uid, group) in enumerate(cases, 1):
            names = [p.removesuffix('_remove') + '_' + v for p in group.index for v in VARIANTS]
            if all(p in complete for p in names):
                continue
            if any(p in complete for p in names):
                raise ValueError('Partial object in recovery file')
            batch = plan.loc[names]
            if not batch.model_id.eq(uid).all() or batch.deformation_path.nunique() != 1:
                raise ValueError(f'Inconsistent latent files for {uid}')
            row = group.iloc[0]
            shard = folder / row.shard
            location = int(row.row)
            source = np.load(shard / 'points.npy', mmap_mode='r')[location].copy()
            xyz = torch.as_tensor(source, device=device)
            path = latent_path(batch.iloc[0], root)
            with np.load(path, allow_pickle=False) as data:
                center = np.load(shard / 'centers.npy', mmap_mode='r')[location]
                scale = np.load(shard / 'scales.npy', mmap_mode='r')[location]
                if not np.allclose(center, data['center']) or not np.allclose(scale, data['scale']):
                    raise ValueError(f'Inconsistent source frame: {uid}')
                z = torch.as_tensor(data['z_original'], dtype=torch.float32, device=device)
            # Neither instructions for other parts nor reference labels are pooled.
            positions = [index[text] for text in batch.instruction]
            point_features, _ = field.point_features(source)
            predictions, original, z_pred = localize_text_edits(
                editor, encoder.model, z, xyz, torch.as_tensor(point_features, device=device),
                tokens[positions], attention[positions])
            # All predicted heatmaps and binary decisions are fixed above. The
            # following diagnostic uses cached GT codes only to assess the field.
            with np.load(path, allow_pickle=False) as data:
                z_gt = torch.as_tensor(np.stack([data[key] for key in batch.latent_key]),
                                       dtype=torch.float32, device=device)
            reference = (source_field_logits(encoder.model, z_gt, xyz) - original).abs().cpu().numpy()
            crossing = source_zero_crossing(encoder.model, z, xyz, original)
            norms = torch.linalg.vector_norm((z_pred - z).flatten(1), dim=1).cpu().numpy()
            true_norms = torch.linalg.vector_norm((z_gt - z).flatten(1), dim=1).cpu().numpy()
            meta = json.loads((shard / 'metadata.json').read_text(encoding='utf-8'))
            item = meta['samples'][location]
            if meta['protocol'] != DATA_PROTOCOL or str(item['model_id']) != uid or item['split'] != 'val':
                raise ValueError(f'Incorrect source metadata for {uid}')
            labels = np.load(shard / 'labels.npy', mmap_mode='r')[location]
            parts = list(map(str, item['part_ids']))
            for j, (pair_id, entry) in enumerate(batch.iterrows()):
                base = pair_id.removesuffix('_' + entry.variant)
                expected = group.loc[base + '_remove']
                target_ids = set(map(str, json.loads(entry.target_obj_ids)))
                if (not target_ids or not target_ids.issubset(parts)
                        or target_ids != set(map(str, json.loads(expected.target_obj_ids)))):
                    raise ValueError(f'Invalid scoring target for {pair_id}')
                target = np.isin(labels, [k for k, name in enumerate(parts) if name in target_ids])
                if target.sum() != expected.target_input_points or target.all():
                    raise ValueError(f'Target mask mismatch for {pair_id}')
                rec = dict(protocol=protocol, editor_sha256=editor_hash, partfield_sha256=field.weights_hash,
                           cohort=expected.cohort, model_id=uid, base=base, pair_id=pair_id,
                           category=expected.category, target_part=expected.target_part, instruction=entry.instruction,
                           variant=entry.variant, operation=entry.operation, target_points=int(target.sum()),
                           status='ok' if target.any() else 'missing_target', pred_delta_l2=norms[j],
                           gt_delta_l2=true_norms[j], source_other_cross02=crossing[~target].mean(),
                           source_target_cross02=crossing[target].mean() if target.any() else np.nan)
                for method, (scores, masks) in predictions.items():
                    metrics = localization_metrics(scores[j], masks[j], target)
                    rec.update({method + '_' + key: value for key, value in metrics.items()})
                if true_norms[j] > 0 and target.any():
                    gt = reference[j]
                    stats = localization_metrics(gt, (gt > 0) & (gt >= gt.max() * 0.5), target)
                    rec.update({'reference_' + k: v for k, v in stats.items()})
                if observer is not None:
                    observer(rec, source, target, predictions, j)
                records.append(rec)
            if number == 1 or number % 40 == 0 or number == len(cases):
                print('Models', number, '/', len(cases), 'edits', len(records), 'seconds',
                      round(time.perf_counter() - started, 1), flush=True)
                atomic_csv(pd.DataFrame(records), partial)
    result = pd.DataFrame(records)
    if set(result.pair_id) != set(keys) or result.pair_id.duplicated().any():
        raise RuntimeError('Incomplete localization comparison')
    partial.replace(dest)
    print(result.groupby(['cohort', 'status'])[['raw_ap', 'spatial_ap', 'partfield_ap', 'partfield_iou',
                                                'partfield_fpr', 'reference_ap']].mean().to_string())
    print(dest)
    return result


def point_retrieval(source, features, mask, probes, probe_features, truth):
    """Ground-truth seeds are for evaluation only. Rank independent detail samples."""
    from sklearn.metrics import average_precision_score
    seeds = np.flatnonzero(mask)[:8]
    if not len(seeds) or not truth.any() or truth.all():
        raise ValueError('Expected query seeds and both classes among detail points')
    distance = np.linalg.norm(source[seeds, None, :] - probes[None, :, :], axis=-1)
    cosine = features[seeds] @ probe_features.T
    metrics = {'num_seeds': len(seeds)}
    for key, scores in [('xyz', -distance), ('field', cosine)]:
        values = []
        spill = []
        for score in scores:
            values.append(average_precision_score(truth, score))
            k = (9 * int(truth.sum()) + 9) // 10
            cutoff = np.partition(score[truth], -k)[-k]
            spill.append(np.mean(score[~truth] >= cutoff))
        metrics[key + '_detail_ap'] = float(np.mean(values))
        metrics[key + '_detail_fpr90'] = float(np.mean(spill))
    return metrics


def evaluate_partfield(root, device, observer=None):
    """Paired PartField study. Source features and partitions never use the target mask."""
    from scipy.spatial import cKDTree
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    from src.encoders import PartFieldEncoder, SuperDecEncoder
    out = root / 'outputs'
    folder = out / 'pointcloud_autoencoder'
    path = out / 'partfield_partnet_partition.csv'
    protocol = 'partfield_objaverse_8192_kmatched_k16_probe2048'
    baseline = out / 'superdec_partnet_partition.csv'
    baseline_hash = sha256(baseline)
    previous = pd.read_csv(baseline, dtype={'model_id': str})
    ref = previous[previous.inputs.eq(8192)].set_index('base')
    if (not ref.index.is_unique or len(ref) != 376 or not ref.weights_sha256.eq(SuperDecEncoder.weights_hash).all()
            or not ref.protocol.eq('superdec_normalized_4096prefix_8192_nn_oracle').all()):
        raise ValueError('SuperDec reference panel mismatch')
    if path.exists():
        saved = pd.read_csv(path)
        if (not saved.protocol.eq(protocol).all() or not saved.weights_sha256.eq(PartFieldEncoder.weights_hash).all()
                or not saved.reference_sha256.eq(baseline_hash).all() or saved.base.duplicated().any()
                or set(saved.base) != set(ref.index)):
            raise RuntimeError('Existing PartField scores are incompatible with this run')
        print('Complete:', path)
        return saved
    cases, cohort = partition_cases(out, folder)
    encoder = PartFieldEncoder(root / 'weights/PartField', device)
    print('Frozen PartField parameters:', sum(p.numel() for p in encoder.model.parameters()), flush=True)
    records = []
    started = time.perf_counter()
    with threadpool_limits(limits=2):
        for pos, (uid, group) in enumerate(cases, start=1):
            row = group.iloc[0]
            index = int(row.row)
            shard = folder / row.shard
            meta = json.loads((shard / 'metadata.json').read_text(encoding='utf-8'))
            item = meta['samples'][index]
            if meta['protocol'] != DATA_PROTOCOL or str(item['model_id']) != uid or item['split'] != 'val':
                raise ValueError(f'Validation shard mismatch for {uid}')
            xyz = np.load(shard / 'points.npy', mmap_mode='r')[index].copy()
            detail = np.load(shard / 'detail_points.npy', mmap_mode='r')[index].copy()
            if detail.shape != (2048, 3):
                raise ValueError('Expected the 2048 independent detail probes')
            features, probe_features = encoder.point_features(xyz, detail)
            targets = [key.removesuffix('_remove') for key in group.index]
            reference = ref.loc[targets]
            if not reference.model_id.eq(uid).all() or reference.assigned_groups.dropna().nunique() > 1:
                raise ValueError(f'Inconsistent reference for {uid}')
            partitions = {}
            if reference.assigned_groups.notna().any():
                k = int(reference.assigned_groups.dropna().iloc[0])
                if not 1 <= k <= 16:
                    raise ValueError(f'Invalid matched group count for {uid}')
                # Use the released point-cloud KMeans procedure with a fixed seed.
                # The matched count is the number of occupied SuperDec slots, independent of GT.
                for count in sorted({k, 16}):
                    groups = KMeans(n_clusters=count, n_init=1, random_state=0).fit_predict(features)
                    partitions['field16' if count == 16 else 'matched'] = groups
                if k == 16:
                    partitions['matched'] = partitions['field16']
                partitions['xyz16'] = KMeans(n_clusters=16, n_init=1, random_state=0).fit_predict(xyz)
            nearest = cKDTree(xyz).query(detail)[1]
            # Only the scorer below reads part annotations.
            labels = np.load(shard / 'labels.npy', mmap_mode='r')[index]
            detail_labels = np.load(shard / 'detail_labels.npy', mmap_mode='r')[index]
            ids = list(map(str, item['part_ids']))
            for pair_id, entry in group.iterrows():
                base = pair_id.removesuffix('_remove')
                old = ref.loc[base]
                target_ids = set(map(str, json.loads(entry.target_obj_ids)))
                if not target_ids or not target_ids.issubset(ids):
                    raise ValueError(f'Missing annotation for {base}')
                target_indices = [i for i, part_id in enumerate(ids) if part_id in target_ids]
                mask = np.isin(labels, target_indices)
                truth = np.isin(detail_labels, target_indices)
                if (mask.sum() != old.target_8192 or truth.sum() != old.target_detail or old.cohort != entry.cohort
                        or bool(mask.any()) != (old.status == 'ok')):
                    raise ValueError(f'Different evaluation targets for {base}')
                rec = dict(protocol=protocol, upstream=encoder.upstream, weights_sha256=encoder.weights_hash,
                           reference_sha256=baseline_hash, cohort=entry.cohort, model_id=uid, base=base,
                           category=entry.category, target_part=entry.target_part, inputs=len(xyz), status=old.status,
                           target_8192=int(mask.sum()), target_detail=int(truth.sum()), superdec_k=old.assigned_groups,
                           superdec_best_iou=old.best_iou, superdec_min_other_at_recall90=old.min_other_at_recall90,
                           superdec_detail_iou=old.detail_iou)
                if mask.any():
                    for key, groups in partitions.items():
                        selected, stats = primitive_ceiling(groups, mask)
                        if stats['assigned_groups'] != (k if key == 'matched' else 16):
                            raise RuntimeError(f'Empty cluster for {key} on {uid}')
                        chosen = np.isin(groups[nearest], selected)
                        stats['detail_iou'] = (chosen & truth).sum() / (chosen | truth).sum()
                        rec.update({key + '_' + metric: value for metric, value in stats.items()})
                    rec.update(point_retrieval(xyz, features, mask, detail, probe_features, truth))
                    if observer is not None:
                        observer(rec, xyz, mask, partitions)
                records.append(rec)
            if pos == 1 or pos % 40 == 0 or pos == len(cases):
                print('Scored models:', pos, '/', len(cases), 'seconds', round(time.perf_counter() - started, 1), flush=True)
    result = pd.DataFrame(records)
    if len(result) != len(cohort) or result.base.duplicated().any() or set(result.base) != set(ref.index):
        raise RuntimeError('Incomplete PartField comparison')
    tmp = path.with_suffix('.csv.tmp')
    result.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)
    metrics = ['superdec_best_iou', 'matched_best_iou', 'field16_best_iou', 'xyz16_best_iou',
               'field_detail_ap', 'xyz_detail_ap']
    print(result.groupby(['cohort', 'status'])[metrics].mean().to_string())
    print(path)
    return result


def evaluate_superdec(root, device, batch_size=8, observer=None):
    """Evaluate the geometric partition before any VLM editing or latent correction."""
    from scipy.spatial import cKDTree
    from src.encoders import SuperDecEncoder
    out = root / 'outputs'
    folder = out / 'pointcloud_autoencoder'
    path = out / 'superdec_partnet_partition.csv'
    protocol = 'superdec_normalized_4096prefix_8192_nn_oracle'
    if path.exists():
        saved = pd.read_csv(path)
        if (not saved.protocol.eq(protocol).all() or not saved.weights_sha256.eq(SuperDecEncoder.weights_hash).all()
                or len(saved) != 752 or saved.duplicated(['base', 'inputs']).any()):
            raise RuntimeError('Existing SuperDec results have a different protocol')
        print('Complete:', path)
        return saved
    cases, cohort = partition_cases(out, folder)
    encoder = SuperDecEncoder(root / 'weights/SuperDec', device)
    print('Frozen SuperDec parameters:', sum(p.numel() for p in encoder.model.parameters()), flush=True)
    records = []
    for first in range(0, len(cases), batch_size):
        batch = cases[first:first + batch_size]
        clouds = []
        for uid, group in batch:
            row = group.iloc[0]
            points = np.load(folder / row.shard / 'points.npy', mmap_mode='r', allow_pickle=False)
            clouds.append(points[int(row.row)].copy())
        clouds = np.stack(clouds)
        if clouds.shape[1:] != (8192, 3):
            raise ValueError('Expected the shuffled 8192-point source surface')
        # Source points were already shuffled at preprocessing. Never resample by part.
        outputs = {n: encoder.decompose(clouds[:, :n]) for n in (4096, 8192)}
        for j, (uid, group) in enumerate(batch):
            xyz = clouds[j]
            row = group.iloc[0]
            index = int(row.row)
            shard = folder / row.shard
            meta = json.loads((shard / 'metadata.json').read_text(encoding='utf-8'))
            item = meta['samples'][index]
            if meta['protocol'] != DATA_PROTOCOL or str(item['model_id']) != uid or item['split'] != 'val':
                raise ValueError(f'Validation shard mismatch for {uid}')
            ids = list(map(str, item['part_ids']))
            labels = np.load(shard / 'labels.npy', mmap_mode='r')[index]
            detail = np.load(shard / 'detail_points.npy', mmap_mode='r')[index]
            detail_labels = np.load(shard / 'detail_labels.npy', mmap_mode='r')[index]
            for n, prediction in outputs.items():
                slots = prediction['assign_matrix'][j].argmax(axis=1)
                exist = prediction['exist'][j, :, 0] > 0.5
                tree = cKDTree(xyz[:n])
                lifted = np.concatenate([slots, slots[tree.query(xyz[n:])[1]]]) if n < len(xyz) else slots
                detail_slots = slots[tree.query(detail)[1]]
                for pair_id, entry in group.iterrows():
                    target_ids = set(map(str, json.loads(entry.target_obj_ids)))
                    if not target_ids or not target_ids.issubset(ids):
                        raise ValueError(f'Missing annotation for {pair_id}')
                    target_indices = [i for i, part_id in enumerate(ids) if part_id in target_ids]
                    mask = np.isin(labels, target_indices)
                    probe_mask = np.isin(detail_labels, target_indices)
                    if mask.sum() != entry.target_input_points or probe_mask.sum() != entry.target_detail_points:
                        raise ValueError(f'Changed scoring labels for {pair_id}')
                    base = pair_id.removesuffix('_remove')
                    rec = dict(protocol=protocol, upstream=encoder.upstream, weights_sha256=encoder.weights_hash,
                               cohort=entry.cohort, model_id=uid, base=base, category=entry.category,
                               target_part=entry.target_part, inputs=n, target_seen=int(mask[:n].sum()),
                               target_8192=int(mask.sum()), target_detail=int(probe_mask.sum()),
                               active=int(exist.sum()), inactive_points=int((~exist[lifted]).sum()),
                               status='ok' if mask.any() else 'missing_target')
                    if mask.any():
                        selected, metrics = primitive_ceiling(lifted, mask)
                        rec.update(metrics)
                        chosen = np.isin(detail_slots, selected)
                        rec['detail_iou'] = (chosen & probe_mask).sum() / max(1, (chosen | probe_mask).sum()) if probe_mask.any() else np.nan
                        if observer is not None:
                            observer(rec, xyz, mask, lifted, selected, entry.instruction)
                    records.append(rec)
        if first == 0 or first + batch_size >= len(cases) or first % 80 == 0:
            print('Scored models:', min(first + batch_size, len(cases)), '/', len(cases), flush=True)
    result = pd.DataFrame(records)
    if len(result) != 2 * len(cohort) or result.duplicated(['base', 'inputs']).any():
        raise RuntimeError('Incomplete SuperDec comparison')
    tmp = path.with_suffix('.csv.tmp')
    result.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)
    print(result.groupby(['cohort', 'inputs', 'status']).size())
    print(result.groupby(['cohort', 'inputs'])[['best_iou', 'best_precision', 'best_recall', 'detail_iou']].mean())
    print(path)
    return result


def triposg_pairs(root):
    """Recover exact source normals with the original PartNet sampling sequence."""
    from scripts.prepare_pointclouds import partnet_model, stable_seed
    import trimesh
    cases = ['11140_screen', '3549_neck', '36416_back_holistic_frame', '12191_brim',
             '3475_display_panel', '11344_camera']
    out = root / 'outputs'
    folder = out / 'pointcloud_autoencoder'
    frame = pd.read_csv(folder / 'manifest.csv', dtype={'model_id': str}, keep_default_na=False)
    frame = frame[frame.source.eq('partnet') & frame.split.eq('val')].set_index('model_id', drop=False)
    prior = pd.read_csv(out / 'pointcloud_ae_d007_cooperative_acceptance.csv',
                        dtype={'model_id': str}).set_index('pair_id')
    pair_ids = [base + '_' + variant for base in cases for variant in VARIANTS]
    if not prior.loc[pair_ids].status.eq('ok').all():
        raise ValueError('Missing paired Stage 0 reference')
    cols = ['pair_id', 'model_id', 'target_part', 'category', 'target_obj_ids', 'operation', 'variant', 'axis', 'amount', 'split']
    edits = pd.read_csv(out / 'partnet_four_operations/deformation_manifest.csv', usecols=cols,
                        dtype={'model_id': str}, keep_default_na=False)
    edits = edits[edits.pair_id.isin(pair_ids) & edits.split.eq('val')].copy()
    edits['base'] = [p.removesuffix('_' + v) for p, v in zip(edits.pair_id, edits.variant)]
    edits = edits.join(frame[['shard', 'row']], on='model_id')
    for base in cases:
        group = edits[edits.base.eq(base)]
        uid = group.model_id.iloc[0]
        row = frame.loc[uid]
        rows, ref, mask, edited, xyz, reason = next(acceptance_inputs(folder / row.shard, group))
        if reason:
            raise ValueError(reason)
        meshes, _, _, _ = partnet_model(row, root)
        rng = np.random.default_rng(stable_seed('partnet:' + uid))
        areas = np.array([m.area for m in meshes])
        counts = rng.multinomial(8192, areas / areas.sum())
        pieces = []
        for mesh, count in zip(meshes, counts):
            if not count:
                continue
            samples, indices = trimesh.sample.sample_surface(mesh, int(count), seed=int(rng.integers(0, 2**32)))
            pieces.append(np.concatenate([samples, mesh.face_normals[indices]], axis=1))
        surface = np.concatenate(pieces)[rng.permutation(8192)].astype(np.float32)
        if not np.array_equal(surface[:, :3], xyz[0]) or np.any(np.linalg.norm(surface[:, 3:], axis=1) < 0.99):
            raise ValueError(f'PartNet face mismatch for {uid}')
        normals = np.repeat(surface[None, :, 3:], len(xyz), axis=0)
        for i, edit in enumerate(rows, 1):
            if edit.operation == 'remove':
                seed = int(hashlib.sha256(base.encode()).hexdigest()[:8], 16)
                order = np.random.default_rng(seed).permutation(np.flatnonzero(~mask[:8192]))
                normals[i] = normals[0, np.resize(order, 8192)]
            elif edit.operation == 'rotate':
                rot = Rotation.from_rotvec(np.eye(3)[int(edit.axis)] * np.deg2rad(float(edit.amount)))
                normals[i, mask[:8192]] = rot.apply(normals[0, mask[:8192]])
        inputs = np.concatenate([xyz, normals], axis=-1)
        yield rows, ref, mask, edited, inputs, prior.loc[[r.pair_id for r in rows]]


@torch.no_grad()
def reproduce_triposg(root, device, observer=None):
    """Frozen published TripoSG VAE on a diagnostic panel, not a training run."""
    import time
    import trimesh
    from scipy.spatial import cKDTree
    from src.encoders import TripoSGShapeEncoder
    from scripts.train_autoencoder import save_history
    name = 'triposg_2048_fps_seed2026_144_mc1.44_fp16decode'
    path = root / 'outputs/pointcloud_ae_triposg_pilot.csv'
    records = []
    if path.exists():
        previous = pd.read_csv(path, dtype={'model_id': str})
        if not previous.protocol.eq(name).all() or previous.pair_id.duplicated().any():
            raise RuntimeError('Different TripoSG evaluation already exists')
        records = previous.to_dict('records')
    done = {r['pair_id'] for r in records}
    if len(done) == 42:
        print('Results already available:', path)
        return
    vae = TripoSGShapeEncoder(root / 'weights/TripoSG', device)
    print('Frozen TripoSG VAE:', sum(p.numel() for p in vae.model.parameters()), flush=True)
    def cosine(a, b):
        a = a.flatten(1).double()
        b = b.flatten(1).double()
        return torch.nn.functional.cosine_similarity(a, b).cpu().numpy()
    def cd(a, b):
        return 0.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean())
    def reconstruct(z):
        mesh = vae.extract_mesh(z)
        points, _ = trimesh.sample.sample_surface(mesh, 8192, seed=2026)
        if not np.isfinite(points).all():
            raise ValueError('Nonfinite mesh samples')
        return mesh, points
    for rows, ref, mask, edited, inputs, prior in triposg_pairs(root):
        if all(r.pair_id in done for r in rows):
            continue
        t0 = time.perf_counter()
        if vae.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        seed = int(hashlib.sha256(rows[0].base.encode()).hexdigest()[-8:], 16)
        perm = np.random.default_rng(seed).permutation(8192)
        codes = vae.encode_surface(inputs)
        shuffled = vae.encode_surface(inputs[:, perm])
        replay = vae.encode_surface(inputs)
        delta = codes[1:] - codes[:1]
        order_cos = cosine(delta, shuffled[1:] - shuffled[:1])
        same_cos = cosine(delta, replay[1:] - replay[:1])
        # Keep the decoded object fixed while permuting the indices of its set.
        token_order = torch.from_numpy(np.random.default_rng(2026).permutation(2048)).to(device)
        permuted_z = codes[1:, token_order]
        slot_cos = cosine(delta, permuted_z - codes[:1])
        probes = torch.from_numpy(inputs[1:, :1024, :3]).to(device)
        values = vae.field(codes[1:], probes)
        alt = vae.field(permuted_z, probes)
        field_error = (values - alt).abs().mean(dim=1).cpu().numpy()
        if not torch.isfinite(alt).all() or not torch.isfinite(values).all():
            raise ValueError('Nonfinite field on the token permutation control')
        norms = delta.flatten(1).norm(dim=1).cpu().numpy()
        # Check the latent-to-field gradient needed for downstream geometric supervision.
        with torch.enable_grad():
            variable = codes[:1].detach().requires_grad_(True)
            q = torch.from_numpy(ref[:128]).to(device).unsqueeze(0)
            gradient = torch.autograd.grad(vae.field(variable, q).mean(), variable)[0]
            grad_norm = float(gradient.norm())
            if not np.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError('No usable latent-to-field gradient')
        encode_seconds = time.perf_counter() - t0
        print(rows[0].base, 'posterior', tuple(codes.shape), 'gradient', grad_norm,
              '3 encodings + gradient (s)', round(encode_seconds, 2), flush=True)
        try:
            original_mesh, original = reconstruct(codes[:1])
            original_tree = cKDTree(original)
            original_dist = original_tree.query(ref)[0]
            source_error = cd(original, ref[:8192])
        except ValueError as error:
            original = None
            original_error = str(error)
        for i, (row, gt) in enumerate(zip(rows, edited)):
            if row.pair_id in done:
                continue
            base = prior.loc[row.pair_id]
            rec = dict(pair_id=row.pair_id, model_id=row.model_id, category=row.category,
                       target_part=row.target_part, operation=row.operation, variant=row.variant,
                       protocol=name, vae_sha256=vae.weights_hash, code_revision=vae.upstream,
                       target_input_points=int(mask[:8192].sum()), target_detail_points=int(mask[8192:].sum()),
                       input_cd=base.input_cd, delta_norm=norms[i], delta_cos=order_cos[i], same_cos=same_cos[i],
                       slot_cos=slot_cos[i], permuted_field_mae=field_error[i],
                       latent_gradient_norm=grad_norm, cooperative_cos=base.delta_cos, status='ok')
            records.append(rec)
            if original is None:
                rec.update(status='failed_source', reason=original_error)
                continue
            try:
                mesh, pred = reconstruct(codes[i+1:i+2])
            except ValueError as error:
                rec.update(status='failed_edit', reason=str(error))
                continue
            removal = row.operation == 'remove'
            reference = ref[:8192][~mask[:8192]] if removal else gt[:8192]
            other = ref[~mask]
            tree = cKDTree(pred)
            other_error = tree.query(other)[0]
            old_target = ref[mask]
            vacated = old_target[cKDTree(gt).query(old_target)[0] > 0.02]
            rec.update(original_cd=source_error, edited_ae_cd=cd(pred, reference),
                       gt_outside_1005=(np.abs(gt).max(axis=1) > 1.005).mean(),
                       pred_outside_1005=(np.abs(pred).max(axis=1) > 1.005).mean(),
                       orig_outside_1005=(np.abs(original).max(axis=1) > 1.005).mean(),
                       other_before=original_dist[~mask].mean(), other_after=other_error.mean(),
                       other_p90_after=np.quantile(other_error, .9), vacated_points=len(vacated),
                       vertices=len(mesh.vertices), faces=len(mesh.faces), watertight=mesh.is_watertight)
            if len(vacated):
                rec['residual_before'] = (original_tree.query(vacated)[0] < 0.01).mean()
                rec['residual_after'] = (tree.query(vacated)[0] < 0.01).mean()
            if not removal:
                target = gt[mask]
                distance = tree.query(target)[0]
                novel = distance[cKDTree(ref).query(target)[0] > 0.02]
                rec.update(target_before=original_tree.query(target)[0].mean(), target_after=distance.mean(),
                           target_p90=np.quantile(distance, .9), coverage_02=(distance < .02).mean(),
                           novel_points=len(novel), novel_miss_02=int(novel.min() >= .02) if len(novel) else np.nan)
            if observer is not None:
                observer(rec, ref, mask, gt, original, pred)
        if vae.device.type == 'cuda':
            peak = torch.cuda.max_memory_allocated() / 2**30
            for rec in records:
                if rec['model_id'] == rows[0].model_id:
                    rec['peak_allocated_gib'] = peak
        save_history(records, path)
        print(rows[0].base, len(records), 'elapsed', round(time.perf_counter() - t0, 2), flush=True)
    print('Results:', path, flush=True)



@torch.no_grad()
def triposg_reference(root, device, observer=None):
    """Run the upstream inference protocol on the 11140 screen rotation pair."""
    from scripts.prepare_pointclouds import partnet_model
    from src.encoders import TripoSGShapeEncoder
    from scipy.spatial import cKDTree
    import trimesh
    rows, ref, mask, edited, _, _ = next(triposg_pairs(root))
    j = VARIANTS.index('rotate_positive')
    row = rows[j]
    pc = pd.read_csv(root / 'outputs/pointcloud_autoencoder/manifest.csv', dtype={'model_id':str}, keep_default_na=False)
    item = pc[pc.model_id.eq(row.model_id) & pc.source.eq('partnet')].iloc[0]
    meshes, names, _, _ = partnet_model(item, root)
    targets = set(map(str, json.loads(row.target_obj_ids)))
    m = trimesh.util.concatenate(meshes)
    face_mask = np.concatenate([np.full(len(mesh.faces), uid in targets) for uid, mesh in zip(names, meshes)])
    xyz, idx = trimesh.sample.sample_surface(m, 204800, seed=2026)
    src = np.concatenate([xyz, m.face_normals[idx]], axis=-1).astype(np.float32)
    selected = face_mask[idx]
    bounds = np.array([mesh.bounds for uid, mesh in zip(names, meshes) if uid in targets], dtype=np.float32)
    pivot = (bounds[:, 0].min(0) + bounds[:, 1].max(0)) / 2
    new = src.copy()
    new[:, :3] = transform_points(src[:, :3], selected, row.operation, int(row.axis), float(row.amount), pivot)
    rot = Rotation.from_rotvec(np.eye(3)[int(row.axis)] * np.deg2rad(float(row.amount)))
    new[selected, 3:] = rot.apply(src[selected, 3:])
    order = np.random.default_rng(2026).permutation(len(src))
    model = TripoSGShapeEncoder(root / 'weights/TripoSG', device)
    clouds = []
    for data, gt in zip([src, new], [ref, edited[j]]):
        mesh = model.reference_mesh(data[order])
        sampled, _ = trimesh.sample.sample_surface(mesh, 8192, seed=2026)
        clouds.append(sampled)
        d = cKDTree(sampled).query(gt)[0]
        score = 0.5 * (d[:8192].mean() + cKDTree(gt[:8192]).query(sampled)[0].mean())
        print(row.model_id, len(clouds), 'vertices', len(mesh.vertices), 'faces', len(mesh.faces),
              'CD', score, 'target', d[mask].mean(), 'other', d[~mask].mean(), flush=True)
    if observer is not None:
        observer({'pair_id': row.pair_id + '_reference'}, ref, mask, edited[j], clouds[0], clouds[1])


def main():
    parser = argparse.ArgumentParser(description='Encode PartNet edit pairs in the frozen pointcloud AE latent space')
    parser.add_argument('--data-root', type=Path, default=Path(r'F:\LatentFieldEditor'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--expected-epoch', type=int, default=None)
    parser.add_argument('--max-new-shards', type=int, default=None)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--text-localization', action='store_true', help='Evaluate automatic four-operation localization from shape and text')
    modes.add_argument('--partfield-partition', action='store_true', help='Compare frozen PartField features with SuperDec using the same 8192 points')
    modes.add_argument('--superdec-partition', action='store_true', help='Score the pretrained SuperDec hard partition on the fixed validation panel')
    modes.add_argument('--accept-stage0', action='store_true', help='Evaluate frozen cooperative AE only, without building the Stage A dataset')
    modes.add_argument('--triposg-pilot', action='store_true', help='Run the frozen upstream TripoSG shape VAE on six fixed validation objects')
    modes.add_argument('--triposg-reference', action='store_true', help='Run the original dense TripoSG inference protocol for the laptop pair')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.max_new_shards is not None and args.max_new_shards < 1):
        parser.error('Invalid batch or shard count')
    root = args.data_root.resolve()
    if args.text_localization:
        torch.set_float32_matmul_precision('highest')
        torch.set_num_threads(2)
        evaluate_text_localization(root, args.device)
        return
    if args.partfield_partition:
        torch.set_float32_matmul_precision('highest')
        torch.set_num_threads(2)
        evaluate_partfield(root, args.device)
        return
    if args.superdec_partition:
        torch.set_float32_matmul_precision('highest')
        torch.set_num_threads(2)
        evaluate_superdec(root, args.device, args.batch_size)
        return
    if args.triposg_reference:
        torch.set_num_threads(2)
        triposg_reference(root, args.device)
        return
    if args.triposg_pilot:
        torch.set_float32_matmul_precision('highest')
        torch.set_num_threads(2)
        reproduce_triposg(root, args.device)
        return
    if args.accept_stage0:
        torch.set_float32_matmul_precision('highest')
        torch.set_num_threads(2)
        accept_stage0(root, args.device)
        return
    folder = root / 'outputs/pointcloud_autoencoder'
    output = root / 'outputs/pointcloud_latent_edits'
    output.mkdir(parents=True, exist_ok=True)
    pc, edits, edit_file, alt_file = read_plans(root, folder)
    pc_hash = sha256(folder / 'manifest.csv')
    device = torch.device(args.device)
    torch.set_float32_matmul_precision('highest')
    model, frozen, epoch = load_encoder(root, pc_hash, device, args.expected_epoch)
    configuration = {'protocol': PROTOCOL, 'ae_epoch': epoch, 'ae_sha256': sha256(frozen), 'pc_manifest_sha256': pc_hash, 'edit_manifest_sha256': sha256(edit_file), 'alt_manifest_sha256': sha256(alt_file), 'latent_shape': [256, 96], 'dtype': 'float32', 'geometry': 'paired_cached_points_fixed_original_frame_variable_length_deletion'}
    configuration_hash = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    config_path = output / 'configuration.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != configuration:
        raise RuntimeError('Existing dataset uses a different frozen encoder or input manifest')
    atomic_json(config_path, configuration)
    print('Protocol:', PROTOCOL, '| Device:', device, '| FP32', flush=True)
    print('Planned models:', len(pc), '| Planned pairs:', len(edits), flush=True)
    print('Free GiB:', round(shutil.disk_usage(output).free / 1024**3, 2), flush=True)
    groups = edits.groupby('model_id', sort=False)
    pc = pc[pc['model_id'].isin(edits['model_id'])]
    destinations = []
    created, reused = 0, 0
    for shard, source_rows in pc.groupby('shard', sort=True):
        destination = output / 'fields' / shard
        if not destination.exists() and args.max_new_shards is not None and created >= args.max_new_shards:
            continue
        info, old = build_shard(folder / shard, destination, shard, source_rows, groups, model, device, args.batch_size, configuration_hash)
        created += int(not old)
        reused += int(old)
        destinations.append(destination)
        if not old:
            print(shard, '| successful:', info['successful'], '| skipped:', info['failed'], flush=True)
    if not destinations:
        raise RuntimeError('No completed shards')
    counts, zero, reasons, instructions, norms = collect(output, destinations)
    print('========== STAGE A LATENT DATA SUMMARY ==========', flush=True)
    print('AE epoch:', epoch, '| New shards:', created, '| Reused shards:', reused, flush=True)
    print('Successful pairs:', sum(counts.values()), '| Skipped pairs:', sum(reasons.values()), flush=True)
    for (split, op), count in sorted(counts.items()):
        print(split, op, count, '| near_zero:', zero[(split, op)], flush=True)
    print('Skip reasons:', dict(reasons), '| Delta norm:', norms, flush=True)
    cache_path = root / 'cache/text_token_embeddings_four_operations.pt'
    if cache_path.is_file():
        cache = torch.load(cache_path, map_location='cpu', weights_only=True, mmap=True)
        missing = sorted(instructions - set(cache['instructions']))
        atomic_json(output / 'missing_text_instructions.json', missing)
        print('Unique instructions:', len(instructions), '| Missing cached instructions:', len(missing), flush=True)
    else:
        print('Text cache missing; will be needed for Stage A training', flush=True)
    print('Manifest:', output / 'training_manifest.csv', flush=True)
    print('Complete:', len(destinations) == pc['shard'].nunique(), flush=True)
if __name__ == '__main__':
    main()
