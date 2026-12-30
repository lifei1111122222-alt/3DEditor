from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from .partnet import parse_obj

OPERATIONS = {'scale': 0, 'rotate': 1, 'translate': 2, 'remove': 3}
VARIANTS = ['enlarge', 'shrink', 'rotate_positive', 'rotate_negative', 'translate_positive', 'translate_negative', 'remove']
PAIRED_VARIANTS = [(VARIANTS[i], VARIANTS[i + 1]) for i in (0, 2, 4)]
SURFACE_PROTOCOL = 'part_grounded_surface_128_normalized_v1'

def stable_seed(value):
    return int(hashlib.sha256(str(value).encode('utf-8')).hexdigest()[:8], 16)

def load_manifest(path):
    frame = pd.read_csv(path, dtype={'model_id': str, 'pair_id': str})
    required = {'pair_id', 'model_id', 'category', 'target_part', 'target_obj_ids', 'operation', 'variant', 'axis', 'amount', 'instruction', 'split', 'field_status', 'deformation_path', 'latent_key', 'decode_limit', 'source_model_dir'}
    missing = required - set(frame)
    if missing:
        raise ValueError(f'Missing manifest columns: {sorted(missing)}')
    frame = frame[frame['field_status'] == 'success'].copy()
    if frame['pair_id'].duplicated().any():
        raise ValueError('Duplicate pair_id in manifest')
    if frame.groupby('model_id')['split'].nunique().max() != 1:
        raise ValueError('A model occurs in multiple splits')
    frame['base_pair_id'] = [p[:-(len(v) + 1)] for p, v in zip(frame['pair_id'], frame['variant'])]
    for p, v in zip(frame['pair_id'], frame['variant']):
        if v not in VARIANTS or not p.endswith('_' + v):
            raise ValueError(f'Unrecognized variant: {p}, {v}')
    return frame

def latent_path(row, root):
    path = Path(row['deformation_path'])
    if path.is_file():
        return path
    model_id = str(row['model_id'])
    alternative = root / 'outputs/partnet_four_operations/fields' / model_id[-2:] / f'{model_id}.npz'
    if alternative.is_file():
        return alternative
    raise FileNotFoundError(path)

def source_dir(row, partnet_root=None):
    source = Path(partnet_root) / str(row['model_id']) if partnet_root else Path(row['source_model_dir'])
    if not (source / 'objs').is_dir():
        raise FileNotFoundError(f'Missing PartNet objects: {source / "objs"}; use --partnet-root if moved')
    return source / 'objs'

def load_text_cache(path):
    cache = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    features, masks = cache['token_features'], cache['attention_masks']
    if features.shape != (len(cache['instructions']), 77, 768) or masks.shape != features.shape[:2]:
        raise ValueError('Incompatible text feature cache')
    return cache, {str(t): i for i, t in enumerate(cache['instructions'])}

def cache_path(root, model_id):
    model_id = str(model_id)
    return root / 'cache/part_surface_points' / model_id[-2:] / f'pg_{model_id}.npz'

def atomic_npz(path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **payload)
    tmp.replace(path)

def prepare_model(row, root, partnet_root=None):
    import trimesh
    model_id = str(row['model_id'])
    path = cache_path(root, model_id)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data['protocol'].item() == SURFACE_PROTOCOL:
                return 'reused'
        raise RuntimeError(f'Incompatible surface cache: {path}')
    with np.load(latent_path(row, root), allow_pickle=False) as data:
        center, scale = data['center'], float(data['scale'])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid normalization')
    ids, points, bounds, areas = [], [], [], []
    for obj in sorted(source_dir(row, partnet_root).glob('*.obj')):
        v, f = parse_obj(obj)
        mesh = trimesh.Trimesh(vertices=(v - center) / scale, faces=f, process=False)
        if not np.isfinite(mesh.area) or mesh.area <= 0:
            continue
        cloud = trimesh.sample.sample_surface(mesh, 128, seed=stable_seed(f'{model_id}_{obj.stem}'))[0]
        ids.append(obj.stem)
        points.append(cloud.astype(np.float32))
        bounds.append(mesh.bounds.astype(np.float32))
        areas.append(mesh.area)
    if not ids:
        raise ValueError('No valid part surfaces')
    atomic_npz(path, protocol=np.asarray(SURFACE_PROTOCOL), ids=np.asarray(ids), points=np.stack(points), bounds=np.stack(bounds), areas=np.asarray(areas, np.float32))
    return 'created'

class GroupedDataset(Dataset):
    def __init__(self, frame, root, split, text_index):
        self.root = root
        self.split = split
        frame = frame[frame['split'] == split].sort_values(['model_id', 'base_pair_id', 'variant'])
        self.groups = [group.to_dict('records') for _, group in frame.groupby('base_pair_id', sort=False)]
        self.text_index = text_index
        self.sample_count = len(frame)
        if not self.groups:
            raise ValueError(f'No groups for {split}')
    def __len__(self):
        return len(self.groups)
    def __getitem__(self, index):
        rows = self.groups[index]
        with np.load(latent_path(rows[0], self.root), allow_pickle=False) as data:
            z = torch.from_numpy(np.array(data['z_original'], dtype=np.float32, copy=True))
            edited = torch.stack([torch.from_numpy(np.array(data[row['latent_key']], dtype=np.float32, copy=True)) for row in rows])
        ids = []
        for row in rows:
            text = row['instruction']
            alt = row.get('instruction_alt', text)
            if self.split == 'train' and isinstance(alt, str) and alt in self.text_index and torch.rand(()).item() < 0.5:
                text = alt
            ids.append(self.text_index[text])
        return {'z': z.unsqueeze(0).expand(len(rows), -1, -1), 'target': edited - z, 'ids': torch.tensor(ids, dtype=torch.long), 'rows': rows}

def collate_groups(items):
    rows, pairs = [], []
    for item in items:
        offset = len(rows)
        variants = {row['variant']: offset + i for i, row in enumerate(item['rows'])}
        pairs.extend((variants[a], variants[b]) for a, b in PAIRED_VARIANTS if a in variants and b in variants)
        rows.extend(item['rows'])
    amounts = [float(r['amount'] - 1 if r['operation'] == 'scale' else r['amount'] / 30 if r['operation'] == 'rotate' else r['amount'] / 0.2 if r['operation'] == 'translate' else 0) for r in rows]
    return {'z': torch.cat([item['z'] for item in items]), 'target': torch.cat([item['target'] for item in items]), 'ids': torch.cat([item['ids'] for item in items]), 'rows': rows, 'operations': torch.tensor([OPERATIONS[r['operation']] for r in rows]), 'axes': torch.tensor([int(r['axis']) if r['operation'] in ('rotate', 'translate') else -1 for r in rows]), 'amounts': torch.tensor(amounts, dtype=torch.float32), 'pairs': torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)}

class BlockSampler(Sampler):
    def __init__(self, size, block=128):
        self.size, self.block = size, block
    def __len__(self):
        return self.size
    def __iter__(self):
        for index in torch.randperm((self.size + self.block - 1) // self.block).tolist():
            start = index * self.block
            length = min(self.block, self.size - start)
            yield from (start + i for i in torch.randperm(length).tolist())

def rotation_matrix(axis, amount):
    a = np.deg2rad(float(amount))
    x = np.eye(3)[int(axis)]
    skew = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) * np.cos(a) + (1 - np.cos(a)) * np.outer(x, x) + np.sin(a) * skew

def transform_points(points, pivot, row):
    op, amount = row['operation'], float(row['amount'])
    points = points.copy()
    if op == 'scale':
        points = pivot + amount * (points - pivot)
    elif op == 'rotate':
        points = (points - pivot) @ rotation_matrix(row['axis'], amount).T + pivot
    elif op == 'translate':
        points[..., int(row['axis'])] += amount
    return points.astype(np.float32)

def geometry_batch(row, root, seed):
    rng = np.random.default_rng(seed)
    path = cache_path(root, row['model_id'])
    with np.load(path, allow_pickle=False) as data:
        ids, points, bounds, areas = data['ids'], data['points'], data['bounds'], data['areas']
        if data['protocol'].item() != SURFACE_PROTOCOL:
            raise ValueError(f'Invalid surface protocol: {path}')
    target_ids = set(map(str, json.loads(row['target_obj_ids'])))
    mask = np.isin(ids, list(target_ids))
    if not mask.any() or mask.all() or not target_ids.issubset(set(ids.tolist())):
        raise ValueError(f'Missing or empty target parts: {row["pair_id"]}')
    pivot = (bounds[mask, 0].min(0) + bounds[mask, 1].max(0)) / 2
    def choose(p, a, n):
        weights = np.sqrt(np.maximum(a.astype(np.float64), 1e-12))
        parts = rng.choice(len(p), n, replace=True, p=weights / weights.sum())
        return p[parts, rng.integers(p.shape[1], size=n)]
    old = choose(points[mask], areas[mask], 128)
    other = choose(points[~mask], areas[~mask], 128)
    removal = row['operation'] == 'remove'
    target = np.empty((0, 3), dtype=np.float32) if removal else transform_points(old, pivot, row)
    edited_bounds = bounds[~mask].copy()
    if not removal:
        corners = np.asarray(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
        original_boxes = bounds[mask]
        xyz = original_boxes[:, :1] + corners[None] * (original_boxes[:, 1:2] - original_boxes[:, :1])
        edited_xyz = transform_points(xyz, pivot, row)
        edited_bounds = np.concatenate([edited_bounds, np.stack([edited_xyz.min(1), edited_xyz.max(1)], axis=1)])
    limit = float(row['decode_limit'])
    candidates = np.concatenate([old, old + rng.normal(0, 0.02, old.shape), rng.uniform(-limit, limit, (512, 3))]).astype(np.float32)
    inside_box = np.zeros(len(candidates), dtype=bool)
    for box in edited_bounds:
        inside_box |= ((candidates >= box[0] - 0.01) & (candidates <= box[1] + 0.01)).all(1)
    empty = candidates[~inside_box]
    empty = empty[rng.choice(len(empty), min(64, len(empty)), replace=False)]
    pool = np.concatenate([old, other, target])
    ref = pool[rng.choice(len(pool), 128, replace=True)] + rng.normal(0, 0.015, (128, 3))
    values = {'ground': np.concatenate([old[:64], other[:64]]), 'labels': np.concatenate([np.ones(64), np.zeros(64)]), 'surface_target': target[:128], 'surface_other': other[:128], 'empty': empty, 'reference': ref}
    return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in values.items()}

def actual_meshes(row, root, partnet_root=None, return_face_mask=False):
    import trimesh
    with np.load(latent_path(row, root), allow_pickle=False) as data:
        center, scale = data['center'], float(data['scale'])
    parts = {}
    for path in sorted(source_dir(row, partnet_root).glob('*.obj')):
        v, f = parse_obj(path)
        parts[path.stem] = trimesh.Trimesh(vertices=(v - center) / scale, faces=f, process=False)
    target_ids = set(map(str, json.loads(row['target_obj_ids'])))
    if not target_ids.issubset(parts):
        raise ValueError('Missing target OBJ files')
    original = trimesh.util.concatenate(list(parts.values()))
    target = trimesh.util.concatenate([parts[k] for k in sorted(target_ids)])
    other = trimesh.util.concatenate([mesh for k, mesh in parts.items() if k not in target_ids])
    pivot = target.bounds.mean(0)
    edited_target = target.copy()
    edited_target.vertices = transform_points(target.vertices, pivot, row)
    edited = other if row['operation'] == 'remove' else trimesh.util.concatenate([other, edited_target])
    result = original, edited, other, target if row['operation'] == 'remove' else edited_target
    if return_face_mask:
        truth = np.concatenate([np.full(len(mesh.faces),key in target_ids) for key,mesh in parts.items()])
        return (*result,truth)
    return result
