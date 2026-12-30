import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import trimesh
from tqdm import tqdm
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.partnet import parse_obj
PROTOCOL = 'stage0_surface_8192_detail2048_v1'
N_POINTS = 8192
N_DETAIL = 2048
SHARD_SIZE = 256
SPLITS = ('train', 'val', 'test')
def stable_seed(key):
    return int(hashlib.sha256(str(key).encode('utf-8')).hexdigest()[:8], 16)
def build_plans(root, caproot, partnet_root):
    columns = ['model_id', 'split', 'category', 'source_model_dir', 'deformation_path']
    pn = pd.read_csv(root / 'outputs/partnet_four_operations/deformation_manifest.csv', usecols=columns, dtype=str, keep_default_na=False)
    if pn.groupby('model_id')['split'].nunique().max() != 1 or not set(pn['split']).issubset(SPLITS):
        raise ValueError('Invalid PartNet model split')
    pn = pn.drop_duplicates('model_id').sort_values('model_id').reset_index(drop=True)
    pn['source'] = 'partnet'
    if partnet_root is not None:
        pn['source_model_dir'] = [str(partnet_root / uid) for uid in pn['model_id']]
    cp = pd.read_csv(caproot / 'manifests/download_plan_160001.csv', dtype=str, keep_default_na=False)
    cp = cp.drop_duplicates('object_uid').sort_values('object_uid').reset_index(drop=True)
    cp = cp.rename(columns={'object_uid': 'model_id'})
    order = np.random.default_rng(2026).permutation(len(cp))
    cp['split'] = 'test'
    cp.loc[order[:int(len(cp) * 0.90)], 'split'] = 'train'
    cp.loc[order[int(len(cp) * 0.90):int(len(cp) * 0.95)], 'split'] = 'val'
    cp['source'] = 'cap3d'
    cp['mesh_path'] = [str(caproot / 'meshes' / p) for p in cp['mesh_relative_path']]
    cp = cp[['model_id', 'split', 'category', 'caption', 'source', 'mesh_path']]
    return [pn, cp]
def valid_mesh(vertices, faces):
    if len(vertices) == 0 or len(faces) == 0 or not np.isfinite(vertices).all():
        raise ValueError('Empty or non-finite mesh')
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError('Invalid surface area')
    return mesh
def partnet_model(row, root):
    uid = row['model_id']
    field = Path(row['deformation_path'])
    if not field.is_file():
        field = root / 'outputs/partnet_four_operations/fields' / uid[-2:] / f'{uid}.npz'
    with np.load(field, allow_pickle=False) as data:
        center = np.asarray(data['center'], dtype=np.float64)
        scale = float(data['scale'])
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid PartNet normalization')
    files = sorted((Path(row['source_model_dir']) / 'objs').glob('*.obj'))
    if not files:
        raise FileNotFoundError(row['source_model_dir'])
    meshes = []
    for path in files:
        vertices, faces = parse_obj(path)
        meshes.append(valid_mesh((vertices - center) / scale, faces))
    return meshes, [path.stem for path in files], center, scale
def cap3d_model(row):
    path = Path(row['mesh_path'])
    if not path.is_file():
        raise FileNotFoundError(path)
    mesh = trimesh.load(path, force='mesh', process=False, skip_materials=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError('Missing triangle geometry')
    vertices = np.asarray(mesh.vertices)
    center = vertices.mean(axis=0)
    scale = float(np.linalg.norm(vertices - center, axis=1).max())
    if not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid Cap3D normalization')
    mesh = valid_mesh((vertices - center) / scale, mesh.faces)
    return [mesh], [], center, scale
def sample_components(meshes, counts, rng):
    clouds, labels = [], []
    for index, (mesh, count) in enumerate(zip(meshes, counts)):
        if count == 0:
            continue
        points, _ = trimesh.sample.sample_surface(mesh, int(count), seed=int(rng.integers(0, 2**32)))
        clouds.append(points.astype(np.float32))
        labels.append(np.full(int(count), index, dtype=np.int32))
    points = np.concatenate(clouds, axis=0)
    labels = np.concatenate(labels, axis=0)
    if not np.isfinite(points).all() or len(points) != sum(counts):
        raise ValueError('Invalid sampled points')
    order = rng.permutation(len(points))
    return points[order], labels[order]
def process_model(row, root):
    partnet = row['source'] == 'partnet'
    meshes, part_ids, center, scale = partnet_model(row, root) if partnet else cap3d_model(row)
    rng = np.random.default_rng(stable_seed(f"{row['source']}:{row['model_id']}"))
    areas = np.asarray([mesh.area for mesh in meshes], dtype=np.float64)
    counts = rng.multinomial(N_POINTS, areas / areas.sum())
    points, labels = sample_components(meshes, counts, rng)
    payload = {'points': points, 'centers': center, 'scales': np.asarray(scale, dtype=np.float64)}
    extra = {}
    if partnet:
        counts = np.full(len(meshes), N_DETAIL // len(meshes), dtype=np.int64)
        counts[rng.permutation(len(meshes))[:N_DETAIL % len(meshes)]] += 1
        detail, detail_labels = sample_components(meshes, counts, rng)
        payload.update({'labels': labels, 'detail_points': detail, 'detail_labels': detail_labels})
        extra = {'part_ids': part_ids, 'part_bounds': [mesh.bounds.tolist() for mesh in meshes], 'part_areas': areas.tolist(), 'detail_parts_covered': int(np.count_nonzero(counts))}
    return payload, extra
def atomic_csv(rows, path, columns=None):
    temporary = path.with_suffix('.tmp')
    pd.DataFrame(rows, columns=columns).to_csv(temporary, index=False, encoding='utf-8-sig')
    temporary.replace(path)
def prepare_shard(rows, path, root, output):
    signature = hashlib.sha256(json.dumps({'protocol': PROTOCOL, 'rows': rows}, sort_keys=True).encode('utf-8')).hexdigest()
    if path.exists():
        metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        if metadata['signature'] != signature:
            raise RuntimeError(f'Shard plan mismatch: {path}')
        expected = ['points', 'centers', 'scales'] + (['labels', 'detail_points', 'detail_labels'] if rows[0]['source'] == 'partnet' else [])
        if metadata['samples'] and any(not (path / f'{key}.npy').is_file() for key in expected):
            raise RuntimeError(f'Incomplete shard: {path}')
        return metadata, True
    arrays, samples, failures = {}, [], []
    for row in tqdm(rows, desc=path.name, leave=False):
        try:
            payload, extra = process_model(row, root)
            record = dict(row, shard=str(path.relative_to(output)), row=len(samples))
            for key, value in payload.items():
                arrays.setdefault(key, []).append(value)
            samples.append(dict(record, **extra))
        except MemoryError:
            raise
        except Exception as error:
            failures.append(dict(row, error=f'{type(error).__name__}: {error}'))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    for key, values in arrays.items():
        np.save(temporary / f'{key}.npy', np.stack(values), allow_pickle=False)
    metadata = {'protocol': PROTOCOL, 'signature': signature, 'samples': samples, 'failures': failures}
    (temporary / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)
    return metadata, False
def main():
    parser = argparse.ArgumentParser(description='Stage 0 pointcloud dataset preparation')
    parser.add_argument('--data-root', type=Path, default=Path(r'F:\LatentFieldEditor'))
    parser.add_argument('--cap3d-root', type=Path, default=Path(r'F:\datasets\Cap3D'))
    parser.add_argument('--partnet-root', type=Path, default=None)
    parser.add_argument('--max-new-shards', type=int, default=None)
    args = parser.parse_args()
    if args.max_new_shards is not None and args.max_new_shards < 1:
        parser.error('--max-new-shards must be positive')
    root = args.data_root.resolve()
    output = root / 'outputs/pointcloud_autoencoder'
    output.mkdir(parents=True, exist_ok=True)
    plans = build_plans(root, args.cap3d_root.resolve(), args.partnet_root.resolve() if args.partnet_root else None)
    print('Protocol:', PROTOCOL, flush=True)
    print('Planned models:', pd.concat(plans).groupby(['source', 'split']).size().to_dict(), flush=True)
    print('Free disk GiB:', round(shutil.disk_usage(output).free / 1024**3, 2), flush=True)
    samples, failures = [], []
    new_shards, reused_shards = 0, 0
    for plan in plans:
        source = plan.iloc[0]['source']
        new_source = 0
        for split in SPLITS:
            rows = plan[plan['split'] == split].to_dict('records')
            for start in range(0, len(rows), SHARD_SIZE):
                path = output / source / split / f'shard_{start // SHARD_SIZE:05d}'
                if not path.exists() and args.max_new_shards is not None and new_source >= args.max_new_shards:
                    continue
                metadata, reused = prepare_shard(rows[start:start + SHARD_SIZE], path, root, output)
                samples.extend({k: v for k, v in row.items() if k not in ('part_ids', 'part_bounds', 'part_areas')} for row in metadata['samples'])
                failures.extend(metadata['failures'])
                new_source += int(not reused)
                new_shards += int(not reused)
                reused_shards += int(reused)
                if not reused:
                    print(f'{source}/{split}/{path.name} | success={len(metadata["samples"])} | failed={len(metadata["failures"])}', flush=True)
    if samples:
        atomic_csv(samples, output / 'manifest.csv')
    atomic_csv(failures, output / 'failures.csv', columns=None if failures else ['source', 'model_id', 'split', 'error'])
    print('========== STAGE 0 DATA SUMMARY ==========', flush=True)
    print('New shards:', new_shards, '| Reused shards:', reused_shards, flush=True)
    print('Successful models:', len(samples), '| Failed models:', len(failures), flush=True)
    if samples:
        print(pd.DataFrame(samples).groupby(['source', 'split']).size().to_string(), flush=True)
    print('Output:', output, flush=True)
if __name__ == '__main__':
    main()
