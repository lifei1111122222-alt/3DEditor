
from pathlib import Path
import sys
import numpy as np
import torch
def add_michelangelo_path(repo_dir):
    repo_dir = Path(repo_dir).resolve()
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Michelangelo repository not found: {repo_dir}")
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
class MichelangeloShapeEncoder:   
    def __init__(self, repo_dir, config_path, checkpoint_path, device=None):
        self.repo_dir = Path(repo_dir).resolve()
        self.config_path = Path(config_path).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not self.config_path.is_file():
            raise FileNotFoundError(self.config_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        add_michelangelo_path(self.repo_dir)
        from michelangelo.utils.misc import get_config_from_file, instantiate_from_config
        config = get_config_from_file(str(self.config_path))
        model_config = config.model if hasattr(config, "model") else config
        shape_config = model_config.params.shape_module_cfg
        self.model = instantiate_from_config(shape_config, device=None, dtype=None)
        # Keep the unused CLIP and optimizer tensors file-backed on large Lightning checkpoints.
        from zipfile import is_zipfile
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False,
                                mmap=is_zipfile(self.checkpoint_path))
        state_dict = checkpoint.get("state_dict", checkpoint)
        expected = self.model.state_dict()
        matched = {}
        for key, value in state_dict.items():
            candidates = [key]
            for prefix in ("model.shape_model.", "shape_model.", "model."):
                if key.startswith(prefix):
                    candidates.append(key[len(prefix):])
            for candidate in candidates:
                if candidate in expected and expected[candidate].shape == value.shape:
                    matched[candidate] = value
                    break
        print(f"Shape VAE matched tensors: {len(matched)}/{len(expected)}")
        if len(matched) < 0.8 * len(expected):
            raise RuntimeError("Too few Shape VAE tensors matched; inspect checkpoint keys before continuing.")
        incompatible = self.model.load_state_dict(matched, strict=False)
        print("Missing tensors:", len(incompatible.missing_keys))
        self.model = self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        print("Shape VAE loaded without constructing the CLIP module.")
        print("Device:", self.device)


    @torch.inference_mode()
    def encode_surface(self, surface_xyz_normals, sample_posterior=False):
        surface = np.asarray(surface_xyz_normals, dtype=np.float32)
        if surface.ndim != 2 or surface.shape[1] != 6:
            raise ValueError(f"Expected (P,6) XYZ+normal input, got {surface.shape}")
        if len(surface) < 1 or not np.isfinite(surface).all():
            raise ValueError("Surface is empty or contains NaN/Inf")
        surface_tensor = torch.from_numpy(surface).unsqueeze(0).to(self.device)
        _, z_q, _ = self.model.encode(pc=surface_tensor[..., :3], feats=surface_tensor[..., 3:6], sample_posterior=sample_posterior)
        if z_q.ndim != 3:
            raise RuntimeError(f"Expected (B,N,D) latent tensor, got {tuple(z_q.shape)}")
        return z_q[0].detach().float().cpu()

    @torch.inference_mode()
    def decode_latent_to_mesh(self, latent, output_path=None, center=None, scale=None, bounds=(-1.25, -1.25, -1.25, 1.25, 1.25, 1.25), octree_depth=7, num_chunks=10000):
        from functools import partial
        import trimesh
        from michelangelo.models.tsal.inference_utils import extract_geometry
        latent = torch.as_tensor(latent, dtype=torch.float32, device=self.device)
        if latent.ndim == 2:
            latent = latent.unsqueeze(0)
        if latent.ndim != 3 or latent.shape[0] != 1:
            raise ValueError(f"Expected latent shape (256, 64) or (1, 256, 64), got {tuple(latent.shape)}")
        if not torch.isfinite(latent).all():
            raise ValueError("Latent contains NaN or Inf")
        decoded_latents = self.model.decode(latent)
        geometric_func = partial(self.model.query_geometry, latents=decoded_latents)
        mesh_v_f, has_surface = extract_geometry(geometric_func=geometric_func, device=latent.device, bounds=bounds, octree_depth=octree_depth, num_chunks=num_chunks)
        if not bool(has_surface[0]):
            raise RuntimeError("Michelangelo decoder did not produce a surface")
        vertices, faces = mesh_v_f[0]
        if vertices is None or faces is None:
            raise RuntimeError("Michelangelo returned an empty mesh")
        if torch.is_tensor(vertices):
            vertices = vertices.detach().cpu().numpy()
        if torch.is_tensor(faces):
            faces = faces.detach().cpu().numpy()
        mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=False)
        if center is not None:
            if scale is None or float(scale) <= 0:
                raise ValueError("A positive scale is required when center is provided")
            mesh.vertices = mesh.vertices * float(scale) + np.asarray(center, dtype=np.float32).reshape(1, 3)
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            mesh.export(output_path)
        return mesh


class PartFieldEncoder:
    """Frozen Objaverse checkpoint. The 448-D point field is separate from AE latents."""

    upstream = '373025dbd283bb44cc4a6dc78c99994dbc91de32'
    revision = '90b9b1e08b6a12fdcb6ee26b4854a26235e1765f'
    weights_hash = '463efc8a3afd3913142aa025e0125c00f16ef452b8de6a132ebe32bbe7877ee4'
    bundle_hash = 'f1737d40d6dfcab6dba04ae914424f0eb0556dba13779b25de2e8b34561d7e23'

    def __init__(self, folder, device='cuda'):
        import hashlib
        from zipfile import ZipFile
        import yaml
        from collections import OrderedDict
        from yacs.config import CfgNode
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('The upstream mixed-precision point pipeline requires CUDA')
        folder = Path(folder).resolve()
        archive = folder / 'source.zip'
        weights = folder / 'model_objaverse.ckpt'
        if hashlib.sha256(archive.read_bytes()).hexdigest() != self.bundle_hash:
            raise ValueError('Unexpected PartField inference bundle')
        checksum = hashlib.sha256()
        with weights.open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                checksum.update(block)
        if checksum.hexdigest() != self.weights_hash:
            raise ValueError('PartField checkpoint mismatch')
        if str(archive) not in sys.path:
            sys.path.insert(0, str(archive))
        import partfield
        if not str(partfield.__file__).startswith(str(archive)):
            raise ImportError('A different partfield package is already loaded')
        from partfield.config.defaults import _C
        from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder, sample_triplane_feat
        from partfield.model.triplane import TriplaneTransformer
        cfg = _C.clone()
        with ZipFile(archive) as bundle:
            cfg.merge_from_other_cfg(CfgNode(yaml.safe_load(bundle.read('configs/final/demo.yaml'))))
        self.sample = sample_triplane_feat
        # Only the two submodules called by Model.predict_step for point clouds.
        model = torch.nn.ModuleDict({
            'pvcnn': TriPlanePC2Encoder(cfg.pvcnn, device=str(self.device), shape_min=-1,
                                        shape_length=2, use_2d_feat=cfg.use_2d_feat),
            'triplane_transformer': TriplaneTransformer(
                input_dim=cfg.triplane_channels_low * 2, transformer_dim=1024,
                transformer_layers=6, transformer_heads=8, triplane_low_res=32,
                triplane_high_res=cfg.triplane_resolution, triplane_dim=cfg.triplane_channels_high)
        })
        # Lightning saved unused training metadata as a dict subclass. Load it as
        # plain OrderedDict so weights_only can populate the mapping and attributes.
        with torch.serialization.safe_globals([(OrderedDict, 'yacs.config.CfgNode')]):
            state = torch.load(weights, weights_only=True, map_location='cpu', mmap=True)['state_dict']
        used = {k: v for k, v in state.items() if k != 'logit_scale' and not k.startswith('sdf_decoder.')}
        model.load_state_dict(used, strict=True)
        self.model = model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def point_features(self, source, probes=None):
        """Fit normalization and the feature planes to source only. Probes are read-only queries."""
        x = np.asarray(source, dtype=np.float32)
        if x.shape != (8192, 3) or not np.isfinite(x).all():
            raise ValueError('Expected a finite 8192 x 3 source cloud')
        low = x.min(axis=0)
        high = x.max(axis=0)
        extent = float((high - low).max())
        if extent <= 0:
            raise ValueError('Degenerate source shape')
        center = (low + high) * 0.5
        scale = 1.8 / extent
        pc = torch.as_tensor((x - center) * scale, device=self.device).unsqueeze(0)
        with torch.autocast('cuda', dtype=torch.float16):
            encoded = self.model.pvcnn(pc, pc)
            planes = self.model.triplane_transformer(encoded)[:, :, 64:]
            queries = pc
            if probes is not None:
                q = np.asarray(probes, dtype=np.float32)
                if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
                    raise ValueError('Invalid query positions')
                additional = torch.as_tensor((q - center) * scale, device=self.device)
                queries = torch.cat([pc, additional.unsqueeze(0)], dim=1)
            features = self.sample(planes, queries.half())[0].float().cpu().numpy()
        norms = np.linalg.norm(features, axis=-1, keepdims=True)
        if features.shape != (queries.shape[1], 448) or not np.isfinite(norms).all() or norms.min() <= 0:
            raise RuntimeError('Invalid PartField feature field')
        features = np.ascontiguousarray(features / norms)
        return features[:len(x)], features[len(x):]


class SuperDecEncoder:
    """Pretrained normalized SuperDec, frozen feed-forward path used by Prox-E."""

    upstream = 'f21922493c0479adf9c6a8b3674b98c7b03be961'
    weights_hash = '20cf3169f255a4bda85ed551128dd762506ac430bded1ffc1179de368494b14a'

    def __init__(self, folder, device='cuda'):
        import hashlib
        from types import ModuleType
        from zipfile import ZipFile
        from omegaconf import OmegaConf
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('The released positional encoder allocates its table on CUDA')
        folder = Path(folder).resolve()
        archive = folder / 'source.zip'
        with ZipFile(archive) as bundle:
            if bundle.comment.decode() != 'https://github.com/elisabettafedele/superdec/tree/' + self.upstream:
                raise ValueError('Unexpected SuperDec source revision')
        weights = folder / 'ckpt.pt'
        config = folder / 'config.yaml'
        if hashlib.sha256(weights.read_bytes()).hexdigest() != self.weights_hash:
            raise ValueError('SuperDec checkpoint mismatch')
        if hashlib.sha256(config.read_bytes()).hexdigest() != '34ee7384549bfc903e229e2c21d5f5d9264c2723d5c7a355c58e135e1132af52':
            raise ValueError('SuperDec configuration mismatch')
        if str(archive) not in sys.path:
            sys.path.insert(0, str(archive))
        import superdec
        if not str(superdec.__file__).startswith(str(archive)):
            raise ImportError('Another SuperDec installation is already loaded')
        # The upstream import normally JIT-compiles two CUDA extensions.
        # Provide their inference equivalents without changing the installed toolchain.
        if 'superdec.superdec' not in sys.modules:
            ops = ModuleType('superdec.functional')
            ops.avg_voxelize = self.avg_voxelize
            ops.trilinear_devoxelize = self.trilinear_devoxelize
            disabled = ModuleType('superdec.lm_optimization.lm_optimizer')
            disabled.LMOptimizer = None
            superdec.functional = ops
            sys.modules[ops.__name__] = ops
            sys.modules[disabled.__name__] = disabled
        from superdec.superdec import SuperDec
        state = torch.load(weights, map_location='cpu', weights_only=True)
        model = SuperDec(OmegaConf.load(config).superdec)
        model.lm_optimization = False
        model.load_state_dict(state['model_state_dict'], strict=True)
        self.model = model.to(self.device).eval().requires_grad_(False)

    @staticmethod
    def avg_voxelize(features, coords, r):
        b, c, n = features.shape
        x, y, z = coords.long().unbind(dim=1)
        index = ((x * r + y) * r + z).view(b, 1, n)
        counts = features.new_zeros(b, 1, r ** 3)
        counts.scatter_add_(2, index, features.new_ones(b, 1, n))
        total = features.new_zeros(b, c, r ** 3)
        total.scatter_add_(2, index.expand(b, c, n), features)
        return total.div_(counts.clamp_min_(1)).view(b, c, r, r, r)

    @staticmethod
    def trilinear_devoxelize(features, coords, r, training):
        if training:
            raise RuntimeError('Frozen SuperDec inference only')
        # grid_sample indexes W,H,D whereas the original kernels store D=x,H=y,W=z.
        grid = coords.transpose(1, 2).flip(-1) * (2.0 / (r - 1)) - 1.0
        xyz = grid[:, None, None, :, :]
        value = torch.nn.functional.grid_sample(features, xyz, mode='bilinear', align_corners=True)
        return value[:, :, 0, 0, :]

    @torch.inference_mode()
    def decompose(self, points):
        """Use only source XYZ. Return soft assignments and parameters in the input frame."""
        x = np.asarray(points, dtype=np.float64)
        if x.ndim != 3 or x.shape[1] not in (4096, 8192) or x.shape[2] != 3 or not np.isfinite(x).all():
            raise ValueError('Expected finite (B,4096,3) or (B,8192,3) source clouds')
        origin = x.mean(axis=1, keepdims=True)
        x = x - origin
        scale = 2 * np.abs(x).max(axis=(1, 2), keepdims=True)
        if np.any(scale <= 0):
            raise ValueError('Degenerate source shape')
        data = torch.as_tensor(x / scale, device=self.device, dtype=torch.float32)
        out = {k: v.cpu().numpy() for k, v in self.model(data).items()}
        if out['assign_matrix'].shape != (*x.shape[:2], 16) or not all(np.isfinite(v).all() for v in out.values()):
            raise RuntimeError('Invalid SuperDec output')
        out['trans'] = out['trans'] * scale + origin
        out['scale'] = out['scale'] * scale
        return out


class TripoSGShapeEncoder:
    """Frozen upstream TripoSG geometry VAE. No diffusion or image components."""

    upstream = 'fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c'
    revision = '2c1c516d22d58db486a058d98d31bb6177344e06'
    weights_hash = 'a2e667c24927a5a35e5f19fcb4c75890e9399aa966b6db8131d7df733a750c8b'

    def __init__(self, folder, device='cuda'):
        import hashlib
        import json
        from zipfile import ZipFile
        from safetensors.torch import load_file
        folder = Path(folder).resolve()
        archive = folder / 'vae_source.zip'
        with ZipFile(archive) as bundle:
            if bundle.comment.decode() != 'https://github.com/VAST-AI-Research/TripoSG/tree/' + self.upstream:
                raise ValueError('Unexpected TripoSG source revision')
        if str(archive) not in sys.path:
            sys.path.insert(0, str(archive))
        from triposg.models.autoencoders import autoencoder_kl_triposg as module
        if not str(module.__file__).startswith(str(archive)):
            raise ImportError('Another TripoSG installation is already loaded')
        # The upstream module calls fps but comments out its torch_cluster import.
        if not hasattr(module, 'fps'):
            module.fps = self._fps
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        weights = folder / 'diffusion_pytorch_model.safetensors'
        checksum = hashlib.sha256()
        with weights.open('rb') as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
                checksum.update(block)
        if checksum.hexdigest() != self.weights_hash:
            raise ValueError('TripoSG VAE weight checksum mismatch')
        self.device = torch.device(device)
        config = {k: v for k, v in config.items() if not k.startswith('_')}
        model = module.TripoSGVAEModel(**config)
        model.load_state_dict(load_file(str(weights)), strict=True)
        self.model = model.to(self.device).eval().requires_grad_(False)

    @staticmethod
    def _fps(xyz, batch, ratio, random_start):
        """Batched farthest point sampling, deterministic start for inference."""
        if random_start or ratio != 0.25:
            raise ValueError('Only the upstream VAE evaluation path is supported')
        b = int(batch[-1].item()) + 1
        x = xyz.float().reshape(b, -1, 3)
        n = x.shape[1]
        if n % 4 or not torch.equal(batch, torch.arange(b, device=x.device).repeat_interleave(n)):
            raise ValueError('Expected equal, contiguous FPS batches')
        selected = torch.empty((b, n // 4), dtype=torch.long, device=x.device)
        distance = x.new_full((b, n), torch.inf)
        start = torch.zeros(b, dtype=torch.long, device=x.device)
        row = torch.arange(b, device=x.device)
        for j in range(n // 4):
            selected[:, j] = start
            diff = x - x[row, start].unsqueeze(1)
            distance = torch.minimum(distance, diff.square().sum(-1))
            start = distance.argmax(dim=1)
        return (selected + row[:, None] * n).flatten()

    @torch.no_grad()
    def encode_surface(self, surface, seed=2026):
        """XYZ and normals. Keep the posterior mean and upstream default 2048 queries."""
        x = torch.as_tensor(surface, dtype=torch.float32, device=self.device)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3 or x.shape[1:] != (8192, 6) or not torch.isfinite(x).all():
            raise ValueError('Expected finite (B,8192,6) XYZ and normal vectors')
        z = self.model.encode(x, num_tokens=2048, seed=seed).latent_dist.mean
        if z.shape[1:] != (2048, 64) or not torch.isfinite(z).all():
            raise ValueError('Invalid TripoSG posterior mean')
        return z

    def field(self, z, queries, chunk=32768):
        """Query logits in source coordinates. Gradients w.r.t. z stay enabled."""
        return self.model.decode(z, queries, num_chunks=chunk).sample[..., 0]

    @torch.no_grad()
    def reference_mesh(self, surface, seed=2026):
        """Upstream scripts/inference_vae.py settings with fixed random seeds."""
        import copy
        import trimesh
        from triposg.inference_utils import hierarchical_extract_geometry
        if self.device.type != 'cuda':
            raise ValueError('The upstream hierarchical extractor requires CUDA')
        x = torch.as_tensor(surface, dtype=torch.float16, device=self.device)
        if x.shape != (204800, 6) or not torch.isfinite(x).all():
            raise ValueError('Expected 204800 XYZ and normal vectors')
        half_model = copy.deepcopy(self.model).half()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        posterior = half_model.encode(x.unsqueeze(0), seed=seed).latent_dist
        z = posterior.sample(generator=generator)
        def query(points):
            return half_model.decode(z, sampled_points=points).sample
        result = hierarchical_extract_geometry(query, self.device, bounds=(-1.005,) * 3 + (1.005,) * 3,
                                               dense_octree_depth=8, hierarchical_octree_depth=9)
        vertices, faces = result[0]
        if vertices is None or not np.isfinite(vertices).all() or not len(faces):
            raise ValueError('Empty upstream mesh')
        return trimesh.Trimesh(vertices, faces, process=False)

    @torch.no_grad()
    def extract_mesh(self, z, cells=144, bound=1.44):
        from skimage.measure import marching_cubes
        import trimesh
        if z.shape != (1, 2048, 64):
            raise ValueError('Decode one TripoSG object at a time')
        axis = torch.linspace(-bound, bound, cells + 1, device=self.device)
        points = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).view(1, -1, 3)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == 'cuda'):
            logits = self.field(z, points)
        grid = logits.float().cpu().numpy().reshape((cells + 1,) * 3)
        if not np.isfinite(grid).all() or not grid.min() < 0 < grid.max():
            raise ValueError('No finite zero crossing in the evaluation volume')
        vertices, faces, _, _ = marching_cubes(grid, level=0, spacing=(2 * bound / cells,) * 3)
        return trimesh.Trimesh(vertices - bound, faces, process=False)


