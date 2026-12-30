import torch
from torch import nn
import torch.nn.functional as F
class PointCloudAutoencoder(nn.Module):
    def __init__(self, tokens=256, latent_dim=96, hidden_dim=192, heads=6, grid_size=8, encoder_layers=2, decoder_layers=3):
        super().__init__()
        self.tokens = tokens
        self.latent_dim = latent_dim
        self.grid_size = grid_size
        self.voxels = grid_size ** 3
        self.point_mlp = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 96), nn.GELU())
        self.voxel_projection = nn.Sequential(nn.Linear(196, hidden_dim), nn.LayerNorm(hidden_dim))
        self.grid_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim * 4, dropout=0.0, activation='gelu', batch_first=True, norm_first=True), encoder_layers, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(1, tokens, hidden_dim) * 0.02)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=0.0, batch_first=True)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.latent_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim * 4, dropout=0.0, activation='gelu', batch_first=True, norm_first=True), 1, enable_nested_tensor=False)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder_position = nn.Parameter(torch.randn(1, tokens, hidden_dim) * 0.02)
        self.latent_decoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim * 4, dropout=0.0, activation='gelu', batch_first=True, norm_first=True), decoder_layers, enable_nested_tensor=False)
        self.center_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 96), nn.GELU(), nn.Linear(96, 3))
        self.patch_scale = nn.Linear(hidden_dim, 1)
        self.patch_features = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 96), nn.GELU())
        self.grid_projection = nn.Sequential(nn.Linear(2, 96), nn.GELU(), nn.Linear(96, 96))
        self.fold = nn.Sequential(nn.GELU(), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 3))
        axis = (torch.arange(grid_size, dtype=torch.float32) + 0.5) * (2.0 / grid_size) - 1.0
        self.register_buffer('voxel_centers', torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(1, self.voxels, 3), persistent=False)
        u = torch.linspace(-1.0, 1.0, 8)
        v = torch.linspace(-1.0, 1.0, 4)
        self.register_buffer('fold_grid', torch.stack(torch.meshgrid(u, v, indexing='ij'), dim=-1).reshape(1, 1, 32, 2), persistent=False)
    def encode(self, points, point_weights=None):
        if points.ndim != 3 or points.shape[-1] != 3 or points.shape[1] == 0:
            raise ValueError('Expected nonempty (B,N,3) point cloud')
        points = points.float()
        batch = points.shape[0]
        grid = self.grid_size
        indices = ((points + 1.0) * (grid / 2.0)).floor().long().clamp(0, grid - 1)
        voxel_id = indices[..., 0] * grid ** 2 + indices[..., 1] * grid + indices[..., 2]
        centers = (indices.float() + 0.5) * (2.0 / grid) - 1.0
        features = self.point_mlp(torch.cat([points, (points - centers) * grid], dim=-1)).float()
        indices_expanded = voxel_id.unsqueeze(-1).expand(-1, -1, features.shape[-1])
        weights = torch.ones_like(points[..., :1]) if point_weights is None else point_weights
        counts = points.new_zeros(batch, self.voxels, 1).scatter_add_(1, voxel_id.unsqueeze(-1), weights)
        values = features if point_weights is None else features * weights
        sums = features.new_zeros(batch, self.voxels, features.shape[-1]).scatter_add_(1, indices_expanded, values)
        maxima = features.new_full((batch, self.voxels, features.shape[-1]), -torch.inf).scatter_reduce_(1, indices_expanded, features, reduce='amax', include_self=True)
        padding = counts[..., 0] == 0
        maxima = maxima.masked_fill(padding.unsqueeze(-1), 0.0)
        pooled = torch.cat([sums / counts.clamp_min(1.0), maxima, self.voxel_centers.expand(batch, -1, -1), counts.log1p() / 8.0], dim=-1)
        memory = self.grid_encoder(self.voxel_projection(pooled), src_key_padding_mask=padding)
        queries = self.queries.expand(batch, -1, -1)
        normalized_memory = self.memory_norm(memory)
        attended, _ = self.cross_attention(self.query_norm(queries), normalized_memory, normalized_memory, key_padding_mask=padding, need_weights=False)
        return self.to_latent(self.latent_encoder(queries + attended))
    def decode(self, latent, return_coarse=False):
        if latent.ndim != 3 or tuple(latent.shape[1:]) != (self.tokens, self.latent_dim):
            raise ValueError(f'Expected (B,{self.tokens},{self.latent_dim}) latent')
        features = self.latent_decoder(self.from_latent(latent) + self.decoder_position)
        with torch.autocast(device_type=features.device.type, enabled=False):
            centers = self.center_head(features.float())
            scale = 0.025 + 0.425 * torch.sigmoid(self.patch_scale(features.float()))
        patch = self.patch_features(features).unsqueeze(2) + self.grid_projection(self.fold_grid)
        offsets = self.fold(patch).float().tanh() * scale.unsqueeze(2)
        points = (centers.unsqueeze(2) + offsets).reshape(latent.shape[0], self.tokens * 32, 3)
        return (points, centers) if return_coarse else points
    def forward(self, points):
        latent = self.encode(points)
        reconstructed, coarse = self.decode(latent, return_coarse=True)
        return reconstructed, coarse, latent
@torch.no_grad()
def nearest_indices(a, b, chunk=512, both=True, patch_size=None):
    a = a.detach().float().contiguous()
    b = b.detach().float().contiguous()
    if a.shape[1] == 0 or b.shape[1] == 0:
        raise ValueError('Nearest-neighbor search requires nonempty clouds')
    forward = []
    alternatives = []
    if both:
        best = b.new_full(b.shape[:2], torch.inf)
        reverse = torch.zeros(b.shape[:2], dtype=torch.long, device=b.device)
    for start in range(0, a.shape[1], chunk):
        distance = torch.cdist(a[:, start:start + chunk], b, p=2, compute_mode='use_mm_for_euclid_dist')
        forward.append(distance.argmin(dim=2))
        if patch_size is not None:
            patch_dist = distance.unflatten(-1, (-1, patch_size)).amin(dim=-1)
            alternatives.append(patch_dist.topk(3, dim=2, largest=False, sorted=True))
        if both:
            value, index = distance.min(dim=1)
            update = value < best
            best = torch.where(update, value, best)
            reverse = torch.where(update, index + start, reverse)
    if patch_size is not None:
        distances = torch.cat([item.values for item in alternatives], dim=1)
        indices = torch.cat([item.indices for item in alternatives], dim=1)
        return torch.cat(forward, dim=1), reverse if both else None, distances, indices
    return torch.cat(forward, dim=1), reverse if both else None
def point_distance(a, b, indices, squared=True):
    differences = a.float() - b.float().gather(1, indices.unsqueeze(-1).expand(-1, -1, 3))
    return differences.square().sum(dim=-1) if squared else torch.linalg.vector_norm(differences, dim=-1)
def chamfer_values(a, b, chunk=512):
    ia, ib = nearest_indices(a, b, chunk, both=True)
    d1 = point_distance(a, b, ia, squared=True)
    d2 = point_distance(b, a, ib, squared=True)
    cd2 = 0.5 * (d1.mean(dim=1) + d2.mean(dim=1))
    cd1 = 0.5 * (point_distance(a, b, ia, squared=False).mean(dim=1) + point_distance(b, a, ib, squared=False).mean(dim=1))
    return cd2, cd1
def coverage_values(target, prediction, chunk=512, squared=True):
    index, _ = nearest_indices(target, prediction, chunk, both=False)
    return point_distance(target, prediction, index, squared=squared).mean(dim=1)
def reconstruction_loss(predicted, coarse, target, detail, points=4096, chunk=512, generator=None):
    pred_ids = torch.randperm(predicted.shape[1], generator=generator, device=predicted.device)[:points]
    gt_ids = torch.randperm(target.shape[1], generator=generator, device=target.device)[:points]
    prediction = predicted[:, pred_ids].float()
    reference = target[:, gt_ids].float()
    cd2, cd1 = chamfer_values(prediction, reference, chunk)
    coarse2, _ = chamfer_values(coarse.float(), reference, chunk)
    detail2 = coverage_values(detail.float(), predicted.float(), chunk).mean() if detail.shape[1] else cd2.new_zeros(())
    loss = cd2.mean() + 0.1 * cd1.mean() + 0.3 * coarse2.mean() + 0.5 * detail2
    return loss, {'cd_squared': cd2.mean(), 'cd': cd1.mean(), 'coarse': coarse2.mean(), 'detail': detail2}
class DetailPointCloudAutoencoder(PointCloudAutoencoder):
    def __init__(self, tokens=256, latent_dim=96, hidden_dim=192, heads=6, grid_size=8, encoder_layers=2, decoder_layers=3, fine_grid_size=16):
        super().__init__(tokens=tokens, latent_dim=latent_dim, hidden_dim=hidden_dim, heads=heads, grid_size=grid_size, encoder_layers=encoder_layers, decoder_layers=decoder_layers)
        self.fine_grid_size = fine_grid_size
        self.fine_voxels = fine_grid_size ** 3
        self.fine_point_mlp = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.fine_memory_projection = nn.Sequential(nn.Linear(141, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.fine_query_projection = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.fine_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=0.0, batch_first=True)
        self.fine_ffn = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))
        self.fine_latent_head = nn.Linear(hidden_dim, latent_dim)
        self.detail_affine = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 128), nn.GELU(), nn.Linear(128, 12))
        self.detail_patch_input = nn.Linear(101, 96)
        self.detail_patch_token = nn.Linear(hidden_dim, 96)
        self.detail_patch_attention = nn.TransformerEncoderLayer(96, 4, 192, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
        self.detail_patch_head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 3))
        axis = (torch.arange(fine_grid_size, dtype=torch.float32) + 0.5) * (2.0 / fine_grid_size) - 1.0
        self.register_buffer('fine_voxel_centers', torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(1, self.fine_voxels, 3), persistent=False)
        for head in (self.fine_latent_head, self.detail_affine[-1], self.detail_patch_head[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
    def encode(self, points, point_weights=None):
        base_latent = super().encode(points, point_weights)
        points = points.float()
        batch = points.shape[0]
        grid = self.fine_grid_size
        indices = ((points + 1.0) * (grid / 2.0)).floor().long().clamp(0, grid - 1)
        voxel_id = indices[..., 0] * grid ** 2 + indices[..., 1] * grid + indices[..., 2]
        centers = (indices.float() + 0.5) * (2.0 / grid) - 1.0
        relative = (points - centers) * grid
        features = self.fine_point_mlp(torch.cat([points, relative], dim=-1)).float()
        feature_ids = voxel_id.unsqueeze(-1).expand(-1, -1, features.shape[-1])
        weights = torch.ones_like(points[..., :1]) if point_weights is None else point_weights
        counts = points.new_zeros(batch, self.fine_voxels, 1).scatter_add_(1, voxel_id.unsqueeze(-1), weights)
        values = features if point_weights is None else features * weights
        sums = features.new_zeros(batch, self.fine_voxels, features.shape[-1]).scatter_add_(1, feature_ids, values)
        maxima = features.new_full((batch, self.fine_voxels, features.shape[-1]), -torch.inf).scatter_reduce_(1, feature_ids, features, reduce='amax', include_self=True)
        padding = counts[..., 0] == 0
        maxima = maxima.masked_fill(padding.unsqueeze(-1), 0.0)
        left = [0, 1, 2, 0, 0, 1]
        right = [0, 1, 2, 1, 2, 2]
        moments = torch.cat([relative, relative[..., left] * relative[..., right]], dim=-1)
        if point_weights is not None:
            moments = moments * weights
        moment_ids = voxel_id.unsqueeze(-1).expand(-1, -1, 9)
        moments = points.new_zeros(batch, self.fine_voxels, 9).scatter_add_(1, moment_ids, moments) / counts.clamp_min(1.0)
        mean = moments[..., :3]
        covariance = moments[..., 3:] - mean[..., left] * mean[..., right]
        packed_count = int((~padding).sum(dim=1).max().item())
        packed_ids = torch.argsort(padding.to(torch.int32), dim=1, stable=True)[:, :packed_count]
        pooled = torch.cat([sums / counts.clamp_min(1.0), maxima, self.fine_voxel_centers.expand(batch, -1, -1), mean, covariance, counts.log1p() / 8.0], dim=-1)
        packed = pooled.gather(1, packed_ids.unsqueeze(-1).expand(-1, -1, pooled.shape[-1]))
        packed_padding = padding.gather(1, packed_ids)
        memory = self.fine_memory_projection(packed)
        query = self.fine_query_projection(base_latent)
        attended, _ = self.fine_attention(query, memory, memory, key_padding_mask=packed_padding, need_weights=False)
        refined = query + attended
        return base_latent + self.fine_latent_head(refined + self.fine_ffn(refined))
    def decode(self, latent, return_coarse=False, patch_ids=None):
        if latent.ndim != 3 or tuple(latent.shape[1:]) != (self.tokens, self.latent_dim):
            raise ValueError(f'Expected (B,{self.tokens},{self.latent_dim}) latent')
        features = self.latent_decoder(self.from_latent(latent) + self.decoder_position)
        if patch_ids is not None:
            features = features.gather(1, patch_ids.unsqueeze(-1).expand(-1, -1, features.shape[-1]))
        with torch.autocast(device_type=features.device.type, enabled=False):
            centers = self.center_head(features.float())
            scale = 0.025 + 0.425 * torch.sigmoid(self.patch_scale(features.float()))
        patch = self.patch_features(features).unsqueeze(2) + self.grid_projection(self.fold_grid)
        offsets = self.fold(patch).float().tanh() * scale.unsqueeze(2)
        affine = self.detail_affine(features).float()
        centers = centers + 0.08 * affine[..., :3].tanh()
        matrix = 0.5 * affine[..., 3:].tanh().reshape(latent.shape[0], features.shape[1], 3, 3)
        with torch.autocast(device_type=features.device.type, enabled=False):
            offsets = offsets + torch.matmul(offsets, matrix)
        count = features.shape[1]
        local_grid = self.fold_grid.expand(latent.shape[0], count, -1, -1)
        patch_input = torch.cat([patch.float(), offsets / scale.unsqueeze(2), local_grid], dim=-1)
        local_features = self.detail_patch_input(patch_input) + self.detail_patch_token(features).unsqueeze(2)
        local_features = self.detail_patch_attention(local_features.reshape(-1, 32, 96)).reshape(latent.shape[0], count, 32, 96)
        offsets = offsets + self.detail_patch_head(local_features).float().tanh() * (0.02 + 0.5 * scale.unsqueeze(2))
        points = (centers.unsqueeze(2) + offsets).reshape(latent.shape[0], count * 32, 3)
        return (points, centers) if return_coarse else points

class AdaptiveDetailPointCloudAutoencoder(DetailPointCloudAutoencoder):
    """Learn local sampling weights from XYZ alone. The decoder is inherited unchanged."""
    def __init__(self, **architecture):
        super().__init__(**architecture)
        self.requires_grad_(False)
        self.density_gate = nn.Sequential(
            nn.Linear(32, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 9),
        )
        self.register_buffer('extra_mass', 64.0 / torch.arange(1, 9).float() - 1.0, persistent=False)
        self.local_residual = None
        self.token_allocator = None
        self.cooperation = None

    def density_logits(self, points, query_ids=None):
        with torch.autocast(device_type=points.device.type, enabled=False):
            return self.density_gate(self.density_features(points, query_ids))

    def density_features(self, points, query_ids=None):
        # Each query is a member of the cloud. Ignore its own zero distance.
        with torch.autocast(device_type=points.device.type, enabled=False):
            xyz = points.float()
            grid = self.fine_grid_size
            cells = ((xyz + 1.0) * (grid / 2.0)).floor().long().clamp(0, grid - 1)
            index = cells[..., 0] * grid ** 2 + cells[..., 1] * grid + cells[..., 2]
            counts = xyz.new_zeros(len(xyz), self.fine_voxels).scatter_add_(1, index, torch.ones_like(xyz[..., 0]))
            queries = xyz if query_ids is None else xyz.gather(1, query_ids.unsqueeze(-1).expand(-1, -1, 3))
            ids = index if query_ids is None else index.gather(1, query_ids)
            occupancy = counts.gather(1, ids).log1p().unsqueeze(-1)
            blocks = []
            for block in queries.split(512, dim=1):
                distances = torch.cdist(block, xyz, compute_mode='use_mm_for_euclid_dist')
                blocks.append(distances.topk(17, dim=2, largest=False).values[:, :, 1:])
                del distances
            radii = torch.log1p(torch.cat(blocks, dim=1) / 0.015)
            gaps = radii[:, :, 1:] - radii[:, :, :-1]
            return torch.cat([radii, gaps * 4.0, occupancy / 4.0], dim=2)

    def aggregation_weights(self, points):
        return self.weights_from_logits(self.density_logits(points))

    def weights_from_logits(self, logits):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            probability = logits.float().softmax(dim=-1)
            # Class zero denotes ordinary surface support. Limit total excess mass
            # to protect the rest of a shape with many isolated observations.
            confidence = (1.0 - 2.0 * probability[..., :1]).clamp_min(0.0)
            extra = (probability[..., 1:] * self.extra_mass).sum(dim=-1, keepdim=True) * confidence
            return 1.0 + extra * (128.0 / extra.sum(dim=1, keepdim=True).clamp_min(128.0))

    def encode(self, points, return_allocation=False, return_pair=False):
        weights = self.aggregation_weights(points)
        latent = super().encode(points, weights)
        if self.local_residual is None:
            return latent
        initial = self.decode(latent)
        latent = latent + self.local_residual(points, initial, latent, weights)
        if self.token_allocator is not None:
            if self.cooperation is not None:
                prior, _, _, slots, active = self.token_allocator.reallocate(self, points, latent, weights, return_pair=True)
                original = self.decode(prior).float()
                updated, info, donors, used = self.cooperation.complete(self, points, prior, original, slots, active)
                if return_pair:
                    return updated, info, original, donors, used
                if return_allocation:
                    return updated, info
                return updated
            if return_pair:
                return self.token_allocator.reallocate(self, points, latent, weights, return_pair=True)
            latent, info = self.token_allocator.reallocate(self, points, latent, weights)
            if return_allocation:
                return latent, info
        return latent


class LocalLatentResidual(nn.Module):
    """One latent query per folding patch, attending to its two-way local correspondences."""
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 64))
        self.position = nn.Linear(4, 64)
        self.key = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 64))
        self.value = nn.Sequential(nn.Linear(12, 64, bias=False), nn.SiLU(), nn.Linear(64, 64, bias=False))
        self.modulate = nn.Linear(64, 76)
        self.project = nn.Linear(76, 96, bias=False)
        nn.init.zeros_(self.project.weight)
        self.register_buffer('side_bias', torch.tensor([-2.0, 2.0, 0.0, 0.0]), persistent=False)

    @torch.no_grad()
    def correspondences(self, points, initial, weights, indices=None):
        # The reverse pass also reaches isolated input points which have no
        # forward match. Pool their vectors at the nearest decoded sample.
        xyz = points.float()
        base = initial.float()
        batch, n, _ = base.shape
        forward, reverse = nearest_indices(base, xyz) if indices is None else indices
        to_input = xyz.gather(1, forward.unsqueeze(-1).expand(-1, -1, 3)) - base
        from_input = xyz - base.gather(1, reverse.unsqueeze(-1).expand(-1, -1, 3))
        mass = 1.0 + weights.float().log()
        count = base.new_zeros(batch, n, 1).scatter_add_(1, reverse.unsqueeze(-1), mass)
        assigned = base.new_zeros(base.shape).scatter_add_(1, reverse.unsqueeze(-1).expand_as(xyz), mass * from_input)
        assigned = assigned / count.clamp_min(1.0)
        strength = mass.gather(1, forward.unsqueeze(-1))
        patches = base.reshape(batch, 256, 32, 3)
        centers = patches.mean(dim=2)
        relative = patches - centers.unsqueeze(2)
        radius = relative.norm(dim=-1).mean(dim=2, keepdim=True).clamp_min(0.012)
        local = relative / radius.unsqueeze(2)
        delta = torch.cat([to_input.reshape_as(patches), assigned.reshape_as(patches)], dim=2)
        support = torch.cat([strength.reshape(batch, 256, 32, 1), count.reshape(batch, 256, 32, 1)], dim=2)
        side = torch.ones_like(support)
        side[:, :, :32] = -1.0
        scaled = torch.asinh(delta / 0.015)
        offsets = local.repeat(1, 1, 2, 1)
        length = scaled.norm(dim=-1, keepdim=True)
        keys = torch.cat([offsets, scaled, length, support.log1p(), side, offsets * scaled], dim=-1)
        values = torch.cat([scaled, scaled * side, scaled * offsets, scaled * length], dim=-1)
        anchors = torch.cat([centers, radius], dim=-1)
        return anchors, keys, values, support, side

    def forward(self, points, initial, latent, weights, indices=None):
        with torch.autocast(device_type=latent.device.type, enabled=False):
            anchors, local, values, support, side = self.correspondences(points, initial, weights, indices)
            z = latent.float()
            b, t, _ = z.shape
            query = self.query(z) + self.position(anchors)
            q = query.reshape(b, t, 1, 4, 16)
            k = self.key(local).reshape(b, t, 64, 4, 16)
            v = self.value(values).reshape(b, t, 64, 4, 16)
            logits = (q * k).sum(dim=-1) * 0.25 + side * self.side_bias
            scores = logits.masked_fill(support == 0, -torch.inf).softmax(dim=2)
            signal = torch.cat([v, values[..., :3].unsqueeze(-2).expand(-1, -1, -1, 4, -1)], dim=-1)
            attended = (scores.unsqueeze(-1) * signal).sum(dim=2).reshape(b, t, 76)
            update = self.project(attended * torch.sigmoid(self.modulate(query)))
            scale = z.square().mean(dim=-1, keepdim=True).sqrt().clamp(100.0, 1200.0)
            return 0.035 * scale * update.tanh()


class LocalPatchDistribution(nn.Module):
    """Condition a positioned patch code on the observed local second moments."""
    def __init__(self):
        super().__init__()
        self.policy = 'distribution'
        self.reference = None
        self.route = False
        self.residual = nn.Sequential(
            nn.Linear(19, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 96),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @staticmethod
    def describe(covariance):
        # Resolve eigenvector signs by the largest coordinate. The normalized
        # covariance remains continuous across flips and near-repeated eigenvalues.
        cov = covariance.float()
        eig, axes = torch.linalg.eigh(cov)
        sizes = eig.clamp_min(0.0).sqrt()
        radius = sizes.norm(dim=-1, keepdim=True).clamp_min(0.004)
        pivot = axes.abs().argmax(dim=-2, keepdim=True)
        frame = axes * axes.gather(-2, pivot).sign()
        frame = frame * (sizes / radius).unsqueeze(-2)
        moments = cov[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]] / radius.square()
        return torch.cat([moments, frame.flatten(-2), (radius / 0.035).log()], dim=-1)

    def forward(self, allocator, centers, descriptor):
        with torch.autocast(device_type=centers.device.type, enabled=False):
            origin = allocator(centers.float())
            features = torch.cat([2.0 * centers.float(), descriptor.float()], dim=-1)
            residual = 900.0 * self.residual(features).tanh()
            axis = allocator.scale_axis
            normal = (residual @ axis).unsqueeze(-1) * axis / axis.square().sum().clamp_min(1e-8)
            return origin + (residual - normal)

    @staticmethod
    def local_support(points, distance, patches, active, coherent=False):
        """Partition uncovered observations between at most two allocated patches."""
        rows = torch.arange(len(points), device=points.device)[:, None]
        to_center = torch.cdist(patches.mean(2), points)
        deficit = distance > 0.020
        ids = to_center.masked_fill(~deficit.unsqueeze(1), torch.inf).argmin(dim=2)
        seed = points[rows, ids]
        gap = distance[rows, ids]
        near_patch = (patches - seed.unsqueeze(2)).norm(dim=-1).amin(-1) < 0.020
        active = active & near_patch & (gap > 0.020)
        radial = torch.cdist(seed, points).masked_fill(~active.unsqueeze(-1), torch.inf)
        closest = radial.amin(dim=1, keepdim=True)
        radius = (gap * 1.5 + 0.04).clamp(max=0.18)
        minimum = (gap * 0.30).clamp(min=0.016, max=0.045)
        if coherent:
            # Do not bridge two uncovered groups through the well reconstructed
            # surface between them. Only raise the floor in shallow neighbourhoods.
            minimum = torch.maximum(minimum, (gap * 0.65).clamp(max=0.035))
        include = (radial <= closest) & (radial <= radius.unsqueeze(-1)) & (distance[:, None] >= minimum.unsqueeze(-1))
        values, indices = radial.masked_fill(~include, torch.inf).topk(64, largest=False)
        support = points[rows.unsqueeze(-1), indices]
        mask = values.isfinite()
        return seed, support, mask

    @staticmethod
    def moments(points, mask):
        weights = mask.float()
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.0)
        center = (points * weights.unsqueeze(-1)).sum(2)
        delta = points - center.unsqueeze(2)
        cov = delta.transpose(-1, -2) @ (delta * weights.unsqueeze(-1))
        radius = cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-10).sqrt()
        return center, cov, radius

    @staticmethod
    def component(seed, support, mask, gap):
        """Graph reachability from the seed, with an edge budget set by the local deficit."""
        xyz = support.float()
        length = torch.cdist(xyz, xyz, compute_mode='donot_use_mm_for_euclid_dist')
        bound = (0.032 + 0.21 * gap).clamp(max=0.062)
        edges = (length < bound[..., None, None]) & mask.unsqueeze(-2) & mask.unsqueeze(-1)
        # Six squarings cover any path through a 64-observation proposal.
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            for _ in range(6):
                adj = edges.float()
                edges = (adj @ adj) > 0
        root = (xyz - seed.unsqueeze(2)).norm(dim=-1) < 1e-5
        return (edges & root.unsqueeze(-1)).any(-2)

    @staticmethod
    def orientation(support, mask, covariance):
        """Prefer the identifiable line or normal. Check stability across three subsamples."""
        with torch.autocast(device_type=support.device.type, enabled=False):
            cov = covariance.float()
            eig, frame = torch.linalg.eigh(cov)
            unit = eig[..., -1].clamp_min(1e-9)
            major = eig[..., 2] - eig[..., 1] >= eig[..., 1] - eig[..., 0]
            axis = torch.where(major.unsqueeze(-1), frame[..., 2], frame[..., 0])
            contrast = torch.maximum(eig[..., 2] - eig[..., 1], eig[..., 1] - eig[..., 0]) / unit
            groups = torch.arange(mask.shape[-1], device=mask.device) % 3
            partial = mask.unsqueeze(-2) & (groups != torch.arange(3, device=mask.device)[:, None])
            weights = partial.float()
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
            delta = support.unsqueeze(-3) - (weights @ support).unsqueeze(-2)
            matrices = delta.transpose(-2, -1) @ (weights.unsqueeze(-1) * delta)
            _, axes = torch.linalg.eigh(matrices)
            projected = torch.where(major[..., None, None], axes[..., 2], axes[..., 0])
            consistency = (projected * axis.unsqueeze(-2)).sum(-1).square().mean(-1)
            n = mask.sum(-1)
            certainty = ((contrast - 0.12) / 0.50).clamp(0, 1) * consistency
            certainty = certainty * ((n - 2) / 4.0).clamp(0, 1)
            return axis, major, certainty

    @staticmethod
    def quality(patches, support, mask, covariance, radius, direction=None):
        # Lower is better. Every option is scored on the same observed neighbourhood.
        dist = torch.cdist(patches, support, compute_mode='donot_use_mm_for_euclid_dist')
        nearest = dist.amin(2)
        forward = (nearest * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        coverage = ((nearest < 0.01) & mask).sum(-1) / mask.sum(-1).clamp_min(1)
        reverse = dist.masked_fill(~mask.unsqueeze(2), 1e3).amin(-1).mean(-1)
        delta = patches - patches.mean(2, keepdim=True)
        cov = delta.transpose(-1, -2) @ delta / 32.0
        mismatch = (cov - covariance).flatten(-2).norm(dim=-1) / (2 * radius).clamp_min(0.025)
        score = forward + 0.35 * reverse + 0.45 * mismatch - 0.012 * coverage
        if direction is not None:
            axis, major, confidence = direction
            values, vectors = torch.linalg.eigh(cov.float())
            predicted = torch.where(major.unsqueeze(-1), vectors[..., 2], vectors[..., 0])
            angle = (1.0 - (axis * predicted).sum(-1).square()).clamp_min(0.0)
            score = score + confidence * radius.clamp(max=0.065) * 0.42 * angle
        return score, coverage

    @staticmethod
    def isolated_component(xyz):
        """Does the cloud contain an isolated component small enough for two patches?"""
        import numpy as np
        from scipy.spatial import cKDTree
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        edges = cKDTree(xyz).query_pairs(0.05, output_type='ndarray')
        graph = csr_matrix((np.ones(len(edges), dtype=np.uint8), (edges[:, 0], edges[:, 1])),
                           shape=(len(xyz), len(xyz)))
        _, labels = connected_components(graph, directed=False)
        return bool(np.bincount(labels).min() <= 64)

    @classmethod
    def use_connected(cls, xyz, assigned, refined):
        if refined == 0:
            return False
        if refined == assigned:
            return True
        return cls.isolated_component(xyz)

    @torch.no_grad()
    def refine(self, model, allocator, points, before, initial, parent, info, return_pair):
        # Both members of a comparison use the very same parent inference.
        base = model.decode(parent).float()
        moved = (initial != parent).any(dim=2)
        active, slots = moved.int().topk(2, dim=1)
        rows = torch.arange(len(points), device=points.device)[:, None]
        old_patch = base.reshape(-1, 256, 32, 3)[rows, slots]
        coherent = self.policy in ('coherent', 'full')
        seed, support, mask = self.local_support(points, before, old_patch, active.bool(), coherent)
        connected = self.policy != 'distribution'
        if connected:
            indices = torch.cdist(seed, points).argmin(-1)
            gap = before.gather(1, indices)
            mask = self.component(seed, support, mask, gap)
        center, cov, radius = self.moments(support, mask)
        eligible = (mask.sum(-1) >= 3) & (radius > 0.010)
        aligned = self.policy == 'aligned' or coherent
        if aligned:
            # A shallow deficit spread over a much broader surface is not
            # reliable evidence for extending a compact patch onto that surface.
            eligible &= radius <= gap
        result = parent.clone()
        logs = info.new_zeros(len(points), 4)
        logs[:, 0] = eligible.sum(dim=1)
        chosen = eligible.any(dim=1).nonzero(as_tuple=True)[0]
        if len(chosen):
            x = points[chosen]
            z = parent[chosen]
            donors = slots[chosen]
            row = torch.arange(len(x), device=x.device)[:, None]
            previous = old_patch[chosen]
            selected = eligible[chosen]
            original_seed = seed[chosen]
            scoring = (support[chosen], mask[chosen], cov[chosen], radius[chosen])
            if connected:
                direction = self.orientation(*scoring[:3])
                scoring = (*scoring, direction)
            old_score, old_cov = self.quality(previous, *scoring)
            best = old_score
            codes = z[row, donors]
            # Two different support scales, both derived solely from input XYZ.
            # Re-centering compensates for the frozen decoder's context-dependent shift.
            for extent in (0.075, 0.18):
                distances = (support[chosen] - original_seed.unsqueeze(2)).norm(dim=-1)
                local = mask[chosen] & (distances <= extent)
                mean, matrix, size = self.moments(support[chosen], local)
                factor = (0.093 / size).clamp(max=1.0)
                matrix = matrix * factor[:, :, None, None].square()
                descriptor = self.describe(matrix)
                valid = selected & (local.sum(-1) >= 3) & (size > 0.010)
                if connected:
                    local_axis, _, _ = self.orientation(support[chosen], local, matrix)
                    agreement = (local_axis * direction[0]).sum(-1).abs()
                    valid &= (direction[2] < 0.65) | (agreement >= 0.8)
                anchor = torch.where(valid.unsqueeze(-1), mean, original_seed)
                for attempt in range(2):
                    proposed = self(allocator, anchor, descriptor)
                    proposed = torch.where(valid.unsqueeze(-1), proposed, z[row, donors])
                    trial = z.scatter(1, donors.unsqueeze(-1).expand(-1, -1, 96), proposed)
                    if aligned:
                        patch = model.decode(trial, patch_ids=donors).float().reshape(-1, 2, 32, 3)
                    else:
                        patch = model.decode(trial).float().reshape(-1, 256, 32, 3)[row, donors]
                    score, fraction = self.quality(patch, *scoring)
                    hit = (patch - original_seed.unsqueeze(2)).norm(dim=-1).amin(-1)
                    better = valid & (hit < 0.018) & (score < best) & (fraction >= old_cov)
                    codes = torch.where(better.unsqueeze(-1), proposed, codes)
                    best = torch.where(better, score, best)
                    if attempt == 0:
                        anchor = anchor + (mean - patch.mean(dim=2)).clamp(-0.04, 0.04)
            if aligned:
                # At a component extremity the centroid may be too far away to retain
                # a seed hit. Test a continuum of offsets along the observed support.
                axis, major, confidence = direction
                normal = axis.unsqueeze(-1) * axis.unsqueeze(-2)
                eye = torch.eye(3, device=x.device)
                flat = torch.where(major[..., None, None], normal, (eye - normal) * 0.5)
                size = radius[chosen].clamp(max=0.093)
                sharp = 0.25 * cov[chosen] + 0.75 * flat * size[..., None, None].square()
                shape = torch.stack([cov[chosen], sharp], dim=2)
                descriptors = self.describe(shape)
                mix = torch.tensor([0.2, 0.5, 0.8, 1.0], device=x.device)
                centers = original_seed.unsqueeze(2) + mix[None, None, :, None] * (center[chosen] - original_seed).unsqueeze(2)
                centers = centers.repeat_interleave(2, dim=2)
                descriptors = descriptors.repeat(1, 1, 4, 1)
                valid = selected & (confidence > 0.4)
                idx = donors[:, None].expand(-1, 8, -1).reshape(-1, 2)
                trial_base = z[:, None].expand(-1, 8, -1, -1).reshape(-1, 256, 96)
                for attempt in range(3 if coherent else 2):
                    proposed = self(allocator, centers, descriptors)
                    proposed = torch.where(valid[..., None, None], proposed, codes.unsqueeze(2))
                    flat_codes = proposed.transpose(1, 2).reshape(-1, 2, 96)
                    trial = trial_base.scatter(1, idx.unsqueeze(-1).expand(-1, -1, 96), flat_codes)
                    patches = model.decode(trial, patch_ids=idx).float().reshape(len(x), 8, 2, 32, 3)
                    scoring_batch = [v.repeat_interleave(8, dim=0) for v in scoring[:4]]
                    axes_batch = tuple(v.repeat_interleave(8, dim=0) for v in direction)
                    score, fraction = self.quality(patches.flatten(0, 1), *scoring_batch, axes_batch)
                    offsets = original_seed[:, None, :, None] - patches
                    hit, nearest = offsets.norm(dim=-1).min(-1)
                    feasible = (hit < 0.018) & (fraction.view_as(hit) >= old_cov.unsqueeze(1))
                    costs = score.reshape_as(hit).masked_fill(~feasible, torch.inf)
                    value, option = costs.min(dim=1)
                    better = valid & (value < best)
                    winner = proposed.gather(2, option[..., None, None].expand(-1, -1, 1, 96)).squeeze(2)
                    codes = torch.where(better.unsqueeze(-1), winner, codes)
                    best = torch.where(better, value, best)
                    if attempt == 0:
                        centers = centers + (centers - patches.mean(dim=-2).transpose(1, 2)).clamp(-0.035, 0.035)
                    elif attempt == 1 and coherent:
                        # Keep the estimated shape and translate its closest end to
                        # the observed seed, even when the centroid is far away.
                        correction = offsets.gather(3, nearest[..., None, None].expand(-1, -1, -1, 1, 3))
                        centers = centers + correction.squeeze(3).transpose(1, 2).clamp(-0.06, 0.06)
            trial = z.scatter(1, donors.unsqueeze(-1).expand(-1, -1, 96), codes)
            pred = model.decode(trial).float()
            patch = pred.reshape(-1, 256, 32, 3)[row, donors]
            score, fraction = self.quality(patch, *scoring)
            changed = (codes != z[row, donors]).any(dim=2)
            hit = (patch - original_seed.unsqueeze(2)).norm(dim=-1).amin(-1)
            useful = (score < old_score) & (fraction >= old_cov) & (hit < 0.02)
            accept = changed.any(1) & (~changed | useful).all(1)
            pending = accept.nonzero(as_tuple=True)[0]
            if len(pending):
                original = base[chosen[pending]]
                final = pred[pending]
                xyz = x[pending]
                ia, ib = nearest_indices(xyz, original)
                ja, jb = nearest_indices(xyz, final)
                old_dist = point_distance(xyz, original, ia, squared=False)
                new_dist = point_distance(xyz, final, ja, squared=False)
                precision = point_distance(final, xyz, jb, squared=False) - point_distance(original, xyz, ib, squared=False)
                cd_delta = 0.5 * (precision + new_dist - old_dist).mean(dim=1)
                holes = (old_dist < 0.02) & (new_dist >= 0.02) & (new_dist - old_dist >= 0.01)
                lost = allocator.disconnected(xyz, old_dist, new_dist, holes)
                drift = (final - original).norm(dim=-1).reshape(-1, 256, 32).mean(-1)
                other_shift = drift.masked_fill(moved[chosen[pending]], 0.0).mean(1)
                keep = ~lost & (cd_delta <= 0.000055) & (other_shift < 0.0018)
                accepted = pending[keep]
                dest = chosen[accepted]
                result[dest] = trial[accepted]
                logs[dest, 1] = changed[accepted].sum(1).float()
                logs[dest, 2] = (old_score - score).masked_fill(~changed, 0.0)[accepted].sum(1)
                logs[dest, 3] = other_shift[keep]
        trace = torch.cat([info, logs], dim=1)
        if self.route:
            counts = torch.stack([info[:, 1], logs[:, 1]], dim=-1).cpu().tolist()
            keep = [self.use_connected(points[i].cpu().numpy() if 0 < used < total else None, total, used)
                    for i, (total, used) in enumerate(counts)]
            accepted = torch.tensor(keep, device=points.device)
            # The prior is a complete policy, not an unrefined compact token.
            if return_pair or any(total and not flag for flag, (total, _) in zip(keep, counts)):
                prior, _ = self.reference.refine(model, allocator, points, before, initial, parent, info, False)
                result = torch.where(accepted[:, None, None], result, prior)
                if return_pair:
                    base = model.decode(prior).float()
            if return_pair:
                return result, trace, base, slots, active.bool()
            return result, trace
        if return_pair:
            if self.reference is not None:
                # Validation only. The parent and child share all token assignments,
                # including any non-determinism in the upstream CUDA reductions.
                prior, _ = self.reference.refine(model, allocator, points, before, initial, parent, info, False)
                base = model.decode(prior).float()
            return result, trace, base, slots, active.bool()
        return result, trace


class CooperativePatches(LocalPatchDistribution):
    """Reserve existing patches and tile distinct residual gaps with spare tokens."""
    def __init__(self):
        super().__init__()
        self.strategy = 5
        self.limit = 6

    def partition(self, xyz, distance, existing, protected):
        batch = len(xyz)
        rows = torch.arange(batch, device=xyz.device)[:, None]
        score = distance
        if self.strategy >= 3:
            # Give uncovered extensions of an allocated component a chance even
            # when a much larger surface has a higher absolute maximum error.
            adjacent = torch.cdist(existing.mean(2), xyz).masked_fill(~protected.unsqueeze(-1), torch.inf)
            adjacent = adjacent.amin(1)
            proximity = ((0.19 - adjacent) / 0.13).clamp(0.0, 1.0)
            score = distance + proximity * 0.06 * (distance > 0.020)
        indices = score.topk(256, dim=1).indices
        gaps = distance.gather(1, indices)
        candidates = xyz[rows, indices]
        # A coherent missing neighbourhood carries more evidence than a lone point.
        near, ids = torch.cdist(candidates, xyz).topk(8, largest=False)
        local = distance[rows.unsqueeze(-1), ids]
        density = (near < 0.060).float()
        mean = (local * density).sum(-1) / density.sum(-1).clamp_min(1)
        priority = gaps * 0.55 + mean * 0.45
        valid = (gaps > 0.043) & ((mean > 0.031) | (gaps > 0.075))
        if self.strategy >= 3:
            close = proximity.gather(1, indices)
            priority = priority + close * 0.055
            valid |= (close > 0.15) & (gaps > 0.021)
        if self.strategy >= 4:
            # The effective dimension rises from one on a line toward three at
            # bends and junctions. Allocate more spatial samples in such regions.
            cloud = xyz[rows.unsqueeze(-1), ids]
            weights = density / density.sum(-1, keepdim=True).clamp_min(1.0)
            delta = cloud - (cloud * weights.unsqueeze(-1)).sum(2, keepdim=True)
            cov = delta.transpose(-1, -2) @ (delta * weights.unsqueeze(-1))
            trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1)
            dimension = trace.square() / cov.square().sum((-1, -2)).clamp_min(1e-12)
            complexity = ((dimension - 1.0) * 0.5).clamp(0, 1)
            if self.strategy == 4:
                priority *= 1.0 + 0.4 * complexity
            else:
                complexity = torch.where(density.sum(-1) >= 6, complexity, torch.full_like(complexity, 0.15 / 0.55))
        priority = priority.masked_fill(~valid, 0.0)
        seeds = []
        available = []
        for _ in range(self.limit):
            val, idx = priority.max(dim=1, keepdim=True)
            point = candidates[rows, idx]
            seeds.append(point)
            available.append(val > 0)
            separation = (candidates - point).norm(dim=-1)
            if self.strategy >= 3:
                spacing = (gaps * 0.65 + 0.016).clamp(0.032, 0.06)
                if self.strategy >= 4:
                    spacing = spacing * (1.15 - 0.55 * complexity)
            else:
                spacing = 0.057
            priority = priority * (separation / (spacing * 1.5)).clamp(max=1.0)
            priority = priority.masked_fill(separation < spacing, 0.0)
        seeds = torch.cat(seeds, dim=1)
        active = torch.cat(available, dim=1)
        dist = torch.cdist(seeds, xyz).masked_fill(~active.unsqueeze(-1), torch.inf)
        assigned = (dist <= dist.amin(1, keepdim=True)) & (dist < 0.075)
        assigned &= distance[:, None] > 0.016
        lengths, ids = dist.masked_fill(~assigned, torch.inf).topk(32, largest=False)
        mask = lengths.isfinite()
        support = xyz[rows.unsqueeze(-1), ids]
        mask = self.component_for_patch(seeds, support, mask)
        return seeds, support, mask, active

    @staticmethod
    def component_for_patch(seeds, support, mask):
        delta = (support - seeds.unsqueeze(-2)).norm(dim=-1)
        return mask & (delta <= 0.075)

    def reserve(self, model, z, owners, distances, indices, locked):
        strength = torch.ones_like(owners, dtype=torch.float32).unsqueeze(-1)
        cost = model.token_allocator.importance(model, z, owners, strength)
        d0, d1, _ = distances.unbind(-1)
        first, second, _ = indices.unbind(-1)
        penalty = (d1 - d0).clamp_min(0) / 0.01
        at_risk = (d0 < 0.02) & (d1 > 0.027)
        if self.strategy >= 2:
            at_risk = (d0 < 0.02) & (d1 > 0.019) & (d1 - d0 > 0.007)
        cost.scatter_add_(1, first, 0.22 * penalty + 20.0 * at_risk)
        cost = cost.masked_fill(locked, torch.inf)
        # Two adjacent donor patches can be each other's only backup.
        reserved = []
        for _ in range(self.limit * (2 if self.strategy >= 3 else 1)):
            slot = cost.argmin(1, keepdim=True)
            reserved.append(slot)
            cost.scatter_add_(1, first, (second == slot).float() * 2.0)
            cost.scatter_add_(1, second, (first == slot).float() * 2.0)
            cost.scatter_(1, slot, torch.inf)
        return torch.cat(reserved, 1)

    def compose(self, model, z, donors, seeds, support, mask, active):
        centers, covariance, radius = self.moments(support, mask)
        detailed = (mask.sum(-1) >= 3) & (radius > 0.009)
        descriptor = self.describe(covariance)
        anchor = torch.where(detailed.unsqueeze(-1), centers, seeds)
        goal = anchor
        gather = donors.unsqueeze(-1).expand(-1, -1, 96)
        old = z.gather(1, gather)
        for attempt in range(2):
            codes = self(model.token_allocator, anchor, descriptor)
            compact = model.token_allocator(anchor)
            codes = torch.where(detailed.unsqueeze(-1), codes, compact)
            trial = z.scatter(1, gather, torch.where(active.unsqueeze(-1), codes, old))
            if attempt == 0:
                patch = model.decode(trial, patch_ids=donors).float().reshape(len(z), -1, 32, 3)
                anchor = anchor + (goal - patch.mean(-2)).clamp(-0.04, 0.04)
        return trial

    def stabilize(self, model, trial, base, slots, active):
        rows = torch.arange(len(base), device=base.device)[:, None]
        target = base.reshape(len(base), 256, 32, 3)[rows, slots].mean(2)
        anchor = target
        offset = torch.zeros_like(target)
        initial = trial[rows, slots]
        reference = model.token_allocator(anchor)
        for _ in range(2):
            xyz = model.decode(trial, patch_ids=slots).float().reshape(len(trial), 2, 32, 3)
            offset = offset + (target - xyz.mean(2)).clamp(-0.045, 0.045)
            shift = model.token_allocator(anchor + offset) - reference
            codes = initial + shift * active.unsqueeze(-1)
            trial = trial.scatter(1, slots.unsqueeze(-1).expand(-1, -1, 96), codes)
        return trial

    @torch.no_grad()
    def complete(self, model, xyz, z, base, slots, active):
        rows = torch.arange(len(z), device=z.device)[:, None]
        locked = torch.zeros_like(z[..., 0], dtype=torch.bool)
        locked[rows, slots] = active
        owners, reverse, distances, ids = nearest_indices(xyz, base, patch_size=32)
        before = point_distance(xyz, base, owners, squared=False)
        prior = point_distance(base, xyz, reverse, squared=False)
        existing = base.view(len(z), 256, 32, 3)[rows, slots]
        seeds, support, mask, use = self.partition(xyz, before, existing, active)
        pool = self.reserve(model, z, owners, distances, ids, locked)
        donors = pool[:, :self.limit].clone()
        if self.strategy == 1:
            trial = self.compose(model, z, donors, seeds, support, mask, use)
            return self.judge(model, xyz, z, base, slots, active, donors, use, trial, before, prior)
        result = z.clone()
        logs = z.new_zeros((len(z), 6), dtype=torch.float32)
        logs[:, 0] = use.sum(1)
        selected = torch.zeros_like(use)
        pending = use.any(1)
        budget = use.sum(1)
        for iteration in range(4 if self.strategy >= 3 else 3):
            idx = pending.nonzero(as_tuple=True)[0]
            if not len(idx):
                break
            if self.strategy >= 3:
                offset = (0, self.limit, 2, 1)[iteration]
                donors[idx] = pool[idx, offset:offset + self.limit]
            current = use[idx] & (torch.arange(self.limit, device=z.device) < budget[idx, None])
            trial = self.compose(model, z[idx], donors[idx], seeds[idx], support[idx], mask[idx], current)
            trial = self.stabilize(model, trial, base[idx], slots[idx], active[idx])
            proposal, details, _, taken = self.judge(model, xyz[idx], z[idx], base[idx], slots[idx], active[idx],
                                                     donors[idx], current, trial, before[idx], prior[idx])
            result[idx] = proposal
            logs[idx, 1:] = details[:, 1:]
            selected[idx] = taken
            pending[idx] = (~taken.any(1)) & ((budget[idx] > 1) | (self.strategy >= 3 and iteration == 0))
            if self.strategy < 3 or iteration:
                budget[idx] = budget[idx] // 2
        return result, logs, donors, selected

    def judge(self, model, xyz, z, base, slots, active, donors, use, trial, before, prior):
        pred = model.decode(trial).float()
        a, b = nearest_indices(xyz, pred)
        after = point_distance(xyz, pred, a, squared=False)
        precision = point_distance(pred, xyz, b, squared=False)
        delta = 0.5 * (after - before + precision - prior).mean(1)
        holes = (before < 0.02) & (after >= 0.02) & (after - before >= 0.01)
        lost = model.token_allocator.disconnected(xyz, before, after, holes)
        deficit = (before > 0.035).float()
        gain = ((before - after) * deficit).sum(1) / deficit.sum(1).clamp_min(1.0)
        movement = (base - pred).norm(dim=-1).view(len(z), 256, 32).mean(2)
        reserved = movement.gather(1, slots).masked_fill(~active, 0.0).amax(1)
        movement.scatter_(1, donors, movement.gather(1, donors) * (~use))
        drift = movement.mean(1)
        keep = use.any(1) & ~lost & (gain > 0.0003) & (delta < 0.00006) & (drift < 0.0025)
        if self.strategy >= 2:
            if self.strategy >= 3:
                original = base.view(len(z), 256, 32, 3)
                context = original.gather(1, slots[:, :, None, None].expand(-1, -1, 32, 3))
                close = torch.cdist(context.mean(2), xyz) < 0.16
                local = (close & active.unsqueeze(-1)).any(1)
                local_gain = ((before - after) * local).sum(1) / local.sum(1).clamp_min(1)
                keep &= ((reserved < 0.0025) | ((reserved < 0.008) & (local_gain > 0.002)))
                keep &= local_gain > -0.00035
            else:
                keep &= reserved < 0.003
        result = torch.where(keep[:, None, None], trial, z)
        counts = use.sum(1)
        logs = torch.stack([counts, counts * keep, gain, delta, drift, lost.float()], dim=1)
        return result, logs, donors, use & keep[:, None]


class CoverageTokenAllocator(nn.Module):
    """Learn a compact patch code and exchange low-responsibility slots for uncovered XYZ."""
    def __init__(self, decoder, protect_coverage=False):
        super().__init__()
        if protect_coverage not in (False, True, 'neighborhood', 'multicandidate'):
            raise ValueError('Unknown coverage protection mode')
        self.protect_coverage = protect_coverage
        self.distribution = None
        self.proposal = nn.Sequential(
            nn.Linear(3, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 96),
        )
        # Keep proposals on the compact side of the frozen folding scale head.
        direction = decoder.patch_scale.weight.detach() @ decoder.from_latent.weight.detach()
        self.register_buffer('scale_axis', direction.flatten(), persistent=False)

    def forward(self, anchors):
        with torch.autocast(device_type=anchors.device.type, enabled=False):
            codes = self.proposal(anchors.float() * 2.0)
            codes = F.normalize(codes, dim=-1) * (1024.0 * 96 ** 0.5)
            excess = (codes @ self.scale_axis + 650.0).relu()
            return codes - excess.unsqueeze(-1) * self.scale_axis / self.scale_axis.square().sum().clamp_min(1e-8)

    @staticmethod
    @torch.no_grad()
    def importance(model, latent, owners, weights):
        # A crowded patch or a key that many other queries use is expensive to remove.
        with torch.autocast(device_type=latent.device.type, enabled=False):
            batch, tokens, _ = latent.shape
            support = latent.new_zeros(batch, tokens, dtype=torch.float32)
            support.scatter_add_(1, owners // 32, weights.float().squeeze(-1).clamp(max=16.0))
            hidden = model.from_latent(latent.float()) + model.decoder_position
            influence = torch.zeros_like(support)
            layers = model.latent_decoder.layers
            for i, layer in enumerate(layers):
                attn = layer.self_attn
                qkv = F.linear(layer.norm1(hidden), attn.in_proj_weight, attn.in_proj_bias)
                width = hidden.shape[-1] // attn.num_heads
                q, k, _ = qkv.reshape(batch, tokens, 3, attn.num_heads, width).unbind(2)
                scores = q.transpose(1, 2) @ k.permute(0, 2, 3, 1) / width ** 0.5
                attention = scores.softmax(dim=-1)
                attention.diagonal(dim1=-2, dim2=-1).zero_()
                influence += attention.sum(dim=2).mean(dim=1) + attention.amax(dim=(1, 2))
                if i + 1 < len(layers):
                    hidden = layer(hidden)
            return support / 32.0 + influence / len(layers)

    @staticmethod
    def missing_sites(points, distance, weights):
        # Score isolated observations and coherent uncovered neighbourhoods.
        # A single large NN distance on a well-covered surface is insufficient.
        rows = torch.arange(len(points), device=points.device)[:, None]
        mass = weights.squeeze(-1)
        score = (distance - 0.016).relu() * (1.0 + mass.log())
        scores, ids = score.topk(256, dim=1)
        candidates = points[rows, ids]
        gaps = distance[rows, ids]
        radii, nearby = torch.cdist(candidates, points).topk(12, largest=False)
        neighbour_gap = distance[rows.unsqueeze(-1), nearby]
        coherent = neighbour_gap[:, :, :5].mean(-1)
        # A sharp jump after 1..8 neighbours can identify a compact missed group
        # even when the original density gate did not upweight those points.
        jump, end = (radii[:, :, 1:9] - radii[:, :, :8]).max(dim=2)
        group_gap = neighbour_gap.cummin(dim=2).values.gather(2, end.unsqueeze(-1)).squeeze(-1)
        isolated = (jump > 0.018) & (group_gap > 0.020)
        sparse = (mass[rows, ids] > 1.25) | isolated
        scores = scores + 0.055 * sparse.float() + jump.clamp(max=0.06) * isolated.float()
        eligible = (gaps > 0.020) & (sparse | ((gaps > 0.050) & (coherent > 0.034)))
        scores = scores.masked_fill(~eligible, 0.0)
        first = scores.argmax(dim=1, keepdim=True)
        separation = (candidates - candidates[rows, first]).norm(dim=-1)
        second = scores.masked_fill(separation < 0.075, 0.0)
        second_ids = second.argmax(dim=1, keepdim=True)
        selected = torch.cat([first, second_ids], dim=1)
        active = torch.cat([scores.amax(1, keepdim=True) > 0, second.amax(1, keepdim=True) > 0.065], dim=1)
        source = candidates[rows, selected]
        # Shift toward the centre of the local deficit, staying close to an actual input point.
        local = points[rows.unsqueeze(-1), nearby[rows, selected]]
        coeff = (-0.5 * (radii[rows, selected] / 0.018).square()).exp()
        coeff = coeff * neighbour_gap[rows, selected].clamp(max=0.06)
        mean = (local * coeff.unsqueeze(-1)).sum(2) / coeff.sum(2, keepdim=True).clamp_min(1e-8)
        return source, 0.5 * (source + mean), active

    @staticmethod
    def coverage_donors(cost, requested, distances, indices, return_costs=False):
        """Select up to two slots by the marginal coverage lost after removal.

        Only the three nearest distinct patches matter when removing at most two.
        This is a pre-decode test on the current points, not a bound on attention drift.
        """
        batch, slots = cost.shape
        d0, d1, d2 = distances.unbind(2)
        primary, backup, _ = indices.unbind(2)
        def loss(remaining):
            crossed = (d0 < 0.02) & (remaining >= 0.02)
            relative = (remaining - d0) / 0.01
            return crossed, crossed & (relative >= 1.0), crossed.float() * relative.square()

        unique, critical, single_loss = loss(d1)
        joint, critical_pair, joint_loss = loss(d2)
        exclusive = torch.zeros_like(cost).scatter_add_(1, primary, critical.float())
        penalty = torch.zeros_like(cost).scatter_add_(1, primary, single_loss)
        # Taking both nearest patches incurs the additional cost of falling back
        # to the third. Two individually safe slots can be incompatible.
        conflict = cost.new_zeros(batch, slots * slots)
        extra = (joint_loss - single_loss).masked_fill(critical_pair, torch.inf)
        conflict.scatter_add_(1, primary * slots + backup, extra)
        conflict = conflict.view(batch, slots, slots)
        safe = (cost + penalty).masked_fill(exclusive > 0, torch.inf)
        pairs = safe.unsqueeze(1) + safe.unsqueeze(2)
        pairs = pairs + conflict + conflict.transpose(1, 2)
        pairs.diagonal(dim1=1, dim2=2).fill_(torch.inf)
        value, best = pairs.flatten(1).min(dim=1)
        pair = torch.stack([best // slots, best % slots], dim=1)
        pair = pair.gather(1, cost.gather(1, pair).argsort(dim=1))
        single = safe.topk(2, largest=False, dim=1).indices
        two = requested[:, 1] & value.isfinite()
        one = requested[:, 0] & safe.amin(dim=1).isfinite()
        donor = torch.where(two[:, None], pair, single)
        use = torch.stack([one, two], dim=1)
        old = cost.topk(2, largest=False, dim=1).indices
        taken = torch.zeros_like(cost, dtype=torch.bool).scatter_(1, old, requested)
        lost = taken.gather(1, primary) & (unique | (joint & taken.gather(1, backup)))
        result = donor, use, lost.sum(dim=1), (exclusive > 0).sum(dim=1)
        if return_costs:
            return result, safe, pairs
        return result

    @torch.no_grad()
    def disconnected(self, x, before, after, holes):
        # Two input points within twice the evaluation radius can share a
        # reconstruction point. Require loss of all previously covered local
        # support before rejecting an otherwise valid reassignment.
        retained = (before < 0.02) & (after < 0.02)
        width = int(holes.sum(dim=1).amax().item())
        if width == 0:
            return holes.any(dim=1)
        ids = holes.float().topk(width, dim=1).indices
        centers = x.gather(1, ids.unsqueeze(-1).expand(-1, -1, 3))
        supported = []
        for block in centers.split(256, dim=1):
            adjacent = torch.cdist(block.float(), x.float()) < 0.04
            supported.append((adjacent & retained.unsqueeze(1)).any(dim=2))
        return (holes.gather(1, ids) & ~torch.cat(supported, dim=1)).any(dim=1)

    @torch.no_grad()
    def reallocate(self, model, points, latent, weights, return_pair=False):
        # All decisions use only the observed XYZ cloud and the frozen AE.
        original = model.decode(latent).float()
        if self.protect_coverage:
            owners, reverse, distances, indices = nearest_indices(points, original, patch_size=32)
        else:
            owners, reverse = nearest_indices(points, original)
        before = point_distance(points, original, owners, squared=False)
        source, anchors, active = self.missing_sites(points, before, weights)
        multi = self.protect_coverage == 'multicandidate'
        columns = 15 if multi else 8 if self.protect_coverage else 4
        info = torch.zeros((len(points), columns), device=points.device)
        info[:, 0] = active.sum(dim=1)
        selected = active[:, 0].nonzero(as_tuple=True)[0]
        if not len(selected):
            if self.distribution is not None:
                empty = torch.zeros((len(points), 2), device=points.device, dtype=torch.long)
                trace = torch.cat([info, info.new_zeros(len(points), 4)], dim=1)
                if return_pair:
                    return latent, trace, original, empty, empty.bool()
                return latent, trace
            return latent, info
        x = points[selected]
        z = latent[selected]
        initial = original[selected]
        density = weights[selected]
        goal = anchors[selected]
        seed = source[selected]
        use = active[selected]
        d0 = before[selected]
        cost = self.importance(model, z, owners[selected], density)
        if self.protect_coverage:
            plans = self.coverage_donors(cost, use, distances[selected], indices[selected], return_costs=multi)
            if multi:
                plans, safe, pairs = plans
            donor, use, at_risk, locked = plans
            info[selected, 4] = at_risk.float()
            info[selected, 5] = locked.float()
            info[selected, 6] = use.sum(dim=1).float()
        else:
            donor = cost.topk(2, largest=False, dim=1).indices
        precision = point_distance(initial, x, reverse[selected], squared=False).mean(dim=1)
        inputs = (x, z, initial, density, d0, precision, seed, goal)
        proposal, keep, error, shift, holes, _, _ = self.evaluate_plan(model, inputs, donor, use)
        result = latent.clone()
        result[selected] = torch.where(keep[:, None, None], proposal, z)
        info[selected, 1] = use.sum(dim=1).float() * keep
        info[selected, 2] = error
        info[selected, 3] = shift
        if self.protect_coverage:
            info[selected, 7] = holes
        if multi:
            # Accepted neighborhood plans stay intact. Compare other safe
            # donors only for clouds which would otherwise revert to the input code.
            info[:, 8] = info[:, 1]
            retry = (~keep & use[:, 0]).nonzero(as_tuple=True)[0]
            if len(retry):
                self.select_alternative(model, tuple(t[retry] for t in inputs), cost[retry], safe[retry],
                                        pairs[retry], donor[retry], use[retry], active[selected[retry]],
                                        selected[retry], result, info)
        if self.distribution is not None:
            return self.distribution.refine(model, self, points, before, latent, result, info, return_pair)
        return result, info

    def evaluate_plan(self, model, inputs, donor, use, requested=None):
        x, z, initial, density, d0, prior_precision, seed, goal = inputs
        rows = torch.arange(len(x), device=x.device)[:, None]
        protected = torch.ones(z.shape[:2], device=z.device, dtype=torch.bool).scatter(1, donor, ~use)
        previous = initial.reshape(-1, 256, 32, 3)

        def propose(centers):
            codes = torch.where(use.unsqueeze(-1), self(centers), z[rows, donor])
            trial = z.scatter(1, donor.unsqueeze(-1).expand(-1, -1, 96), codes)
            pred = model.decode(trial).float().reshape_as(previous)
            moved = pred[rows, donor]
            error = (moved - seed.unsqueeze(2)).norm(dim=-1).amin(dim=2)
            drift = (pred - previous).norm(dim=-1).mean(dim=-1)
            shift = drift.masked_fill(~protected, 0).mean(dim=1)
            worst = error.masked_fill(~use, 0).amax(dim=1)
            return trial, pred, moved.mean(dim=2), worst, shift

        # One fixed feed-forward compensation for context-dependent centre bias.
        first = propose(goal)
        correction = (goal - first[2]).clamp(-0.055, 0.055)
        second = propose(goal + correction)
        better = second[3] + 3 * second[4] < first[3] + 3 * first[4]
        proposal = torch.where(better[:, None, None], second[0], first[0])
        prediction = torch.where(better[:, None, None, None], second[1], first[1]).reshape_as(initial)
        error = torch.where(better, second[3], first[3])
        shift = torch.where(better, second[4], first[4])
        new_owner, new_reverse = nearest_indices(x, prediction)
        after = point_distance(x, prediction, new_owner, squared=False)
        precision = point_distance(prediction, x, new_reverse, squared=False).mean(dim=1)
        cd_delta = 0.5 * ((after - d0).mean(dim=1) + precision - prior_precision)
        lost_sparse = ((density.squeeze(-1) > 1.25) & (d0 < 0.018) & (after > 0.022)).any(dim=1)
        keep = (error < 0.018) & (shift < 0.0018) & (cd_delta <= 0.000055) & ~lost_sparse
        hole_count = torch.zeros_like(error)
        if self.protect_coverage:
            # Attention can move even the patches we did not reassign. Reject
            # major new holes after decoding, irrespective of the density gate.
            holes = (d0 < 0.020) & (after >= 0.020) & (after - d0 >= 0.010)
            hole_count = holes.sum(dim=1).float()
            if self.protect_coverage in ('neighborhood', 'multicandidate'):
                veto = self.disconnected(x, d0, after, holes)
            else:
                veto = holes.any(dim=1)
            keep = keep & use.any(dim=1) & ~veto
        gain = torch.zeros_like(error)
        penalty = torch.zeros_like(error)
        if requested is not None:
            # Same spatial support and normalization for every plan, including
            # single-slot alternatives. The identity plan has net gain zero.
            nearby = torch.cdist(seed.float(), x.float()) < 0.04
            deficit = (nearby & requested.unsqueeze(-1)).any(dim=1) & (d0 >= 0.02)
            importance = deficit.float() * (1.0 + density.squeeze(-1).float().log())
            improvement = d0 - after + 0.01 * (after < 0.02).float()
            gain = (importance * improvement).sum(1) / importance.sum(1).clamp_min(1.0)
            loss = (after - d0).relu().masked_fill(d0 >= 0.02, 0.0)
            tail = loss.topk(82, dim=1).values.mean(dim=1)
            penalty = loss.mean(dim=1) + tail + shift + cd_delta.relu()
        return proposal, keep, error, shift, hole_count, gain, penalty

    def select_alternative(self, model, inputs, cost, safe, pairs, donor, use, requested, selected, result, info):
        """Try four other pairs and up to four single-slot donors per deficit."""
        batch, slots = cost.shape
        rows = torch.arange(batch, device=cost.device)
        # Retain one order per pair. Exclude the rejected pair.
        upper = torch.ones_like(pairs[0], dtype=torch.bool).triu(1)
        pairs = pairs.masked_fill(~upper, torch.inf)
        pairs[rows, donor.amin(1), donor.amax(1)] = torch.inf
        pair_cost, flat = pairs.flatten(1).topk(4, dim=1, largest=False)
        paired = torch.stack([flat // slots, flat % slots], dim=2)
        order = cost[rows[:, None, None], paired].argsort(dim=2)
        paired = paired.gather(2, order)
        pair_ok = pair_cost.isfinite() & requested[:, 1:2]
        # A single-token move can succeed even if both slots together cause
        # excessive drift. Keep the second site's option independent of the first.
        single_cost, single = safe.topk(4, dim=1, largest=False)
        spare = (single + 1) % slots
        first = torch.stack([single, spare], dim=2)
        last = first.flip(2)
        first_ok = single_cost.isfinite() & (use[:, 1:2] | (single != donor[:, :1]))
        last_ok = single_cost.isfinite() & requested[:, 1:2]
        choices = torch.cat([paired, first, last], dim=1)
        valid = torch.cat([pair_ok, first_ok, last_ok], dim=1)
        plan_type = torch.tensor([[True, True], [True, False], [False, True]], device=cost.device)
        info[selected, 9] = valid.sum(dim=1).float()
        source, rank = valid.nonzero(as_tuple=True)
        if not len(source):
            return
        candidates = []
        # Bound GPU memory independently of the number of feasible combinations.
        for src, choice in zip(source.split(8), rank.split(8)):
            subset = tuple(t[src] for t in inputs)
            attempt = self.evaluate_plan(model, subset, choices[src, choice], plan_type[choice // 4], requested[src])
            candidates.append(attempt)
        codes, keep, error, shift, holes, gain, penalty = (torch.cat(parts) for parts in zip(*candidates))
        score = gain - penalty
        keep = keep & score.isfinite()
        matrix = torch.full(valid.shape, -torch.inf, device=cost.device)
        matrix[source, rank] = score.masked_fill(~keep, -torch.inf)
        info[selected, 10] = matrix.isfinite().sum(dim=1).float()
        best, index = matrix.max(dim=1)
        winner = (best[source] > 0.0) & (rank == index[source])
        dest = selected[source[winner]]
        result[dest] = codes[winner]
        info[dest, 1] = plan_type[rank[winner] // 4].sum(dim=1).float()
        info[dest, 2] = error[winner]
        info[dest, 3] = shift[winner]
        info[dest, 7] = holes[winner]
        info[dest, 11] = rank[winner].float() + 1
        info[dest, 12] = gain[winner]
        info[dest, 13] = penalty[winner]
        info[dest, 14] = score[winner]


def detail_reconstruction_loss(predicted, coarse, target, detail, points=8192, chunk=512, generator=None):
    count = min(points, predicted.shape[1], target.shape[1])
    pred_ids = torch.randperm(predicted.shape[1], generator=generator, device=predicted.device)[:count] if count < predicted.shape[1] else slice(None)
    gt_ids = torch.randperm(target.shape[1], generator=generator, device=target.device)[:count] if count < target.shape[1] else slice(None)
    prediction = predicted[:, pred_ids].float()
    reference = target[:, gt_ids].float()
    ia, ib = nearest_indices(prediction, reference, chunk, both=True)
    d1 = point_distance(prediction, reference, ia, squared=True)
    d2 = point_distance(reference, prediction, ib, squared=True)
    cd2 = 0.5 * (d1.mean() + d2.mean())
    cd1 = 0.5 * (point_distance(prediction, reference, ia, squared=False).mean() + point_distance(reference, prediction, ib, squared=False).mean())
    tail_count = max(1, count // 10)
    tail = 0.5 * (d1.topk(tail_count, dim=1).values.mean() + d2.topk(tail_count, dim=1).values.mean())
    with torch.no_grad():
        multiplicity_a = d1.new_zeros(d1.shape).scatter_add_(1, ia, torch.ones_like(d1)).gather(1, ia).clamp_min(1.0)
        multiplicity_b = d2.new_zeros(d2.shape).scatter_add_(1, ib, torch.ones_like(d2)).gather(1, ib).clamp_min(1.0)
    density = 0.5 * ((1.0 - torch.exp(-500.0 * d1) / multiplicity_a.sqrt()).mean() + (1.0 - torch.exp(-500.0 * d2) / multiplicity_b.sqrt()).mean())
    coarse2, _ = chamfer_values(coarse.float(), reference, chunk)
    detail2 = cd2.new_zeros(())
    detail_tail = cd2.new_zeros(())
    if detail.shape[1]:
        detail_ids, _ = nearest_indices(detail.float(), predicted.float(), chunk, both=False)
        detail_distances = point_distance(detail.float(), predicted.float(), detail_ids, squared=True)
        detail2 = detail_distances.mean()
        detail_tail = detail_distances.topk(max(1, detail.shape[1] // 10), dim=1).values.mean()
    loss = cd2 + 0.1 * cd1 + 0.3 * coarse2.mean() + 0.5 * detail2 + 0.2 * tail + 0.125 * detail_tail + 0.002 * density
    return loss, {'cd_squared': cd2, 'cd': cd1, 'coarse': coarse2.mean(), 'detail': detail2, 'tail': tail, 'detail_tail': detail_tail, 'density': density}
