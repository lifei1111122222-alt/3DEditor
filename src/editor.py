
import math

import torch
from torch import nn
import torch.nn.functional as F


@torch.inference_mode()
def source_field_logits(decoder, latents, xyz):
    """Sample the frozen Michelangelo field in the original coordinate frame."""
    if latents.ndim != 3 or latents.shape[1:] != (256, 64) or xyz.shape != (8192, 3):
        raise ValueError('Expected Michelangelo 256 x 64 codes and a common 8192-point surface')
    fields = []
    for z in latents.split(8):
        h = decoder.decode(z)
        q = xyz.unsqueeze(0).expand(len(z), -1, -1)
        fields.append(decoder.query_geometry(q, latents=h).float())
    values = torch.cat(fields)
    if not torch.isfinite(values).all():
        raise ValueError('Non-finite implicit field')
    return values


@torch.inference_mode()
def localize_text_edits(editor, decoder, z, xyz, features, text, attention):
    """Predict one source-point heatmap per instruction with no cross-prompt pooling.

    All inputs are derived from the unedited shape and the text. Grouping requests
    only amortizes the original field query and the two source graphs.
    """
    if z.shape != (256, 64) or xyz.shape != (8192, 3) or features.shape != (8192, 448):
        raise ValueError('Incompatible frozen editor, source or PartField features')
    predicted = editor(z[None].expand(len(text), -1, -1), text, attention)['z_edited']
    logits = source_field_logits(decoder, torch.cat([z[None], predicted]), xyz)
    original = logits[0]
    raw = (logits[1:] - original).abs()
    # Use the same 128 nearest coordinates for both filters. The bilateral
    # kernel penalizes neighbors across a PartField discontinuity.
    ids = []
    spatial = []
    bilateral = []
    for start in range(0, len(xyz), 1024):
        subset = slice(start, start + 1024)
        distance, index = torch.cdist(xyz[subset], xyz).topk(128, largest=False, sorted=True)
        radius = distance[:, 31:32].clamp_min(1e-6)
        exponent = -0.5 * (distance / radius).square()
        cosine = (features[subset] @ features.T).gather(1, index)
        dissimilarity = (1.0 - cosine).clamp_min(0.0)
        bandwidth = dissimilarity.median(dim=1, keepdim=True).values.clamp_min(1e-5)
        ids.append(index)
        spatial.append(exponent.softmax(dim=1))
        bilateral.append((exponent - dissimilarity / bandwidth).softmax(dim=1))
    neighbors = torch.cat(ids)
    scores = {'raw': raw}
    for kind, weights in [('spatial', spatial), ('partfield', bilateral)]:
        w = torch.cat(weights)
        value = raw
        for _ in range(2):
            smoothed = (value[:, neighbors] * w[None]).sum(dim=2)
            value = 0.2 * raw + 0.8 * smoothed
        scores[kind] = value
    result = {}
    for kind, value in scores.items():
        # Fixed half-peak operating point. No part-size quota or GT threshold.
        peak = value.amax(dim=1, keepdim=True)
        chosen = (peak > 0) & (value >= 0.5 * peak)
        result[kind] = (value.cpu().numpy(), chosen.cpu().numpy())
    return result, original, predicted


class SurfaceGrounder(nn.Module):
    """Condition a shared surface descriptor on object, part phrase and their combination."""

    def __init__(self, dim, vocab):
        super().__init__()
        self.vocab = {s: i for i, s in enumerate(vocab)}
        terms = [v.split('/') for v in vocab]
        objects, parts = [sorted(set(col)) for col in zip(*terms)]
        links = [[objects.index(o), parts.index(p)] for o, p in terms]
        self.register_buffer('groups', torch.tensor(links, dtype=torch.long))
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('std', torch.ones(dim))
        self.joint = nn.Embedding(len(vocab), 40)
        self.part = nn.Embedding(len(parts), 32)
        self.obj = nn.Embedding(len(objects), 24)
        self.shared = nn.Sequential(nn.Linear(dim, 96), nn.SiLU(), nn.Linear(96, 96))
        self.lang = nn.Sequential(nn.Linear(96, 128), nn.SiLU(), nn.Linear(128, 288))
        self.field = nn.Sequential(nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.readout = nn.Linear(64, 1)
        self.dynamic = nn.Linear(96, 64)

    def forward(self, features, requests):
        ids = self.groups[requests]
        text = torch.cat([self.joint(requests), self.part(ids[:, 1]), self.obj(ids[:, 0])], dim=-1)
        scale, bias, gate = self.lang(text).chunk(3, dim=-1)
        x = ((features.float() - self.mean) / self.std).clamp(-6, 6)
        h = self.shared(x)
        context = h.mean(1, keepdim=True)
        h = h * (1 + scale[:, None]) + bias[:, None] + context * gate[:, None]
        h = self.field(h)
        attention = self.dynamic(text)
        return (self.readout(h).squeeze(-1) + (h * attention[:, None]).sum(-1) * 0.125).float()


class DenseResidualStudent(nn.Module):
    """Cross-attend from shape tokens to text-localized source and destination probes."""

    def __init__(self, token_dim, point_dim, text_dim, width=96, sensitivity_gate=False, trajectory=False,
                 response_width=0, split_directions=False):
        super().__init__()
        self.shape = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, width))
        self.local = nn.Sequential(nn.Linear(point_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width), nn.SiLU())
        self.meta = nn.Linear(7, width)
        self.cross = nn.MultiheadAttention(width, 4, dropout=.05, batch_first=True)
        self.fuse = nn.Sequential(nn.LayerNorm(3 * width), nn.Linear(3 * width, width),
                                  nn.SiLU(), nn.Dropout(.08), nn.Linear(width, width), nn.SiLU())
        self.residual = nn.Linear(width, 64)
        self.local_gate = nn.Linear(width, 1)
        self.confidence = nn.Sequential(nn.Linear(width * 2, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.residual.bias)
        nn.init.normal_(self.residual.weight, std=.012)
        nn.init.constant_(self.confidence[-1].bias, -.8)
        self.update = None
        if trajectory:
            if sensitivity_gate:
                raise ValueError('Trajectory training uses the functional student directly')
            # Token state, starting shape, proposal, running shift, attention and local field feedback.
            channels = width + 3 * 64 + 2 * (token_dim - 128) + 6 + 7 + 3
            self.update = nn.Sequential(nn.Linear(channels, 128), nn.SiLU(),
                                        nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 65))
            nn.init.zeros_(self.update[-1].weight)
            nn.init.zeros_(self.update[-1].bias)
        self.sensitivity = None
        self.response = None
        self.directions = None
        if response_width:
            if not trajectory:
                raise ValueError('Response correction needs the frozen trajectory proposal')
            # Per-token decoder features and routed queries, three local attention
            # masses and their signed field values, initial edit and global cues.
            inputs = 2 * response_width + 6 * (token_dim - 128) + 3 * 64 + 7
            self.response = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(),
                                          nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 64))
            nn.init.zeros_(self.response[-1].weight)
            nn.init.zeros_(self.response[-1].bias)
            if split_directions:
                self.directions = nn.Sequential(nn.Linear(inputs, 192), nn.SiLU(),
                                                nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 3*65))
                nn.init.normal_(self.directions[-1].weight, std=.001)
                nn.init.zeros_(self.directions[-1].bias)
        if sensitivity_gate:
            # Frozen functional student state, geometry attention, edit statistics and localization cues.
            self.sensitivity = nn.Sequential(nn.Linear(width + token_dim - 128 + 15, 64),
                                             nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.sensitivity[-1].weight)
            nn.init.constant_(self.sensitivity[-1].bias, math.log(1. / .35))

    def response_correct(self, start, proposal, features):
        """An additive rotation/scale correction bounded by the original trust radius."""
        radius = .105 * start.flatten(1).norm(dim=1).clamp_min(1.e-6)
        scale = radius / math.sqrt(proposal[0].numel())
        change = self.response(features).tanh() * scale[:, None, None]
        total = proposal + change
        limit = radius / total.flatten(1).norm(dim=1).clamp_min(1.e-6)
        return total * limit.clamp_max(1.)[:, None, None]

    def separate(self, start, proposal, features):
        """Three descent directions with one gate each and conflict projection in latent space."""
        y = self.directions(features).view(len(start), 256, 3, 65).transpose(1,2)
        raw = y[..., :64].flatten(2)
        unit = F.normalize(raw, dim=2, eps=1.e-6)
        support, exclude, protect = unit.unbind(1)
        for _ in range(3):
            for guard in (exclude, protect):
                support = support + (-support * guard).sum(1,keepdim=True).relu() * guard
        basis = torch.stack([support,exclude,protect],dim=1)
        scale = start.flatten(1).norm(dim=1) * .105
        strength = y[...,64].mean(2).sigmoid() * raw.norm(dim=2).div(6.).tanh()
        delta = (basis * strength[:,:,None]).sum(1).view_as(start)
        total = proposal + scale[:,None,None] * delta
        limit = scale / total.flatten(1).norm(dim=1).clamp_min(1.e-6)
        return total * limit.clamp_max(1.)[:,None,None], unit

    def forward(self, tokens, region, bias, language, return_gate=False, bypass_gate=False,
                feedback=None, return_path=False):
        condition = self.text(language) + self.meta(language[:, -7:])
        query = self.shape(tokens) + condition[:, None]
        context = self.local(region) + condition[:, None]
        # The bias comes from frozen geometry attention, independent of part annotations.
        prior = bias.repeat_interleave(self.cross.num_heads, dim=0)
        read = self.cross(query, context, context, attn_mask=prior, need_weights=False)[0]
        state = self.fuse(torch.cat([query, read, read * query], dim=-1))
        gate = self.local_gate(state).sigmoid()
        confidence = self.confidence(torch.cat([condition, state.mean(1)], dim=-1)).sigmoid()
        residual = self.residual(state) * (.25 + 1.5 * gate) * confidence[:, None]
        # A trust radius tied to the shape, independent of the sometimes near-zero initial edit.
        radius = .105 * tokens[:, :, :64].flatten(1).norm(dim=1)
        norm = residual.flatten(1).norm(dim=1).clamp_min(1.e-6)
        residual = residual * (radius / norm).clamp_max(1.)[:, None, None]
        if self.update is not None:
            if feedback is None:
                raise ValueError('A trajectory student requires local decoder feedback')
            current = torch.zeros_like(residual)
            path = []
            initial = region[:, :, -3:]
            local = initial
            pool = tokens[:, :, 128:]
            weights = bias.softmax(dim=2)
            stages = torch.eye(3, device=tokens.device, dtype=tokens.dtype)
            scale = (radius / math.sqrt(residual[0].numel())).clamp_min(1.e-6)[:, None, None]
            # Zero-initialised updates reproduce the one-shot prediction at the final step.
            for step, share in enumerate((.25, .375, .375)):
                if step:
                    local, pool, attention = feedback(current)
                    weights = attention * region[:, None, :, -4]
                    weights = weights / weights.sum(2, keepdim=True).clamp_min(1.e-9)
                signals = weights @ torch.cat([local, local - initial], dim=2)
                features = torch.cat([F.layer_norm(state, (state.size(-1),)),
                                      F.layer_norm(tokens[:, :, :64], (64,)), residual / scale, current / scale,
                                      pool, pool - tokens[:, :, 128:], signals,
                                      language[:, None, -7:].expand(-1, tokens.size(1), -1),
                                      stages[step].expand(len(tokens), tokens.size(1), -1)], dim=-1)
                output = self.update(features)
                gain = 1. + .85 * output[:, :, 64:].tanh()
                direction = scale * output[:, :, :64].tanh()
                current = current + share * (gain * residual + direction)
                size = current.flatten(1).norm(dim=1).clamp_min(1.e-6)
                current = current * (radius / size).clamp_max(1.)[:, None, None]
                path.append(current)
            return torch.stack(path, dim=1) if return_path else current
        if self.sensitivity is None or bypass_gate:
            return residual
        global_features = torch.cat([language[:, -7:], confidence, region[:, :, -1:].mean(1),
                                     region[:, :, -1:].std(1), norm[:, None].log()], dim=1)
        local_features = torch.stack([bias.amax(2), bias.mean(2), gate.squeeze(2),
                                      residual.norm(dim=2).clamp_min(1.e-6).log()], dim=2)
        features = torch.cat([F.layer_norm(state, (state.size(-1),)), tokens[:, :, 128:],
                              global_features[:, None].expand(-1, state.size(1), -1), local_features], dim=2)
        multiplier = 1.35 * self.sensitivity(features).sigmoid()
        moved = residual * multiplier
        limit = (radius / moved.flatten(1).norm(dim=1).clamp_min(1.e-6)).clamp_max(1.)[:, None, None]
        moved = moved * limit
        if return_gate:
            return moved, (multiplier * limit).squeeze(2)
        return moved


class NormalCorrectionHead(nn.Module):
    """Four bounded coefficients in the same latent basis as the surface teacher."""

    def __init__(self, dim, limits):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('std', torch.ones(dim))
        self.register_buffer('limits', torch.tensor(limits))
        self.net = nn.Sequential(nn.Linear(dim, 48), nn.SiLU(), nn.Dropout(.12),
                                 nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, len(limits)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        values = ((x.float()-self.mean)/self.std).clamp(-5,5)
        coeff = self.net(values).tanh() * self.limits
        strength = (.24 / coeff.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)
        return coeff * strength


class LocalityStudent(nn.Module):
    """Point supervision and a bounded three-direction latent residual share the text context."""

    def __init__(self, point_dim, context_dim):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(context_dim, 64), nn.SiLU(), nn.Linear(64, 32))
        self.project = nn.Linear(point_dim, 48)
        self.condition = nn.Linear(32, 96)
        self.local = nn.Sequential(nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        self.mass = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        self.adjust = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 3))
        self.register_buffer('point_mean', torch.zeros(point_dim))
        self.register_buffer('point_std', torch.ones(point_dim))
        self.register_buffer('context_mean', torch.zeros(context_dim))
        self.register_buffer('context_std', torch.ones(context_dim))
        self.register_buffer('limits', torch.tensor([0.06, 0.22, 0.14]))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, points, context):
        x = ((points.float() - self.point_mean) / self.point_std).clamp(-6, 6)
        c = ((context.float() - self.context_mean) / self.context_std).clamp(-6, 6)
        c = self.context(c)
        scale, bias = self.condition(c).chunk(2, dim=1)
        h = self.project(x) * (1 + scale[:, None].tanh()) + bias[:, None]
        score = self.local(h).squeeze(-1)
        mass = self.mass(c).squeeze(-1)
        coefficients = self.adjust(c).tanh() * self.limits
        return score, mass, coefficients

    @staticmethod
    def directions(delta, aux_delta, attention, weight):
        """Base edit, orthogonal auxiliary edit and a region-specific token direction."""
        def dot(x, y):
            return (x * y).sum((1, 2), keepdim=True)
        def unit(x):
            return x / dot(x, x).sqrt().clamp_min(1e-8)
        norm = dot(delta, delta).sqrt()
        first = unit(delta)
        second = unit(aux_delta - dot(aux_delta, first) * first)
        focused = (weight @ attention) / weight.sum(1, keepdim=True).clamp_min(1e-8)
        ratio = focused / attention.mean(0).clamp_min(1e-8)
        relative = torch.log(ratio.clamp_min(1e-5)).clamp(-3, 3)
        third = delta * relative.unsqueeze(-1)
        third = third - dot(third, first) * first - dot(third, second) * second
        return torch.stack([delta, second * norm, unit(third) * norm], dim=1)

    @staticmethod
    def correct(delta, basis, coefficients):
        residual = (basis * coefficients[:, :, None, None]).sum(1)
        limit = 0.24 * delta.flatten(1).norm(dim=1)
        strength = (limit / residual.flatten(1).norm(dim=1).clamp_min(1e-8)).clamp_max(1.0)
        return delta + residual * strength[:, None, None]

    @torch.no_grad()
    def predict(self, inputs):
        """No GT, teacher, Jacobian, GT part size or edit metadata available here."""
        score, mass, coeff = self(inputs['point'], inputs['context'])
        probability = (score + mass[:, None]).sigmoid()
        weights = (score * 1.5).softmax(dim=1)
        basis = self.directions(inputs['d'], inputs['aux'], inputs['attention'], weights)
        corrected = self.correct(inputs['d'], basis, coeff)
        return dict(prob=probability, mask=probability >= 0.5, delta_z=corrected,
                    coefficients=coeff, z_edited=inputs['z'][None] + corrected)


class TextConditionedLatentEditor(nn.Module):
    def __init__(self, latent_dim=64, text_dim=768, hidden_dim=128, num_layers=2, num_heads=4, max_tokens=256, dropout=0.1, use_film=False):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.latent_dim = latent_dim
        self.text_dim = text_dim
        self.max_tokens = max_tokens
        self.input_proj = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, hidden_dim))
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, hidden_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, max_tokens, hidden_dim) * 0.02)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.use_film = bool(use_film)
        if self.use_film:
            self.condition_scale_shift = nn.Linear(hidden_dim, hidden_dim * 2)
            nn.init.zeros_(self.condition_scale_shift.weight)
            nn.init.zeros_(self.condition_scale_shift.bias)
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.backbone = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.delta_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim))
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
    def forward(self, z, text_features, text_mask=None):
        if z.ndim != 3:
            raise ValueError(f"Expected z shape (B,N,D), got {tuple(z.shape)}")
        if text_features.ndim != 3:
            raise ValueError(f"Expected text_features shape (B,T,C), got {tuple(text_features.shape)}")
        if z.shape[0] != text_features.shape[0]:
            raise ValueError("Batch sizes of latent tokens and text features must match")
        if z.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got {z.shape[-1]}")
        if text_features.shape[-1] != self.text_dim:
            raise ValueError(f"Expected text_dim={self.text_dim}, got {text_features.shape[-1]}")
        if z.shape[1] > self.max_tokens:
            raise ValueError(f"Token count {z.shape[1]} exceeds max_tokens={self.max_tokens}")
        if text_mask is None:
            text_mask = torch.ones(text_features.shape[:2], dtype=torch.bool, device=text_features.device)
        if text_mask.shape != text_features.shape[:2]:
            raise ValueError("text_mask must have shape (B,T)")
        text_mask = text_mask.to(device=text_features.device, dtype=torch.bool)
        if not text_mask.any(dim=1).all():
            raise ValueError("Every text sequence must contain at least one valid token")
        x = self.input_proj(z) + self.pos_embed[:, :z.shape[1], :]
        text = self.text_proj(text_features)
        attended, _ = self.cross_attention(query=x, key=text, value=text, key_padding_mask=~text_mask, need_weights=False)
        x = self.cross_norm(x + attended)
        hidden = self.backbone(x)
        if self.use_film:
            text_summary = (text * text_mask.unsqueeze(-1)).sum(dim=1) / text_mask.sum(dim=1, keepdim=True).clamp_min(1)
            scale, shift = self.condition_scale_shift(text_summary).chunk(2, dim=-1)
            hidden = hidden * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        delta_z = self.delta_head(hidden)
        return {"delta_z": delta_z, "z_edited": z + delta_z}


class PartGroundedEditor(TextConditionedLatentEditor):
    def __init__(self, latent_dim=64, text_dim=768, hidden_dim=256, num_layers=4, num_heads=8, max_tokens=256, dropout=0.1, use_film=False):
        super().__init__(latent_dim, text_dim, hidden_dim, num_layers, num_heads, max_tokens, dropout, use_film)
        if use_film:
            raise ValueError('Expected four-operations baseline with use_film=False')
        h = hidden_dim
        self.raw_proj = nn.Linear(latent_dim, h, bias=False)
        self.condition_queries = nn.Parameter(torch.randn(1, 2, h) * 0.02)
        self.condition_read = nn.MultiheadAttention(h, num_heads, batch_first=True, dropout=dropout)
        self.part_read = nn.MultiheadAttention(h, num_heads, batch_first=True, dropout=dropout)
        self.part_norm = nn.LayerNorm(h)
        self.adapter_norms = nn.ModuleList([nn.LayerNorm(h) for _ in range(num_layers)])
        self.adapter_attn = nn.ModuleList([nn.MultiheadAttention(h, num_heads, batch_first=True, dropout=dropout) for _ in range(num_layers)])
        self.adapter_film = nn.ModuleList([nn.Linear(2 * h, 2 * h) for _ in range(num_layers)])
        self.operation_head = nn.Linear(h, 4)
        self.axis_head = nn.Linear(h, 3)
        self.amount_head = nn.Linear(h, 1)
        self.operation_residuals = nn.ModuleList([nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Linear(h, latent_dim)) for _ in range(4)])
        self.magnitude_head = nn.Linear(2 * h, 1)
        self.query_proj = nn.Sequential(nn.Linear(27, h), nn.GELU(), nn.Linear(h, h))
        self.ground_read = nn.MultiheadAttention(h, num_heads, batch_first=True, dropout=dropout)
        self.ground_head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
        for module in [self.raw_proj, self.magnitude_head] + [m.out_proj for m in self.adapter_attn] + list(self.adapter_film) + [m[-1] for m in self.operation_residuals]:
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    def forward(self, z, text_features, text_mask=None, return_context=False):
        if text_mask is None:
            text_mask = torch.ones(text_features.shape[:2], dtype=torch.bool, device=z.device)
        text_mask = text_mask.bool()
        if not text_mask.any(dim=1).all():
            raise ValueError('Empty text sequence')
        source = self.input_proj(z) + self.pos_embed[:, :z.shape[1]] + self.raw_proj(z)
        text = self.text_proj(text_features)
        query = self.condition_queries.expand(z.shape[0], -1, -1)
        conditions = self.condition_read(query, text, text, key_padding_mask=~text_mask, need_weights=False)[0] + query
        part = conditions[:, :1]
        part = self.part_norm(part + self.part_read(part, source, source, need_weights=False)[0])
        operation = conditions[:, 1]
        cond = torch.cat([part[:, 0], operation], dim=-1)
        x = self.cross_norm(source + self.cross_attention(source, text, text, key_padding_mask=~text_mask, need_weights=False)[0])
        for layer, norm, attn, film in zip(self.backbone.layers, self.adapter_norms, self.adapter_attn, self.adapter_film):
            x = layer(x)
            x = x + attn(norm(x), text, text, key_padding_mask=~text_mask, need_weights=False)[0]
            scale, shift = film(cond).chunk(2, dim=-1)
            x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        if self.backbone.norm is not None:
            x = self.backbone.norm(x)
        operation_logits = self.operation_head(operation)
        probs = operation_logits.softmax(dim=-1)
        residual = sum(head(x) * probs[:, i, None, None] for i, head in enumerate(self.operation_residuals))
        magnitude = torch.exp(self.magnitude_head(cond).tanh() * 0.69314718056).unsqueeze(-1)
        delta = (self.delta_head(x) + residual) * magnitude
        result = {'delta_z': delta, 'z_edited': z + delta, 'operation_logits': operation_logits, 'axis_logits': self.axis_head(operation), 'amount': self.amount_head(operation).squeeze(-1)}
        if return_context:
            result['source'] = source
            result['part'] = part
        return result
    def ground(self, source, part, points):
        frequencies = (2.0 ** torch.arange(4, device=points.device, dtype=points.dtype)) * torch.pi
        phase = points.unsqueeze(-1) * frequencies
        encoded = torch.cat([points, phase.sin().flatten(-2), phase.cos().flatten(-2)], dim=-1)
        query = self.query_proj(encoded) + part
        hidden = query + self.ground_read(query, source, source, need_weights=False)[0]
        return self.ground_head(hidden).squeeze(-1)
    def load_baseline(self, state):
        legacy = TextConditionedLatentEditor(latent_dim=self.latent_dim, text_dim=self.text_dim, hidden_dim=self.input_proj[-1].out_features, num_layers=len(self.backbone.layers), num_heads=self.cross_attention.num_heads, max_tokens=self.max_tokens, use_film=False)
        legacy.load_state_dict(state, strict=True)
        result = self.load_state_dict(state, strict=False)
        if result.unexpected_keys or any(k in state for k in result.missing_keys):
            raise RuntimeError('Baseline mismatch')
        return len(result.missing_keys)
