import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels):
    for candidate in [8, 4, 2]:
        if channels % candidate == 0:
            return candidate
    return 1


def _attention_head_count(channels, max_heads=4):
    for candidate in [max_heads, 2]:
        if candidate > 0 and channels % candidate == 0:
            return candidate
    return 1


class ConditionalResidualBlock(nn.Module):
    def __init__(self, channels, cond_dim, dropout):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.cond_scale = nn.Linear(cond_dim, channels)
        self.cond_shift = nn.Linear(cond_dim, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, condition):
        residual = features
        updated = self.depthwise(features)
        updated = F.gelu(updated)
        updated = self.pointwise(updated)
        scale = torch.tanh(self.cond_scale(condition)).unsqueeze(-1)
        shift = self.cond_shift(condition).unsqueeze(-1)
        updated = self.norm(updated) * (1.0 + 0.2 * scale) + 0.1 * shift
        updated = F.gelu(updated)
        updated = self.dropout(updated)
        return residual + 0.2 * updated


class LightweightSelfAttention1D(nn.Module):
    def __init__(self, channels, dropout, heads=4, pool_stride=4):
        super().__init__()
        self.pool_stride = max(1, int(pool_stride))
        self.pool = nn.AvgPool1d(kernel_size=self.pool_stride, stride=self.pool_stride) if self.pool_stride > 1 else None
        self.norm_attn = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, features):
        total_len = features.shape[-1]
        reduced = self.pool(features) if self.pool is not None and total_len >= self.pool_stride else features
        tokens = reduced.transpose(1, 2)

        attn_input = self.norm_attn(tokens)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        tokens = tokens + self.dropout(attn_output)

        ffn_input = self.norm_ffn(tokens)
        tokens = tokens + self.dropout(self.ffn(ffn_input))

        enhanced = tokens.transpose(1, 2)
        if enhanced.shape[-1] != total_len:
            enhanced = F.interpolate(enhanced, size=total_len, mode="linear", align_corners=False)
        return features + 0.15 * enhanced


class TACGenerator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.frag_len = int(args.frag_len)
        self.hidden_dim = max(16, int(args.feats_base))
        self.latent_dim = int(getattr(args, "latent_dim", 24))
        self.num_classes = int(getattr(args, "num_classes", 4))
        self.dropout = float(getattr(args, "residual_dropout", 0.1))
        self.residual_layers = max(1, int(getattr(args, "residual_layers", 2)))
        self.residual_scale = float(getattr(args, "residual_scale", 0.35))
        self.attn_pool_stride = max(1, int(getattr(args, "attn_pool_stride", 4)))
        model_name = str(getattr(args, "model", "TACGAN"))
        if model_name == "TAWGAN":
            model_name = "TACGAN"
        self.use_attention = model_name.startswith("TACGAN") and model_name != "TACGAN_NoAttn"
        label_dim = max(8, self.latent_dim // 2)
        condition_dim = self.hidden_dim

        self.label_emb = nn.Embedding(self.num_classes, label_dim)
        self.condition_mlp = nn.Sequential(
            nn.Linear(self.latent_dim + label_dim, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, condition_dim),
        )
        self.anchor_encoder = nn.Sequential(
            nn.Conv1d(1, self.hidden_dim, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
        )
        self.noise_seed_len = max(16, self.frag_len // 8)
        self.noise_map = nn.Linear(self.latent_dim, self.noise_seed_len)
        self.noise_encoder = nn.Sequential(
            nn.Conv1d(1, self.hidden_dim // 2, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(self.hidden_dim // 2, self.hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
        )
        if self.use_attention:
            self.self_attention = LightweightSelfAttention1D(
                channels=self.hidden_dim,
                dropout=self.dropout,
                heads=_attention_head_count(self.hidden_dim, max_heads=4),
                pool_stride=self.attn_pool_stride,
            )
        else:
            self.self_attention = nn.Identity()
        self.blocks = nn.ModuleList(
            [ConditionalResidualBlock(self.hidden_dim, condition_dim, self.dropout) for _ in range(self.residual_layers)]
        )
        self.residual_head = nn.Sequential(
            nn.Conv1d(self.hidden_dim, self.hidden_dim // 2, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(self.hidden_dim // 2, 1, kernel_size=7, padding=3),
        )

    def forward(self, noise, labels, anchors):
        label_features = self.label_emb(labels)
        condition = self.condition_mlp(torch.cat([noise, label_features], dim=1))
        features = self.anchor_encoder(anchors.unsqueeze(1))
        noise_seed = self.noise_map(noise).unsqueeze(1)
        noise_curve = F.interpolate(noise_seed, size=self.frag_len, mode="linear", align_corners=False)
        noise_features = self.noise_encoder(noise_curve)
        features = features + 0.12 * noise_features
        features = self.self_attention(features)
        for block in self.blocks:
            features = block(features, condition)
        residual = torch.tanh(self.residual_head(features).squeeze(1))
        return anchors + self.residual_scale * residual


class TACDiscriminator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_classes = int(getattr(args, "num_classes", 4))
        channels = max(16, int(args.feats_base))
        model_name = str(getattr(args, "model", "TACGAN"))
        if model_name == "TAWGAN":
            model_name = "TACGAN"
        self.use_cls_branch = model_name not in {"TACGAN_NoCls", "TAWGAN_NoCls"}
        norm_groups = _group_count(channels)
        norm_groups_wide = _group_count(channels * 2)

        self.encoder = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=15, stride=2, padding=7),
            nn.GroupNorm(norm_groups, channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels, channels * 2, kernel_size=9, stride=2, padding=4),
            nn.GroupNorm(norm_groups_wide, channels * 2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels * 2, channels * 2, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.adv_head = nn.Linear(channels * 2, 1)
        self.class_head = nn.Linear(channels * 2, self.num_classes) if self.use_cls_branch else None
        self.label_projection = nn.Embedding(self.num_classes, channels * 2)

    def forward(self, signals, labels, return_features=False):
        fmap = self.encoder(signals.unsqueeze(1))
        features = self.pool(fmap).squeeze(-1)
        validity = self.adv_head(features).squeeze(1)
        validity = validity + torch.sum(features * self.label_projection(labels), dim=1)
        if self.class_head is None:
            logits = torch.zeros((features.shape[0], self.num_classes), dtype=features.dtype, device=features.device)
        else:
            logits = self.class_head(features)
        if return_features:
            return validity, logits, features
        return validity, logits

