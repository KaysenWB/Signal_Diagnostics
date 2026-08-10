import torch
import torch.nn as nn

from common.model_blocks import Trans


class ResidualStack(nn.Module):
    def __init__(self, channels, layers, dropout):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                    nn.Dropout(dropout),
                )
                for _ in range(layers)
            ]
        )

    def forward(self, features):
        for block in self.blocks:
            features = features + 0.2 * block(features)
        return features


class RepairBackbone(nn.Module):
    def __init__(self, args, *, use_transformer=True, use_residual=True, use_global_skip=True):
        super().__init__()
        self.use_global_skip = use_global_skip
        channels = int(args.feats_base)
        dropout = float(getattr(args, "residual_dropout", 0.1))
        residual_layers = int(getattr(args, "residual_layers", 4))

        self.encoder = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=15, padding=7),
            nn.GELU(),
        )
        self.channel_norm = nn.LayerNorm(channels)
        self.trans_infer = Trans(args) if use_transformer else None
        self.residuals = ResidualStack(channels, residual_layers, dropout) if use_residual else None
        self.decoder = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(channels, 1, kernel_size=15, padding=7),
        )

    def _normalize(self, features):
        return self.channel_norm(features.transpose(1, 2)).transpose(1, 2)

    def forward(self, inputs):
        source = inputs
        features = self.encoder(inputs.unsqueeze(1))
        features = self._normalize(features)
        if self.trans_infer is not None:
            features = self.trans_infer(features)
        if self.residuals is not None:
            features = self.residuals(features)
        delta = self.decoder(features).squeeze(1)
        return source + delta if self.use_global_skip else delta


class GANGenerator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = RepairBackbone(args, use_transformer=True, use_residual=True, use_global_skip=True)

    def forward(self, x):
        return self.backbone(x)


class GANNoTransGenerator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = RepairBackbone(args, use_transformer=False, use_residual=True, use_global_skip=True)

    def forward(self, x):
        return self.backbone(x)


class GANNoResGenerator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = RepairBackbone(args, use_transformer=True, use_residual=False, use_global_skip=True)

    def forward(self, x):
        return self.backbone(x)


class GANNoSkipGenerator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = RepairBackbone(args, use_transformer=True, use_residual=True, use_global_skip=False)

    def forward(self, x):
        return self.backbone(x)


class CNNTrans(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = RepairBackbone(args, use_transformer=True, use_residual=False, use_global_skip=True)

    def forward(self, x):
        return self.backbone(x)


class CNN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.backbone = RepairBackbone(args, use_transformer=False, use_residual=False, use_global_skip=True)

    def forward(self, x):
        return self.backbone(x)


class Discriminator(nn.Module):
    def __init__(self, args):
        super().__init__()
        channels = int(args.feats_base)
        self.net = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=15, padding=7),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels, channels, kernel_size=7, padding=3),
            nn.LeakyReLU(0.2),
            nn.Conv1d(channels, 1, kernel_size=7, padding=3),
        )

    def forward(self, x, y):
        x = x.unsqueeze(1)
        y = y.unsqueeze(1)
        out = self.net(torch.cat([x, y], dim=1))
        return out.squeeze(1)

