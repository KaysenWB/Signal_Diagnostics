import torch.nn as nn


class Trans(nn.Module):
    def __init__(self, args, heads=None, feats = None):
        super().__init__()
        self.feats_base = args.feats_base if feats is None else feats
        self.layers = args.trans_layers
        self.heads = args.trans_heads if heads is None else heads
        self.trans = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(self.feats_base, self.heads),
            self.layers,
        )

    def forward(self, features):
        features = features.permute(2, 0, 1)
        features = self.trans(features)
        features = features.permute(1, 2, 0)
        return features


class ResiBlock(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.layers = args.residual_layers
        self.feats_base = args.feats_base
        self.residual_list = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(self.feats_base, self.feats_base, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                )
                for _ in range(self.layers)
            ]
        )

    def forward(self, features):
        for layer in self.residual_list:
            features = features + layer(features)
        return features


