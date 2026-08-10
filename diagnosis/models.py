import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _valid_heads(dim, target_heads):
    target = max(1, int(target_heads))
    for heads in range(target, 0, -1):
        if dim % heads == 0:
            return heads
    return 1


class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, tokens):
        seq_len = tokens.size(1)
        return tokens + self.pe[:, :seq_len]


class ConvTokenizer1D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2),
            nn.GELU(),
        )

    def forward(self, signals):
        return self.net(signals.unsqueeze(1)).transpose(1, 2)


class TokenTransformer(nn.Module):
    def __init__(self, dim, layers, heads, dropout, max_len):
        super().__init__()
        heads = _valid_heads(dim, heads)
        self.position = PositionalEncoding1D(dim, max_len=max_len + 8)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, layers))

    def forward(self, tokens):
        return self.encoder(self.position(tokens))


class CNN1DClassifier(nn.Module):
    def __init__(self, args):
        super().__init__()
        channels = max(20, int(args.feats_base) * 3 // 4)
        self.backbone = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(channels, channels * 2, kernel_size=7, padding=3),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(channels * 2, channels * 2, kernel_size=7, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout = nn.Dropout(p=0.18)
        self.head = nn.Linear(channels * 2, int(getattr(args, "num_classes", 4)))

    def extract_features(self, signals):
        return self.backbone(signals.unsqueeze(1)).squeeze(-1)

    def forward(self, signals):
        features = self.extract_features(signals)
        return self.head(self.dropout(features))


class CNN2DClassifier(nn.Module):
    def __init__(self, args):
        super().__init__()
        channels = max(12, int(args.feats_base) // 2)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(1, 15), padding=(0, 7)),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=(1, 7), padding=(0, 3)),
            nn.GELU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=(1, 7), padding=(0, 3)),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(channels * 2, int(getattr(args, "num_classes", 4)))

    def extract_features(self, signals):
        return self.backbone(signals.unsqueeze(1).unsqueeze(2)).squeeze(-1).squeeze(-1)

    def forward(self, signals):
        features = self.extract_features(signals)
        return self.head(features)


class TransformerClassifier(nn.Module):
    def __init__(self, args):
        super().__init__()
        dim = max(32, int(args.feats_base))
        heads = _valid_heads(dim, getattr(args, "trans_heads", 4))
        layers = max(1, int(getattr(args, "trans_layers", 2)))
        dropout = float(getattr(args, "residual_dropout", 0.1))
        self.in_proj = nn.Linear(1, dim)
        self.position = PositionalEncoding1D(dim, max_len=int(getattr(args, "frag_len", 1024)))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.head = nn.Linear(dim, int(getattr(args, "num_classes", 4)))

    def extract_features(self, signals):
        tokens = self.in_proj(signals.unsqueeze(-1))
        tokens = self.position(tokens)
        tokens = self.encoder(tokens)
        return tokens.mean(dim=1)

    def forward(self, signals):
        return self.head(self.extract_features(signals))


class LSTMClassifier(nn.Module):
    def __init__(self, args):
        super().__init__()
        dim = max(32, int(args.feats_base))
        hidden = max(16, dim // 2)
        dropout = float(getattr(args, "residual_dropout", 0.1))
        self.in_proj = nn.Linear(1, dim)
        self.norm = nn.LayerNorm(dim)
        self.rnn = nn.LSTM(
            input_size=dim,
            hidden_size=hidden,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, int(getattr(args, "num_classes", 4)))

    def extract_features(self, signals):
        sequence = self.norm(self.in_proj(signals.unsqueeze(-1)))
        _, (hidden, _) = self.rnn(sequence)
        return torch.cat([hidden[-2], hidden[-1]], dim=1)

    def forward(self, signals):
        pooled = self.extract_features(signals)
        return self.head(self.dropout(pooled))


class GRUClassifier(nn.Module):
    def __init__(self, args):
        super().__init__()
        dim = max(32, int(args.feats_base))
        hidden = max(16, dim // 2)
        dropout = float(getattr(args, "residual_dropout", 0.1))
        self.in_proj = nn.Linear(1, dim)
        self.norm = nn.LayerNorm(dim)
        self.rnn = nn.GRU(
            input_size=dim,
            hidden_size=hidden,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, int(getattr(args, "num_classes", 4)))

    def extract_features(self, signals):
        sequence = self.norm(self.in_proj(signals.unsqueeze(-1)))
        _, hidden = self.rnn(sequence)
        return torch.cat([hidden[-2], hidden[-1]], dim=1)

    def forward(self, signals):
        pooled = self.extract_features(signals)
        return self.head(self.dropout(pooled))


class CNNTransClassifier(nn.Module):
    def __init__(self, args):
        super().__init__()
        dim = max(32, int(args.feats_base))
        self.tokenizer = ConvTokenizer1D(1, dim)
        self.encoder = TokenTransformer(
            dim=dim,
            layers=max(1, int(getattr(args, "trans_layers", 2))),
            heads=getattr(args, "trans_heads", 4),
            dropout=float(getattr(args, "residual_dropout", 0.1)),
            max_len=int(getattr(args, "frag_len", 1024)) // 2,
        )
        self.head = nn.Linear(dim, int(getattr(args, "num_classes", 4)))

    def extract_features(self, signals):
        tokens = self.tokenizer(signals)
        tokens = self.encoder(tokens)
        return tokens.mean(dim=1)

    def forward(self, signals):
        return self.head(self.extract_features(signals))


class TransDCCBackbone(nn.Module):
    def __init__(
        self,
        args,
        *,
        use_time=True,
        use_freq=True,
        use_cross=True,
        use_transformer=True,
    ):
        super().__init__()
        if not use_time and not use_freq:
            raise ValueError("TransDCC requires at least one branch enabled.")
        self.use_time = use_time
        self.use_freq = use_freq
        self.use_cross = use_cross and use_time and use_freq
        self.use_transformer = use_transformer
        dim = max(32, int(args.feats_base))
        dropout = float(getattr(args, "residual_dropout", 0.1))
        layers = max(1, int(getattr(args, "trans_layers", 2)))
        heads = getattr(args, "trans_heads", 4)
        max_len = int(getattr(args, "frag_len", 1024)) // 2

        if self.use_time:
            self.time_tokenizer = ConvTokenizer1D(1, dim)
            self.time_encoder = TokenTransformer(dim, layers, heads, dropout, max_len) if use_transformer else None
        else:
            self.time_tokenizer = None
            self.time_encoder = None

        if self.use_freq:
            self.freq_tokenizer = ConvTokenizer1D(1, dim)
            self.freq_encoder = TokenTransformer(dim, layers, heads, dropout, max_len) if use_transformer else None
        else:
            self.freq_tokenizer = None
            self.freq_encoder = None

        if self.use_cross:
            cross_heads = _valid_heads(dim, heads)
            self.time_to_freq = nn.MultiheadAttention(embed_dim=dim, num_heads=cross_heads, batch_first=True)
            self.freq_to_time = nn.MultiheadAttention(embed_dim=dim, num_heads=cross_heads, batch_first=True)
            self.fuse_proj = nn.Linear(dim * 2, dim)
        elif self.use_time and self.use_freq:
            self.fuse_proj = nn.Linear(dim * 2, dim)
        else:
            self.fuse_proj = None

        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, int(getattr(args, "num_classes", 4))),
        )

    def _forward_time(self, signals):
        tokens = self.time_tokenizer(signals)
        if self.time_encoder is not None:
            tokens = self.time_encoder(tokens)
        return tokens

    def _forward_freq(self, signals):
        freq = torch.abs(torch.fft.rfft(signals, dim=-1))
        freq = F.interpolate(freq.unsqueeze(1), size=signals.shape[-1], mode="linear", align_corners=False).squeeze(1)
        tokens = self.freq_tokenizer(freq)
        if self.freq_encoder is not None:
            tokens = self.freq_encoder(tokens)
        return tokens

    def extract_features(self, signals):
        time_tokens = self._forward_time(signals) if self.use_time else None
        freq_tokens = self._forward_freq(signals) if self.use_freq else None

        if self.use_time and self.use_freq:
            if self.use_cross:
                time_cross, _ = self.time_to_freq(time_tokens, freq_tokens, freq_tokens)
                freq_cross, _ = self.freq_to_time(freq_tokens, time_tokens, time_tokens)
                pooled = torch.cat([time_cross.mean(dim=1), freq_cross.mean(dim=1)], dim=1)
                pooled = self.fuse_proj(pooled)
            else:
                pooled = torch.cat([time_tokens.mean(dim=1), freq_tokens.mean(dim=1)], dim=1)
                pooled = self.fuse_proj(pooled)
        elif self.use_time:
            pooled = time_tokens.mean(dim=1)
        else:
            pooled = freq_tokens.mean(dim=1)

        return pooled

    def forward(self, signals):
        return self.classifier(self.extract_features(signals))


class TransDCC(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = TransDCCBackbone(
            args,
            use_time=True,
            use_freq=True,
            use_cross=True,
            use_transformer=True,
        )

    def forward(self, signals):
        return self.model(signals)

    def extract_features(self, signals):
        return self.model.extract_features(signals)


class TransDCC_NoCross(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = TransDCCBackbone(
            args,
            use_time=True,
            use_freq=True,
            use_cross=False,
            use_transformer=True,
        )

    def forward(self, signals):
        return self.model(signals)

    def extract_features(self, signals):
        return self.model.extract_features(signals)


class TransDCC_TimeOnly(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = TransDCCBackbone(
            args,
            use_time=True,
            use_freq=False,
            use_cross=False,
            use_transformer=True,
        )

    def forward(self, signals):
        return self.model(signals)

    def extract_features(self, signals):
        return self.model.extract_features(signals)


class TransDCC_FreqOnly(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = TransDCCBackbone(
            args,
            use_time=False,
            use_freq=True,
            use_cross=False,
            use_transformer=True,
        )

    def forward(self, signals):
        return self.model(signals)

    def extract_features(self, signals):
        return self.model.extract_features(signals)


class TransDCC_NoTrans(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = TransDCCBackbone(
            args,
            use_time=True,
            use_freq=True,
            use_cross=True,
            use_transformer=False,
        )

    def forward(self, signals):
        return self.model(signals)

    def extract_features(self, signals):
        return self.model.extract_features(signals)

