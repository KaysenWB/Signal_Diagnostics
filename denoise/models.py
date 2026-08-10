import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class MRCTAblationModel(nn.Module):
    def __init__(self, args, *, use_transformer=True, use_residual=True, trans_heads=None, use_global_skip=True):
        super().__init__()
        self.args = args
        self.feats_base = args.feats_base
        self.use_transformer = use_transformer
        self.use_residual = use_residual
        self.use_global_skip = use_global_skip
        self.l1_weight = float(getattr(args, "l1_weight", 0.1))

        self.encoder = nn.Sequential(
            nn.Conv1d(1, self.feats_base, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(self.feats_base, self.feats_base, kernel_size=15, padding=7),
            nn.GELU(),
        )
        self.channel_norm = nn.LayerNorm(self.feats_base)

        if self.use_transformer:
            self.trans_infer = Trans(args, heads=trans_heads)
        else:
            self.trans_infer = None

        if self.use_residual:
            residual_layers = int(getattr(args, "residual_layers", 4))
            residual_dropout = float(getattr(args, "residual_dropout", 0.1))
            self.residuals = ResidualStack(self.feats_base, residual_layers, residual_dropout)
        else:
            self.residuals = None

        self.decoder = nn.Sequential(
            nn.Conv1d(self.feats_base, self.feats_base, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(self.feats_base, 1, kernel_size=15, padding=7),
        )

    def _normalize(self, features):
        return self.channel_norm(features.transpose(1, 2)).transpose(1, 2)

    def forward(self, inputs, label):
        signal = inputs.unsqueeze(1)
        features = self.encoder(signal)
        features = self._normalize(features)

        if self.trans_infer is not None:
            features = self.trans_infer(features)
        if self.residuals is not None:
            features = self.residuals(features)

        delta = self.decoder(features).squeeze(1)
        output = inputs + delta if self.use_global_skip else delta
        loss = F.mse_loss(output, label) + self.l1_weight * F.l1_loss(output, label)
        return output, loss


class MRCT(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = MRCTAblationModel(
            args,
            use_transformer=True,
            use_residual=True,
            trans_heads=1,
            use_global_skip=True,
        )

    def forward(self, inputs, label):
        return self.model(inputs, label)


class MRCT_NoRes(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = MRCTAblationModel(
            args,
            use_transformer=True,
            use_residual=False,
            trans_heads=getattr(args, "trans_heads", 4),
            use_global_skip=True,
        )

    def forward(self, inputs, label):
        return self.model(inputs, label)


class MRCT_NoTrans(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = MRCTAblationModel(
            args,
            use_transformer=False,
            use_residual=True,
            trans_heads=None,
            use_global_skip=True,
        )

    def forward(self, inputs, label):
        return self.model(inputs, label)


class MRCT_NoSkip(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = MRCTAblationModel(
            args,
            use_transformer=True,
            use_residual=True,
            trans_heads=getattr(args, "trans_heads", 4),
            use_global_skip=False,
        )

    def forward(self, inputs, label):
        return self.model(inputs, label)


class _LossMixin:
    def _build_loss(self, output, label):
        l1_weight = float(getattr(self.args, "l1_weight", 0.1))
        return F.mse_loss(output, label) + l1_weight * F.l1_loss(output, label)


def _valid_heads(channels, target_heads):
    target = max(1, int(target_heads))
    for heads in range(target, 0, -1):
        if channels % heads == 0:
            return heads
    return 1


class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, tokens):
        seq_len = tokens.size(1)
        return tokens + self.pe[:, :seq_len]


class CNN1dDenoiser(nn.Module, _LossMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        channels = args.feats_base
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(channels, 1, kernel_size=7, padding=3),
        )

    def forward(self, inputs, label):
        output = self.net(inputs.unsqueeze(1)).squeeze(1)
        loss = self._build_loss(output, label)
        return output, loss


class CNN2dDenoiser(nn.Module, _LossMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        channels = max(16, args.feats_base // 2)
        self.net = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(1, 15), padding=(0, 7)),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3)),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=(1, 7), padding=(0, 3)),
        )

    def forward(self, inputs, label):
        features = inputs.unsqueeze(1).unsqueeze(2)
        output = self.net(features).squeeze(1).squeeze(1)
        loss = self._build_loss(output, label)
        return output, loss


class TransformerDenoiser(nn.Module, _LossMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        dim = args.feats_base
        heads = _valid_heads(dim, getattr(args, "trans_heads", 4))
        max_len = int(getattr(args, "frag_len", 1024)) + 8
        self.in_proj = nn.Linear(1, dim)
        self.positional = PositionalEncoding1D(dim, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dropout=float(getattr(args, "residual_dropout", 0.1)),
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, args.trans_layers))
        self.out_proj = nn.Linear(dim, 1)

    def forward(self, inputs, label):
        tokens = self.in_proj(inputs.unsqueeze(-1))
        tokens = self.positional(tokens)
        tokens = self.encoder(tokens)
        output = self.out_proj(tokens).squeeze(-1)
        loss = self._build_loss(output, label)
        return output, loss


class LSTMDenoiser(nn.Module, _LossMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        dim = max(32, int(args.feats_base))
        hidden = max(16, dim // 2)
        dropout = float(getattr(args, "residual_dropout", 0.1))
        self.in_proj = nn.Linear(1, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.rnn = nn.LSTM(
            input_size=dim,
            hidden_size=hidden,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(hidden * 2)
        self.out_proj = nn.Linear(hidden * 2, 1)

    def forward(self, inputs, label):
        sequence = self.in_proj(inputs.unsqueeze(-1))
        sequence = self.in_norm(sequence)
        features, _ = self.rnn(sequence)
        features = self.out_norm(features)
        delta = self.out_proj(features).squeeze(-1)
        output = delta
        loss = self._build_loss(output, label)
        return output, loss


class GRUDenoiser(nn.Module, _LossMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        dim = max(32, int(args.feats_base))
        hidden = max(16, dim // 2)
        dropout = float(getattr(args, "residual_dropout", 0.1))
        self.in_proj = nn.Linear(1, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.rnn = nn.GRU(
            input_size=dim,
            hidden_size=hidden,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(hidden * 2)
        self.out_proj = nn.Linear(hidden * 2, 1)

    def forward(self, inputs, label):
        sequence = self.in_proj(inputs.unsqueeze(-1))
        sequence = self.in_norm(sequence)
        features, _ = self.rnn(sequence)
        features = self.out_norm(features)
        delta = self.out_proj(features).squeeze(-1)
        output = delta
        loss = self._build_loss(output, label)
        return output, loss



class Shallow:
    def __init__(self, args):
        self.args = args

    def ewt(self, signals):
        import ewtpy

        signal_denoised = []
        ewt, mfb, boundaries = ewtpy.EWT1D(signals[0])
        ewt = ewt.T
        signal_denoised.append(np.sum(ewt[1:4], axis=0))

        ewt, mfb, boundaries = ewtpy.EWT1D(signals[1])
        ewt = ewt.T
        signal_denoised.append(np.sum(ewt[1:], axis=0))

        ewt, mfb, boundaries = ewtpy.EWT1D(signals[2])
        ewt = ewt.T
        signal_denoised.append(np.sum(ewt[1:], axis=0))

        ewt, mfb, boundaries = ewtpy.EWT1D(signals[3])
        ewt = ewt.T
        signal_denoised.append(np.sum(ewt[1:], axis=0))

        return signal_denoised

    def emd_(self, signals):
        from PyEMD import EMD

        emd = EMD()
        signal_denoised =[]

        imfs = emd.emd(signals[0])
        signal_denoised.append(np.sum(imfs[1:], axis=0))

        imfs = emd.emd(signals[1])
        signal_denoised.append(np.sum(imfs[:8], axis=0))

        imfs = emd.emd(signals[2])
        signal_denoised.append(np.sum(imfs[:8], axis=0))

        imfs = emd.emd(signals[3])
        signal_denoised.append(np.sum(imfs[:8], axis=0))

        return signal_denoised


    def dwt(self, signals, wavelet = 'db4', level = 1, mode = 'soft'):

        denoised_signals = []
        for signal in signals:
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            uthresh = sigma * np.sqrt(2 * np.log(len(signal)))

            new_coeffs = coeffs.copy()
            new_coeffs[1:] = [pywt.threshold(d, value=uthresh, mode=mode) for d in coeffs[1:]]

            denoised_signal = pywt.waverec(new_coeffs, wavelet)

            n = len(signal)
            if len(denoised_signal) > n:
                denoised_signal = denoised_signal[:n]
            else:
                denoised_signal = np.pad(denoised_signal, (0, n - len(denoised_signal)), "constant")
            denoised_signals.append(denoised_signal)
        return denoised_signals

    def forward(self, singlies, flag = 'dwt'):

        if flag == 'dwt':
            denoised = self.dwt(singlies)
        elif flag == 'ewt':
            denoised = self.ewt(singlies)
        elif flag == 'emd':
            denoised = self.emd_(singlies)

        return denoised

