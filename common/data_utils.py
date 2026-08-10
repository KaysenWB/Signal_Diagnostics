import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F


class Metrics:
    def mse(self, first, second, mask=None):
        if mask is None:
            return F.mse_loss(first, second).item()
        diff = (first - second) ** 2
        denom = torch.sum(mask) + 1e-8
        return torch.sum(diff * mask) / denom

    def mae(self, first, second, mask=None):
        if mask is None:
            return F.l1_loss(first, second).item()
        diff = torch.abs(first - second)
        denom = torch.sum(mask) + 1e-8
        return torch.sum(diff * mask) / denom

    def snr(self, signal, noise):
        signal_power = torch.mean(signal ** 2) + 1e-8
        noise_power = torch.mean(noise ** 2) + 1e-8
        return 10.0 * torch.log10(signal_power / noise_power)

    def si_snr(self, estimate, reference, eps=1e-8):
        reference_zero_mean = reference - torch.mean(reference, dim=-1, keepdim=True)
        estimate_zero_mean = estimate - torch.mean(estimate, dim=-1, keepdim=True)
        projection = (
            torch.sum(estimate_zero_mean * reference_zero_mean, dim=-1, keepdim=True)
            * reference_zero_mean
            / (torch.sum(reference_zero_mean ** 2, dim=-1, keepdim=True) + eps)
        )
        error_noise = estimate_zero_mean - projection
        ratio = (torch.sum(projection ** 2, dim=-1) + eps) / (torch.sum(error_noise ** 2, dim=-1) + eps)
        return 10.0 * torch.log10(ratio)


class Standardizer:
    def fit(self, data, labels):
        self.mean_data = torch.mean(data)
        self.std_data = torch.std(data)
        self.mean_labels = torch.mean(labels)
        self.std_labels = torch.std(labels)

    def transform(self, data, labels):
        data = (data - self.mean_data) / self.std_data
        labels = (labels - self.mean_labels) / self.std_labels
        return data, labels

    def inverse_transform(self, data, labels):
        data = data * self.std_data + self.mean_data
        labels = labels * self.std_labels + self.mean_labels
        return data, labels


class BaseSignalDataset:
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.raw_root = args.raw_root
        self.frag_len = args.frag_len
        self.ratio = args.ratio
        self.scaler = Standardizer()
        self.raw_data, self.input_data = self._initialize()

    def _initialize(self):
        self._prepare_raw_file()
        with open(self.raw_root, "rb") as handle:
            raw_data = pickle.load(handle)
        raw_data = self._preprocess_raw_data(raw_data)
        input_data = self._build_input_data(raw_data)
        return raw_data, input_data

    def _prepare_raw_file(self):
        if not os.path.exists(self.raw_root):
            raise FileNotFoundError(f"Raw data file not found: {self.raw_root}")

    def _preprocess_raw_data(self, raw_data):
        return raw_data

    def _build_input_data(self, raw_data):
        raise NotImplementedError

    def _should_standardize(self):
        return True

    def _eval_index(self, frag_count, border):
        return frag_count - border - 1

    def _split_fragments(self):
        train_data = []
        train_labels = []
        test_data = []
        test_labels = []
        eval_offsets = []

        for input_signal, target_signal in zip(self.input_data, self.raw_data):
            frag_num = len(input_signal) // self.frag_len
            if frag_num < 2:
                continue

            input_fragments = input_signal[: frag_num * self.frag_len].reshape(-1, self.frag_len)
            target_fragments = target_signal[: frag_num * self.frag_len].reshape(-1, self.frag_len)

            border = int(len(input_fragments) * self.ratio)
            border = max(1, min(border, len(input_fragments) - 1))

            eval_offsets.append(self._eval_index(len(input_fragments), border))
            train_data.append(input_fragments[:border])
            test_data.append(input_fragments[border:])
            train_labels.append(target_fragments[:border])
            test_labels.append(target_fragments[border:])

        if not train_data or not test_data:
            raise ValueError("Insufficient fragments generated from raw data.")

        return train_data, train_labels, test_data, test_labels, eval_offsets

    def get_(self):
        return self.input_data, self.raw_data

    def get_learning(self, ifeval=False):
        train_data, train_labels, test_data, test_labels, eval_offsets = self._split_fragments()

        train_data = torch.tensor(np.concatenate(train_data), dtype=torch.float, device=self.device)
        train_labels = torch.tensor(np.concatenate(train_labels), dtype=torch.float, device=self.device)
        test_data = torch.tensor(np.concatenate(test_data), dtype=torch.float, device=self.device)
        test_labels = torch.tensor(np.concatenate(test_labels), dtype=torch.float, device=self.device)

        if self._should_standardize():
            self.scaler.fit(train_data, train_labels)
            train_data, train_labels = self.scaler.transform(train_data, train_labels)
            test_data, test_labels = self.scaler.transform(test_data, test_labels)

        test_eval_data = test_data
        test_eval_labels = test_labels

        train_indices = torch.randperm(len(train_data), device=self.device)
        test_indices = torch.randperm(len(test_data), device=self.device)
        shuffled_train_data = train_data[train_indices]
        shuffled_train_labels = train_labels[train_indices]
        shuffled_test_data = test_data[test_indices]
        shuffled_test_labels = test_labels[test_indices]

        if ifeval:
            eval_indices = [sum(eval_offsets[: index + 1]) for index in range(len(eval_offsets))]
            eval_data = test_eval_data[eval_indices]
            eval_labels = test_eval_labels[eval_indices]
            return eval_data, eval_labels

        return shuffled_train_data, shuffled_train_labels, shuffled_test_data, shuffled_test_labels


def extract_denoise_raw_data(raw_root, mat_root):
    from scipy.io import loadmat

    names = ["0_0", "21_1", "21_2", "21_3"]
    all_data = []
    for index, name in enumerate(names):
        mat_path = os.path.join(mat_root, f"{name}.mat")
        event = loadmat(mat_path)
        keys = list(event.keys())[-4:-1]
        if index == 0:
            keys = keys[1:]
        for key in keys:
            all_data.append(event[key])
    raw_data = [all_data[index][:, 0] for index in [0, 2, 5, 8]]

    parent_dir = os.path.dirname(raw_root)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(raw_root, "wb") as handle:
        pickle.dump(raw_data, handle)


class DenoiseDataset(BaseSignalDataset):
    def __init__(self, args):
        self.snr = args.tar_snr
        super().__init__(args)

    def _prepare_raw_file(self):
        if os.path.exists(self.raw_root):
            return
        mat_root = getattr(self.args, "mat_root", "./data/denoise_mat")
        extract_denoise_raw_data(self.raw_root, mat_root)

    def _preprocess_raw_data(self, raw_data):
        if getattr(self.args, "small_sample", False):
            raw_data = [signal[:30000] for signal in raw_data]
        if getattr(self.args, "show_pics", False):
            raw_data = [signal[:1024] for signal in raw_data]
        return raw_data

    def _build_input_data(self, raw_data):
        noisy_signals = []
        for signal in raw_data:
            signal_power = np.mean(signal ** 2)
            snr_linear = 10 ** (self.snr / 10)
            noise_power = signal_power / snr_linear
            noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
            noisy_signals.append(signal + noise)
        return noisy_signals

    def _eval_index(self, frag_count, border):
        if getattr(self.args, "show_pics", False):
            return border
        return frag_count - border - 1


class RepairDataset(BaseSignalDataset):
    def __init__(self, args):
        self.miss_r = args.miss_r
        super().__init__(args)

    def _build_input_data(self, raw_data):
        miss_signals = []
        for signal in raw_data:
            signal_len = len(signal)
            miss_count = int(signal_len * self.miss_r)
            missing_indices = np.random.choice(signal_len, miss_count, replace=False)
            signal_missing = signal.astype(np.float32).copy()
            signal_missing[missing_indices] = 0.0
            miss_signals.append(signal_missing)
        return miss_signals

    def _should_standardize(self):
        return getattr(self.args, "model", "") not in ["svr", "knn", "rege"]
