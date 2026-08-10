import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from common.data_utils import DenoiseDataset
from denoise.models import (
    CNN1dDenoiser,
    CNN2dDenoiser,
    GRUDenoiser,
    LSTMDenoiser,
    MRCT,
    MRCT_NoRes,
    MRCT_NoSkip,
    MRCT_NoTrans,
    Shallow,
    TransformerDenoiser,
)


class DenoisePipeline:
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.model = args.model
        self.save_dir = args.save_dir
        self.dataset = DenoiseDataset(args)
        self.learning_rate = args.learning_rate
        self.epoch = args.epoch
        self.batch_size = args.batch_size
        self.weight_decay = float(getattr(args, "weight_decay", 1e-4))
        self.grad_clip = float(getattr(args, "grad_clip", 1.0))
        self.min_learning_rate = float(getattr(args, "min_learning_rate", 1e-5))
        self.best_snr = -np.inf
        self.latest_metrics = None

    @property
    def model_dir(self):
        return f"{self.save_dir}_{self.model}"

    def _batch_starts(self, total_size):
        if total_size <= self.batch_size:
            return [0]
        return list(range(0, total_size, self.batch_size))

    def _build_model(self):
        model_map = {
            "MRCT": MRCT,
            "MRCT_NoRes": MRCT_NoRes,
            "MRCT_NoTrans": MRCT_NoTrans,
            "MRCT_NoSkip": MRCT_NoSkip,
            "CNN1d": CNN1dDenoiser,
            "CNN2d": CNN2dDenoiser,
            "Transformer": TransformerDenoiser,
            "LSTM": LSTMDenoiser,
            "GRU": GRUDenoiser,
        }
        self.net = model_map[self.model](self.args).to(self.device)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.epoch),
            eta_min=self.min_learning_rate,
        )
        os.makedirs(self.model_dir, exist_ok=True)

    def _compute_metrics(self, prediction, target):
        if isinstance(prediction, torch.Tensor):
            prediction = prediction.detach().cpu().numpy()
            target = target.detach().cpu().numpy()

        metrics = np.zeros((4, 4))
        for index in range(4):
            diff = prediction[index] - target[index]
            signal_power = np.mean(target[index] ** 2) + 1e-8
            noise_power = np.mean(diff ** 2) + 1e-8
            snr_linear = signal_power / noise_power
            metrics[0, index] = noise_power
            metrics[1, index] = np.sqrt(noise_power)
            metrics[2, index] = 10 * np.log10(snr_linear)
            metrics[3, index] = noise_power / signal_power
        return metrics

    def _summarize_metrics(self, metrics):
        return {
            "mse_mean": float(metrics[0].mean()),
            "rmse_mean": float(metrics[1].mean()),
            "snr_mean": float(metrics[2].mean()),
            "nmse_mean": float(metrics[3].mean()),
            "mse_normal": float(metrics[0, 0]),
            "mse_inner": float(metrics[0, 1]),
            "mse_ball": float(metrics[0, 2]),
            "mse_outer": float(metrics[0, 3]),
            "snr_normal": float(metrics[2, 0]),
            "snr_inner": float(metrics[2, 1]),
            "snr_ball": float(metrics[2, 2]),
            "snr_outer": float(metrics[2, 3]),
            "nmse_normal": float(metrics[3, 0]),
            "nmse_inner": float(metrics[3, 1]),
            "nmse_ball": float(metrics[3, 2]),
            "nmse_outer": float(metrics[3, 3]),
        }

    def _to_sequences(self, signal):
        if isinstance(signal, torch.Tensor):
            array = signal.detach().cpu().numpy()
        else:
            array = signal

        if isinstance(array, (list, tuple)):
            return [np.asarray(item).reshape(-1) for item in array]

        np_array = np.asarray(array)
        if np_array.ndim == 1:
            return [np_array.reshape(-1)]
        if np_array.ndim >= 2:
            return [np_array[index].reshape(-1) for index in range(np_array.shape[0])]
        return [np_array.reshape(-1)]

    def _print_metrics(self, metrics):
        mean_values = metrics.mean(1)
        print(
            f"MSE: {mean_values[0]:.4f}, RMSE: {mean_values[1]:.4f}, "
            f"SNR_m:{mean_values[2]:.4f}, NMSE_m:{mean_values[3]:.6f}"
        )
        print(
            f"snr:{metrics[2, 0]:.2f}, {metrics[2, 1]:.2f}, {metrics[2, 2]:.2f}, {metrics[2, 3]:.2f}"
        )

    def _save_result(self, metrics, noisy, labels, denoised):
        os.makedirs(self.model_dir, exist_ok=True)
        np.save(os.path.join(self.model_dir, "metrics.npy"), metrics)
        noisy_seq = self._to_sequences(noisy)
        denoised_seq = self._to_sequences(denoised)
        labels_seq = self._to_sequences(labels)

        sample_count = min(len(noisy_seq), len(denoised_seq), len(labels_seq))
        if sample_count == 0:
            raise ValueError("No signals available for saving.")

        aligned_noisy = []
        aligned_denoised = []
        aligned_labels = []
        sample_lengths = []
        for index in range(sample_count):
            current_len = min(len(noisy_seq[index]), len(denoised_seq[index]), len(labels_seq[index]))
            aligned_noisy.append(noisy_seq[index][:current_len])
            aligned_denoised.append(denoised_seq[index][:current_len])
            aligned_labels.append(labels_seq[index][:current_len])
            sample_lengths.append(current_len)

        common_len = min(sample_lengths)
        aligned_noisy = [item[:common_len] for item in aligned_noisy]
        aligned_denoised = [item[:common_len] for item in aligned_denoised]
        aligned_labels = [item[:common_len] for item in aligned_labels]

        noisy_np = np.stack(aligned_noisy, axis=0)
        denoised_np = np.stack(aligned_denoised, axis=0)
        labels_np = np.stack(aligned_labels, axis=0)
        np.save(os.path.join(self.model_dir, "signals.npy"), np.stack((noisy_np, denoised_np, labels_np), axis=0))

        for index in range(sample_count):
            figure, axes = plt.subplots(3, 1, figsize=(8, 8))
            axes[0].plot(noisy_np[index][:1024])
            axes[1].plot(denoised_np[index][:1024])
            axes[2].plot(labels_np[index][:1024])
            figure.savefig(os.path.join(self.model_dir, f"pic_{index}.jpg"), dpi=500, bbox_inches="tight")
            plt.close(figure)

    def run_shallow(self, return_plot_data=False):
        noisy, labels = self.dataset.get_()
        shallow_model = Shallow(self.args)
        denoised = shallow_model.forward(noisy, flag=self.model)
        metrics = self._compute_metrics(denoised, labels)
        self._print_metrics(metrics)

        if return_plot_data:
            return noisy, denoised, labels

        self._save_result(metrics, noisy, labels, denoised)
        self.latest_metrics = self._summarize_metrics(metrics)
        print(f"shallow_{self.model} finished")
        return self.latest_metrics

    def evaluate_model(self, return_plot_data=False):
        checkpoint_path = os.path.join(self.model_dir, "model_para.pth")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=self.device)
        self.net.load_state_dict(state_dict)

        _, _, test_data, test_labels = self.dataset.get_learning()
        metrics = self.test_model(test_data, test_labels)

        self.net.eval()
        if return_plot_data:
            noisy, labels = self.dataset.get_()
            noisy = torch.tensor(np.stack(noisy, axis=0), dtype=torch.float, device=self.device)
            labels = torch.tensor(np.stack(labels, axis=0), dtype=torch.float, device=self.device)
            self.dataset.scaler.fit(noisy, labels)
            noisy, labels = self.dataset.scaler.transform(noisy, labels)
        else:
            noisy, labels = self.dataset.get_learning(ifeval=True)

        denoised, _ = self.net(noisy, labels)
        denoised, labels = self.dataset.scaler.inverse_transform(denoised, labels)
        noisy, _ = self.dataset.scaler.inverse_transform(noisy, labels)

        if return_plot_data:
            return noisy, denoised, labels

        self._save_result(metrics, noisy, labels, denoised)
        self.latest_metrics = self._summarize_metrics(metrics)
        print("eval finished, save result")
        return self.latest_metrics

    def test_model(self, test_data, test_labels):
        self.net.eval()
        denoised, _ = self.net(test_data, test_labels)
        denoised, test_labels = self.dataset.scaler.inverse_transform(denoised, test_labels)
        metrics = self._compute_metrics(denoised, test_labels)
        self._print_metrics(metrics)
        return metrics

    def train_model(self):
        train_data, train_labels, test_data, test_labels = self.dataset.get_learning()
        for epoch in range(self.epoch):
            train_indices = torch.randperm(len(train_data), device=self.device)
            train_data = train_data[train_indices]
            train_labels = train_labels[train_indices]
            self.net.train()
            for step, start in enumerate(self._batch_starts(len(train_data))):
                batch_data = train_data[start : start + self.batch_size]
                batch_labels = train_labels[start : start + self.batch_size]
                self.optimizer.zero_grad(set_to_none=True)
                _, loss = self.net(batch_data, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                self.optimizer.step()
                if step % 200 == 0:
                    print(f"Epoch: {epoch}, Loss: {loss}")

            metrics = self.test_model(test_data, test_labels)
            snr_mean = metrics[2, :].mean()
            if snr_mean > self.best_snr:
                torch.save(self.net.state_dict(), os.path.join(self.model_dir, "model_para.pth"))
                self.best_snr = snr_mean
            self.scheduler.step()

        print("train finished")

    def run(self):
        if self.model in ["emd", "ewt", "dwt"]:
            return self.run_shallow()

        self._build_model()
        checkpoint_path = os.path.join(self.model_dir, "model_para.pth")
        if getattr(self.args, "train_before_eval", False) or not os.path.exists(checkpoint_path):
            self.train_model()
        return self.evaluate_model()

    def collect_plot_data(self):
        if self.model in ["emd", "ewt", "dwt"]:
            return self.run_shallow(return_plot_data=True)
        self._build_model()
        return self.evaluate_model(return_plot_data=True)

