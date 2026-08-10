import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from common.data_utils import Metrics, RepairDataset
from repair.models import (
    CNN,
    CNNTrans,
    Discriminator,
    GANGenerator,
    GANNoResGenerator,
    GANNoSkipGenerator,
    GANNoTransGenerator,
)
from repair.models_ml import AutoRegressiveRepair, KNNAudioRepair, SVRAudioRepair


class RepairPipeline:
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.model = args.model
        self.save_dir = args.save_dir
        self.pic_root = args.pic_root
        os.makedirs(self.save_dir, exist_ok=True)
        self.lr_g = args.lr_G
        self.lr_d = args.lr_D
        self.epoch = args.epoch
        self.batch_size = args.batch_size
        self.recon_weight = getattr(args, "recon_weight", 50.0)
        self.weight_decay = float(getattr(args, "weight_decay", 1e-4))
        self.grad_clip = float(getattr(args, "grad_clip", 1.0))
        self.dataset = RepairDataset(args)
        self.metrics = Metrics()
        self.best_sisnr = -np.inf
        self.generator = None
        self.discriminator = None
        self.latest_metrics = None
        self.split_seed = int(getattr(args, "seed", 42))
        self.critic_steps = 1

    def _batch_starts(self, total_size):
        if total_size <= self.batch_size:
            return [0]
        return list(range(0, total_size, self.batch_size))

    def _is_ml_model(self):
        return self.model in ["svr", "knn", "rege"]

    def _is_gan_model(self):
        return self.model in ["GAN", "GAN_NoTrans", "GAN_NoRes", "GAN_NoSkip"]

    def _is_generator_only_model(self):
        return self.model in ["CNN", "CNNTrans"]

    def _init_networks(self):
        generator_map = {
            "GAN": GANGenerator,
            "GAN_NoTrans": GANNoTransGenerator,
            "GAN_NoRes": GANNoResGenerator,
            "GAN_NoSkip": GANNoSkipGenerator,
            "CNN": CNN,
            "CNNTrans": CNNTrans,
        }
        self.generator = generator_map[self.model](self.args).to(self.device)
        self.discriminator = Discriminator(self.args).to(self.device)
        self.adv_criterion = nn.BCEWithLogitsLoss()
        self.recon_criterion = nn.MSELoss()
        self.optimizer_g = torch.optim.AdamW(
            self.generator.parameters(),
            lr=self.lr_g,
            betas=(0.5, 0.999),
            weight_decay=self.weight_decay,
        )
        self.optimizer_d = torch.optim.AdamW(
            self.discriminator.parameters(),
            lr=self.lr_d,
            betas=(0.5, 0.999),
            weight_decay=self.weight_decay,
        )

    @property
    def checkpoint_path(self):
        return os.path.join(self.save_dir, "model_para.pth")

    def _summary_metrics(self, data, target):
        all_metrics = {"NMSE": [], "NMAE": [], "SiSNR": [], "SNR_damaged": [], "SNR_recon": []}
        self.generator.eval()
        with torch.no_grad():
            for start in self._batch_starts(len(data)):
                x = data[start : start + self.batch_size]
                y = target[start : start + self.batch_size]
                y_gen = self.generator(x)
                mse = F.mse_loss(y_gen, y)
                mae = F.l1_loss(y_gen, y)
                target_power = torch.mean(y**2) + 1e-8
                target_abs = torch.mean(torch.abs(y)) + 1e-8
                all_metrics["NMSE"].append((mse / target_power).item())
                all_metrics["NMAE"].append((mae / target_abs).item())
                all_metrics["SiSNR"].append(self.metrics.si_snr(y_gen, y).mean().item())
                all_metrics["SNR_damaged"].append(self.metrics.snr(y, y - x).item())
                all_metrics["SNR_recon"].append(self.metrics.snr(y, y - y_gen).item())

        summary = {name: float(np.mean(values)) for name, values in all_metrics.items()}
        print(
            f"NMSE={summary['NMSE']:.4f} | NMAE={summary['NMAE']:.4f} | "
            f"SiSNR={summary['SiSNR']:.3f} dB | "
            f"SNR_dmg={summary['SNR_damaged']:.2f} dB -> SNR_rec={summary['SNR_recon']:.2f} dB"
        )
        return summary

    def _summary_to_vector(self, summary):
        return np.array(
            [
                summary["NMSE"],
                summary["NMAE"],
                summary["SiSNR"],
                summary["SNR_damaged"],
                summary["SNR_recon"],
            ],
            dtype=np.float32,
        )

    def _save_best(self, summary):
        if summary["SiSNR"] <= self.best_sisnr:
            return
        state = {"net": self.generator.state_dict(), "opt": self.optimizer_g.state_dict()}
        torch.save(state, self.checkpoint_path)
        self.best_sisnr = summary["SiSNR"]

    def train_gan(self):
        torch.manual_seed(self.split_seed)
        np.random.seed(self.split_seed)
        train_data, train_labels, test_data, test_labels = self.dataset.get_learning()
        self._init_networks()
        history = np.zeros((self.epoch, 7))
        batch_starts = self._batch_starts(len(train_data))

        for epoch in range(self.epoch):
            self.generator.train()
            self.discriminator.train()
            loss_g_epoch = 0.0
            loss_d_epoch = 0.0
            for step, start in enumerate(batch_starts):
                x = train_data[start : start + self.batch_size]
                y = train_labels[start : start + self.batch_size]

                for _ in range(self.critic_steps):
                    self.optimizer_d.zero_grad()
                    with torch.no_grad():
                        y_fake = self.generator(x)
                    logits_real = self.discriminator(y, x)
                    logits_fake = self.discriminator(y_fake, x)
                    valid = torch.ones_like(logits_real)
                    fake = torch.zeros_like(logits_fake)
                    loss_d = self.adv_criterion(logits_real, valid) + self.adv_criterion(logits_fake, fake)
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.grad_clip)
                    self.optimizer_d.step()

                self.optimizer_g.zero_grad()
                y_gen = self.generator(x)
                logits_fake = self.discriminator(y_gen, x)
                adv_loss = self.adv_criterion(logits_fake, torch.ones_like(logits_fake))
                recon_loss = 0.7 * self.recon_criterion(y_gen, y) + 0.3 * F.l1_loss(y_gen, y)
                loss_g = adv_loss + self.recon_weight * recon_loss
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), self.grad_clip)
                self.optimizer_g.step()

                if step % 200 == 0:
                    print(f"Epoch: {epoch}, loss_G: {loss_g:.4f}, loss_D: {loss_d:.4f}")
                loss_g_epoch += loss_g.item()
                loss_d_epoch += loss_d.item()

            summary = self._summary_metrics(test_data, test_labels)
            history[epoch] = np.array(
                [
                    value for value in summary.values()
                ]
                + [loss_g_epoch / max(1, len(batch_starts)), loss_d_epoch / max(1, len(batch_starts))]
            )
            self._save_best(summary)

        np.save(os.path.join(self.save_dir, "summary.npy"), history)
        self._init_networks()
        self._load_generator()
        self.latest_metrics = self._summary_metrics(test_data, test_labels)
        np.save(os.path.join(self.save_dir, "test_metrics.npy"), self._summary_to_vector(self.latest_metrics))
        print("train finished")

    def train_generator_only(self):
        torch.manual_seed(self.split_seed)
        np.random.seed(self.split_seed)
        train_data, train_labels, test_data, test_labels = self.dataset.get_learning()
        self._init_networks()
        history = np.zeros((self.epoch, 6))
        batch_starts = self._batch_starts(len(train_data))

        for epoch in range(self.epoch):
            self.generator.train()
            loss_epoch = 0.0
            for step, start in enumerate(batch_starts):
                x = train_data[start : start + self.batch_size]
                y = train_labels[start : start + self.batch_size]
                self.optimizer_g.zero_grad()
                y_gen = self.generator(x)
                loss_g = self.recon_criterion(y_gen, y)
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), self.grad_clip)
                self.optimizer_g.step()
                if step % 200 == 0:
                    print(f"Epoch: {epoch}, loss_G: {loss_g:.4f}")
                loss_epoch += loss_g.item()

            summary = self._summary_metrics(test_data, test_labels)
            history[epoch] = np.array([value for value in summary.values()] + [loss_epoch / max(1, len(batch_starts))])
            self._save_best(summary)

        np.save(os.path.join(self.save_dir, "summary.npy"), history)
        self._init_networks()
        self._load_generator()
        self.latest_metrics = self._summary_metrics(test_data, test_labels)
        np.save(os.path.join(self.save_dir, "test_metrics.npy"), self._summary_to_vector(self.latest_metrics))
        print("train finished")

    def _load_generator(self):
        state = torch.load(self.checkpoint_path, map_location=self.device)
        self.generator.load_state_dict(state["net"])
        self.optimizer_g.load_state_dict(state["opt"])

    def evaluate(self):
        self._init_networks()
        self._load_generator()
        self.generator.eval()
        eval_data, eval_labels = self.dataset.get_learning(ifeval=True)
        repaired = self.generator(eval_data)
        repaired, eval_labels = self.dataset.scaler.inverse_transform(repaired, eval_labels)
        eval_data, _ = self.dataset.scaler.inverse_transform(eval_data, eval_labels)
        saved = torch.stack((eval_data, repaired, eval_labels)).detach().cpu().numpy()
        np.save(os.path.join(self.save_dir, "repaired.npy"), saved)

    def run_machine_learning(self):
        torch.manual_seed(self.split_seed)
        np.random.seed(self.split_seed)
        train_data, train_labels, test_data, test_labels = self.dataset.get_learning()
        train_data = train_data.cpu().numpy()
        train_labels = train_labels.cpu().numpy()
        test_data = test_data.cpu().numpy()
        test_labels = test_labels.cpu().numpy()

        if self.model == "rege":
            ml_model = AutoRegressiveRepair(window_size=20, lookback=8)
        elif self.model == "knn":
            ml_model = KNNAudioRepair()
        else:
            ml_model = SVRAudioRepair()

        ml_model.train(train_labels)
        joblib.dump(ml_model, os.path.join(self.save_dir, "model.pkl"))
        repaired = ml_model.repaired(test_data)

        y_gen = torch.tensor(repaired)
        y = torch.tensor(test_labels)
        x = torch.tensor(test_data)
        metrics = np.array(
            [
                (F.mse_loss(y_gen, y) / (torch.mean(y**2) + 1e-8)).item(),
                (F.l1_loss(y_gen, y) / (torch.mean(torch.abs(y)) + 1e-8)).item(),
                self.metrics.si_snr(y_gen, y).mean().item(),
                self.metrics.snr(y, y - x).item(),
                self.metrics.snr(y, y - y_gen).item(),
            ]
        )
        np.save(os.path.join(self.save_dir, "summary.npy"), metrics)
        np.save(os.path.join(self.save_dir, "test_metrics.npy"), metrics)
        self.latest_metrics = {
            "NMSE": float(metrics[0]),
            "NMAE": float(metrics[1]),
            "SiSNR": float(metrics[2]),
            "SNR_damaged": float(metrics[3]),
            "SNR_recon": float(metrics[4]),
        }

        eval_data, eval_labels = self.dataset.get_learning(ifeval=True)
        eval_data = eval_data.cpu().numpy()
        eval_labels = eval_labels.cpu().numpy()
        repaired_eval = ml_model.repaired(eval_data)
        saved = np.stack((eval_data, repaired_eval, eval_labels))
        np.save(os.path.join(self.save_dir, "repaired.npy"), saved)

    def run(self):
        if self._is_ml_model():
            self.run_machine_learning()
            return

        if self._is_gan_model():
            self.train_gan()
            self.evaluate()
            return

        if self._is_generator_only_model():
            self.train_generator_only()
            self.evaluate()
            return

        raise ValueError(f"Unknown repair model: {self.model}")

