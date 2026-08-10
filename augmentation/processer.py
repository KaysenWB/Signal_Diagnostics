import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier

from augmentation.models import TACDiscriminator, TACGenerator


class TinyVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        hidden = max(32, int(hidden_dim))
        latent = max(2, int(latent_dim))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden, latent)
        self.logvar_head = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_dim),
        )

    def encode(self, inputs):
        features = self.encoder(inputs)
        return self.mu_head(features), self.logvar_head(features)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, latent):
        return self.decoder(latent)

    def forward(self, inputs):
        mu, logvar = self.encode(inputs)
        latent = self.reparameterize(mu, logvar)
        recon = self.decode(latent)
        return recon, mu, logvar


class AugmentationPipeline:
    def __init__(self, args):
        self.args = args
        self.model = args.model
        alias_map = {
            "TAWGAN": "TACGAN",
            "TAWGAN_NoAttn": "TACGAN_NoAttn",
            "TAWGAN_NoFM": "TACGAN_NoFM",
            "TAWGAN_NoCls": "TACGAN_NoCls",
            "TAWGAN_NoWReg": "TACGAN_NoWReg",
        }
        self.model = alias_map.get(self.model, self.model)
        self.args.model = self.model
        self.save_dir = args.save_dir
        self.pic_root = getattr(args, "pic_root", os.path.dirname(self.save_dir))
        self.device = self._resolve_device(args.device)

        self.frag_len = int(args.frag_len)
        self.batch_size = int(args.batch_size)
        self.epoch = int(args.epoch)
        self.num_classes = int(getattr(args, "num_classes", 4))
        self.latent_dim = int(getattr(args, "latent_dim", 24))

        self.lr_g = float(getattr(args, "lr_G", 2e-4))
        self.lr_d = float(getattr(args, "lr_D", 1e-4))
        self.weight_decay = float(getattr(args, "weight_decay", 1e-4))
        self.grad_clip = float(getattr(args, "grad_clip", 1.0))
        self.n_critic = max(1, int(getattr(args, "n_critic", 1)))
        self.r1_weight = float(getattr(args, "r1_weight", 0.1))
        self.r1_interval = max(1, int(getattr(args, "r1_interval", 32)))
        self.gp_weight = float(getattr(args, "gp_weight", 10.0))

        self.cls_weight = float(getattr(args, "cls_weight", 1.0))
        self.psd_weight = float(getattr(args, "psd_weight", 0.2))
        self.acf_weight = float(getattr(args, "acf_weight", 0.08))

        self.mixup_alpha = float(getattr(args, "mixup_alpha", 0.4))
        self.jitter_std = float(getattr(args, "jitter_std", 0.05))
        self.tstr_train_cap_per_class = max(32, int(getattr(args, "tstr_train_cap_per_class", 256)))
        self.tstr_test_cap_per_class = max(32, int(getattr(args, "tstr_test_cap_per_class", 512)))
        self.tstr_rf_trees = max(50, int(getattr(args, "tstr_rf_trees", 300)))
        self.ratio = float(getattr(args, "ratio", 0.7))
        self.val_ratio = float(getattr(args, "val_ratio", 0.15))
        self.shots_per_class = max(1, int(getattr(args, "shots_per_class", 1)))
        self.steps_per_epoch = max(1, int(getattr(args, "steps_per_epoch", 18)))
        self.log_interval = max(1, int(getattr(args, "log_interval", 6)))
        self.ckpt_interval = max(1, int(getattr(args, "ckpt_interval", self.log_interval)))
        self.ckpt_warmup_epochs = max(0, int(getattr(args, "ckpt_warmup_epochs", self.ckpt_interval)))

        self.support_jitter_std = float(getattr(args, "support_jitter_std", 0.01))
        self.support_shift_max = max(0, int(getattr(args, "support_shift_max", 8)))
        self.support_scale = float(getattr(args, "support_scale", 0.06))
        self.tacgan_cls_boost = float(getattr(args, "tacgan_cls_boost", 1.8))
        self.tacgan_fm_weight = float(getattr(args, "tacgan_fm_weight", 0.12))
        self.tacgan_center_weight = float(getattr(args, "tacgan_center_weight", 0.02))
        self.tacgan_anchor_weight = float(getattr(args, "tacgan_anchor_weight", 0.03))
        self.tacgan_calibrate_strength = float(getattr(args, "tacgan_calibrate_strength", 0.04))
        self.tacgan_w_weight = float(getattr(args, "tacgan_w_weight", 0.04))
        self.gauss_std_scale = float(getattr(args, "gauss_std_scale", 1.0))
        self.vae_latent_dim = max(2, int(getattr(args, "vae_latent_dim", 8)))
        self.vae_hidden_dim = max(32, int(getattr(args, "vae_hidden_dim", 128)))
        self.vae_epoch = max(1, int(getattr(args, "vae_epoch", 20)))
        self.vae_lr = float(getattr(args, "vae_lr", 1e-3))
        self.vae_kl_weight = float(getattr(args, "vae_kl_weight", 0.05))
        self.vae_batch_size = max(1, int(getattr(args, "vae_batch_size", 16)))
        self.vae_sample_scale = float(getattr(args, "vae_sample_scale", 0.7))

        self.tacgan_family_models = {
            "TACGAN",
            "TACGAN_NoAttn",
            "TACGAN_NoFM",
            "TACGAN_NoCls",
            "TACGAN_NoWReg",
        }
        self.classic_models = {"ros", "jitter", "mixup", "gauss", "vae"}
        self.generative_models = set(self.tacgan_family_models) | {"ACGAN", "CGAN", "WGAN_GP"}
        self.latest_metrics = None
        self.latest_log_lines = []
        self.class_center_tensor = None

        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.pic_root, exist_ok=True)
        self._load_dataset()

    def _log(self, message):
        print(message)
        self.latest_log_lines.append(str(message))

    def _ensure_save_dir(self):
        os.makedirs(self.save_dir, exist_ok=True)

    def _resolve_device(self, device):
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return device

    def _to_tensor(self, array, dtype=torch.float32):
        return torch.tensor(array, dtype=dtype, device=self.device)

    def _sample_noise(self, batch_size):
        return torch.randn(batch_size, self.latent_dim, device=self.device)

    def _load_dataset(self):
        with open(self.args.raw_root, "rb") as handle:
            raw_data = pickle.load(handle)
        raw_data = [np.asarray(signal, dtype=np.float32).reshape(-1) for signal in raw_data]
        if len(raw_data) < self.num_classes:
            raise ValueError(f"raw data only has {len(raw_data)} classes, required {self.num_classes}")

        train_by_class = []
        test_by_class = []
        for class_idx in range(self.num_classes):
            fragments = self._segment_signal(raw_data[class_idx])
            split = int(len(fragments) * self.ratio)
            split = max(1, min(split, len(fragments) - 1))
            train_by_class.append(fragments[:split])
            test_by_class.append(fragments[split:])

        train_all = np.concatenate(train_by_class, axis=0)
        mean = float(train_all.mean())
        std = float(train_all.std() + 1e-6)

        self.train_full_by_class = {}
        self.train_seed_by_class = {}
        self.val_ref_by_class = {}
        self.test_by_class = {}
        class_centers = []
        for class_idx in range(self.num_classes):
            train_norm = (train_by_class[class_idx] - mean) / std
            test_norm = (test_by_class[class_idx] - mean) / std
            if len(train_norm) < 2:
                raise ValueError("Each class needs at least 2 train fragments for train/val split.")
            val_count = int(len(train_norm) * self.val_ratio)
            val_count = max(1, min(val_count, len(train_norm) - 1))
            order = np.random.permutation(len(train_norm))
            val_idx = order[:val_count]
            train_idx = order[val_count:]

            train_core = train_norm[train_idx].astype(np.float32)
            val_core = train_norm[val_idx].astype(np.float32)
            self.train_full_by_class[class_idx] = train_core
            self.val_ref_by_class[class_idx] = val_core
            self.test_by_class[class_idx] = test_norm.astype(np.float32)
            class_centers.append(train_core.mean(axis=0).astype(np.float32))

            keep = min(len(train_core), self.shots_per_class)
            picked = np.random.permutation(len(train_core))[:keep]
            self.train_seed_by_class[class_idx] = train_core[picked].astype(np.float32)

        self.ckpt_count_per_class = min(len(self.val_ref_by_class[idx]) for idx in range(self.num_classes))
        self.eval_count_per_class = min(len(self.test_by_class[idx]) for idx in range(self.num_classes))
        self.eval_ref_by_class = {}
        for class_idx in range(self.num_classes):
            source = self.test_by_class[class_idx]
            picked = np.random.permutation(len(source))[: self.eval_count_per_class]
            self.eval_ref_by_class[class_idx] = source[picked].astype(np.float32)
        self.class_center_array = np.stack(class_centers, axis=0).astype(np.float32)

        seed_counts = ",".join(str(len(self.train_seed_by_class[idx])) for idx in range(self.num_classes))
        self._log(f"[AUG] shots_per_class={self.shots_per_class} | support_counts={seed_counts}")
        if self.shots_per_class <= 1:
            self._log("[AUG][WARN] shots_per_class=1: ROS and classic methods will have very limited diversity by design.")

    def _segment_signal(self, signal):
        frag_num = len(signal) // self.frag_len
        if frag_num < 2:
            raise ValueError(f"Signal length {len(signal)} is too short for frag_len={self.frag_len}")
        fragments = signal[: frag_num * self.frag_len].reshape(-1, self.frag_len)
        return fragments[np.random.permutation(len(fragments))]

    def _iter_training_batches(self):
        class_template = np.tile(np.arange(self.num_classes, dtype=np.int64), int(np.ceil(self.batch_size / self.num_classes)))
        class_template = class_template[: self.batch_size]
        for _ in range(self.steps_per_epoch):
            labels = class_template[np.random.permutation(len(class_template))]
            support_batch = np.zeros((self.batch_size, self.frag_len), dtype=np.float32)
            real_batch = np.zeros((self.batch_size, self.frag_len), dtype=np.float32)
            for idx, class_idx in enumerate(labels):
                support_source = self.train_seed_by_class[int(class_idx)]
                real_source = self.train_full_by_class[int(class_idx)]
                support_batch[idx] = support_source[np.random.randint(len(support_source))]
                real_batch[idx] = real_source[np.random.randint(len(real_source))]
            yield (
                self._to_tensor(support_batch),
                self._to_tensor(real_batch),
                self._to_tensor(labels, dtype=torch.long),
            )

    def _is_tacgan_family(self):
        return self.model in self.tacgan_family_models

    def _use_wasserstein_adv(self):
        return self.model == "WGAN_GP"

    def _use_cls_loss(self):
        return (self._is_tacgan_family() and self.model != "TACGAN_NoCls") or self.model == "ACGAN"

    def _use_psd_loss(self):
        return self._is_tacgan_family()

    def _use_acf_loss(self):
        return self._is_tacgan_family()

    def _use_r1_regularization(self):
        return not self._use_wasserstein_adv()

    def _use_support_perturb(self):
        return True

    def _use_feature_matching(self):
        return self._is_tacgan_family() and self.model != "TACGAN_NoFM" and self.tacgan_fm_weight > 0

    def _use_center_loss(self):
        return self._is_tacgan_family() and self.tacgan_center_weight > 0

    def _use_anchor_loss(self):
        return self._is_tacgan_family() and self.tacgan_anchor_weight > 0

    def _use_tacgan_wasserstein_constraint(self):
        return self._is_tacgan_family() and self.model != "TACGAN_NoWReg" and self.tacgan_w_weight > 0

    def _effective_cls_weight(self):
        if self._is_tacgan_family():
            return self.cls_weight * self.tacgan_cls_boost
        return self.cls_weight

    def _loss_profile(self):
        terms = ["wgan-gp"] if self._use_wasserstein_adv() else ["logistic"]
        if self._use_r1_regularization():
            terms.append("r1")
        if self._use_cls_loss():
            terms.append("cls")
        if self._use_psd_loss():
            terms.append("psd")
        if self._use_acf_loss():
            terms.append("acf")
        if self._use_feature_matching():
            terms.append("fm")
        if self._use_center_loss():
            terms.append("center")
        if self._use_anchor_loss():
            terms.append("anchor")
        if self._use_tacgan_wasserstein_constraint():
            terms.append("wreg")
        return "+".join(terms)

    def _class_center_loss(self, generated, labels):
        if self.class_center_tensor is None or self.class_center_tensor.device != generated.device:
            self.class_center_tensor = self._to_tensor(self.class_center_array)
        centers = self.class_center_tensor.index_select(0, labels)
        return F.l1_loss(generated, centers)

    def _support_perturb(self, batch):
        if not self._use_support_perturb():
            return batch
        augmented = batch
        if self.support_shift_max > 0:
            shifts = torch.randint(
                -self.support_shift_max,
                self.support_shift_max + 1,
                (len(batch),),
                device=batch.device,
            )
            augmented = torch.stack([torch.roll(augmented[idx], int(shifts[idx].item())) for idx in range(len(batch))], dim=0)
        if self.support_scale > 0:
            scales = 1.0 + (torch.rand(len(batch), device=batch.device) * 2.0 - 1.0) * self.support_scale
            augmented = augmented * scales.unsqueeze(1)
        if self.support_jitter_std > 0:
            augmented = augmented + torch.randn_like(augmented) * self.support_jitter_std
        return augmented

    def _support_perturb_numpy(self, batch):
        augmented = np.asarray(batch, dtype=np.float32).copy()
        if self.support_shift_max > 0:
            shifts = np.random.randint(-self.support_shift_max, self.support_shift_max + 1, size=len(augmented))
            for idx, shift in enumerate(shifts):
                augmented[idx] = np.roll(augmented[idx], int(shift))
        if self.support_scale > 0:
            scales = 1.0 + (np.random.rand(len(augmented)) * 2.0 - 1.0) * self.support_scale
            augmented = augmented * scales[:, None]
        if self.support_jitter_std > 0:
            noise = np.random.normal(0.0, self.support_jitter_std, size=augmented.shape).astype(np.float32)
            augmented = augmented + noise
        return augmented.astype(np.float32)

    @staticmethod
    def _flatten_features(samples):
        return samples.reshape(samples.shape[0], -1)

    def _rbf_mmd(self, first, second, sample_cap=256):
        if len(first) == 0 or len(second) == 0:
            return 0.0
        first = first[np.random.permutation(len(first))[: min(sample_cap, len(first))]]
        second = second[np.random.permutation(len(second))[: min(sample_cap, len(second))]]
        first = self._to_tensor(self._flatten_features(first))
        second = self._to_tensor(self._flatten_features(second))
        gamma = 1.0 / float(first.shape[1])
        xx = torch.cdist(first, first, p=2) ** 2
        yy = torch.cdist(second, second, p=2) ** 2
        xy = torch.cdist(first, second, p=2) ** 2
        value = torch.exp(-gamma * xx).mean() + torch.exp(-gamma * yy).mean() - 2.0 * torch.exp(-gamma * xy).mean()
        return float(value.detach().cpu().item())

    @staticmethod
    def _sample_rows(samples, sample_cap):
        if len(samples) <= sample_cap:
            return samples
        picked = np.random.permutation(len(samples))[:sample_cap]
        return samples[picked]

    def _pairwise_distance_mean(self, samples, sample_cap=128):
        samples = self._sample_rows(samples, sample_cap)
        if len(samples) < 2:
            return 0.0
        tensor = self._to_tensor(self._flatten_features(samples))
        distances = torch.cdist(tensor, tensor, p=2)
        mask = ~torch.eye(len(samples), device=distances.device, dtype=torch.bool)
        return float(distances[mask].mean().detach().cpu().item())

    def _diversity_gap(self, reference, generated, sample_cap=128):
        ref_value = self._pairwise_distance_mean(reference, sample_cap=sample_cap)
        gen_value = self._pairwise_distance_mean(generated, sample_cap=sample_cap)
        return float(abs(gen_value - ref_value) / (ref_value + 1e-8))

    def _recall_gap(self, reference, generated, sample_cap=192, tau=1.25):
        reference = self._sample_rows(reference, sample_cap)
        generated = self._sample_rows(generated, sample_cap)
        if len(reference) < 2 or len(generated) == 0:
            return 1.0

        ref_tensor = self._to_tensor(self._flatten_features(reference))
        gen_tensor = self._to_tensor(self._flatten_features(generated))
        d_ref_gen = torch.cdist(ref_tensor, gen_tensor, p=2).min(dim=1).values
        d_ref_ref = torch.cdist(ref_tensor, ref_tensor, p=2)
        d_ref_ref = d_ref_ref + torch.eye(len(reference), device=d_ref_ref.device) * 1e6
        nn_ref = d_ref_ref.min(dim=1).values
        radius = tau * nn_ref
        recall = (d_ref_gen <= radius).float().mean()
        return float(1.0 - recall.detach().cpu().item())

    def _compute_quality_for_reference(self, generated_by_class, reference_by_class, mmd_sample_cap=256):
        mmd = np.zeros(self.num_classes, dtype=np.float32)
        div_gap = np.zeros(self.num_classes, dtype=np.float32)
        balance_gap = np.zeros(self.num_classes, dtype=np.float32)

        for class_idx in range(self.num_classes):
            reference = reference_by_class[class_idx]
            generated = generated_by_class[class_idx]
            count = min(len(reference), len(generated))
            ref = reference[:count]
            gen = generated[:count]
            mmd[class_idx] = self._rbf_mmd(ref, gen, sample_cap=mmd_sample_cap)
            div_gap[class_idx] = self._diversity_gap(ref, gen, sample_cap=min(128, count))
            rec_gap = self._recall_gap(ref, gen, sample_cap=min(192, count))
            balance_gap[class_idx] = 0.5 * (div_gap[class_idx] + rec_gap)

        return {
            "mmd_per_class": mmd,
            "div_gap_per_class": div_gap,
            "balance_gap_per_class": balance_gap,
        }

    def _compute_quality_per_class(self, generated_by_class):
        return self._compute_quality_for_reference(generated_by_class, self.eval_ref_by_class, mmd_sample_cap=256)

    def _checkpoint_mmd(self, generated_by_class, reference_by_class, sample_cap=96):
        values = np.zeros(self.num_classes, dtype=np.float32)
        for class_idx in range(self.num_classes):
            reference = reference_by_class[class_idx]
            generated = generated_by_class[class_idx]
            count = min(len(reference), len(generated))
            ref = reference[:count]
            gen = generated[:count]
            values[class_idx] = self._rbf_mmd(ref, gen, sample_cap=sample_cap)
        return float(np.mean(values))

    def _build_sample_gallery(self, generated_by_class):
        gallery = np.zeros((3, self.num_classes, self.frag_len), dtype=np.float32)
        for class_idx in range(self.num_classes):
            seeds = self.train_seed_by_class[class_idx]
            generated = generated_by_class[class_idx]
            reference = self.eval_ref_by_class[class_idx]
            gallery[0, class_idx] = seeds[np.random.randint(len(seeds))]
            gallery[1, class_idx] = generated[np.random.randint(len(generated))]
            gallery[2, class_idx] = reference[np.random.randint(len(reference))]
        return gallery

    @staticmethod
    def _sample_class_numpy(samples, cap):
        samples = np.asarray(samples, dtype=np.float32)
        if len(samples) <= cap:
            return samples
        picked = np.random.permutation(len(samples))[:cap]
        return samples[picked]

    def _build_tstr_dataset(self, generated_by_class):
        train_parts = []
        train_labels = []
        test_parts = []
        test_labels = []

        for class_idx in range(self.num_classes):
            generated = self._sample_class_numpy(generated_by_class[class_idx], self.tstr_train_cap_per_class)
            if len(generated) == 0:
                continue
            train_parts.append(generated)
            train_labels.append(np.full(len(generated), class_idx, dtype=np.int64))

            real_test = self._sample_class_numpy(self.test_by_class[class_idx], self.tstr_test_cap_per_class)
            if len(real_test) == 0:
                continue
            test_parts.append(real_test)
            test_labels.append(np.full(len(real_test), class_idx, dtype=np.int64))

        if not train_parts or not test_parts:
            return None

        train_x = np.concatenate(train_parts, axis=0).astype(np.float32)
        train_y = np.concatenate(train_labels, axis=0).astype(np.int64)
        test_x = np.concatenate(test_parts, axis=0).astype(np.float32)
        test_y = np.concatenate(test_labels, axis=0).astype(np.int64)

        train_perm = np.random.permutation(len(train_x))
        test_perm = np.random.permutation(len(test_x))
        return (
            train_x[train_perm],
            train_y[train_perm],
            test_x[test_perm],
            test_y[test_perm],
        )

    def _compute_tstr_metrics(self, generated_by_class):
        dataset = self._build_tstr_dataset(generated_by_class)
        if dataset is None:
            return {
                "tstr_acc": 0.0,
                "tstr_f1_macro": 0.0,
                "tstr_precision_macro": 0.0,
                "tstr_recall_macro": 0.0,
                "tstr_confusion": np.zeros((self.num_classes, self.num_classes), dtype=np.float32),
            }

        train_x, train_y, test_x, test_y = dataset
        clf = RandomForestClassifier(
            n_estimators=self.tstr_rf_trees,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(train_x, train_y)
        pred = clf.predict(test_x)
        confusion = confusion_matrix(test_y, pred, labels=np.arange(self.num_classes)).astype(np.float32)
        return {
            "tstr_acc": float(accuracy_score(test_y, pred)),
            "tstr_f1_macro": float(f1_score(test_y, pred, average="macro", zero_division=0)),
            "tstr_precision_macro": float(precision_score(test_y, pred, average="macro", zero_division=0)),
            "tstr_recall_macro": float(recall_score(test_y, pred, average="macro", zero_division=0)),
            "tstr_confusion": confusion,
        }

    def _draw_gaussian_samples(self, source, count):
        source = np.asarray(source, dtype=np.float32)
        if len(source) == 0:
            return np.zeros((count, self.frag_len), dtype=np.float32)
        mean = source.mean(axis=0, keepdims=True)
        std = np.maximum(source.std(axis=0, keepdims=True), 0.02)
        noise = np.random.normal(0.0, 1.0, size=(count, self.frag_len)).astype(np.float32)
        sampled = mean + noise * std * self.gauss_std_scale
        base = source[np.random.randint(len(source), size=count)]
        return (0.75 * sampled + 0.25 * base).astype(np.float32)

    def _draw_vae_samples(self, source, count):
        source = np.asarray(source, dtype=np.float32)
        if len(source) < 2:
            return self._draw_gaussian_samples(source, count)

        model = TinyVAE(
            input_dim=self.frag_len,
            hidden_dim=self.vae_hidden_dim,
            latent_dim=self.vae_latent_dim,
        ).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.vae_lr)
        samples = self._to_tensor(source)

        model.train()
        for _ in range(self.vae_epoch):
            order = torch.randperm(len(samples), device=samples.device)
            for start in range(0, len(samples), self.vae_batch_size):
                batch_idx = order[start : start + self.vae_batch_size]
                batch = samples.index_select(0, batch_idx)
                optimizer.zero_grad(set_to_none=True)
                recon, mu, logvar = model(batch)
                recon_loss = 0.6 * F.mse_loss(recon, batch) + 0.4 * F.l1_loss(recon, batch)
                kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + self.vae_kl_weight * kl_loss
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            mu_all, logvar_all = model.encode(samples)

        outputs = []
        with torch.no_grad():
            remaining = count
            while remaining > 0:
                batch = min(self.batch_size, remaining)
                picked = torch.randint(0, len(samples), (batch,), device=self.device)
                mu = mu_all.index_select(0, picked)
                logvar = logvar_all.index_select(0, picked)
                std = torch.exp(0.5 * logvar) * self.vae_sample_scale
                latent = mu + torch.randn_like(std) * std
                decoded = model.decode(latent).detach().cpu().numpy().astype(np.float32)
                outputs.append(decoded)
                remaining -= batch
        generated = np.concatenate(outputs, axis=0).astype(np.float32)
        base = source[np.random.randint(len(source), size=count)]
        return (0.92 * generated + 0.08 * base).astype(np.float32)

    def _build_classic_augmentation(self):
        generated_by_class = {}
        for class_idx in range(self.num_classes):
            if self.model in {"gauss", "vae"}:
                source = self.train_full_by_class[class_idx]
            else:
                source = self.train_seed_by_class[class_idx]
            count = self.eval_count_per_class

            if self.model == "ros":
                generated = source[np.random.choice(len(source), count, replace=True)]
            elif self.model == "jitter":
                picked = source[np.random.choice(len(source), count, replace=True)]
                noise = np.random.normal(0.0, self.jitter_std, size=(count, self.frag_len)).astype(np.float32)
                generated = picked + noise
            elif self.model == "mixup":
                if len(source) == 1:
                    base = np.repeat(source[:1], count * 2, axis=0)
                    views = self._support_perturb_numpy(base)
                    lam = np.random.beta(self.mixup_alpha, self.mixup_alpha, size=count).astype(np.float32)
                    generated = lam[:, None] * views[:count] + (1.0 - lam)[:, None] * views[count:]
                else:
                    first = source[np.random.randint(len(source), size=count)]
                    second = source[np.random.randint(len(source), size=count)]
                    lam = np.random.beta(self.mixup_alpha, self.mixup_alpha, size=count).astype(np.float32)
                    generated = lam[:, None] * first + (1.0 - lam)[:, None] * second
            elif self.model == "gauss":
                generated = self._draw_gaussian_samples(source, count)
            elif self.model == "vae":
                generated = self._draw_vae_samples(source, count)
            else:
                raise ValueError(f"Unsupported classic augmentation model: {self.model}")

            generated_by_class[class_idx] = generated.astype(np.float32)
        return generated_by_class

    def _build_gan_modules(self):
        generator = TACGenerator(self.args).to(self.device)
        discriminator = TACDiscriminator(self.args).to(self.device)
        return generator, discriminator

    def _sample_class_anchors(self, class_idx, batch_size):
        source = self.train_seed_by_class[class_idx]
        picked = np.random.choice(len(source), batch_size, replace=len(source) < batch_size)
        anchors = self._to_tensor(source[picked])
        return self._support_perturb(anchors)

    def _generate_samples_for_class(self, generator, class_idx, count):
        generator.eval()
        outputs = []
        with torch.no_grad():
            remaining = count
            while remaining > 0:
                batch = min(self.batch_size, remaining)
                labels = torch.full((batch,), class_idx, device=self.device, dtype=torch.long)
                anchors = self._sample_class_anchors(class_idx, batch)
                noise = self._sample_noise(batch)
                generated = generator(noise, labels, anchors).detach().cpu().numpy().astype(np.float32)
                outputs.append(generated)
                remaining -= batch
        return np.concatenate(outputs, axis=0)

    def _build_generative_augmentation(self, generator, count=None):
        count = count or self.eval_count_per_class
        return {
            class_idx: self._generate_samples_for_class(generator, class_idx, count)
            for class_idx in range(self.num_classes)
        }

    def _calibrate_tacgan_samples(self, generated_by_class):
        if (not self._is_tacgan_family()) or self.tacgan_calibrate_strength <= 0:
            return generated_by_class
        calibrated = {}
        blend = float(np.clip(self.tacgan_calibrate_strength, 0.0, 0.20))
        for class_idx in range(self.num_classes):
            generated = np.asarray(generated_by_class[class_idx], dtype=np.float32)
            reference = np.asarray(self.train_full_by_class[class_idx], dtype=np.float32)
            if len(generated) == 0 or len(reference) == 0:
                calibrated[class_idx] = generated
                continue

            gen_center = generated.mean(axis=0, keepdims=True)
            ref_center = reference.mean(axis=0, keepdims=True)
            gen_disp = np.sqrt(np.mean(np.sum((generated - gen_center) ** 2, axis=1))) + 1e-8
            ref_disp = np.sqrt(np.mean(np.sum((reference - ref_center) ** 2, axis=1))) + 1e-8
            scale = float(np.clip(ref_disp / gen_disp, 0.92, 1.12))

            adjusted = gen_center + (generated - gen_center) * scale
            adjusted = (1.0 - blend) * adjusted + blend * ref_center
            calibrated[class_idx] = adjusted.astype(np.float32)
        return calibrated

    @staticmethod
    def _psd_profile_loss(generated, target):
        def _normalized_power(samples):
            centered = samples - samples.mean(dim=1, keepdim=True)
            power = torch.fft.rfft(centered, dim=1).abs().pow(2)
            return power / (power.sum(dim=1, keepdim=True) + 1e-6)

        gen_profile = _normalized_power(generated).mean(dim=0)
        tar_profile = _normalized_power(target).mean(dim=0)
        return F.l1_loss(gen_profile, tar_profile)

    def _acf_profile_loss(self, generated, target, max_lag=64):
        use_lag = min(max_lag, self.frag_len - 1)
        if use_lag <= 0:
            return generated.new_tensor(0.0)

        def _acf_tensor(samples):
            centered = samples - samples.mean(dim=1, keepdim=True)
            centered = centered / (centered.std(dim=1, keepdim=True, unbiased=False) + 1e-6)
            values = []
            for lag in range(1, use_lag + 1):
                values.append((centered[:, :-lag] * centered[:, lag:]).mean(dim=1).mean())
            return torch.stack(values)

        return F.l1_loss(_acf_tensor(generated), _acf_tensor(target))

    def _r1_penalty(self, discriminator, real_signals, labels):
        real_signals = real_signals.requires_grad_(True)
        scores, _ = discriminator(real_signals, labels)
        gradients = torch.autograd.grad(scores.sum(), real_signals, create_graph=True, retain_graph=True)[0]
        return gradients.pow(2).reshape(len(real_signals), -1).sum(dim=1).mean()

    def _gradient_penalty(self, discriminator, real_signals, fake_signals, labels):
        alpha = torch.rand(len(real_signals), 1, device=real_signals.device)
        interpolates = alpha * real_signals + (1.0 - alpha) * fake_signals
        interpolates = interpolates.requires_grad_(True)
        scores, _ = discriminator(interpolates, labels)
        gradients = torch.autograd.grad(scores.sum(), interpolates, create_graph=True, retain_graph=True)[0]
        grad_norm = gradients.reshape(len(interpolates), -1).norm(2, dim=1)
        return ((grad_norm - 1.0) ** 2).mean()

    def _train_generator(self):
        generator, discriminator = self._build_gan_modules()
        optimizer_g = torch.optim.AdamW(
            generator.parameters(),
            lr=self.lr_g,
            betas=(0.5, 0.999),
            weight_decay=self.weight_decay,
        )
        optimizer_d = torch.optim.AdamW(
            discriminator.parameters(),
            lr=self.lr_d,
            betas=(0.5, 0.999),
            weight_decay=self.weight_decay,
        )
        ce_loss = nn.CrossEntropyLoss()
        cls_weight = self._effective_cls_weight()

        history = np.zeros((self.epoch, 4), dtype=np.float32)
        best_mmd = float("inf")
        best_epoch = -1
        best_state = None
        ckpt_sample_cap = 192 if self._is_tacgan_family() else 96

        self._log(
            f"[GAN] {self.model} | loss={self._loss_profile()} | "
            f"n_critic={self.n_critic} | steps_per_epoch={self.steps_per_epoch} | "
            f"ckpt_interval={self.ckpt_interval} | ckpt_metric=mmd"
        )

        for epoch in range(self.epoch):
            generator.train()
            discriminator.train()
            loss_d_epoch = 0.0
            loss_g_epoch = 0.0
            loss_reg_epoch = 0.0
            d_steps = 0
            g_steps = 0

            for step, (support_batch, real_batch, labels) in enumerate(self._iter_training_batches()):
                anchors = self._support_perturb(support_batch)

                with torch.no_grad():
                    fake_batch = generator(self._sample_noise(len(real_batch)), labels, anchors)

                optimizer_d.zero_grad(set_to_none=True)
                real_scores, real_logits, _ = discriminator(real_batch, labels, return_features=True)
                fake_scores, _, _ = discriminator(fake_batch, labels, return_features=True)

                if self._use_wasserstein_adv():
                    adv_d = fake_scores.mean() - real_scores.mean()
                    gp_d = self._gradient_penalty(discriminator, real_batch.detach(), fake_batch.detach(), labels)
                    loss_d = adv_d + self.gp_weight * gp_d
                    if self._use_cls_loss():
                        cls_d = ce_loss(real_logits, labels)
                        loss_d = loss_d + cls_weight * cls_d
                else:
                    adv_d = F.softplus(-real_scores).mean() + F.softplus(fake_scores).mean()
                    if self._use_tacgan_wasserstein_constraint():
                        adv_d = adv_d + self.tacgan_w_weight * (fake_scores.mean() - real_scores.mean())
                    loss_d = adv_d
                    if self._use_cls_loss():
                        cls_d = ce_loss(real_logits, labels)
                        loss_d = loss_d + cls_weight * cls_d
                    if self._use_r1_regularization() and self.r1_weight > 0 and (step % self.r1_interval == 0):
                        loss_d = loss_d + self.r1_weight * self._r1_penalty(discriminator, real_batch.detach(), labels)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), self.grad_clip)
                optimizer_d.step()

                loss_d_epoch += float(loss_d.detach().cpu().item())
                d_steps += 1

                if (step + 1) % self.n_critic != 0:
                    continue

                optimizer_g.zero_grad(set_to_none=True)
                noise = self._sample_noise(len(anchors))
                generated = generator(noise, labels, anchors)
                fake_scores, fake_logits, fake_features = discriminator(generated, labels, return_features=True)

                if self._use_wasserstein_adv():
                    adv_g = -fake_scores.mean()
                else:
                    adv_g = F.softplus(-fake_scores).mean()
                    if self._use_tacgan_wasserstein_constraint():
                        adv_g = adv_g + self.tacgan_w_weight * (-fake_scores.mean())

                reg_g = adv_g.new_tensor(0.0)
                if self._use_cls_loss():
                    cls_g = ce_loss(fake_logits, labels)
                    reg_g = reg_g + cls_weight * cls_g
                if self._use_psd_loss():
                    psd_g = self._psd_profile_loss(generated, real_batch)
                    reg_g = reg_g + self.psd_weight * psd_g
                if self._use_acf_loss():
                    acf_g = self._acf_profile_loss(generated, real_batch)
                    reg_g = reg_g + self.acf_weight * acf_g
                if self._use_feature_matching():
                    with torch.no_grad():
                        _, _, real_features = discriminator(real_batch, labels, return_features=True)
                    fm_g = F.l1_loss(fake_features, real_features)
                    reg_g = reg_g + self.tacgan_fm_weight * fm_g
                if self._use_center_loss():
                    center_g = self._class_center_loss(generated, labels)
                    reg_g = reg_g + self.tacgan_center_weight * center_g
                if self._use_anchor_loss():
                    anchor_g = F.l1_loss(generated, anchors)
                    reg_g = reg_g + self.tacgan_anchor_weight * anchor_g
                loss_g = adv_g + reg_g
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(generator.parameters(), self.grad_clip)
                optimizer_g.step()

                loss_g_epoch += float(loss_g.detach().cpu().item())
                loss_reg_epoch += float(reg_g.detach().cpu().item())
                g_steps += 1

            history[epoch] = np.array(
                [
                    float(epoch),
                    loss_d_epoch / max(1, d_steps),
                    loss_g_epoch / max(1, g_steps),
                    loss_reg_epoch / max(1, g_steps),
                ],
                dtype=np.float32,
            )
            score_text = ""
            if epoch % self.ckpt_interval == 0 or epoch == self.epoch - 1:
                val_generated = self._build_generative_augmentation(generator, count=self.ckpt_count_per_class)
                val_mmd = self._checkpoint_mmd(val_generated, self.val_ref_by_class, sample_cap=ckpt_sample_cap)
                score_text = f" | ValMMD={val_mmd:.5f}"
                can_update = (epoch >= self.ckpt_warmup_epochs) or (epoch == self.epoch - 1)
                if can_update and val_mmd + 1e-8 < best_mmd:
                    best_mmd = val_mmd
                    best_epoch = epoch
                    best_state = {key: value.detach().cpu() for key, value in generator.state_dict().items()}

            if epoch % self.log_interval == 0 or epoch == self.epoch - 1:
                self._log(
                    f"Epoch {epoch:03d} | D={history[epoch,1]:.4f} | G={history[epoch,2]:.4f} | "
                    f"Reg={history[epoch,3]:.4f}{score_text}"
                )
        if best_state is not None:
            generator.load_state_dict(best_state, strict=True)
            self._log(f"[GAN] load best checkpoint epoch={best_epoch:03d} mmd={best_mmd:.5f}")
        return generator, history

    def _save_outputs(self, quality, gallery, gan_history=None, tstr_metrics=None):
        self._ensure_save_dir()
        mmd_per_class = quality["mmd_per_class"].astype(np.float32)
        div_gap_per_class = quality["div_gap_per_class"].astype(np.float32)
        balance_gap_per_class = quality["balance_gap_per_class"].astype(np.float32)
        vector = np.array(
            [
                float(np.mean(mmd_per_class)),
                float(np.mean(div_gap_per_class)),
                float(np.mean(balance_gap_per_class)),
            ],
            dtype=np.float32,
        )

        np.save(os.path.join(self.save_dir, "test_metrics.npy"), vector)
        np.save(os.path.join(self.save_dir, "samples.npy"), gallery.astype(np.float32))
        np.save(os.path.join(self.save_dir, "mmd_per_class.npy"), mmd_per_class)
        np.save(os.path.join(self.save_dir, "div_gap_per_class.npy"), div_gap_per_class)
        np.save(os.path.join(self.save_dir, "balance_gap_per_class.npy"), balance_gap_per_class)
        if gan_history is not None:
            np.save(os.path.join(self.save_dir, "gan_history.npy"), gan_history.astype(np.float32))
        if tstr_metrics is not None:
            tstr_vector = np.array(
                [
                    float(tstr_metrics["tstr_acc"]),
                    float(tstr_metrics["tstr_f1_macro"]),
                    float(tstr_metrics["tstr_precision_macro"]),
                    float(tstr_metrics["tstr_recall_macro"]),
                ],
                dtype=np.float32,
            )
            np.save(os.path.join(self.save_dir, "tstr_metrics.npy"), tstr_vector)
            if "tstr_confusion" in tstr_metrics:
                np.save(
                    os.path.join(self.save_dir, "tstr_confusion.npy"),
                    np.asarray(tstr_metrics["tstr_confusion"], dtype=np.float32),
                )

        self.latest_metrics = {
            "mmd_mean": float(vector[0]),
            "div_gap_mean": float(vector[1]),
            "balance_gap_mean": float(vector[2]),
        }
        if tstr_metrics is not None:
            self.latest_metrics.update(
                {
                    "tstr_acc": float(tstr_metrics["tstr_acc"]),
                    "tstr_f1_macro": float(tstr_metrics["tstr_f1_macro"]),
                    "tstr_precision_macro": float(tstr_metrics["tstr_precision_macro"]),
                    "tstr_recall_macro": float(tstr_metrics["tstr_recall_macro"]),
                }
            )
        self._log(
            "MMD={mmd_mean:.5f} | DivGap={div_gap_mean:.5f} | "
            "BalanceGap={balance_gap_mean:.5f}".format(**self.latest_metrics)
        )
        if tstr_metrics is not None:
            self._log(
                "TSTR-Acc={tstr_acc:.4f} | TSTR-Recall={tstr_recall_macro:.4f} | "
                "TSTR-F1={tstr_f1_macro:.4f} | TSTR-P={tstr_precision_macro:.4f}".format(**self.latest_metrics)
            )
        return self.latest_metrics

    def run_classic(self):
        self._log(f"[AUG] {self.model} | classic")
        generated_by_class = self._build_classic_augmentation()
        quality = self._compute_quality_per_class(generated_by_class)
        gallery = self._build_sample_gallery(generated_by_class)
        tstr_metrics = self._compute_tstr_metrics(generated_by_class)
        return self._save_outputs(quality, gallery, gan_history=None, tstr_metrics=tstr_metrics)

    def run_generative(self):
        generator, gan_history = self._train_generator()
        self._ensure_save_dir()
        torch.save({"net": generator.state_dict()}, os.path.join(self.save_dir, "model_para.pth"))
        generated_by_class = self._build_generative_augmentation(generator)
        generated_by_class = self._calibrate_tacgan_samples(generated_by_class)
        quality = self._compute_quality_per_class(generated_by_class)
        gallery = self._build_sample_gallery(generated_by_class)
        tstr_metrics = self._compute_tstr_metrics(generated_by_class)
        return self._save_outputs(quality, gallery, gan_history=gan_history, tstr_metrics=tstr_metrics)

    def run(self):
        self.latest_log_lines = []
        if self.model in self.classic_models:
            return self.run_classic()
        if self.model in self.generative_models:
            return self.run_generative()
        raise ValueError(f"Unknown augmentation model: {self.model}")

