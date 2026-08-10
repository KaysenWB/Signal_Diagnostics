import os
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.svm import SVC

from diagnosis.models import (
    CNN1DClassifier,
    CNN2DClassifier,
    CNNTransClassifier,
    GRUClassifier,
    LSTMClassifier,
    TransDCC,
    TransDCC_FreqOnly,
    TransDCC_NoCross,
    TransDCC_NoTrans,
    TransDCC_TimeOnly,
    TransformerClassifier,
)


MODEL_MAP = {
    "TransDCC": TransDCC,
    "TransDCC_NoCross": TransDCC_NoCross,
    "TransDCC_TimeOnly": TransDCC_TimeOnly,
    "TransDCC_FreqOnly": TransDCC_FreqOnly,
    "TransDCC_NoTrans": TransDCC_NoTrans,
    "CNN1D": CNN1DClassifier,
    "CNN2D": CNN2DClassifier,
    "Transformer": TransformerClassifier,
    "LSTM": LSTMClassifier,
    "GRU": GRUClassifier,
    "CNNTrans": CNNTransClassifier,
}


class DiagnosisPipeline:
    def __init__(self, args):
        self.args = args
        self.model = args.model
        self.save_dir = args.save_dir
        self.device = self._resolve_device(args.device)

        self.frag_len = int(args.frag_len)
        self.batch_size = int(args.batch_size)
        self.epoch = int(args.epoch)
        self.learning_rate = float(getattr(args, "learning_rate", 5e-4))
        self.min_learning_rate = float(getattr(args, "min_learning_rate", 1e-5))
        self.weight_decay = float(getattr(args, "weight_decay", 1e-4))
        self.grad_clip = float(getattr(args, "grad_clip", 1.0))
        self.label_smoothing = float(getattr(args, "label_smoothing", 0.0))

        self.ratio = float(getattr(args, "ratio", 0.7))
        self.val_ratio = max(0.0, min(float(getattr(args, "val_ratio", 0.15)), 0.5))
        self.split_mode = str(getattr(args, "split_mode", "random")).strip().lower()
        self.split_gap = max(0.0, float(getattr(args, "split_gap", 0.0)))
        self.raw_noise_scale = max(0.0, float(getattr(args, "raw_noise_scale", 0.0)))
        self.num_classes = int(getattr(args, "num_classes", 4))
        self.seed = int(getattr(args, "seed", 42))
        self.class_balance = str(getattr(args, "class_balance", "loss")).strip().lower()
        if self.class_balance not in {"none", "loss", "sampler", "both"}:
            raise ValueError("class_balance must be one of: none, loss, sampler, both")
        self.class_weight_power = max(0.0, float(getattr(args, "class_weight_power", 1.0)))
        self.class_weight_clip = max(0.0, float(getattr(args, "class_weight_clip", 4.0)))
        self.use_loss_weights = self.class_balance in {"loss", "both"}
        self.use_balanced_sampler = self.class_balance in {"sampler", "both"}

        if self.split_mode not in {"temporal", "random"}:
            raise ValueError(f"Unsupported split_mode={self.split_mode}. Choose from temporal/random.")

        self.ml_models = {"svm", "knn", "rf"}
        self.latest_metrics = None
        self.latest_log_lines = []
        self.latest_embedding = None
        self.train_x = self.train_y = None
        self.val_x = self.val_y = None
        self.test_x = self.test_y = None
        self.class_counts = None
        self.class_weights = None
        self.train_sample_probs = None

        os.makedirs(self.save_dir, exist_ok=True)
        self.raw_data = self._load_raw_data()

    def _log(self, msg):
        print(msg)
        self.latest_log_lines.append(str(msg))

    @staticmethod
    def _resolve_device(device):
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return device

    def _set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def _load_raw_data(self):
        if not os.path.exists(self.args.raw_root):
            raise FileNotFoundError(f"Raw data file not found: {self.args.raw_root}")
        with open(self.args.raw_root, "rb") as handle:
            raw_data = pickle.load(handle)
        raw_data = [np.asarray(signal, dtype=np.float32).reshape(-1) for signal in raw_data]
        if len(raw_data) < self.num_classes:
            raise ValueError(f"raw data only has {len(raw_data)} classes, required {self.num_classes}")
        raw_data = raw_data[: self.num_classes]
        if self.raw_noise_scale > 0.0:
            rng = np.random.RandomState(self.seed)
            raw_data = [
                signal + self.raw_noise_scale * rng.normal(0.0, 1.0, size=signal.shape).astype(np.float32)
                for signal in raw_data
            ]
        return raw_data

    def _segment_signal(self, signal):
        frag_num = len(signal) // self.frag_len
        if frag_num < 2:
            raise ValueError(f"Signal length {len(signal)} is too short for frag_len={self.frag_len}")
        return signal[: frag_num * self.frag_len].reshape(-1, self.frag_len)

    def _split_train_test(self, fragments):
        total = len(fragments)
        if total < 2:
            raise ValueError("Need at least 2 fragments for train/test split.")

        train_count = int(total * self.ratio)
        train_count = max(1, min(train_count, total - 1))

        if self.split_mode == "random":
            order = np.random.permutation(total)
            return fragments[order[:train_count]], fragments[order[train_count:]]

        max_gap = max(0, total - train_count - 1)
        gap_count = int(round(total * self.split_gap))
        gap_count = max(0, min(gap_count, max_gap))
        train_split = fragments[:train_count]
        test_split = fragments[train_count + gap_count :]
        if len(test_split) == 0:
            train_split = fragments[:-1]
            test_split = fragments[-1:]
        return train_split, test_split

    def _split_train_val(self, train_split):
        total = len(train_split)
        if total <= 1 or self.val_ratio <= 0.0:
            return train_split, None

        val_count = int(round(total * self.val_ratio))
        val_count = max(1, min(val_count, total - 1))

        if self.split_mode == "random":
            order = np.random.permutation(total)
            val_idx = order[:val_count]
            trn_idx = order[val_count:]
            return train_split[trn_idx], train_split[val_idx]

        train_count = total - val_count
        return train_split[:train_count], train_split[train_count:]

    def _prepare_dataset(self):
        train_parts, train_labels = [], []
        val_parts, val_labels = [], []
        test_parts, test_labels = [], []

        for class_idx, signal in enumerate(self.raw_data):
            fragments = self._segment_signal(signal)
            train_split, test_split = self._split_train_test(fragments)
            train_core, val_split = self._split_train_val(train_split)

            train_parts.append(train_core)
            train_labels.append(np.full(len(train_core), class_idx, dtype=np.int64))
            test_parts.append(test_split)
            test_labels.append(np.full(len(test_split), class_idx, dtype=np.int64))

            if val_split is not None and len(val_split) > 0:
                val_parts.append(val_split)
                val_labels.append(np.full(len(val_split), class_idx, dtype=np.int64))

        train_x = np.concatenate(train_parts, axis=0)
        test_x = np.concatenate(test_parts, axis=0)
        train_y = np.concatenate(train_labels, axis=0)
        test_y = np.concatenate(test_labels, axis=0)

        mean, std = float(train_x.mean()), float(train_x.std() + 1e-6)
        self.train_x = (train_x - mean) / std
        self.test_x = (test_x - mean) / std
        self.train_y = train_y
        self.test_y = test_y

        if val_parts:
            val_x = np.concatenate(val_parts, axis=0)
            val_y = np.concatenate(val_labels, axis=0)
            self.val_x = (val_x - mean) / std
            self.val_y = val_y
        else:
            self.val_x, self.val_y = None, None

        train_perm = np.random.permutation(len(self.train_x))
        self.train_x, self.train_y = self.train_x[train_perm], self.train_y[train_perm]

        if self.split_mode == "random":
            if self.val_x is not None:
                val_perm = np.random.permutation(len(self.val_x))
                self.val_x, self.val_y = self.val_x[val_perm], self.val_y[val_perm]
            test_perm = np.random.permutation(len(self.test_x))
            self.test_x, self.test_y = self.test_x[test_perm], self.test_y[test_perm]

        self._build_class_balance_terms()
        self._log(
            f"[DATA] split={self.split_mode} ratio={self.ratio:.2f} gap={self.split_gap:.2f} raw_noise={self.raw_noise_scale:.3f} | "
            f"train={len(self.train_x)} val={0 if self.val_x is None else len(self.val_x)} test={len(self.test_x)}"
        )

    def _build_class_balance_terms(self):
        class_counts = np.bincount(self.train_y, minlength=self.num_classes).astype(np.float32)
        safe_counts = np.maximum(class_counts, 1.0)
        class_weights = safe_counts.sum() / (self.num_classes * safe_counts)
        if self.class_weight_power != 1.0:
            class_weights = np.power(class_weights, self.class_weight_power)
        if self.class_weight_clip > 0.0:
            class_weights = np.minimum(class_weights, self.class_weight_clip)
        class_weights = class_weights / max(float(class_weights.mean()), 1e-8)

        sample_probs = class_weights[self.train_y].astype(np.float64)
        sample_probs = sample_probs / max(float(sample_probs.sum()), 1e-12)

        self.class_counts = class_counts.astype(np.int64)
        self.class_weights = class_weights.astype(np.float32)
        self.train_sample_probs = sample_probs

        counts_text = ",".join(str(int(v)) for v in self.class_counts.tolist())
        self._log(f"[DATA] train_class_count=[{counts_text}]")
        if self.use_loss_weights:
            weight_text = ",".join(f"{weight:.3f}" for weight in self.class_weights.tolist())
            self._log(f"[BALANCE] loss_weight=[{weight_text}]")
        if self.use_balanced_sampler:
            self._log("[BALANCE] sampler=enabled")

    def _iter_batches(self):
        if self.use_balanced_sampler and self.train_sample_probs is not None:
            indices = np.random.choice(
                len(self.train_x),
                size=len(self.train_x),
                replace=True,
                p=self.train_sample_probs,
            )
        else:
            indices = np.random.permutation(len(self.train_x))
        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            batch_x = torch.as_tensor(self.train_x[batch_idx], dtype=torch.float32, device=self.device)
            batch_y = torch.as_tensor(self.train_y[batch_idx], dtype=torch.long, device=self.device)
            yield batch_x, batch_y

    def _evaluate_predictions(self, targets, predictions):
        kappa = float(cohen_kappa_score(targets, predictions))
        if not np.isfinite(kappa):
            kappa = 0.0
        metrics = {
            "accuracy": float(accuracy_score(targets, predictions)),
            "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0)),
            "precision_macro": float(precision_score(targets, predictions, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(targets, predictions, average="macro", zero_division=0)),
            "kappa": kappa,
        }
        confusion = confusion_matrix(targets, predictions, labels=np.arange(self.num_classes)).astype(np.int64)
        return metrics, confusion

    def _predict_deep(self, network, features):
        predictions, _ = self._deep_predictions_and_features(network, features)
        return predictions

    def _deep_predictions_and_features(self, network, features, chunk_size=512):
        network.eval()
        logits_parts, feature_parts = [], []
        with torch.no_grad():
            for start in range(0, len(features), chunk_size):
                batch = torch.as_tensor(features[start : start + chunk_size], dtype=torch.float32, device=self.device)
                logits = network(batch)
                logits_parts.append(logits.detach().cpu())
                if hasattr(network, "extract_features"):
                    deep_feature = network.extract_features(batch)
                else:
                    deep_feature = logits
                deep_feature = deep_feature.reshape(deep_feature.shape[0], -1)
                feature_parts.append(deep_feature.detach().cpu())

        logits = torch.cat(logits_parts, dim=0).numpy()
        features_2d = torch.cat(feature_parts, dim=0).numpy()
        predictions = np.argmax(logits, axis=1).astype(np.int64)
        return predictions, features_2d.astype(np.float32)

    def _evaluate_deep(self, network, features=None, labels=None):
        features = self.test_x if features is None else features
        labels = self.test_y if labels is None else labels
        predictions = self._predict_deep(network, features)
        return self._evaluate_predictions(labels, predictions)

    def _build_model(self):
        if self.model not in MODEL_MAP:
            raise ValueError(f"Unknown diagnosis model: {self.model}")
        return MODEL_MAP[self.model](self.args).to(self.device)

    def _run_deep(self):
        network = self._build_model()
        loss_weight = None
        if self.use_loss_weights and self.class_weights is not None:
            loss_weight = torch.as_tensor(self.class_weights, dtype=torch.float32, device=self.device)
        criterion = nn.CrossEntropyLoss(weight=loss_weight, label_smoothing=self.label_smoothing)
        optimizer = torch.optim.AdamW(network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.epoch), eta_min=self.min_learning_rate
        )

        has_val = self.val_x is not None and self.val_y is not None and len(self.val_x) > 0
        best_score = -np.inf
        best_state = None

        for epoch in range(self.epoch):
            network.train()
            loss_sum, steps = 0.0, 0

            for batch_x, batch_y in self._iter_batches():
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(network(batch_x), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), self.grad_clip)
                optimizer.step()
                loss_sum += float(loss.detach().cpu().item())
                steps += 1

            avg_loss = loss_sum / max(1, steps)
            score = -avg_loss
            log_tail = ""
            if has_val:
                val_metrics, _ = self._evaluate_deep(network, self.val_x, self.val_y)
                score = val_metrics["f1_macro"]
                log_tail = f" | val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['f1_macro']:.4f}"

            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu() for k, v in network.state_dict().items()}

            scheduler.step()
            if epoch % 5 == 0 or epoch == self.epoch - 1:
                self._log(f"Epoch {epoch:03d} | loss={avg_loss:.4f}{log_tail}")

        if best_state is not None:
            network.load_state_dict(best_state)
            torch.save({"net": best_state}, os.path.join(self.save_dir, "model_para.pth"))
        metrics, confusion = self._evaluate_deep(network)
        _, train_feature = self._deep_predictions_and_features(network, self.train_x)
        _, test_feature = self._deep_predictions_and_features(network, self.test_x)
        embedding = self._build_embedding_payload(train_feature, self.train_y, test_feature, self.test_y)
        return metrics, confusion, embedding

    def _run_ml(self):
        self._log(f"[ML] {self.model}")
        train_x = self.train_x.reshape(len(self.train_x), -1)
        test_x = self.test_x.reshape(len(self.test_x), -1)
        if self.model == "svm":
            classifier = SVC(C=5.0, kernel="rbf", gamma="scale", class_weight="balanced")
        elif self.model == "knn":
            k = self._select_knn_k(train_x, self.train_y)
            self._log(f"[ML] knn_k={k}")
            predictions = self._predict_knn(train_x, self.train_y, test_x, neighbors=k)
            metrics, confusion = self._evaluate_predictions(self.test_y, predictions)
            embedding = self._build_embedding_payload(train_x, self.train_y, test_x, self.test_y)
            return metrics, confusion, embedding
        elif self.model == "rf":
            classifier = RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                random_state=self.seed,
                class_weight="balanced_subsample",
            )
        else:
            raise ValueError(f"Unknown diagnosis ML model: {self.model}")
        classifier.fit(train_x, self.train_y)
        predictions = classifier.predict(test_x)
        metrics, confusion = self._evaluate_predictions(self.test_y, predictions)
        embedding = self._build_embedding_payload(train_x, self.train_y, test_x, self.test_y)
        return metrics, confusion, embedding

    def _predict_knn(self, train_x, train_y, test_x, neighbors=5, chunk_size=256):
        # sklearn KNN may block on some environments; use a deterministic numpy fallback.
        if len(train_x) == 0:
            raise ValueError("Empty train set for knn.")
        k = max(1, min(int(neighbors), len(train_x)))
        train_norm = train_x / (np.linalg.norm(train_x, axis=1, keepdims=True) + 1e-8)
        predictions = np.zeros(len(test_x), dtype=np.int64)

        for start in range(0, len(test_x), chunk_size):
            batch = test_x[start : start + chunk_size]
            batch_norm = batch / (np.linalg.norm(batch, axis=1, keepdims=True) + 1e-8)
            similarity = batch_norm @ train_norm.T

            nn_idx = np.argpartition(-similarity, kth=k - 1, axis=1)[:, :k]
            nn_labels = train_y[nn_idx]
            nn_sim = np.take_along_axis(similarity, nn_idx, axis=1)
            weights = np.maximum(nn_sim, 0.0) + 1e-8

            scores = np.zeros((len(batch), self.num_classes), dtype=np.float64)
            for class_idx in range(self.num_classes):
                scores[:, class_idx] = np.sum(weights * (nn_labels == class_idx), axis=1)
            predictions[start : start + len(batch)] = np.argmax(scores, axis=1).astype(np.int64)

        return predictions

    def _select_knn_k(self, train_x, train_y):
        if self.val_x is None or self.val_y is None or len(self.val_x) == 0:
            return 5
        val_x = self.val_x.reshape(len(self.val_x), -1)
        candidates = [1, 3, 5, 7, 9]
        best_k = candidates[0]
        best_f1 = -1.0
        for k in candidates:
            pred = self._predict_knn(train_x, train_y, val_x, neighbors=k)
            score = f1_score(self.val_y, pred, average="macro", zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_k = k
        return int(best_k)

    @staticmethod
    def _build_embedding_payload(train_feature, train_label, test_feature, test_label):
        train_feature = np.asarray(train_feature, dtype=np.float32).reshape(len(train_label), -1)
        test_feature = np.asarray(test_feature, dtype=np.float32).reshape(len(test_label), -1)
        train_label = np.asarray(train_label, dtype=np.int64).reshape(-1)
        test_label = np.asarray(test_label, dtype=np.int64).reshape(-1)
        features = np.concatenate([train_feature, test_feature], axis=0).astype(np.float32)
        labels = np.concatenate([train_label, test_label], axis=0).astype(np.int64)
        split = np.concatenate(
            [
                np.zeros(len(train_feature), dtype=np.int64),
                np.ones(len(test_feature), dtype=np.int64),
            ],
            axis=0,
        )
        return {"features": features, "labels": labels, "split": split}

    def _save_outputs(self, metrics, confusion, embedding_payload=None):
        metric_vector = np.array(
            [metrics["accuracy"], metrics["f1_macro"], metrics["precision_macro"], metrics["recall_macro"], metrics["kappa"]],
            dtype=np.float32,
        )
        np.save(os.path.join(self.save_dir, "test_metrics.npy"), metric_vector)
        np.save(os.path.join(self.save_dir, "confusion.npy"), confusion.astype(np.int64))
        embed_paths = {
            "features": os.path.join(self.save_dir, "embedding_features.npy"),
            "labels": os.path.join(self.save_dir, "embedding_labels.npy"),
            "split": os.path.join(self.save_dir, "embedding_split.npy"),
        }
        if embedding_payload is not None and all(key in embedding_payload for key in ("features", "labels", "split")):
            np.save(embed_paths["features"], np.asarray(embedding_payload["features"], dtype=np.float32))
            np.save(embed_paths["labels"], np.asarray(embedding_payload["labels"], dtype=np.int64))
            np.save(embed_paths["split"], np.asarray(embedding_payload["split"], dtype=np.int64))
            self.latest_embedding = {
                "features": np.asarray(embedding_payload["features"], dtype=np.float32),
                "labels": np.asarray(embedding_payload["labels"], dtype=np.int64),
                "split": np.asarray(embedding_payload["split"], dtype=np.int64),
            }
        else:
            for path in embed_paths.values():
                if os.path.exists(path):
                    os.remove(path)
            self.latest_embedding = None
        self.latest_metrics = {
            "accuracy": float(metric_vector[0]),
            "f1_macro": float(metric_vector[1]),
            "precision_macro": float(metric_vector[2]),
            "recall_macro": float(metric_vector[3]),
            "kappa": float(metric_vector[4]),
        }
        self._log(
            "Acc={accuracy:.4f} | F1={f1_macro:.4f} | "
            "P={precision_macro:.4f} | R={recall_macro:.4f} | Kappa={kappa:.4f}".format(**self.latest_metrics)
        )
        return self.latest_metrics

    def run(self):
        self.latest_log_lines = []
        self._set_seed()
        self._prepare_dataset()
        if self.model in self.ml_models:
            metrics, confusion, embedding_payload = self._run_ml()
        else:
            metrics, confusion, embedding_payload = self._run_deep()
        return self._save_outputs(metrics, confusion, embedding_payload=embedding_payload)

