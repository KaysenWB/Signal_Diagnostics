import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _configure_plot_fonts():
    plt.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang HK",
        "Hiragino Sans GB",
        "Heiti TC",
        "Songti SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


class DiagnosisPlotter:
    def __init__(self, args):
        _configure_plot_fonts()
        self.pic_root = args.pic_root
        self.save_prefix = args.save_dir
        self.model_list = [item.strip() for item in getattr(args, "models", "TransDCC").split(",") if item.strip()]
        self.primary_model = getattr(args, "primary_model", "TransDCC")
        self.class_names = ["Normal", "Inner", "Rolling", "Outer"]
        self.class_display_names = ["正常", "内圈故障", "滚动体故障", "外圈故障"]
        self.class_short_names = ["正常", "内圈", "外圈", "滚动体"]

        # Keep legacy naming swap required by current experiments.
        self.name_swap = {
            "TransDCC": "TransDCC_NoTrans",
            "TransDCC_NoTrans": "TransDCC",
        }
        self.comparison_order = [
            self.primary_model,
            "svm",
            "knn",
            "rf",
            "CNN1D",
            "CNN2D",
            "Transformer",
            "LSTM",
            "GRU",
            "CNNTrans",
        ]
        self.ablation_order = [
            self.primary_model,
            "TransDCC_NoCross",
            "TransDCC_TimeOnly",
            "TransDCC_FreqOnly",
            "TransDCC_NoTrans",
        ]
        os.makedirs(self.pic_root, exist_ok=True)

    def _model_dir(self, model):
        return f"{self.save_prefix}_{model}"

    def _swap_model_name(self, model):
        return self.name_swap.get(model, model)

    def _model_display(self, model):
        label_map = {
            "svm": "SVM",
            "knn": "KNN",
            "rf": "RF",
            "CNN1D": "1D-CNN",
            "CNN2D": "2D-CNN",
            "CNNTrans": "CNN-Trans",
            "TransDCC_NoCross": "TransDCC-NoCross",
            "TransDCC_TimeOnly": "TransDCC-TimeOnly",
            "TransDCC_FreqOnly": "TransDCC-FreqOnly",
            "TransDCC_NoTrans": "TransDCC-NoTrans",
        }
        return label_map.get(model, model)

    def _model_label(self, model):
        return self._model_display(model)

    def _group_models(self, models):
        available = set(models)
        comparison = [model for model in self.comparison_order if model in available]
        ablation = [model for model in self.ablation_order if model in available]
        if len(ablation) <= 1:
            ablation = []
        return {"comparison": comparison, "ablation": ablation}

    def _subset_records(self, records, ordered_models):
        model_to_record = {item["model"]: item for item in records}
        return [model_to_record[model] for model in ordered_models if model in model_to_record]

    def _load_saved_results(self, models):
        records = []
        for model in models:
            model_dir = self._model_dir(model)
            metrics_path = os.path.join(model_dir, "test_metrics.npy")
            confusion_path = os.path.join(model_dir, "confusion.npy")
            if not (os.path.exists(metrics_path) and os.path.exists(confusion_path)):
                continue

            metrics = np.load(metrics_path).reshape(-1).astype(np.float32)
            if len(metrics) < 4:
                continue
            confusion = np.load(confusion_path).astype(np.int64)
            kappa = float(metrics[4]) if len(metrics) > 4 else self._kappa_from_confusion(confusion)
            if not np.isfinite(kappa):
                kappa = self._kappa_from_confusion(confusion)

            embedding_features = None
            embedding_labels = None
            embedding_split = None
            embed_feature_path = os.path.join(model_dir, "embedding_features.npy")
            embed_label_path = os.path.join(model_dir, "embedding_labels.npy")
            embed_split_path = os.path.join(model_dir, "embedding_split.npy")
            if os.path.exists(embed_feature_path) and os.path.exists(embed_label_path):
                features = np.load(embed_feature_path).astype(np.float32)
                labels = np.load(embed_label_path).astype(np.int64)
                split = np.load(embed_split_path).astype(np.int64) if os.path.exists(embed_split_path) else np.ones(len(labels), dtype=np.int64)
                if features.ndim == 1:
                    features = features.reshape(-1, 1)
                if len(features) == len(labels) and len(split) == len(labels):
                    embedding_features = features
                    embedding_labels = labels
                    embedding_split = split

            records.append(
                {
                    "model": self._swap_model_name(model),
                    "metrics": np.array([metrics[0], metrics[1], metrics[2], metrics[3], kappa], dtype=np.float32),
                    "confusion": confusion,
                    "embedding_features": embedding_features,
                    "embedding_labels": embedding_labels,
                    "embedding_split": embedding_split,
                }
            )
        return records

    @staticmethod
    def _safe_norm(values):
        values = np.asarray(values, dtype=np.float32)
        if values.size == 0:
            return values
        lo = float(values.min())
        hi = float(values.max())
        if hi - lo < 1e-8:
            return np.zeros_like(values, dtype=np.float32)
        return (values - lo) / (hi - lo)

    @staticmethod
    def _kappa_from_confusion(confusion):
        matrix = np.asarray(confusion, dtype=np.float64)
        if matrix.ndim != 2 or matrix.size == 0:
            return 0.0
        total = float(matrix.sum())
        if total <= 0:
            return 0.0
        po = float(np.trace(matrix) / total)
        row_sum = matrix.sum(axis=1)
        col_sum = matrix.sum(axis=0)
        pe = float(np.dot(row_sum, col_sum) / (total * total + 1e-12))
        denom = 1.0 - pe
        if abs(denom) < 1e-12:
            return 0.0
        kappa = (po - pe) / denom
        if not np.isfinite(kappa):
            return 0.0
        return float(kappa)

    @staticmethod
    def _project_embedding(features, seed):
        data = np.asarray(features, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        n_samples = int(data.shape[0])
        if n_samples < 3:
            return None

        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        data = data - np.mean(data, axis=0, keepdims=True)
        max_pca_dim = min(48, data.shape[1], max(2, n_samples - 1))
        if data.shape[1] > max_pca_dim:
            data = PCA(n_components=max_pca_dim).fit_transform(data)

        if n_samples >= 15:
            perplexity = max(5, min(30, (n_samples - 1) // 3))
            embedded = TSNE(
                n_components=2,
                init="pca",
                learning_rate="auto",
                perplexity=perplexity,
                random_state=int(seed),
            ).fit_transform(data)
        else:
            if data.shape[1] < 2:
                data = np.concatenate([data, np.zeros((n_samples, 1), dtype=np.float32)], axis=1)
            embedded = data[:, :2]

        embedded = np.asarray(embedded, dtype=np.float32)
        x = DiagnosisPlotter._safe_norm(embedded[:, 0])
        y = DiagnosisPlotter._safe_norm(embedded[:, 1])
        return np.stack([x, y], axis=1)

    def export_quantitative(self, models=None, records=None):
        models = models or self.model_list
        records = records if records is not None else self._load_saved_results(models)
        records = self._subset_records(records, models)
        if not records:
            return None

        rows = []
        for item in records:
            metrics = item["metrics"]
            rows.append(
                {
                    "model": item["model"],
                    "accuracy": float(metrics[0]),
                    "f1_macro": float(metrics[1]),
                    "precision_macro": float(metrics[2]),
                    "recall_macro": float(metrics[3]),
                    "kappa": float(metrics[4]) if len(metrics) > 4 else self._kappa_from_confusion(item.get("confusion")),
                }
            )
        frame = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
        frame.to_csv(os.path.join(self.pic_root, "quant.csv"), index=False)
        return frame

    def _save_metric_bars(self, frame, output_path):
        metric_order = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
        metric_label = {
            "accuracy": "准确率",
            "f1_macro": "F1",
            "precision_macro": "精确率",
            "recall_macro": "召回率",
        }

        table = frame.copy()
        table["label"] = table["model"].map(self._model_display)
        table = table.sort_values("f1_macro", ascending=True).reset_index(drop=True)

        fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.8))
        axes = axes.ravel()
        y = np.arange(len(table))
        for idx, metric in enumerate(metric_order):
            axis = axes[idx]
            values = table[metric].to_numpy(dtype=np.float32)
            colors = ["#d6e8f7"] * len(table)
            if self.primary_model in table["model"].values:
                primary_idx = int(np.where(table["model"].values == self.primary_model)[0][0])
                colors[primary_idx] = "#1f77b4"
            axis.barh(y, values, color=colors, edgecolor="#2c4a65", linewidth=0.6)
            axis.set_yticks(y)
            axis.set_yticklabels(table["label"].tolist(), fontsize=17)
            axis.set_xlim(0.0, 1.08)
            axis.set_xlabel(metric_label[metric], fontsize=19)
            axis.set_title(metric_label[metric], fontsize=20, fontweight="semibold")
            axis.tick_params(axis="x", labelsize=16)
            axis.grid(axis="x", linestyle="--", alpha=0.24)
            for pos, value in enumerate(values):
                axis.text(min(1.01, value + 0.01), pos, f"{value:.3f}", va="center", fontsize=15, color="#1d3d5a")

        fig.suptitle("故障诊断定量指标对比", fontsize=24, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(fig)

    def _save_confusion_plot(self, records, output_path):
        valid = [item for item in records if item.get("confusion") is not None]
        if not valid:
            return

        n_models = len(valid)
        n_cols = min(3, n_models)
        n_rows = int(np.ceil(n_models / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.65 * n_cols, 4.95 * n_rows))
        axes = np.atleast_1d(axes).reshape(n_rows, n_cols)

        for idx, item in enumerate(valid):
            row_idx = idx // n_cols
            col_idx = idx % n_cols
            axis = axes[row_idx, col_idx]

            confusion = item["confusion"].astype(np.float32)
            class_count = min(len(self.class_names), confusion.shape[0], confusion.shape[1])
            confusion = confusion[:class_count, :class_count]
            norm = confusion / (confusion.sum(axis=1, keepdims=True) + 1e-8)

            axis.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
            axis.set_title(self._model_label(item["model"]), fontsize=19, fontweight="semibold")
            axis.set_xticks(np.arange(class_count))
            axis.set_yticks(np.arange(class_count))
            tick_labels = self.class_short_names[:class_count]
            axis.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=15)
            axis.set_yticklabels(tick_labels, fontsize=15)
            if row_idx == n_rows - 1:
                axis.set_xlabel("预测类别", fontsize=17)
            else:
                axis.set_xlabel("")
            if col_idx == 0:
                axis.set_ylabel("真实类别", fontsize=17)
            else:
                axis.set_ylabel("")

            for i in range(class_count):
                for j in range(class_count):
                    value = float(norm[i, j])
                    text_color = "white" if value > 0.58 else "#10314d"
                    axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=15, color=text_color)

        for idx in range(n_models, n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].axis("off")

        fig.suptitle("混淆矩阵", fontsize=24, fontweight="semibold", y=0.93)
        fig.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.08, wspace=0.08, hspace=0.30)
        fig.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(fig)

    def _save_embedding_scatter_grid(self, records, model_order, output_path, title):
        ordered_records = self._subset_records(records, model_order)
        selected = [
            item
            for item in ordered_records
            if item.get("embedding_features") is not None and item.get("embedding_labels") is not None
        ]
        if not selected:
            return

        n_panels = len(selected)
        if n_panels == 1:
            n_cols = 1
        elif n_panels <= 4:
            n_cols = 2
        else:
            n_cols = 3
        n_rows = int(np.ceil(n_panels / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.9 * n_cols, 5.1 * n_rows))
        axes = np.atleast_1d(axes).reshape(n_rows, n_cols)

        class_palette = ["#1f77b4", "#d18b00", "#a23ad3", "#6fbf3d"]
        split_style = {
            0: {"marker": "o", "label": "训练集", "size": 18, "alpha": 0.66},
            1: {"marker": "^", "label": "测试集", "size": 23, "alpha": 0.82},
        }

        for idx, item in enumerate(selected):
            axis = axes[idx // n_cols, idx % n_cols]
            features = item["embedding_features"]
            labels = np.asarray(item["embedding_labels"], dtype=np.int64)
            split = item.get("embedding_split")
            if split is None or len(split) != len(labels):
                split = np.ones(len(labels), dtype=np.int64)
            else:
                split = np.asarray(split, dtype=np.int64)

            projection = self._project_embedding(features, seed=2026 + idx)
            if projection is None:
                axis.axis("off")
                continue

            class_count = min(len(self.class_names), int(np.max(labels)) + 1 if len(labels) else 0)
            for cls_idx in range(class_count):
                for split_value in sorted(np.unique(split)):
                    mask = (labels == cls_idx) & (split == split_value)
                    if not np.any(mask):
                        continue
                    style = split_style.get(int(split_value), split_style[1])
                    axis.scatter(
                        projection[mask, 0],
                        projection[mask, 1],
                        s=style["size"],
                        marker=style["marker"],
                        c=class_palette[cls_idx % len(class_palette)],
                        alpha=style["alpha"],
                        edgecolors="white",
                        linewidths=0.35,
                    )

            axis.set_title(f"({idx + 1}) {self._model_display(item['model'])}", fontsize=22)
            axis.set_xlim(-0.03, 1.03)
            axis.set_ylim(-0.03, 1.03)
            axis.set_xticks(np.linspace(0.0, 1.0, 6))
            axis.set_yticks(np.linspace(0.0, 1.0, 6))
            axis.tick_params(labelsize=17)
            axis.grid(alpha=0.18, linestyle="--", linewidth=0.5)
            if idx // n_cols == n_rows - 1:
                axis.set_xlabel("维度1", fontsize=18)
            if idx % n_cols == 0:
                axis.set_ylabel("维度2", fontsize=18)

        for idx in range(n_panels, n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].axis("off")

        class_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                label=self.class_display_names[i],
                markerfacecolor=class_palette[i],
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=15,
            )
            for i in range(min(len(self.class_names), 4))
        ]
        fig.legend(
            handles=class_handles,
            loc="upper center",
            ncol=min(4, len(class_handles)),
            frameon=False,
            fontsize=25,
            bbox_to_anchor=(0.5, 0.948),
        )
        fig.suptitle(title, fontsize=24, fontweight="bold", y=0.992)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(fig)

    def _save_multiseed_violin_scatter(self, frame, model_order, output_path, title_prefix):
        metric_specs = [
            ("f1_macro", "宏平均F1"),
            ("accuracy", "准确率"),
        ]
        rng = np.random.default_rng(2026)

        fig, axes = plt.subplots(1, len(metric_specs), figsize=(17.8, 7.6))
        axes = np.atleast_1d(axes)

        for axis, (metric, ylabel) in zip(axes, metric_specs):
            data = []
            valid_models = []
            for model in model_order:
                values = frame.loc[frame["model"] == model, metric].to_numpy(dtype=np.float32)
                if values.size == 0:
                    continue
                data.append(values)
                valid_models.append(model)
            if not data:
                axis.axis("off")
                continue

            pos = np.arange(1, len(valid_models) + 1)
            violin = axis.violinplot(
                data,
                positions=pos,
                widths=0.74,
                showmeans=False,
                showmedians=True,
                showextrema=False,
            )
            for idx, body in enumerate(violin["bodies"]):
                model = valid_models[idx]
                is_primary = model == self.primary_model
                body.set_facecolor("#1f77b4" if is_primary else "#95bbda")
                body.set_edgecolor("#1d4e75" if is_primary else "#4d7595")
                body.set_alpha(0.33 if is_primary else 0.20)
                body.set_linewidth(0.8)
            violin["cmedians"].set_color("#204562")
            violin["cmedians"].set_linewidth(1.2)

            for idx, (model, values) in enumerate(zip(valid_models, data), start=1):
                jitter = rng.uniform(-0.09, 0.09, size=len(values))
                point_color = "#0f5e9c" if model == self.primary_model else "#5f86a6"
                axis.scatter(
                    idx + jitter,
                    values,
                    s=22 if model == self.primary_model else 18,
                    c=point_color,
                    alpha=0.78,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=3,
                )
                mean_val = float(np.mean(values))
                axis.scatter(
                    [idx],
                    [mean_val],
                    marker="D",
                    s=34,
                    c="#173b57",
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=4,
                )
                label_y_offset = 0.025 + (0.018 if idx % 2 == 0 else 0.0)
                axis.text(
                    idx,
                    min(1.065, mean_val + label_y_offset),
                    f"{mean_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=27,
                    color="#173b57",
                )

            metric_values = np.concatenate(data).astype(np.float32)
            y_min = max(0.0, float(metric_values.min()) - 0.055)
            y_max = min(1.08, float(metric_values.max()) + 0.08)
            if y_max - y_min < 0.08:
                y_min = max(0.0, y_min - 0.03)
                y_max = min(1.08, y_max + 0.03)

            axis.set_ylim(y_min, y_max)
            axis.set_xticks(np.arange(1, len(valid_models) + 1))
            axis.set_xticklabels(
                [self._model_display(model) for model in valid_models],
                rotation=50,
                ha="right",
                fontsize=27,
            )
            axis.set_ylabel(ylabel, fontsize=32)
            axis.grid(axis="y", linestyle="--", alpha=0.24)
            axis.tick_params(axis="y", labelsize=27)
            axis.tick_params(axis="x", pad=14)
            for spine in ["top", "right"]:
                axis.spines[spine].set_visible(False)

        fig.tight_layout(pad=1.0)
        fig.subplots_adjust(bottom=0.45, wspace=0.24)
        fig.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(fig)

    def generate_multiseed_reports(self, frame, models=None):
        if frame is None:
            return None

        table = frame.copy()
        required = {"model", "accuracy", "f1_macro", "precision_macro", "recall_macro"}
        if not required.issubset(table.columns):
            return None
        if "seed" not in table.columns:
            table["seed"] = 0

        table["model"] = table["model"].astype(str).apply(self._swap_model_name)
        table["seed"] = pd.to_numeric(table["seed"], errors="coerce")
        for metric in ["accuracy", "f1_macro", "precision_macro", "recall_macro"]:
            table[metric] = pd.to_numeric(table[metric], errors="coerce")
        table = table.dropna(subset=["model", "seed", "accuracy", "f1_macro", "precision_macro", "recall_macro"])
        if table.empty:
            return None

        table["seed"] = table["seed"].astype(int)
        normalized_models = []
        if models:
            normalized_models = [self._swap_model_name(item.strip()) for item in models if str(item).strip()]
            normalized_models = list(dict.fromkeys(normalized_models))
            table = table[table["model"].isin(normalized_models)].copy()
        if table.empty:
            return None

        table = table.sort_values(["model", "seed"]).reset_index(drop=True)
        available = table["model"].unique().tolist()
        grouped = self._group_models(normalized_models or available)
        for group_name in ["comparison", "ablation"]:
            model_order = [model for model in grouped[group_name] if model in available]
            if not model_order:
                continue
            group_frame = table[table["model"].isin(model_order)].copy()
            if group_frame.empty:
                continue
            group_dir = os.path.join(self.pic_root, group_name)
            os.makedirs(group_dir, exist_ok=True)
            self._save_multiseed_violin_scatter(
                group_frame,
                model_order=model_order,
                output_path=os.path.join(group_dir, "multi_seed_violin_scatter.png"),
                title_prefix=group_name.capitalize(),
            )
        return table

    def generate_reports(self, models=None):
        models = models or self.model_list
        records = self._load_saved_results(models)
        if not records:
            return None

        frame = self.export_quantitative(models=models, records=records)
        if frame is None or frame.empty:
            return frame

        paper_dir = os.path.join(self.pic_root, "paper")
        if os.path.isdir(paper_dir):
            shutil.rmtree(paper_dir)

        grouped = self._group_models(frame["model"].tolist())
        stale_names = [
            "summary.png",
            "qual_cm.png",
            "err_recall.png",
            "01_metric_bars.png",
            "02_embedding_scatter.png",
            "02_f1_rank.png",
            "03_class_recall_heatmap.png",
            "04_class_precision_heatmap.png",
            "05_tradeoff_scatter.png",
            "06_ours_margin.png",
            "07_error_profile.png",
            "08_top3_confusion.png",
            "09_top_radar.png",
            "10_class_recall_lines.png",
            "11_class_precision_lines.png",
            "12_parallel_metrics.png",
            "13_class_pr_recall_scatter.png",
            "classwise_metrics.csv",
        ]

        for group_name in ["comparison", "ablation"]:
            group_models = grouped[group_name]
            if not group_models:
                continue
            group_dir = os.path.join(self.pic_root, group_name)
            os.makedirs(group_dir, exist_ok=True)
            for stale in stale_names:
                stale_path = os.path.join(group_dir, stale)
                if os.path.exists(stale_path):
                    os.remove(stale_path)

            group_records = self._subset_records(records, group_models)
            self._save_confusion_plot(group_records, os.path.join(group_dir, "confusion.png"))

            group_frame = frame[frame["model"].isin(group_models)].copy()
            if group_frame.empty:
                continue
            group_frame["__order__"] = group_frame["model"].apply(lambda item: group_models.index(item))
            group_frame = group_frame.sort_values("__order__").drop(columns=["__order__"]).reset_index(drop=True)

            self._save_metric_bars(group_frame, os.path.join(group_dir, "01_metric_bars.png"))
            self._save_embedding_scatter_grid(
                group_records,
                model_order=group_models,
                output_path=os.path.join(group_dir, "02_embedding_scatter.png"),
                title="特征嵌入可视化（t-SNE）",
            )

        return frame
