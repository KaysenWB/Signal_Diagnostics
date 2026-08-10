import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


class AugmentationPlotter:
    def __init__(self, args):
        _configure_plot_fonts()
        self.pic_root = args.pic_root
        self.save_prefix = args.save_dir
        self.model_list = [item.strip() for item in getattr(args, "models", "TACGAN").split(",") if item.strip()]
        self.primary_model = getattr(args, "primary_model", "TACGAN")
        self.class_names = ["Normal", "Inner", "Rolling", "Outer"]
        self.class_display_names = ["正常", "内圈故障", "滚动体故障", "外圈故障"]
        self.class_short_names = ["正常", "内圈", "外圈", "滚动体"]
        self.plot_len = int(getattr(args, "plot_len", 1024))
        self.colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#17becf", "#e377c2"]
        self.effect_color = "#2a9d8f"
        self.effect_title_fontsize = 19.0
        self.effect_label_fontsize = 16.0
        self.effect_tick_fontsize = 14.0
        self.effect_legend_fontsize = 14.5
        self.effect_suptitle_fontsize = 21.0
        self.summary_title_fontsize = 31.0
        self.summary_x_tick_fontsize = 24.2
        self.summary_y_tick_fontsize = 23.6
        self.summary_value_fontsize = 20.8
        self.radar_label_fontsize = 14.2
        self.radar_tick_fontsize = 10.0
        self.radar_title_fontsize = 17.5
        self.confusion_title_fontsize = 18.0
        self.confusion_tick_fontsize = 14.0
        self.confusion_label_fontsize = 16.0
        self.confusion_value_fontsize = 12.5
        self.comparison_order = [self.primary_model, "ACGAN", "WGAN_GP", "CGAN", "gauss", "vae", "ros", "jitter", "mixup"]
        self.ablation_order = [
            "TACGAN",
            "TACGAN_NoAttn",
            "TACGAN_NoFM",
            "TACGAN_NoCls",
            "TACGAN_NoWReg",
        ]
        os.makedirs(self.pic_root, exist_ok=True)

    def _model_dir(self, model):
        return f"{self.save_prefix}_{model}"

    @staticmethod
    def _canonical_model_name(model):
        alias = {
            "TAWGAN": "TACGAN",
            "TAWGAN_NoAttn": "TACGAN_NoAttn",
            "TAWGAN_NoFM": "TACGAN_NoFM",
            "TAWGAN_NoCls": "TACGAN_NoCls",
            "TAWGAN_NoWReg": "TACGAN_NoWReg",
        }
        return alias.get(model, model)

    def _model_dir_candidates(self, model):
        canonical = self._canonical_model_name(model)
        if canonical == "TACGAN":
            return [self._model_dir("TACGAN"), self._model_dir("TAWGAN")]
        if canonical.startswith("TACGAN_No"):
            legacy = canonical.replace("TACGAN_", "TAWGAN_", 1)
            return [self._model_dir(canonical), self._model_dir(legacy)]
        return [self._model_dir(canonical)]

    def _model_label(self, model):
        alias = {
            "TACGAN_NoAttn": "TACGAN-NoAttn",
            "TACGAN_NoFM": "TACGAN-NoFM",
            "TACGAN_NoCls": "TACGAN-NoCls",
            "TACGAN_NoWReg": "TACGAN-NoWReg",
            "WGAN_GP": "WGAN-GP",
            "gauss": "Gauss",
            "vae": "VAE",
            "ros": "ROS",
            "jitter": "Jitter",
            "mixup": "Mixup",
        }
        base = alias.get(model, model)
        return base

    def _is_primary_label(self, label):
        return label == self._model_label(self.primary_model)

    def _group_models(self, models):
        available = set(models)
        comparison = [model for model in self.comparison_order if model in available]
        ablation = [model for model in self.ablation_order if model in available]
        if len(ablation) <= 1:
            ablation = []
        return {
            "comparison": comparison,
            "ablation": ablation,
        }

    def _load_saved_results(self, models):
        records = []
        for model in models:
            canonical_model = self._canonical_model_name(model)
            resolved_dir = None
            for candidate_dir in self._model_dir_candidates(model):
                metrics_path = os.path.join(candidate_dir, "test_metrics.npy")
                samples_path = os.path.join(candidate_dir, "samples.npy")
                mmd_path = os.path.join(candidate_dir, "mmd_per_class.npy")
                div_gap_path = os.path.join(candidate_dir, "div_gap_per_class.npy")
                balance_gap_path = os.path.join(candidate_dir, "balance_gap_per_class.npy")
                required = [metrics_path, samples_path, mmd_path, div_gap_path, balance_gap_path]
                if all(os.path.exists(path) for path in required):
                    resolved_dir = candidate_dir
                    break
            if resolved_dir is None:
                continue
            history_path = os.path.join(resolved_dir, "gan_history.npy")
            tstr_path = os.path.join(resolved_dir, "tstr_metrics.npy")
            tstr_confusion_path = os.path.join(resolved_dir, "tstr_confusion.npy")
            metrics_path = os.path.join(resolved_dir, "test_metrics.npy")
            samples_path = os.path.join(resolved_dir, "samples.npy")
            mmd_path = os.path.join(resolved_dir, "mmd_per_class.npy")
            div_gap_path = os.path.join(resolved_dir, "div_gap_per_class.npy")
            balance_gap_path = os.path.join(resolved_dir, "balance_gap_per_class.npy")

            metrics_raw = np.load(metrics_path).reshape(-1).astype(np.float32)
            if len(metrics_raw) >= 4:
                metrics = np.array([metrics_raw[0], metrics_raw[2], metrics_raw[3]], dtype=np.float32)
            elif len(metrics_raw) >= 3:
                metrics = metrics_raw[:3]
            else:
                continue

            records.append(
                {
                    "model": canonical_model,
                    "metrics": metrics[:3],
                    "samples": np.load(samples_path).astype(np.float32),
                    "mmd_per_class": np.load(mmd_path).reshape(-1).astype(np.float32),
                    "div_gap_per_class": np.load(div_gap_path).reshape(-1).astype(np.float32),
                    "balance_gap_per_class": np.load(balance_gap_path).reshape(-1).astype(np.float32),
                    "gan_history": np.load(history_path).astype(np.float32) if os.path.exists(history_path) else None,
                    "tstr_metrics": np.load(tstr_path).reshape(-1).astype(np.float32) if os.path.exists(tstr_path) else None,
                    "tstr_confusion": np.load(tstr_confusion_path).astype(np.float32) if os.path.exists(tstr_confusion_path) else None,
                }
            )
        return records

    def _subset_records(self, records, ordered_models):
        model_to_record = {item["model"]: item for item in records}
        return [model_to_record[model] for model in ordered_models if model in model_to_record]

    def _metric_frame_from_records(self, records):
        rows = []
        for item in records:
            metrics = item["metrics"]
            rows.append(
                {
                    "model": item["model"],
                    "mmd_mean": float(metrics[0]),
                    "div_gap_mean": float(metrics[1]),
                    "balance_gap_mean": float(metrics[2]),
                    "tstr_acc": float(item["tstr_metrics"][0]) if item["tstr_metrics"] is not None and len(item["tstr_metrics"]) > 0 else np.nan,
                    "tstr_f1_macro": float(item["tstr_metrics"][1]) if item["tstr_metrics"] is not None and len(item["tstr_metrics"]) > 1 else np.nan,
                    "tstr_precision_macro": float(item["tstr_metrics"][2]) if item["tstr_metrics"] is not None and len(item["tstr_metrics"]) > 2 else np.nan,
                    "tstr_recall_macro": float(item["tstr_metrics"][3]) if item["tstr_metrics"] is not None and len(item["tstr_metrics"]) > 3 else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def export_train_log(self, models=None, records=None):
        models = models or self.model_list
        records = records if records is not None else self._load_saved_results(models)
        records = self._subset_records(records, models)
        if not records:
            return None

        lines = []
        for item in records:
            lines.append(f"[MODEL] {item['model']}")
            history = item["gan_history"]
            if history is not None and len(history) > 0:
                stride = max(1, len(history) // 8)
                picked = list(range(0, len(history), stride))
                if picked[-1] != len(history) - 1:
                    picked.append(len(history) - 1)
                for idx in picked:
                    row = history[int(idx)].tolist()
                    epoch, loss_d, loss_g, loss_reg = row[:4]
                    lines.append(
                        f"Epoch {int(epoch):03d} | D={loss_d:.4f} | G={loss_g:.4f} | Reg={loss_reg:.4f}"
                    )
            metrics = item["metrics"]
            tstr_text = ""
            if item["tstr_metrics"] is not None and len(item["tstr_metrics"]) > 3:
                tstr_text = " | TSTR-Acc={:.4f} | TSTR-F1={:.4f} | TSTR-Precision={:.4f} | TSTR-Recall={:.4f}".format(
                    float(item["tstr_metrics"][0]),
                    float(item["tstr_metrics"][1]),
                    float(item["tstr_metrics"][2]),
                    float(item["tstr_metrics"][3]),
                )
            lines.append(
                "MMD={:.5f} | DivGap={:.5f} | BalanceGap={:.5f}{}".format(
                    float(metrics[0]), float(metrics[1]), float(metrics[2]), tstr_text
                )
            )
            lines.append("")

        path = os.path.join(self.pic_root, "train_log.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines).rstrip() + "\n")
        return path

    def export_quantitative(self, models=None, records=None):
        models = models or self.model_list
        records = records if records is not None else self._load_saved_results(models)
        records = self._subset_records(records, models)
        if not records:
            return None

        frame = self._metric_frame_from_records(records)
        frame = frame.sort_values(["mmd_mean", "div_gap_mean"], ascending=[True, True]).reset_index(drop=True)
        frame.to_csv(os.path.join(self.pic_root, "quant.csv"), index=False)
        return frame

    def _metric_palette(self, labels):
        non_ours_count = max(1, sum(not self._is_primary_label(label) for label in labels))
        blue_scale = plt.cm.Blues(np.linspace(0.42, 0.78, non_ours_count))
        ours_color = "#0b2a6f"
        palette = []
        blue_index = 0
        for label in labels:
            if self._is_primary_label(label):
                palette.append(ours_color)
            else:
                palette.append(blue_scale[blue_index])
                blue_index += 1
        return palette

    def _draw_metric_bar(self, axis, labels, values, title):
        positions = np.arange(len(labels))
        colors = self._metric_palette(labels)
        values = np.asarray(values, dtype=np.float32)
        max_value = float(np.max(values)) if len(values) else 1.0
        min_headroom = 0.0015
        label_offset = max(min_headroom, max_value * 0.018)
        bars = axis.bar(
            positions,
            values,
            width=0.58,
            color=colors,
            edgecolor="#2a3f5f",
            linewidth=1.0,
            alpha=0.9,
            zorder=2,
        )
        for idx, bar in enumerate(bars):
            is_ours = self._is_primary_label(labels[idx])
            bar.set_linewidth(1.8 if is_ours else 1.0)
            bar.set_edgecolor("#0b1f52" if is_ours else "#2a3f5f")
        axis.set_title(title, fontsize=self.summary_title_fontsize, fontweight="semibold", pad=18)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=34, ha="right")
        axis.set_ylim(0.0, max_value + label_offset * 4.0)
        axis.grid(axis="y", linestyle="--", alpha=0.24, linewidth=0.8)
        axis.tick_params(axis="x", labelsize=self.summary_x_tick_fontsize)
        axis.tick_params(axis="y", labelsize=self.summary_y_tick_fontsize)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_alpha(0.4)
        axis.spines["bottom"].set_alpha(0.4)

    def _save_summary_plot(self, frame, output_path):
        labels = [self._model_label(model) for model in frame["model"]]
        figure, axes = plt.subplots(1, 3, figsize=(22.4, 8.95))
        self._draw_metric_bar(axes[0], labels, frame["mmd_mean"].to_numpy(), "MMD")
        self._draw_metric_bar(axes[1], labels, frame["div_gap_mean"].to_numpy(), "多样性差距")
        self._draw_metric_bar(axes[2], labels, frame["balance_gap_mean"].to_numpy(), "均衡性差距")
        figure.subplots_adjust(left=0.06, right=0.995, top=0.75, bottom=0.42, wspace=0.14)
        figure.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(figure)

    @staticmethod
    def _per_class_tstr(confusion):
        confusion = np.asarray(confusion, dtype=np.float32)
        total = float(np.sum(confusion)) + 1e-8
        tp = np.diag(confusion)
        row_sum = np.sum(confusion, axis=1)
        col_sum = np.sum(confusion, axis=0)
        recall = tp / (row_sum + 1e-8)
        precision = tp / (col_sum + 1e-8)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
        tn = total - row_sum - col_sum + tp
        acc = (tp + tn) / total
        return acc.astype(np.float32), f1.astype(np.float32), precision.astype(np.float32), recall.astype(np.float32)

    def _save_radar_plot(self, frame, records, output_path):
        if frame is None or frame.empty or not records:
            return
        model_to_record = {item["model"]: item for item in records}
        ordered_models = [model for model in frame["model"].tolist() if model in model_to_record]
        if not ordered_models:
            return

        class_count = len(self.class_names)
        for model in ordered_models:
            item = model_to_record[model]
            class_count = min(class_count, len(item.get("mmd_per_class", [])))
            confusion = item.get("tstr_confusion")
            if confusion is None:
                return
            class_count = min(class_count, confusion.shape[0])
        if class_count <= 0:
            return

        metric_names = ["mmd", "acc", "f1", "precision", "recall"]
        metric_labels = ["MMD", "准确率", "F1", "精确率", "召回率"]
        angle = np.linspace(0, 2 * np.pi, len(metric_names), endpoint=False)
        angle = np.concatenate([angle, angle[:1]])

        per_model_tstr = {}
        for model in ordered_models:
            confusion = model_to_record[model]["tstr_confusion"]
            per_model_tstr[model] = self._per_class_tstr(confusion)

        radar_count = min(class_count, 4)
        n_rows, n_cols = 2, 2
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(9.4, 9.7),
            subplot_kw={"projection": "polar"},
        )
        axes = np.atleast_1d(axes).reshape(n_rows, n_cols)

        for class_idx in range(radar_count):
            row_idx = class_idx // n_cols
            col_idx = class_idx % n_cols
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#f6fbfa")
            ax.set_theta_offset(np.pi / 2.0)
            ax.set_theta_direction(-1)

            raw = []
            for model in ordered_models:
                item = model_to_record[model]
                acc, f1, prec, rec = per_model_tstr[model]
                raw.append(
                    [
                        float(item["mmd_per_class"][class_idx]),
                        float(acc[class_idx]),
                        float(f1[class_idx]),
                        float(prec[class_idx]),
                        float(rec[class_idx]),
                    ]
                )
            raw = np.asarray(raw, dtype=np.float32)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

            norm = np.zeros_like(raw)
            best_mmd = max(float(np.min(raw[:, 0])), 1e-8)
            norm[:, 0] = best_mmd / np.maximum(raw[:, 0], 1e-8)
            for col in range(1, raw.shape[1]):
                top = max(float(np.max(raw[:, col])), 1e-8)
                norm[:, col] = raw[:, col] / top
            norm = np.clip(norm, 0.0, 1.05)

            for model_idx, model in enumerate(ordered_models):
                is_ours = model == self.primary_model
                values = np.concatenate([norm[model_idx], norm[model_idx, :1]])
                color = self.effect_color if is_ours else self.colors[model_idx % len(self.colors)]
                ax.plot(
                    angle,
                    values,
                    color=color,
                    linewidth=2.4 if is_ours else 1.55,
                    alpha=0.98 if is_ours else 0.82,
                    linestyle="-" if is_ours else "--",
                    marker="o",
                    markersize=4.2 if is_ours else 3.2,
                    label=self._model_label(model),
                )
                ax.fill(angle, values, color=color, alpha=0.11 if is_ours else 0.035)

            ax.set_xticks(angle[:-1])
            ax.set_xticklabels(metric_labels, fontsize=self.radar_label_fontsize)
            ax.set_ylim(0.35, 1.03)
            ax.set_yticks([0.40, 0.55, 0.70, 0.85, 1.00])
            ax.set_yticklabels(["0.40", "0.55", "0.70", "0.85", "1.00"], fontsize=self.radar_tick_fontsize, color="#35586d")
            ax.tick_params(axis="x", pad=8)
            ax.grid(alpha=0.36, linestyle="-", linewidth=0.95, color="#7e9eb0")
            ax.spines["polar"].set_color("#5f8599")
            ax.spines["polar"].set_linewidth(1.5)
            ax.set_title(self.class_display_names[class_idx], fontsize=self.radar_title_fontsize, fontweight="semibold", pad=10)

        for class_idx in range(radar_count, n_rows * n_cols):
            row_idx = class_idx // n_cols
            col_idx = class_idx % n_cols
            axes[row_idx, col_idx].axis("off")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        legend_cols = max(1, int(np.ceil(len(labels) / 2.0)))
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=legend_cols,
            fontsize=12.5,
            frameon=False,
            bbox_to_anchor=(0.5, 0.06),
            columnspacing=1.0,
            handlelength=2.4,
            borderaxespad=0.0,
        )
        fig.suptitle("分故障类别雷达图", fontsize=20.0, fontweight="semibold", y=0.985)
        fig.subplots_adjust(left=0.07, right=0.93, top=0.86, bottom=0.145, wspace=0.12, hspace=0.34)
        fig.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def _normalized_psd(signal):
        centered = signal - np.mean(signal)
        power = np.abs(np.fft.rfft(centered)) ** 2
        return power / (float(power.sum()) + 1e-8)

    def _save_effect_plot(self, records, output_dir):
        if not records:
            return
        model_to_record = {item["model"]: item for item in records}
        model_display = {
            "TACGAN": "TACGAN",
            "vae": "VAE",
            "gauss": "Gauss",
            "ros": "ROS",
        }
        targets = [
            ("TACGAN", "effect.png"),
            ("vae", "effect_vae.png"),
            ("gauss", "effect_gauss.png"),
            ("ros", "effect_ros.png"),
        ]

        for target_model, file_name in targets:
            if target_model not in model_to_record:
                continue
            item = model_to_record[target_model]
            class_count = min(len(self.class_names), item["samples"].shape[1])
            if class_count <= 0:
                continue

            class_ids = [0]
            if class_count > 1:
                class_ids.append(1)
            class_ids = sorted(set(class_ids))

            figure, axes = plt.subplots(len(class_ids), 2, figsize=(11.8, 3.45 * len(class_ids)))
            axes = np.asarray(axes).reshape(len(class_ids), 2)
            target_label = model_display.get(target_model, target_model)

            for row_idx, class_idx in enumerate(class_ids):
                ref = item["samples"][2, class_idx][: self.plot_len]
                gen = item["samples"][1, class_idx][: self.plot_len]
                class_name = self.class_display_names[class_idx] if class_idx < len(self.class_display_names) else self.class_names[class_idx]

                left = axes[row_idx, 0]
                left.plot(ref, color="black", linewidth=1.05, label="参考样本")
                left.plot(gen, color=self.effect_color, linewidth=1.2, label=f"{target_label}生成样本")
                left.set_title(f"{class_name}波形对比", fontsize=self.effect_title_fontsize, fontweight="semibold")
                left.set_xlabel("采样点", fontsize=self.effect_label_fontsize)
                left.set_ylabel("振幅", fontsize=self.effect_label_fontsize)
                left.grid(alpha=0.24, linestyle="--")
                left.legend(loc="upper right", fontsize=self.effect_legend_fontsize, frameon=True, framealpha=0.88)
                left.tick_params(axis="both", labelsize=self.effect_tick_fontsize)

                right = axes[row_idx, 1]
                right.plot(self._normalized_psd(ref), color="black", linewidth=1.05, label="参考样本")
                right.plot(self._normalized_psd(gen), color=self.effect_color, linewidth=1.2, label=f"{target_label}生成样本")
                right.set_title(f"{class_name}功率谱对比", fontsize=self.effect_title_fontsize, fontweight="semibold")
                right.set_xlabel("频率点", fontsize=self.effect_label_fontsize)
                right.set_ylabel("归一化功率", fontsize=self.effect_label_fontsize)
                right.grid(alpha=0.24, linestyle="--")
                right.legend(loc="upper right", fontsize=self.effect_legend_fontsize, frameon=True, framealpha=0.88)
                right.tick_params(axis="both", labelsize=self.effect_tick_fontsize)

            figure.suptitle(
                f"参考样本与{target_label}生成样本效果对比",
                fontsize=self.effect_suptitle_fontsize,
                fontweight="semibold",
                y=1.005,
            )
            figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.98])
            figure.savefig(os.path.join(output_dir, file_name), dpi=320, bbox_inches="tight")
            plt.close(figure)

    def _save_confusion_plot(self, records, output_path):
        valid = [item for item in records if item.get("tstr_confusion") is not None]
        if not valid:
            return

        n_models = len(valid)
        n_cols = 3
        n_rows = int(np.ceil(n_models / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.85 * n_cols, 5.05 * n_rows))
        axes = np.atleast_1d(axes).reshape(n_rows, n_cols)
        cmap = plt.cm.YlGnBu

        for idx, item in enumerate(valid):
            row_idx = idx // n_cols
            col_idx = idx % n_cols
            ax = axes[row_idx, col_idx]
            confusion = item["tstr_confusion"].astype(np.float32)
            row_sum = confusion.sum(axis=1, keepdims=True) + 1e-8
            norm_confusion = confusion / row_sum
            class_count = min(len(self.class_names), norm_confusion.shape[0])
            norm_confusion = norm_confusion[:class_count, :class_count]
            raw_confusion = confusion[:class_count, :class_count]
            image = ax.imshow(norm_confusion, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")
            model_label = self._model_label(item["model"])
            diag_mean = float(np.mean(np.diag(norm_confusion))) if class_count > 0 else 0.0
            ax.set_title(f"{model_label}\n对角均值={diag_mean:.3f}", fontsize=self.confusion_title_fontsize, fontweight="semibold", pad=12)
            ax.set_xticks(np.arange(class_count))
            ax.set_yticks(np.arange(class_count))
            tick_labels = self.class_short_names[:class_count]
            ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=self.confusion_tick_fontsize)
            ax.set_yticklabels(tick_labels, fontsize=self.confusion_tick_fontsize)
            if row_idx == n_rows - 1:
                ax.set_xlabel("预测类别", fontsize=self.confusion_label_fontsize, fontweight="semibold")
            else:
                ax.set_xlabel("")
            if col_idx == 0:
                ax.set_ylabel("真实类别", fontsize=self.confusion_label_fontsize, fontweight="semibold")
            else:
                ax.set_ylabel("")

            ax.set_xticks(np.arange(-0.5, class_count, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, class_count, 1), minor=True)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=0.85, alpha=0.9)
            ax.tick_params(which="minor", bottom=False, left=False)

            for r in range(norm_confusion.shape[0]):
                for c in range(norm_confusion.shape[1]):
                    value = norm_confusion[r, c]
                    count = int(round(float(raw_confusion[r, c])))
                    color = "white" if value > 0.62 else "#0f2c45"
                    ax.text(
                        c,
                        r,
                        f"{value:.2f}\n({count})",
                        ha="center",
                        va="center",
                        fontsize=self.confusion_value_fontsize,
                        color=color,
                        linespacing=0.95,
                        fontweight="semibold" if r == c else "normal",
                    )

        for idx in range(n_models, n_rows * n_cols):
            row_idx = idx // n_cols
            col_idx = idx % n_cols
            axes[row_idx, col_idx].axis("off")

        top = 0.90 if n_rows > 2 else 0.83
        hspace = 0.34 if n_rows > 2 else 0.46
        fig.suptitle("TSTR混淆矩阵", fontsize=24.0, fontweight="semibold", y=0.985)
        fig.subplots_adjust(left=0.055, right=0.995, top=top, bottom=0.085, wspace=0.08, hspace=max(0.24, hspace - 0.08))
        fig.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(fig)

    def generate_reports(self, models=None):
        models = models or self.model_list
        records = self._load_saved_results(models)
        if not records:
            return None

        frame = self.export_quantitative(models=models, records=records)
        if frame is None or frame.empty:
            return frame

        grouped_models = self._group_models(frame["model"].tolist())

        for group_name in ["comparison", "ablation"]:
            group_models = grouped_models[group_name]
            if not group_models:
                continue
            group_dir = os.path.join(self.pic_root, group_name)
            os.makedirs(group_dir, exist_ok=True)
            stale_files = ["effect_tacgan.png", "effecttacgan.png"]
            for stale in stale_files:
                stale_path = os.path.join(group_dir, stale)
                if os.path.exists(stale_path):
                    os.remove(stale_path)
            for file_name in os.listdir(group_dir):
                if file_name.startswith("qual_") or file_name.startswith("effect_tacgan"):
                    os.remove(os.path.join(group_dir, file_name))

            group_frame = frame[frame["model"].isin(group_models)].copy()
            if group_frame.empty:
                continue
            group_frame["rank"] = group_frame["model"].map({model: idx for idx, model in enumerate(group_models)})
            group_frame = group_frame.sort_values("rank").drop(columns=["rank"]).reset_index(drop=True)
            group_records = self._subset_records(records, group_models)

            self._save_summary_plot(group_frame, os.path.join(group_dir, "summary.png"))
            self._save_radar_plot(group_frame, group_records, os.path.join(group_dir, "radar.png"))
            self._save_effect_plot(group_records, group_dir)
            self._save_confusion_plot(group_records, os.path.join(group_dir, "confusion.png"))

        self.export_train_log(models=models, records=records)
        return frame
