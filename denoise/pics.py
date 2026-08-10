import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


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


class DenoisePlotter:
    def __init__(self, args):
        _configure_plot_fonts()
        self.pic_root = args.pic_root
        os.makedirs(self.pic_root, exist_ok=True)
        self.summary_fontsize = 23
        self.legend_fontsize = 31
        self.axis_fontsize = 28
        self.fault_names = ["Normal", "Inner Race", "Rolling Element", "Outer Race"]
        self.fault_file_tags = ["Normal", "Inner_Race", "Rolling_Element", "Outer_Race"]
        self.fault_display_names = ["正常", "内圈故障", "滚动体故障", "外圈故障"]
        self.colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#17becf", "#e377c2"]
        self.plot_len = int(getattr(args, "plot_len", 1024))
        self.waveform_plot_len = max(64, int(self.plot_len * 2 / 3))
        self.wave_legend_fontsize = 20.0
        self.wave_title_fontsize = 21.0
        self.wave_err_title_fontsize = 20.0
        self.wave_tick_fontsize = 17.0
        self.wave_xlabel_fontsize = 20.0
        self.wave_section_title_fontsize = 29.0
        self.primary_model = getattr(args, "primary_model", "MRCT")
        self.shallow_order = [self.primary_model, "emd", "ewt", "dwt"]
        self.ablation_order = [
            self.primary_model,
            "MRCT_NoTrans",
            "MRCT_NoRes",
            "MRCT_NoSkip",
        ]
        self.deep_order = [self.primary_model, "CNN1d", "CNN2d", "Transformer", "LSTM", "GRU"]
        self.deep_focus_order = ["Transformer", "CNN1d", "LSTM"]

    def _model_dir(self, save_prefix, model):
        return f"{save_prefix}_{model}"

    def _model_label(self, model):
        label_map = {
            "emd": "EMD",
            "ewt": "EWT",
            "dwt": "DWT",
            "CNN1d": "1D-CNN",
            "CNN2d": "2D-CNN",
            "MRCT_NoTrans": "MRCT-NoTrans",
            "MRCT_NoRes": "MRCT-NoRes",
            "MRCT_NoSkip": "MRCT-NoSkip",
        }
        if model == self.primary_model:
            return label_map.get(model, model)
        return label_map.get(model, model)

    def _is_primary_label(self, label):
        primary_label = self._model_label(self.primary_model)
        return label == primary_label or "（本文）" in label or "(Ours)" in label

    def _sort_records(self, records, ordered_models):
        rank = {model: index for index, model in enumerate(ordered_models)}
        return sorted(records, key=lambda item: rank.get(item["model"], len(rank)))

    def _load_saved_results(self, save_prefix, models):
        records = []
        for model in models:
            model_dir = self._model_dir(save_prefix, model)
            metrics_path = os.path.join(model_dir, "metrics.npy")
            signals_path = os.path.join(model_dir, "signals.npy")
            if not os.path.exists(metrics_path) or not os.path.exists(signals_path):
                continue
            metrics = np.load(metrics_path)
            signals = np.load(signals_path)
            records.append({"model": model, "metrics": metrics, "signals": signals, "model_dir": model_dir})
        return records

    def _nmse_from_metrics(self, metrics):
        if metrics.shape[0] >= 4:
            return metrics[3]
        snr = metrics[2]
        return 1.0 / np.power(10.0, snr / 10.0)

    def _align_signals(self, *signals):
        min_len = min(len(signal) for signal in signals)
        return [signal[:min_len] for signal in signals]

    def _group_models(self, models):
        available = set(models)
        shallow_models = [model for model in self.shallow_order if model in available]
        ablation_models = [model for model in self.ablation_order if model in available]
        deep_models = [model for model in self.deep_order if model in available]
        return {
            "shallow": shallow_models,
            "ablation": ablation_models,
            "deep": deep_models,
        }

    def _shared_waveform_models(self, grouped_models):
        shallow_models = grouped_models.get("shallow", [])
        deep_models = set(grouped_models.get("deep", []))
        selected = list(shallow_models)
        for model in self.deep_focus_order:
            if model in deep_models and model not in selected:
                selected.append(model)
        return selected

    def _bar_palette(self, labels):
        non_ours_count = max(1, sum(not self._is_primary_label(label) for label in labels))
        blue_scale = plt.cm.Blues(np.linspace(0.35, 0.62, non_ours_count))
        ours_color = "#08306b"
        palette = []
        blue_index = 0
        for label in labels:
            if self._is_primary_label(label):
                palette.append(ours_color)
            else:
                palette.append(blue_scale[blue_index])
                blue_index += 1
        return palette

    def _draw_metric_bars(self, axis, labels, per_fault_values, title, ylabel, higher_better=True):
        font_size = self.summary_fontsize
        palette = self._bar_palette(labels)
        means = np.array([values.mean() for values in per_fault_values], dtype=np.float32)
        stds = np.array([values.std() for values in per_fault_values], dtype=np.float32)
        positions = np.arange(len(labels))
        axis.set_facecolor("#fcfdff")

        bars = axis.bar(
            positions,
            means,
            yerr=np.maximum(stds, 1e-9),
            capsize=3,
            width=0.55,
            color=palette,
            edgecolor="#2a3f5f",
            linewidth=0.9,
            alpha=0.92,
            error_kw={"elinewidth": 0.95, "ecolor": "#2a2a2a", "capthick": 0.95},
            zorder=2,
        )

        for idx, bar in enumerate(bars):
            is_ours = self._is_primary_label(labels[idx])
            bar.set_edgecolor("#0b1f52" if is_ours else "#2a3f5f")
            bar.set_linewidth(1.8 if is_ours else 0.9)
            bar.set_alpha(0.98 if is_ours else 0.88)

        marker_offsets = np.linspace(-0.14, 0.14, 4)
        markers = ["o", "s", "^", "D"]
        for index, points in enumerate(per_fault_values):
            is_ours = self._is_primary_label(labels[index])
            for fault_idx, value in enumerate(points[:4]):
                axis.scatter(
                    positions[index] + marker_offsets[fault_idx],
                    value,
                    s=84 if is_ours else 54,
                    marker=markers[fault_idx],
                    facecolors="#ffffff",
                    edgecolors="#0b1f52" if is_ours else "#2d2d2d",
                    linewidths=0.95 if is_ours else 0.8,
                    alpha=0.95 if is_ours else 0.88,
                    zorder=3,
                )

        for idx, (mean_value, std_value) in enumerate(zip(means, stds)):
            offset = max(stds.max() * 0.12, 1e-3)
            if not higher_better:
                offset = max(offset, means.max() * 0.015)
            if self._is_primary_label(labels[idx]):
                axis.text(
                    positions[idx],
                    mean_value + offset,
                    f"{mean_value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=font_size,
                    color="#0b1f52",
                    fontweight="semibold",
                    zorder=4,
                )

        y_min = float(np.min(means - stds))
        y_max = float(np.max(means + stds))
        padding = max((y_max - y_min) * 0.16, 1e-4)
        axis.set_ylim(y_min - padding * 0.3, y_max + padding)
        if title:
            axis.set_title(title, fontsize=font_size, fontweight="semibold")
        axis.set_ylabel(ylabel, fontsize=self.axis_fontsize)
        axis.set_axisbelow(True)
        axis.grid(axis="y", linestyle="--", alpha=0.22, linewidth=0.75)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=18, ha="right")
        axis.tick_params(axis="x", width=0.8, labelsize=self.axis_fontsize)
        axis.tick_params(axis="y", width=0.8, labelsize=self.axis_fontsize)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_alpha(0.4)
        axis.spines["bottom"].set_alpha(0.4)

    def _summary_arrays(self, frame):
        model_labels = [self._model_label(model) for model in frame["model"]]
        snr_values = []
        mse_values = []
        for _, row in frame.iterrows():
            snr_values.append(np.array([row["snr_normal"], row["snr_inner"], row["snr_ball"], row["snr_outer"]]))
            mse_values.append(np.array([row["mse_normal"], row["mse_inner"], row["mse_ball"], row["mse_outer"]]))
        return model_labels, snr_values, mse_values

    def _save_summary_plot(self, frame, output_path):
        model_labels, snr_values, mse_values = self._summary_arrays(frame)

        figure, axes = plt.subplots(1, 2, figsize=(20.5, 6.4), facecolor="white")
        self._draw_metric_bars(
            axes[0],
            model_labels,
            snr_values,
            title="信噪比（均值±标准差）",
            ylabel="信噪比 SNR (dB)",
            higher_better=True,
        )
        self._draw_metric_bars(
            axes[1],
            model_labels,
            mse_values,
            title="均方误差（均值±标准差）",
            ylabel="均方误差 MSE",
            higher_better=False,
        )
        fault_markers = ["o", "s", "^", "D"]
        fault_handles = [
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="None",
                markersize=22.5,
                markerfacecolor="#ffffff",
                markeredgecolor="#2d2d2d",
                label=name,
            )
            for marker, name in zip(fault_markers, self.fault_display_names)
        ]
        figure.legend(
            handles=fault_handles,
            loc="upper center",
            ncol=4,
            frameon=False,
            fontsize=self.legend_fontsize,
            bbox_to_anchor=(0.5, 1.01),
            handletextpad=0.45,
            columnspacing=1.6,
        )
        figure.subplots_adjust(wspace=0.30, left=0.07, right=0.99, top=0.78, bottom=0.26)
        figure.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(figure)

    def _save_joint_shallow_deep_summary(self, frame, output_paths):
        available_models = set(frame["model"].tolist())
        shallow_models = [model for model in self.shallow_order if model in available_models]
        deep_models = [model for model in self.deep_order if model in available_models]
        if not shallow_models or not deep_models:
            return

        shallow_frame = frame[frame["model"].isin(shallow_models)].copy()
        shallow_frame["rank"] = shallow_frame["model"].map({model: idx for idx, model in enumerate(shallow_models)})
        shallow_frame = shallow_frame.sort_values("rank").drop(columns=["rank"])
        deep_frame = frame[frame["model"].isin(deep_models)].copy()
        deep_frame["rank"] = deep_frame["model"].map({model: idx for idx, model in enumerate(deep_models)})
        deep_frame = deep_frame.sort_values("rank").drop(columns=["rank"])

        shallow_labels, shallow_snr, shallow_mse = self._summary_arrays(shallow_frame)
        deep_labels, deep_snr, deep_mse = self._summary_arrays(deep_frame)

        figure, axes = plt.subplots(2, 2, figsize=(20.5, 10.8), facecolor="white")
        self._draw_metric_bars(
            axes[0, 0],
            shallow_labels,
            shallow_snr,
            title="",
            ylabel="信噪比 SNR (dB)",
            higher_better=True,
        )
        self._draw_metric_bars(
            axes[0, 1],
            shallow_labels,
            shallow_mse,
            title="",
            ylabel="均方误差 MSE",
            higher_better=False,
        )
        self._draw_metric_bars(
            axes[1, 0],
            deep_labels,
            deep_snr,
            title="",
            ylabel="信噪比 SNR (dB)",
            higher_better=True,
        )
        self._draw_metric_bars(
            axes[1, 1],
            deep_labels,
            deep_mse,
            title="",
            ylabel="均方误差 MSE",
            higher_better=False,
        )

        fault_markers = ["o", "s", "^", "D"]
        fault_handles = [
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="None",
                markersize=22.5,
                markerfacecolor="#ffffff",
                markeredgecolor="#2d2d2d",
                label=name,
            )
            for marker, name in zip(fault_markers, self.fault_display_names)
        ]
        figure.legend(
            handles=fault_handles,
            loc="upper center",
            ncol=4,
            frameon=False,
            fontsize=self.legend_fontsize,
            bbox_to_anchor=(0.5, 0.985),
            handletextpad=0.45,
            columnspacing=1.4,
        )
        figure.subplots_adjust(hspace=0.56, wspace=0.31, left=0.07, right=0.995, top=0.89, bottom=0.14)

        for output_path in output_paths:
            figure.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(figure)

    def export_quantitative(self, save_prefix, models):
        records = self._load_saved_results(save_prefix, models)
        rows = []
        for item in records:
            metrics = item["metrics"]
            nmse = self._nmse_from_metrics(metrics)
            rows.append(
                {
                    "model": item["model"],
                    "mse_mean": float(metrics[0].mean()),
                    "rmse_mean": float(metrics[1].mean()),
                    "snr_mean": float(metrics[2].mean()),
                    "nmse_mean": float(nmse.mean()),
                    "mse_normal": float(metrics[0, 0]),
                    "mse_inner": float(metrics[0, 1]),
                    "mse_ball": float(metrics[0, 2]),
                    "mse_outer": float(metrics[0, 3]),
                    "snr_normal": float(metrics[2, 0]),
                    "snr_inner": float(metrics[2, 1]),
                    "snr_ball": float(metrics[2, 2]),
                    "snr_outer": float(metrics[2, 3]),
                    "nmse_normal": float(nmse[0]),
                    "nmse_inner": float(nmse[1]),
                    "nmse_ball": float(nmse[2]),
                    "nmse_outer": float(nmse[3]),
                }
            )

        if not rows:
            return None

        frame = pd.DataFrame(rows).sort_values("snr_mean", ascending=False)
        frame.to_csv(os.path.join(self.pic_root, "quant.csv"), index=False)

        return frame

    def _qualitative_error_from_saved(self, save_prefix, models, output_dir=None, output_dirs=None):
        records = self._load_saved_results(save_prefix, models)
        if not records:
            return
        records = self._sort_records(records, models)
        save_dirs = output_dirs if output_dirs is not None else ([output_dir] if output_dir else [])
        if not save_dirs:
            return
        for directory in save_dirs:
            os.makedirs(directory, exist_ok=True)

        row_count = len(records) + 1
        fault_count = min(records[0]["signals"].shape[1], len(self.fault_names))
        for fault_index in range(fault_count):
            figure = plt.figure(figsize=(17.2, 1.62 * row_count), facecolor="white")
            grid = figure.add_gridspec(
                row_count,
                2,
                width_ratios=[3.9, 2.1],
                wspace=0.18,
                hspace=0.28,
                left=0.055,
                right=0.99,
                top=0.91,
                bottom=0.06,
            )
            axes_qual = [figure.add_subplot(grid[i, 0]) for i in range(row_count)]
            axes_err = [figure.add_subplot(grid[i, 1]) for i in range(row_count)]
            figure.text(0.33, 0.97, "波形重建", ha="center", va="top", fontsize=self.wave_section_title_fontsize, fontweight="semibold")
            figure.text(0.81, 0.97, "误差分析", ha="center", va="top", fontsize=self.wave_section_title_fontsize, fontweight="semibold")

            base = records[0]["signals"]
            noisy = base[0, fault_index][: self.waveform_plot_len]
            clean = base[2, fault_index][: self.waveform_plot_len]
            series = [noisy, clean] + [item["signals"][1, fault_index][: self.waveform_plot_len] for item in records]
            aligned_series = self._align_signals(*series)
            noisy = aligned_series[0]
            clean = aligned_series[1]
            outputs = aligned_series[2:]

            global_min = min(np.min(noisy), np.min(clean), min(np.min(output) for output in outputs))
            global_max = max(np.max(noisy), np.max(clean), max(np.max(output) for output in outputs))
            padding = max((global_max - global_min) * 0.08, 1e-6)

            noisy_error = noisy - clean
            model_errors = [output - clean for output in outputs]
            max_abs = max(np.max(np.abs(noisy_error)), max(np.max(np.abs(error)) for error in model_errors))
            max_abs = max(max_abs * 1.1, 1e-6)
            noisy_snr = 10 * np.log10((np.mean(clean**2) + 1e-8) / (np.mean(noisy_error**2) + 1e-8))

            x_axis = np.arange(len(clean))
            display_name = self.fault_display_names[fault_index]
            axes_qual[0].plot(x_axis, noisy, label="带噪信号", color="gray", alpha=0.75, linewidth=1.1)
            axes_qual[0].plot(x_axis, clean, label="真实信号", color="black", linewidth=1.1)
            axes_qual[0].legend(loc="upper right", fontsize=self.wave_legend_fontsize)
            axes_qual[0].set_title(f"{display_name} | 输入对比", fontsize=self.wave_title_fontsize)
            axes_qual[0].grid(alpha=0.25, linestyle="--")
            axes_qual[0].set_ylim(global_min - padding, global_max + padding)
            axes_qual[0].set_xlim(0, len(clean) - 1)

            axes_err[0].fill_between(x_axis, 0.0, noisy_error, color="gray", alpha=0.22, linewidth=0.0)
            axes_err[0].plot(x_axis, noisy_error, label="输入误差", color="gray", linewidth=1.1)
            axes_err[0].axhline(0.0, linestyle="--", linewidth=0.9, color="black")
            axes_err[0].legend(loc="upper right", fontsize=self.wave_legend_fontsize - 0.1)
            axes_err[0].set_title(f"输入误差 | SNR={noisy_snr:.2f} dB", fontsize=self.wave_err_title_fontsize)
            axes_err[0].grid(alpha=0.25, linestyle="--")
            axes_err[0].set_ylim(-max_abs, max_abs)
            axes_err[0].set_xlim(0, len(clean) - 1)

            for row_index, (item, repaired_draw, error) in enumerate(zip(records, outputs, model_errors), start=1):
                model_label = self._model_label(item["model"])
                axes_qual[row_index].plot(x_axis, clean, label="真实信号", color="black", linewidth=1.1)
                axes_qual[row_index].plot(
                    x_axis,
                    repaired_draw,
                    label=model_label,
                    color=self.colors[(row_index - 1) % len(self.colors)],
                    linewidth=1.3,
                )
                axes_qual[row_index].legend(loc="upper right", fontsize=self.wave_legend_fontsize)
                axes_qual[row_index].set_title(
                    f"{model_label} | SNR={item['metrics'][2, fault_index]:.2f} dB | MSE={item['metrics'][0, fault_index]:.4f}",
                    fontsize=self.wave_title_fontsize,
                )
                axes_qual[row_index].grid(alpha=0.25, linestyle="--")
                axes_qual[row_index].set_ylim(global_min - padding, global_max + padding)
                axes_qual[row_index].set_xlim(0, len(clean) - 1)

                snr_gain = item["metrics"][2, fault_index] - noisy_snr
                axes_err[row_index].fill_between(x_axis, 0.0, error, color=self.colors[(row_index - 1) % len(self.colors)], alpha=0.2, linewidth=0.0)
                axes_err[row_index].plot(
                    x_axis,
                    error,
                    label=f"{model_label} 误差",
                    color=self.colors[(row_index - 1) % len(self.colors)],
                    linewidth=1.3,
                )
                axes_err[row_index].axhline(0.0, linestyle="--", linewidth=0.9, color="black")
                axes_err[row_index].legend(loc="upper right", fontsize=self.wave_legend_fontsize - 0.1)
                axes_err[row_index].set_title(f"误差变化 | ΔSNR={snr_gain:.2f} dB", fontsize=self.wave_err_title_fontsize)
                axes_err[row_index].grid(alpha=0.25, linestyle="--")
                axes_err[row_index].set_ylim(-max_abs, max_abs)
                axes_err[row_index].set_xlim(0, len(clean) - 1)

            for row_index in range(row_count):
                if row_index < row_count - 1:
                    axes_qual[row_index].set_xticklabels([])
                    axes_err[row_index].set_xticklabels([])
                axes_qual[row_index].tick_params(axis="both", labelsize=self.wave_tick_fontsize)
                axes_err[row_index].tick_params(axis="both", labelsize=self.wave_tick_fontsize - 0.4)
                axes_qual[row_index].spines["top"].set_visible(False)
                axes_qual[row_index].spines["right"].set_visible(False)
                axes_err[row_index].spines["top"].set_visible(False)
                axes_err[row_index].spines["right"].set_visible(False)
            axes_qual[-1].set_xlabel("采样点", fontsize=self.wave_xlabel_fontsize)
            axes_err[-1].set_xlabel("采样点", fontsize=self.wave_xlabel_fontsize)

            fault_tag = self.fault_file_tags[fault_index]
            file_name = f"qual_{fault_tag}.png"
            for directory in save_dirs:
                figure.savefig(
                    os.path.join(directory, file_name),
                    dpi=300,
                    bbox_inches="tight",
                )
                legacy_err = os.path.join(directory, f"err_{fault_tag}.png")
                if os.path.exists(legacy_err):
                    os.remove(legacy_err)
            plt.close(figure)

    def generate_reports(self, save_prefix, models):
        frame = self.export_quantitative(save_prefix, models)
        if frame is None or frame.empty:
            return frame

        available_models = frame["model"].tolist()
        grouped_models = self._group_models(available_models)

        # shallow + deep use one shared summary (2x2 bars, no subplot titles)
        shared_summary_paths = []
        shared_dirs = [self.pic_root, os.path.join(self.pic_root, "shallow"), os.path.join(self.pic_root, "deep")]
        for path in shared_dirs:
            os.makedirs(path, exist_ok=True)
            shared_summary_paths.append(os.path.join(path, "summary.png"))
        self._save_joint_shallow_deep_summary(frame, shared_summary_paths)

        # shallow + deep use one shared qualitative+error fused set; deep keeps only Transformer and CNN1d
        shared_waveform_models = self._shared_waveform_models(grouped_models)
        if shared_waveform_models:
            self._qualitative_error_from_saved(save_prefix, shared_waveform_models, output_dirs=shared_dirs)

        grouped_modes = {
            "shallow": {"waveform": False},
            "ablation": {"waveform": True},
            "deep": {"waveform": False},
        }

        for group_name, settings in grouped_modes.items():
            group_dir = os.path.join(self.pic_root, group_name)
            os.makedirs(group_dir, exist_ok=True)
            group_models = grouped_models[group_name]
            if not group_models:
                continue
            group_frame = frame[frame["model"].isin(group_models)].copy()
            if group_frame.empty:
                continue
            group_frame["rank"] = group_frame["model"].map({m: i for i, m in enumerate(group_models)})
            group_frame = group_frame.sort_values("rank").drop(columns=["rank"])
            if group_name == "ablation":
                self._save_summary_plot(group_frame, os.path.join(group_dir, "summary.png"))

            if settings["waveform"]:
                self._qualitative_error_from_saved(save_prefix, group_models, output_dir=group_dir)

        return frame

