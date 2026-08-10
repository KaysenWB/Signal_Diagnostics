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


class RepairPlotter:
    def __init__(self, args):
        _configure_plot_fonts()
        self.pic_root = args.pic_root
        self.save_prefix = args.save_dir
        self.model_list = [model.strip() for model in getattr(args, "models", "GAN").split(",") if model.strip()]
        self.state_names = ["Normal", "Inner Race", "Rolling Element", "Outer Race"]
        self.state_display_names = ["正常", "内圈故障", "滚动体故障", "外圈故障"]
        self.state_codes = ["n", "i", "r", "o"]
        self.colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#17becf", "#e377c2"]
        self.primary_model = getattr(args, "primary_model", "GAN")
        self.plot_len = int(getattr(args, "plot_len", 1024))
        self.waveform_plot_len = max(64, int(self.plot_len * 2 / 3))
        self.wave_legend_fontsize = 20.0
        self.wave_title_fontsize = 21.0
        self.wave_err_title_fontsize = 20.0
        self.wave_tick_fontsize = 17.0
        self.wave_xlabel_fontsize = 20.0
        self.wave_section_title_fontsize = 29.0
        self.boxplot_label_fontsize = 29.0
        self.boxplot_tick_fontsize = 25.0
        self.boxplot_width = 0.42
        self.compare_order = [self.primary_model, "svr", "knn", "rege", "CNN", "CNNTrans"]
        self.ablation_order = [self.primary_model, "GAN_NoTrans", "GAN_NoRes", "GAN_NoSkip"]
        os.makedirs(self.pic_root, exist_ok=True)

    def _model_dir(self, model):
        return f"{self.save_prefix}_{model}"

    def _model_label(self, model):
        label_map = {
            "GAN": "TE-GAN",
            "GAN_NoTrans": "TE-GAN-NoTrans",
            "GAN_NoRes": "TE-GAN-NoRes",
            "GAN_NoSkip": "TE-GAN-NoSkip",
            "svr": "SVR",
            "knn": "KNN",
            "rege": "线性回归",
            "CNN": "CNN",
            "CNNTrans": "CNN-Trans",
        }
        return label_map.get(model, model)

    def _is_primary_label(self, label):
        return label == self._model_label(self.primary_model)

    def _sort_records(self, records, ordered_models):
        rank = {model: index for index, model in enumerate(ordered_models)}
        return sorted(records, key=lambda item: rank.get(item["model"], len(rank)))

    def _group_models(self, models):
        available = set(models)
        compare_models = [model for model in self.compare_order if model in available]
        ablation_models = [model for model in self.ablation_order if model in available]
        return {
            "comparison": compare_models,
            "ablation": ablation_models,
        }

    def _load_saved_results(self, models):
        records = []
        for model in models:
            model_dir = self._model_dir(model)
            metrics_path = os.path.join(model_dir, "test_metrics.npy")
            signals_path = os.path.join(model_dir, "repaired.npy")
            if not os.path.exists(metrics_path) or not os.path.exists(signals_path):
                continue
            metrics = np.load(metrics_path).reshape(-1)
            if len(metrics) < 5:
                continue
            signals = np.load(signals_path)
            records.append({"model": model, "metrics": metrics[:5], "signals": signals, "model_dir": model_dir})
        return records

    def _si_snr(self, estimate, reference):
        reference_zero = reference - np.mean(reference)
        estimate_zero = estimate - np.mean(estimate)
        projection = np.dot(estimate_zero, reference_zero) / (np.sum(reference_zero**2) + 1e-8) * reference_zero
        noise = estimate_zero - projection
        ratio = (np.sum(projection**2) + 1e-8) / (np.sum(noise**2) + 1e-8)
        return 10.0 * np.log10(ratio)

    def _state_stats(self, record):
        state_count = min(record["signals"].shape[1], len(self.state_names))
        nmse_values = []
        nmae_values = []
        sisnr_values = []
        snr_recon_values = []
        for state_index in range(state_count):
            damaged = record["signals"][0, state_index][: self.plot_len]
            repaired = record["signals"][1, state_index][: self.plot_len]
            clean = record["signals"][2, state_index][: self.plot_len]
            damaged, repaired, clean = self._align_signals(damaged, repaired, clean)
            mse = np.mean((repaired - clean) ** 2)
            mae = np.mean(np.abs(repaired - clean))
            nmse_values.append(mse / (np.mean(clean**2) + 1e-8))
            nmae_values.append(mae / (np.mean(np.abs(clean)) + 1e-8))
            sisnr_values.append(self._si_snr(repaired, clean))
            snr_recon_values.append(self._snr(clean, repaired))
        return {
            "nmse": np.asarray(nmse_values),
            "nmae": np.asarray(nmae_values),
            "sisnr": np.asarray(sisnr_values),
            "snr_recon": np.asarray(snr_recon_values),
        }

    def _style_boxplot(self, axis, values, labels, title, ylabel):
        non_ours_count = max(1, sum(not self._is_primary_label(label) for label in labels))
        blue_scale = plt.cm.Blues(np.linspace(0.45, 0.78, non_ours_count))
        ours_color = "#0b2a6f"
        palette = []
        blue_index = 0
        for label in labels:
            if self._is_primary_label(label):
                palette.append(ours_color)
            else:
                palette.append(blue_scale[blue_index])
                blue_index += 1

        box = axis.boxplot(
            values,
            patch_artist=True,
            labels=labels,
            widths=self.boxplot_width,
            medianprops={"color": "#1f1f1f", "linewidth": 1.3},
        )
        for idx, (patch, color) in enumerate(zip(box["boxes"], palette)):
            is_ours = self._is_primary_label(labels[idx])
            patch.set_facecolor(color)
            patch.set_alpha(0.40 if is_ours else 0.26)
            patch.set_edgecolor(color)
            patch.set_linewidth(2.2 if is_ours else 1.2)

        for idx, median in enumerate(box["medians"]):
            is_ours = self._is_primary_label(labels[idx])
            median.set_color("#091a47" if is_ours else "#1f1f1f")
            median.set_linewidth(2.0 if is_ours else 1.3)

        for idx, whisker in enumerate(box["whiskers"]):
            label_idx = idx // 2
            is_ours = self._is_primary_label(labels[label_idx])
            whisker.set_color(palette[label_idx])
            whisker.set_linewidth(1.8 if is_ours else 1.0)

        for idx, cap in enumerate(box["caps"]):
            label_idx = idx // 2
            is_ours = self._is_primary_label(labels[label_idx])
            cap.set_color(palette[label_idx])
            cap.set_linewidth(1.8 if is_ours else 1.0)

        for index, points in enumerate(values):
            jitter = np.random.uniform(-0.08, 0.08, size=len(points))
            is_ours = self._is_primary_label(labels[index])
            axis.scatter(
                np.full(len(points), index + 1) + jitter,
                points,
                s=24 if is_ours else 14,
                color=palette[index],
                alpha=0.9 if is_ours else 0.72,
                edgecolors="white" if is_ours else "none",
                linewidths=0.4 if is_ours else 0.0,
                zorder=3 if is_ours else 2,
            )
        axis.set_title("")
        axis.set_ylabel(ylabel, fontsize=self.boxplot_label_fontsize)
        axis.grid(axis="y", linestyle="--", alpha=0.26, linewidth=0.8)
        axis.tick_params(axis="x", rotation=25, width=0.8, labelsize=self.boxplot_tick_fontsize)
        axis.tick_params(axis="y", width=0.8, labelsize=self.boxplot_tick_fontsize)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_alpha(0.4)
        axis.spines["bottom"].set_alpha(0.4)

    def _save_summary_plot(self, records, output_path):
        labels = [self._model_label(record["model"]) for record in records]
        nmse_values = []
        nmae_values = []
        sisnr_values = []
        snr_recon_values = []
        for record in records:
            local_stats = self._state_stats(record)
            nmse_values.append(local_stats["nmse"])
            nmae_values.append(local_stats["nmae"])
            sisnr_values.append(local_stats["sisnr"])
            snr_recon_values.append(local_stats["snr_recon"])

        figure, axes = plt.subplots(2, 2, figsize=(18.0, 10.6))
        axes = axes.reshape(2, 2)
        self._style_boxplot(
            axes[0, 0],
            nmse_values,
            labels,
            title="",
            ylabel="均方误差 MSE",
        )
        self._style_boxplot(
            axes[0, 1],
            nmae_values,
            labels,
            title="",
            ylabel="平均绝对误差 MAE",
        )
        self._style_boxplot(
            axes[1, 0],
            sisnr_values,
            labels,
            title="",
            ylabel="尺度不变信噪比 SiSNR (dB)",
        )
        self._style_boxplot(
            axes[1, 1],
            snr_recon_values,
            labels,
            title="",
            ylabel="重建信噪比 SNR (dB)",
        )
        figure.tight_layout(pad=1.25)
        figure.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(figure)

    def _align_signals(self, *signals):
        min_len = min(len(signal) for signal in signals)
        return [signal[:min_len] for signal in signals]

    def _snr(self, clean, estimate):
        noise = clean - estimate
        return 10 * np.log10((np.mean(clean**2) + 1e-8) / (np.mean(noise**2) + 1e-8))

    def export_quantitative(self, models=None):
        models = models or self.model_list
        records = self._load_saved_results(models)
        rows = []
        state_rows = []
        state_keys = ["normal", "inner_race", "rolling_element", "outer_race"]
        for item in records:
            metrics = item["metrics"]
            rows.append(
                {
                    "model": item["model"],
                    "nmse": float(metrics[0]),
                    "nmae": float(metrics[1]),
                    "sisnr": float(metrics[2]),
                    "snr_damaged": float(metrics[3]),
                    "snr_recon": float(metrics[4]),
                }
            )

            local_stats = self._state_stats(item)
            nmse_state = local_stats["nmse"]
            sisnr_state = local_stats["sisnr"]
            state_row = {"model": item["model"]}
            for state_index, state_key in enumerate(state_keys):
                nmse_value = float(nmse_state[state_index]) if state_index < len(nmse_state) else np.nan
                sisnr_value = float(sisnr_state[state_index]) if state_index < len(sisnr_state) else np.nan
                state_row[f"nmse_{state_key}"] = nmse_value
                state_row[f"sisnr_{state_key}"] = sisnr_value
            state_rows.append(state_row)

        if not rows:
            return None

        frame = pd.DataFrame(rows).sort_values("sisnr", ascending=False)
        frame.to_csv(os.path.join(self.pic_root, "quant.csv"), index=False)

        if state_rows:
            state_frame = pd.DataFrame(state_rows)
            state_frame["rank"] = state_frame["model"].map({model: idx for idx, model in enumerate(frame["model"].tolist())})
            state_frame = state_frame.sort_values("rank").drop(columns=["rank"])
            state_frame.to_csv(os.path.join(self.pic_root, "quant_state.csv"), index=False)
        return frame

    def _qualitative_error_from_saved(self, models, output_dir, compact_header=False):
        records = self._load_saved_results(models)
        if not records:
            return
        records = self._sort_records(records, models)
        os.makedirs(output_dir, exist_ok=True)

        row_count = len(records) + 1
        state_count = min(records[0]["signals"].shape[1], len(self.state_names))
        for state_index in range(state_count):
            if compact_header:
                figure_height = 1.60 * row_count
                grid_top = 0.90
                header_y = 0.975
                row_space = 0.34
            else:
                figure_height = 1.72 * row_count
                grid_top = 0.86
                header_y = 0.985
                row_space = 0.38

            figure = plt.figure(figsize=(17.2, figure_height), facecolor="white")
            grid = figure.add_gridspec(
                row_count,
                2,
                width_ratios=[3.9, 2.1],
                wspace=0.18,
                hspace=row_space,
                left=0.055,
                right=0.99,
                top=grid_top,
                bottom=0.06,
            )
            axes_qual = [figure.add_subplot(grid[i, 0]) for i in range(row_count)]
            axes_err = [figure.add_subplot(grid[i, 1]) for i in range(row_count)]
            figure.text(0.33, header_y, "波形重建", ha="center", va="top", fontsize=self.wave_section_title_fontsize, fontweight="semibold")
            figure.text(0.81, header_y, "误差分析", ha="center", va="top", fontsize=self.wave_section_title_fontsize, fontweight="semibold")

            base = records[0]["signals"]
            damaged = base[0, state_index][: self.waveform_plot_len]
            clean = base[2, state_index][: self.waveform_plot_len]
            series = [damaged, clean] + [item["signals"][1, state_index][: self.waveform_plot_len] for item in records]
            aligned_series = self._align_signals(*series)
            damaged = aligned_series[0]
            clean = aligned_series[1]
            outputs = aligned_series[2:]

            global_min = min(np.min(damaged), np.min(clean), min(np.min(output) for output in outputs))
            global_max = max(np.max(damaged), np.max(clean), max(np.max(output) for output in outputs))
            padding = max((global_max - global_min) * 0.08, 1e-6)

            damaged_error = damaged - clean
            model_errors = [output - clean for output in outputs]
            max_abs = max(np.max(np.abs(damaged_error)), max(np.max(np.abs(error)) for error in model_errors))
            max_abs = max(max_abs * 1.1, 1e-6)
            base_snr = self._snr(clean, damaged)

            x_axis = np.arange(len(clean))
            display_name = self.state_display_names[state_index]
            axes_qual[0].plot(x_axis, damaged, color="gray", label="缺损信号", alpha=0.75, linewidth=1.1)
            axes_qual[0].plot(x_axis, clean, color="black", label="真实信号", linewidth=1.1)
            axes_qual[0].legend(loc="upper right", fontsize=self.wave_legend_fontsize)
            axes_qual[0].set_title(f"{display_name} | 输入对比", fontsize=self.wave_title_fontsize)
            axes_qual[0].grid(alpha=0.25, linestyle="--")
            axes_qual[0].set_ylim(global_min - padding, global_max + padding)
            axes_qual[0].set_xlim(0, len(clean) - 1)

            axes_err[0].fill_between(x_axis, 0.0, damaged_error, color="gray", alpha=0.22, linewidth=0.0)
            axes_err[0].plot(x_axis, damaged_error, label="输入误差", color="gray", linewidth=1.1)
            axes_err[0].axhline(0.0, linestyle="--", linewidth=0.9, color="black")
            axes_err[0].legend(loc="upper right", fontsize=self.wave_legend_fontsize - 0.1)
            axes_err[0].set_title(f"输入误差 | SNR={base_snr:.2f} dB", fontsize=self.wave_err_title_fontsize)
            axes_err[0].grid(alpha=0.25, linestyle="--")
            axes_err[0].set_ylim(-max_abs, max_abs)
            axes_err[0].set_xlim(0, len(clean) - 1)

            for row_index, (item, repaired_draw, error) in enumerate(zip(records, outputs, model_errors), start=1):
                model_label = self._model_label(item["model"])
                local_nmse = np.mean((repaired_draw - clean) ** 2) / (np.mean(clean**2) + 1e-8)
                local_snr = self._snr(clean, repaired_draw)
                gain = local_snr - base_snr

                axes_qual[row_index].plot(x_axis, clean, color="black", linewidth=1.1, label="真实信号")
                axes_qual[row_index].plot(
                    x_axis,
                    repaired_draw,
                    color=self.colors[(row_index - 1) % len(self.colors)],
                    linewidth=1.3,
                    label=model_label,
                )
                axes_qual[row_index].legend(loc="upper right", fontsize=self.wave_legend_fontsize)
                axes_qual[row_index].set_title(
                    f"{model_label} | SNR={local_snr:.2f} dB | MSE={local_nmse:.4f}",
                    fontsize=self.wave_title_fontsize,
                )
                axes_qual[row_index].grid(alpha=0.25, linestyle="--")
                axes_qual[row_index].set_ylim(global_min - padding, global_max + padding)
                axes_qual[row_index].set_xlim(0, len(clean) - 1)

                axes_err[row_index].fill_between(
                    x_axis,
                    0.0,
                    error,
                    color=self.colors[(row_index - 1) % len(self.colors)],
                    alpha=0.2,
                    linewidth=0.0,
                )
                axes_err[row_index].plot(
                    x_axis,
                    error,
                    label=f"{model_label} 误差",
                    color=self.colors[(row_index - 1) % len(self.colors)],
                    linewidth=1.3,
                )
                axes_err[row_index].axhline(0.0, linestyle="--", linewidth=0.9, color="black")
                axes_err[row_index].legend(loc="upper right", fontsize=self.wave_legend_fontsize - 0.1)
                axes_err[row_index].set_title(f"误差变化 | ΔSNR={gain:.2f} dB", fontsize=self.wave_err_title_fontsize)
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

            code = self.state_codes[state_index]
            figure.savefig(
                os.path.join(output_dir, f"q_{code}.png"),
                dpi=300,
                bbox_inches="tight",
            )
            legacy_error = os.path.join(output_dir, f"e_{code}.png")
            if os.path.exists(legacy_error):
                os.remove(legacy_error)
            plt.close(figure)

    def generate_reports(self, models=None):
        models = models or self.model_list
        frame = self.export_quantitative(models=models)
        if frame is None or frame.empty:
            return frame

        grouped_models = self._group_models(frame["model"].tolist())
        grouped_modes = ["comparison", "ablation"]

        for group_name in grouped_modes:
            group_dir = os.path.join(self.pic_root, group_name)
            os.makedirs(group_dir, exist_ok=True)
            group_models = grouped_models[group_name]
            if not group_models:
                continue

            group_frame = frame[frame["model"].isin(group_models)].copy()
            if group_frame.empty:
                continue
            group_frame["rank"] = group_frame["model"].map({model: idx for idx, model in enumerate(group_models)})
            group_frame = group_frame.sort_values("rank").drop(columns=["rank"])
            records = self._load_saved_results(group_models)
            records = self._sort_records(records, group_models)
            self._save_summary_plot(records, os.path.join(group_dir, "sum.png"))
            self._qualitative_error_from_saved(group_models, output_dir=group_dir, compact_header=(group_name == "comparison"))

        return frame

    def plot_missr_sweep(self, frame, output_path):
        if frame is None or frame.empty:
            return
        frame = frame[frame["miss_r"] <= 0.9].copy()
        if frame.empty:
            return

        metric_keys = ["nmse", "nmae", "sisnr", "snr_recon"]
        summary = (
            frame.groupby(["model", "miss_r"])[metric_keys]
            .agg(["mean", "std"])
            .reset_index()
        )
        summary.columns = ["model", "miss_r"] + [f"{metric}_{stat}" for metric in metric_keys for stat in ("mean", "std")]
        summary = summary.fillna(0.0)

        figure, axes = plt.subplots(2, 2, figsize=(16.8, 13.2), sharex=True)
        axes = axes.reshape(2, 2)
        figure.patch.set_facecolor("white")

        available_models = set(frame["model"].tolist())
        ordered_models = [model for model in self.compare_order if model in available_models]
        if not ordered_models:
            ordered_models = sorted(available_models)
        if self.primary_model in ordered_models:
            ordered_models = [model for model in ordered_models if model != self.primary_model] + [self.primary_model]

        non_primary_count = max(1, len([model for model in ordered_models if model != self.primary_model]))
        blue_scale = plt.cm.Blues(np.linspace(0.45, 0.82, non_primary_count))
        color_map = {}
        marker_map = {}
        marker_cycle = ["o", "s", "^", "D", "P", "X", "v"]
        marker_cursor = 0
        blue_cursor = 0
        for model in ordered_models:
            if model == self.primary_model:
                color_map[model] = "#0b2a6f"
                marker_map[model] = "o"
            else:
                color_map[model] = blue_scale[blue_cursor]
                marker_map[model] = marker_cycle[marker_cursor % len(marker_cycle)]
                blue_cursor += 1
                marker_cursor += 1

        metric_specs = [
            ("nmse", axes[0, 0], "均方误差", "MSE", False),
            ("nmae", axes[0, 1], "平均绝对误差", "MAE", False),
            ("sisnr", axes[1, 0], "尺度不变信噪比", "SiSNR (dB)", True),
            ("snr_recon", axes[1, 1], "重建信噪比", "SNR (dB)", True),
        ]

        font_boost = 12
        title_fontsize = 12 + font_boost
        axis_label_fontsize = 12 + font_boost
        tick_fontsize = 10.5 + font_boost
        legend_fontsize = 13.0 + font_boost

        def _draw(metric_key, axis, title, ylabel, higher_better):
            y_bounds = []
            for model in ordered_models:
                sub = summary[summary["model"] == model].sort_values("miss_r")
                if sub.empty:
                    continue
                values = sub[f"{metric_key}_mean"].to_numpy(dtype=np.float32)
                stds = sub[f"{metric_key}_std"].to_numpy(dtype=np.float32)
                x_values = sub["miss_r"].to_numpy(dtype=np.float32)
                color = color_map[model]
                line_style = "-" if model == self.primary_model else "--"
                z_order = 6 if model == self.primary_model else 3
                axis.plot(
                    x_values,
                    values,
                    marker=marker_map[model],
                    linewidth=2.4 if model == self.primary_model else 1.6,
                    markersize=9.0 if model == self.primary_model else 8.0,
                    linestyle=line_style,
                    label=self._model_label(model),
                    color=color,
                    zorder=z_order,
                    markerfacecolor="white",
                    markeredgewidth=1.0 if model == self.primary_model else 0.85,
                    markeredgecolor=color,
                )
                if np.any(stds > 0):
                    axis.fill_between(
                        x_values,
                        values - stds,
                        values + stds,
                        color=color,
                        alpha=0.14 if model == self.primary_model else 0.07,
                        linewidth=0.0,
                        zorder=z_order - 1,
                    )
                y_bounds.extend((values - stds).tolist())
                y_bounds.extend((values + stds).tolist())

            axis.set_title(title, fontsize=title_fontsize, fontweight="semibold")
            axis.set_ylabel(ylabel, fontsize=axis_label_fontsize)
            axis.grid(alpha=0.25, linestyle="--", linewidth=0.8)
            axis.set_xlim(-0.01, 0.91)
            axis.set_xticks(np.arange(0.0, 1.0, 0.1))
            axis.tick_params(axis="both", labelsize=tick_fontsize)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["left"].set_alpha(0.4)
            axis.spines["bottom"].set_alpha(0.4)
            if y_bounds:
                lower = float(np.min(y_bounds))
                upper = float(np.max(y_bounds))
                span = max(upper - lower, 1e-6)
                if higher_better:
                    axis.set_ylim(lower - 0.10 * span, upper + 0.18 * span)
                else:
                    axis.set_ylim(max(0.0, lower - 0.12 * span), upper + 0.18 * span)

        for metric_key, axis, title, ylabel, higher_better in metric_specs:
            _draw(metric_key, axis, title, ylabel, higher_better)

        for axis in axes.reshape(-1):
            axis.set_xlabel("缺损率", fontsize=axis_label_fontsize)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.07),
            ncol=max(1, len(labels)),
            frameon=False,
            fontsize=legend_fontsize,
            handlelength=2.8,
            columnspacing=1.3,
        )
        figure.subplots_adjust(top=0.92, left=0.08, right=0.99, bottom=0.22, wspace=0.20, hspace=0.34)
        figure.savefig(output_path, dpi=320, bbox_inches="tight")
        plt.close(figure)

