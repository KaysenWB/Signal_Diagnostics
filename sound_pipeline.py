import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent


REPAIR_COMPARISON_MODELS = ["GAN", "svr", "knn", "rege", "CNN", "CNNTrans"]

MODEL_GROUPS = {
    "denoise": {
        "shallow": ["MRCT", "emd", "ewt", "dwt"],
        "ablation": ["MRCT", "MRCT_NoTrans", "MRCT_NoRes", "MRCT_NoSkip"],
        "deep": ["MRCT", "CNN1d", "CNN2d", "Transformer", "LSTM", "GRU"],
    },
    "repair": {
        "shallow": REPAIR_COMPARISON_MODELS,
        "ablation": ["GAN", "GAN_NoTrans", "GAN_NoRes", "GAN_NoSkip"],
    },
    "augmentation": {
        "comparison": ["TACGAN", "ACGAN", "WGAN_GP", "CGAN", "gauss", "vae", "ros", "jitter", "mixup"],
        "ablation": ["TACGAN", "TACGAN_NoAttn", "TACGAN_NoFM", "TACGAN_NoCls", "TACGAN_NoWReg"],
    },
    "diagnosis": {
        "comparison": ["TransDCC", "svm", "knn", "rf", "CNN1D", "CNN2D", "Transformer", "LSTM", "GRU", ],#"CNNTrans" , "CNN1D"
        "ablation": ["TransDCC", "TransDCC_NoCross", "TransDCC_TimeOnly", "TransDCC_FreqOnly", "TransDCC_NoTrans"],
    },
}

for task, groups in MODEL_GROUPS.items():
    ordered = []
    for key, value in groups.items():
        if key == "all":
            continue
        ordered.extend(value)
    MODEL_GROUPS[task]["all"] = list(dict.fromkeys(ordered))


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_models(raw_models, task_name):
    key = raw_models.strip().lower()
    groups = MODEL_GROUPS[task_name]
    if key in groups:
        models = groups[key]
    elif key in {"all", "shallow", "ablation", "deep"}:
        available = ", ".join(groups.keys())
        raise ValueError(f"Unsupported model group '{key}' for {task_name}. Available groups: {available}")
    else:
        models = [name.strip() for name in raw_models.split(",") if name.strip()]

    if task_name != "augmentation":
        return models

    alias_map = {
        "TAWGAN": "TACGAN",
        "TAWGAN_NoAttn": "TACGAN_NoAttn",
        "TAWGAN_NoFM": "TACGAN_NoFM",
        "TAWGAN_NoCls": "TACGAN_NoCls",
        "TAWGAN_NoWReg": "TACGAN_NoWReg",
    }
    remapped = []
    normalized = []
    for name in models:
        mapped = alias_map.get(name, name)
        if mapped != name:
            remapped.append(f"{name}->{mapped}")
        normalized.append(mapped)
    models = list(dict.fromkeys(normalized))
    if remapped:
        print(f"[AUG][INFO] alias remap: {','.join(remapped)}")

    deprecated = {"TAWGAN_NoACF", "TAWGAN_NoPSD", "TAWGAN_NoR1", "TAWGAN_NoPerturb"}
    dropped = [name for name in models if name in deprecated]
    models = [name for name in models if name not in deprecated]
    if dropped:
        print(f"[AUG][WARN] deprecated models removed: {','.join(dropped)}")
    if not models:
        raise ValueError("No valid augmentation models after removing deprecated names.")

    valid = set(groups["all"])
    unknown = [name for name in models if name not in valid]
    if unknown:
        raise ValueError(
            f"Unknown augmentation model(s): {','.join(unknown)}. "
            f"Supported: {','.join(groups['all'])}"
        )
    return models


def _parse_float_list(raw_values):
    values = []
    for token in str(raw_values).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def _parse_int_list(raw_values):
    values = []
    for token in str(raw_values).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.append(int(token))
        except ValueError:
            continue
    return values


def _metrics_row_from_file(metrics_path, miss_r, model):
    if not Path(metrics_path).exists():
        return None
    metrics = np.load(metrics_path).reshape(-1)
    if len(metrics) < 5:
        return None
    return {
        "miss_r": float(miss_r),
        "model": model,
        "nmse": float(metrics[0]),
        "nmae": float(metrics[1]),
        "sisnr": float(metrics[2]),
        "snr_damaged": float(metrics[3]),
        "snr_recon": float(metrics[4]),
    }


def _resolve_path(raw_path):
    path = Path(str(raw_path)).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return str(path)


def _prepare_task_dirs(args):
    for field in ("raw_root", "save_dir", "pic_root", "mat_root"):
        if hasattr(args, field):
            setattr(args, field, _resolve_path(getattr(args, field)))
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"[DEVICE] {args.device} is unavailable; falling back to CPU.")
        args.device = "cpu"
    Path(args.pic_root).mkdir(parents=True, exist_ok=True)
    Path(args.save_dir).parent.mkdir(parents=True, exist_ok=True)



def _execute_models(args, models, pipeline_cls, model_args_builder):
    model_logs = {}
    for model in models:
        model_args = model_args_builder(model, copy.deepcopy(args))
        set_global_seed(args.seed)
        pipeline = pipeline_cls(model_args)
        pipeline.run()
        if hasattr(pipeline, "latest_log_lines"):
            model_logs[model] = list(getattr(pipeline, "latest_log_lines"))
    return model_logs



def _default_model_args_builder(model, model_args):
    model_args.model = model
    model_args.save_dir = f"{model_args.save_dir}_{model}"
    return model_args


def _default_plot_runner(_, plotter, models):
    plotter.generate_reports(models=models)


def _run_standard_task(args, task_name, pipeline_cls, plotter_cls, build_model_args=None, plot_runner=None):
    _prepare_task_dirs(args)
    models = resolve_models(args.models, task_name)
    print(f"[TASK] {task_name} | mode={args.mode} | models={','.join(models)}")
    plotter = plotter_cls(args)
    build_model_args = build_model_args or _default_model_args_builder
    plot_runner = plot_runner or _default_plot_runner

    if args.mode == "plot":
        print("[TASK] plot mode only reads existing result files and redraws figures.")
        plot_runner(args, plotter, models)
        return

    model_logs = _execute_models(args, models, pipeline_cls, build_model_args)
    if task_name in {"augmentation", "diagnosis"} and model_logs:
        log_path = Path(args.pic_root) / "train_log.txt"
        with open(log_path, "w", encoding="utf-8") as handle:
            for model in models:
                if model not in model_logs:
                    continue
                handle.write("\n".join(model_logs[model]).rstrip())
                handle.write("\n")
    if args.mode == "benchmark":
        plot_runner(args, plotter, models)


def run_denoise(args):
    from denoise.pics import DenoisePlotter
    from denoise.processer import DenoisePipeline

    def build_model_args(model, model_args):
        model_args.model = model
        if args.mode == "benchmark":
            model_args.train_before_eval = True
        return model_args

    def plot_runner(local_args, plotter, models):
        plotter.generate_reports(local_args.save_dir, models)

    _run_standard_task(args, "denoise", DenoisePipeline, DenoisePlotter,
                       build_model_args=build_model_args, plot_runner=plot_runner,
    )


def run_repair(args):
    from repair.pics import RepairPlotter
    from repair.processer import RepairPipeline

    if args.mode != "sweep":
        _run_standard_task(args, "repair", RepairPipeline, RepairPlotter)
        return

    _prepare_task_dirs(args)
    models = resolve_models(args.models, "repair")
    selected = [model for model in REPAIR_COMPARISON_MODELS if model in set(models)] or REPAIR_COMPARISON_MODELS
    miss_r_values = _parse_float_list(args.miss_r_values)
    miss_r_values = sorted({round(value, 1) for value in miss_r_values if 0.0 <= value <= 0.9})
    if not miss_r_values:
        miss_r_values = [round(step * 0.1, 1) for step in range(10)]

    sweep_root = Path(args.save_dir).parent / "sweep_miss_r"
    sweep_plot_root = Path(args.pic_root) / "sweep"
    sweep_root.mkdir(parents=True, exist_ok=True)
    sweep_plot_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for miss_r in miss_r_values:
        for model in selected:
            model_args = copy.deepcopy(args)
            model_args.model = model
            model_args.miss_r = float(miss_r)
            result_dir = sweep_root / f"miss_{miss_r:.1f}" / f"result_{model}"
            model_args.save_dir = str(result_dir)

            cached_metrics = _metrics_row_from_file(result_dir / "test_metrics.npy", miss_r, model)
            if cached_metrics is not None:
                rows.append(cached_metrics)
                continue

            set_global_seed(args.seed)
            pipeline = RepairPipeline(model_args)
            try:
                pipeline.run()
            except Exception as error:
                if args.skip_failed:
                    print(f"[WARN] skip {model}@{miss_r:.1f}: {error}")
                    continue
                raise
            metrics = pipeline.latest_metrics or {}
            if not metrics:
                continue
            rows.append(
                {
                    "miss_r": float(miss_r),
                    "model": model,
                    "nmse": float(metrics["NMSE"]),
                    "nmae": float(metrics["NMAE"]),
                    "sisnr": float(metrics["SiSNR"]),
                    "snr_damaged": float(metrics["SNR_damaged"]),
                    "snr_recon": float(metrics["SNR_recon"]),
                }
            )

    if not rows:
        return

    frame = pd.DataFrame(rows).sort_values(["miss_r", "model"])
    frame.to_csv(sweep_plot_root / "missr.csv", index=False)
    RepairPlotter(args).plot_missr_sweep(frame, str(sweep_plot_root / "missr.png"))


def run_augmentation(args):
    from augmentation.pics import AugmentationPlotter
    from augmentation.processer import AugmentationPipeline

    _run_standard_task(args, "augmentation", AugmentationPipeline, AugmentationPlotter)


def run_diagnosis(args):
    from diagnosis.pics import DiagnosisPlotter
    from diagnosis.processer import DiagnosisPipeline

    profile_map = {
        "easy": {
            "split_mode": "random",
            "ratio": 0.7,
            "split_gap": 0.0,
            "raw_noise_scale": 0.0,
            "val_ratio": 0.15,
            "class_balance": "loss",
        },
        "challenge": {
            "split_mode": "temporal",
            "ratio": 0.35,
            "split_gap": 0.30,
            "raw_noise_scale": 0.10,
            "val_ratio": 0.15,
            "class_balance": "loss",
        },
    }
    profile = str(getattr(args, "benchmark_profile", "easy")).strip().lower()
    if profile in profile_map:
        for key, value in profile_map[profile].items():
            setattr(args, key, value)
        print(
            "[DIAG] profile={profile} | split={split_mode} ratio={ratio:.2f} gap={split_gap:.2f} "
            "noise={raw_noise_scale:.2f} val={val_ratio:.2f} balance={class_balance}".format(
                profile=profile,
                split_mode=args.split_mode,
                ratio=float(args.ratio),
                split_gap=float(args.split_gap),
                raw_noise_scale=float(args.raw_noise_scale),
                val_ratio=float(args.val_ratio),
                class_balance=args.class_balance,
            )
        )
    else:
        print(
            "[DIAG] profile=custom | split={split_mode} ratio={ratio:.2f} gap={split_gap:.2f} "
            "noise={raw_noise_scale:.2f} val={val_ratio:.2f} balance={class_balance}".format(
                split_mode=args.split_mode,
                ratio=float(args.ratio),
                split_gap=float(args.split_gap),
                raw_noise_scale=float(args.raw_noise_scale),
                val_ratio=float(args.val_ratio),
                class_balance=args.class_balance,
            )
        )
    seed_list = _parse_int_list(getattr(args, "seed_list", ""))
    if not seed_list:
        seed_list = [int(args.seed)]
    seed_list = list(dict.fromkeys(seed_list))
    if not bool(getattr(args, "multi_seed", False)) and len(seed_list) > 1:
        print("[DIAG][INFO] detected multiple seeds in --seed_list; auto-enable multi_seed mode.")
        args.multi_seed = True

    if not bool(getattr(args, "multi_seed", False)):
        _run_standard_task(args, "diagnosis", DiagnosisPipeline, DiagnosisPlotter)
        return

    _prepare_task_dirs(args)
    models = resolve_models(args.models, "diagnosis")
    plotter = DiagnosisPlotter(args)
    metrics_csv = Path(args.pic_root) / "multi_seed_metrics.csv"
    print(
        "[DIAG] multi_seed=enabled | mode={mode} | seeds={seeds} | models={models}".format(
            mode=args.mode,
            seeds=",".join(str(seed) for seed in seed_list),
            models=",".join(models),
        )
    )

    if args.mode == "plot":
        frame = None
        rows = []
        for seed in seed_list:
            for model in models:
                model_dir = Path(f"{args.save_dir}_{model}_seed{seed}")
                metrics_path = model_dir / "test_metrics.npy"
                if not metrics_path.exists():
                    continue
                metrics = np.load(metrics_path).reshape(-1)
                if len(metrics) < 4:
                    continue
                kappa = float(metrics[4]) if len(metrics) > 4 else np.nan
                rows.append(
                    {
                        "seed": int(seed),
                        "model": model,
                        "accuracy": float(metrics[0]),
                        "f1_macro": float(metrics[1]),
                        "precision_macro": float(metrics[2]),
                        "recall_macro": float(metrics[3]),
                        "kappa": kappa,
                    }
                )
        if rows:
            frame = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
            frame.to_csv(metrics_csv, index=False)
        elif metrics_csv.exists():
            frame = pd.read_csv(metrics_csv)
            if "seed" in frame.columns:
                frame = frame[frame["seed"].isin(seed_list)].reset_index(drop=True)

        if frame is None or frame.empty:
            print("[DIAG][WARN] multi_seed plot skipped: no metrics found.")
            return
        plotter.generate_multiseed_reports(frame=frame, models=models)
        return

    rows = []
    log_blocks = []
    for seed in seed_list:
        for model in models:
            print(f"[DIAG] running seed={seed} | model={model}")
            model_args = copy.deepcopy(args)
            model_args.seed = int(seed)
            model_args.model = model
            model_args.save_dir = f"{args.save_dir}_{model}_seed{seed}"
            set_global_seed(model_args.seed)
            pipeline = DiagnosisPipeline(model_args)
            pipeline.run()
            if getattr(pipeline, "latest_metrics", None):
                rows.append(
                    {
                        "seed": int(seed),
                        "model": model,
                        "accuracy": float(pipeline.latest_metrics["accuracy"]),
                        "f1_macro": float(pipeline.latest_metrics["f1_macro"]),
                        "precision_macro": float(pipeline.latest_metrics["precision_macro"]),
                        "recall_macro": float(pipeline.latest_metrics["recall_macro"]),
                        "kappa": float(pipeline.latest_metrics.get("kappa", np.nan)),
                    }
                )
            if hasattr(pipeline, "latest_log_lines"):
                log_blocks.append(
                    "\n".join(
                        [f"[seed={seed}] [model={model}]"]
                        + list(getattr(pipeline, "latest_log_lines"))
                    ).rstrip()
                )

    if log_blocks:
        log_path = Path(args.pic_root) / "train_log.txt"
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write("\n\n".join(log_blocks).rstrip() + "\n")

    if not rows:
        print("[DIAG][WARN] multi_seed run finished with no metrics rows.")
        return

    frame = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
    frame.to_csv(metrics_csv, index=False)
    if args.mode == "benchmark":
        plotter.generate_multiseed_reports(frame=frame, models=models)


def _add_common_task_args(parser, mode_default, mode_choices, save_dir, pic_root, primary_model):
    parser.add_argument("--mode", type=str, default=mode_default, choices=mode_choices)
    parser.add_argument("--models", type=str, default="all") #comparison, ablation
    parser.add_argument("--raw_root", type=str, default="./data/raw_data.pkl")
    parser.add_argument("--save_dir", type=str, default=save_dir)
    parser.add_argument("--pic_root", type=str, default=pic_root)
    parser.add_argument("--primary_model", type=str, default=primary_model)
    parser.add_argument("--plot_len", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--frag_len", type=int, default=1024)
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--feats_base", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_failed", action="store_true")


def _build_denoise_parser(subparsers):
    parser = subparsers.add_parser("denoise", help="Run denoise workflow")
    _add_common_task_args(
        parser,
        mode_default="plot",
        mode_choices=["run", "benchmark", "plot"],
        save_dir="./denoise/results/result",
        pic_root="./denoise/plot",
        primary_model="MRCT",
    )
    parser.set_defaults(epoch=50, batch_size=16, feats_base=32, ratio=0.9)
    parser.add_argument("--mat_root", type=str, default="./data/denoise_mat")
    parser.add_argument("--tar_snr", type=int, default=5)
    parser.add_argument("--trans_layers", type=int, default=2)
    parser.add_argument("--trans_heads", type=int, default=8)
    parser.add_argument("--residual_layers", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--min_learning_rate", type=float, default=1e-5)
    parser.add_argument("--l1_weight", type=float, default=0.1)
    parser.add_argument("--residual_dropout", type=float, default=0.1)
    parser.add_argument("--small_sample", action="store_true")
    parser.add_argument("--show_pics", action="store_true")
    parser.add_argument("--train_before_eval", action="store_true")


def _build_repair_parser(subparsers):
    parser = subparsers.add_parser("repair", help="Run repair workflow")
    _add_common_task_args(
        parser,
        mode_default="plot",
        mode_choices=["train", "benchmark", "plot", "sweep"],
        save_dir="./repair/results/result",
        pic_root="./repair/plot",
        primary_model="GAN",
    )
    parser.set_defaults(epoch=150, batch_size=16, feats_base=32, ratio=0.8)
    parser.add_argument("--miss_r", type=float, default=0.4)
    parser.add_argument("--lr_G", type=float, default=2e-4)
    parser.add_argument("--lr_D", type=float, default=7e-5)
    parser.add_argument("--recon_weight", type=float, default=0.5)
    parser.add_argument("--trans_layers", type=int, default=1)
    parser.add_argument("--trans_heads", type=int, default=4)
    parser.add_argument("--residual_layers", type=int, default=4)
    parser.add_argument("--residual_dropout", type=float, default=0.1)
    parser.add_argument("--miss_r_values", type=str, default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")


def _build_augmentation_parser(subparsers):
    parser = subparsers.add_parser("augmentation", help="Run sample augmentation workflow")
    _add_common_task_args(
        parser,
        mode_default="plot",
        mode_choices=["train", "benchmark", "plot"],
        save_dir="./augmentation/results/result",
        pic_root="./augmentation/plot",
        primary_model="TACGAN",
    )
    parser.set_defaults(epoch=70, batch_size=16, feats_base=256, ratio=0.7)
    parser.add_argument("--lr_G", type=float, default=2e-4)
    parser.add_argument("--lr_D", type=float, default=1e-4)
    parser.add_argument("--residual_dropout", type=float, default=0.3)
    parser.add_argument("--residual_layers", type=int, default=3)
    parser.add_argument("--residual_scale", type=float, default=0.5)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--shots_per_class", type=int, default=8)
    parser.add_argument("--steps_per_epoch", type=int, default=18)
    parser.add_argument("--log_interval", type=int, default=6)
    parser.add_argument("--ckpt_interval", type=int, default=6)
    parser.add_argument("--n_critic", type=int, default=1)
    parser.add_argument("--r1_weight", type=float, default=0.1)
    parser.add_argument("--r1_interval", type=int, default=32)
    parser.add_argument("--gp_weight", type=float, default=10.0)
    parser.add_argument("--cls_weight", type=float, default=1.0)
    parser.add_argument("--psd_weight", type=float, default=0.2)
    parser.add_argument("--acf_weight", type=float, default=0.12)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--support_jitter_std", type=float, default=0.01)
    parser.add_argument("--support_shift_max", type=int, default=8)
    parser.add_argument("--support_scale", type=float, default=0.06)
    parser.add_argument("--mixup_alpha", type=float, default=0.4)
    parser.add_argument("--jitter_std", type=float, default=0.05)
    parser.add_argument("--tacgan_cls_boost", type=float, default=1.8)
    parser.add_argument("--tacgan_fm_weight", type=float, default=0.12)
    parser.add_argument("--tacgan_center_weight", type=float, default=0.02)
    parser.add_argument("--tacgan_anchor_weight", type=float, default=0.03)
    parser.add_argument("--tacgan_calibrate_strength", type=float, default=0.04)
    parser.add_argument("--tacgan_w_weight", type=float, default=0.04)
    parser.add_argument("--gauss_std_scale", type=float, default=1.0)
    parser.add_argument("--vae_latent_dim", type=int, default=8)
    parser.add_argument("--vae_hidden_dim", type=int, default=256)
    parser.add_argument("--vae_epoch", type=int, default=70)
    parser.add_argument("--vae_lr", type=float, default=1e-3)
    parser.add_argument("--vae_kl_weight", type=float, default=0.05)
    parser.add_argument("--vae_batch_size", type=int, default=16)
    parser.add_argument("--vae_sample_scale", type=float, default=0.5)
    parser.add_argument("--tstr_train_cap_per_class", type=int, default=256)
    parser.add_argument("--tstr_test_cap_per_class", type=int, default=512)
    parser.add_argument("--tstr_rf_trees", type=int, default=300)


def _build_diagnosis_parser(subparsers):
    parser = subparsers.add_parser("diagnosis", help="Run fault diagnosis workflow")
    _add_common_task_args(
        parser,
        mode_default="plot",
        mode_choices=["train", "benchmark", "plot"],
        save_dir="./diagnosis/results/result",
        pic_root="./diagnosis/plot",
        primary_model="TransDCC",
    )
    parser.set_defaults(epoch=20, batch_size=32, feats_base=32, ratio=0.7, models="all")
    parser.add_argument("--trans_layers", type=int, default=2)
    parser.add_argument("--trans_heads", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--min_learning_rate", type=float, default=1e-5)
    parser.add_argument("--residual_dropout", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--split_mode", type=str, default="random", choices=["temporal", "random"])
    parser.add_argument("--split_gap", type=float, default=0.0)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--raw_noise_scale", type=float, default=0.3)
    parser.add_argument("--class_balance", type=str, default="loss", choices=["none", "loss", "sampler", "both"])
    parser.add_argument("--class_weight_power", type=float, default=1.0)
    parser.add_argument("--class_weight_clip", type=float, default=4.0)
    parser.add_argument("--benchmark_profile", type=str, default="challenge", choices=["easy", "challenge", "custom"])
    parser.add_argument("--multi_seed", action="store_true")
    #parser.add_argument("--seed_list", type=str, default="13,42,77,123,3407,15,32,57,103,3207")#"13,42,77,123,3407"
    parser.add_argument("--seed_list", type=str, default="42")  # "13,42,77,123,3407"


def build_parser():
    parser = argparse.ArgumentParser(description="Unified signal processing pipeline")
    subparsers = parser.add_subparsers(dest="task", required=True)
    _build_denoise_parser(subparsers)
    _build_repair_parser(subparsers)
    _build_augmentation_parser(subparsers)
    _build_diagnosis_parser(subparsers)
    return parser


RUNNERS = {
    "denoise": run_denoise,
    "repair": run_repair,
    "augmentation": run_augmentation,
    "diagnosis": run_diagnosis,
}


def main(argv=None):
    parser = build_parser()
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    RUNNERS[args.task](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
