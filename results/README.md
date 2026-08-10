# Curated reference results

These tables and figures were selected from the complete archived experiments in `Sounds_zj`. They document the behavior of the current codebase but are not associated with a peer-reviewed publication.

| File | Contents |
| --- | --- |
| `augmentation_metrics.csv` | MMD, diversity/balance gaps, and train-on-synthetic-test-on-real (TSTR) metrics |
| `denoise_metrics.csv` | MSE, RMSE, SNR, and NMSE overall and by bearing state |
| `repair_metrics.csv` | NMSE, NMAE, SI-SNR, damaged-signal SNR, and reconstructed-signal SNR at a 40% missing ratio |
| `repair_missing_ratio_sweep.csv` | Repair performance from 0% to 90% missing samples |
| `diagnosis_metrics.csv` | Accuracy, macro F1, macro precision/recall, and Cohen's kappa |
| `diagnosis_multi_seed_metrics.csv` | Repeated fault-diagnosis runs across random seeds |
| `condition_transfer_*.csv` | Cross-speed transfer results for unseen target conditions |
| `inference_benchmark.csv` | CPU latency, parameter counts, and estimated FP32 model size |

Metric directions:

- Lower is better: MMD, diversity gap, balance gap, MSE, RMSE, NMSE, NMAE.
- Higher is better: SNR, SI-SNR, accuracy, F1, precision, recall, and kappa.

Latency is hardware- and software-dependent. The included inference values are reference measurements from the archived environment and should be remeasured on the target machine with:

```bash
python analysis_outputs/inference_benchmark.py
```
