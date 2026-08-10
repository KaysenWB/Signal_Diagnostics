# Data format

The unified CLI expects a pickle file containing a Python list of four one-dimensional NumPy arrays:

```python
signals = [normal, inner_race, rolling_element, outer_race]
```

Each array is a continuous vibration signal. The pipeline divides it into non-overlapping fragments controlled by `--frag_len` (1024 samples by default).

The repository does not redistribute the archived experimental dataset. To check the installation and workflow without private data, generate an illustrative four-class dataset:

```bash
python scripts/make_demo_data.py
```

This writes `data/raw_data.pkl`. The synthetic signals are intended only for software testing; they are not a bearing benchmark and should not be used to validate scientific performance.

For denoising directly from MATLAB files, place `0_0.mat`, `21_1.mat`, `21_2.mat`, and `21_3.mat` in `data/denoise_mat/`, or pass a different directory with `--mat_root`.
