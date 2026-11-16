<div align="center">

# *Aligned*, *Conflicting*, or *Unspecified*?

### A Diagnostic Benchmark for Multimodal Time Series Forecasting

[![arXiv](https://img.shields.io/badge/arXiv-2611.17680-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.17680)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ACU--Bench-FFD21E)](https://huggingface.co/datasets/WANG12022/ACU-Bench)
![Venue](https://img.shields.io/badge/IEEE%20AIoT%202026-Workshop-00629B?logo=ieee&logoColor=white)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-2%20Tesla%20T4-76B900?logo=nvidia&logoColor=white)

[Paper](https://arxiv.org/abs/2611.17680) · [HF Paper Page](https://huggingface.co/papers/2611.17680) · [Dataset](#dataset) · [🤗 HF Dataset](https://huggingface.co/datasets/WANG12022/ACU-Bench) · [Run](#run) · [Citation](#citation)

</div>

## Dataset

`dataset.jsonl` holds **1,762 text–window pairs** over **1,396 numerical windows**. Each pair has 96 historical observations, one text, and 12 future observations.

The dataset is also on the Hugging Face Hub at [WANG12022/ACU-Bench](https://huggingface.co/datasets/WANG12022/ACU-Bench):

```python
from datasets import load_dataset

ds = load_dataset("WANG12022/ACU-Bench", split="test")
```

<p align="center">
  <img src="figures/exp.png" width="100%" alt="Text–window examples from Weather, Finance, and Wikipedia">
</p>

<div align="center">

| Domain | Variables | Windows | *Aligned* | *Conflicting* | *Unspecified* | Pairs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Weather | 5 | 401 | 201 | 165 | 401 | 767 |
| Finance | 64 | 519 | 270 | 249 | – | 519 |
| Wikipedia | 445 | 476 | – | – | 476 | 476 |
| **Total** | **514** | **1,396** | **471** | **414** | **877** | **1,762** |

</div>

## Run

> [!NOTE]
> Requires Linux, Python 3.11, and exactly two NVIDIA Tesla T4 GPUs.

**1. Set up the environments**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/setup_environment.py gpu
.venv/bin/python scripts/setup_environment.py timebraid
```

**2. Run all six models and score them**

```bash
./run.sh outputs results
```

Tables are written to `results/benchmark_results.md` and `results/benchmark_results.tex`. Rerun the same command to resume after an interruption.

## Citation

If you find ACU-Bench useful, please cite our paper:

```bibtex
@article{wang2026aligned,
  title   = {Aligned, Conflicting, or Unspecified? A Diagnostic Benchmark for Multimodal Time Series Forecasting},
  author  = {Wang, Xintong and Nan, Haihan and Li, Ruidong},
  journal = {arXiv preprint arXiv:2611.17680},
  year    = {2026}
}
```
