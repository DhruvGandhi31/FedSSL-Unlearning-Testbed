<div align="center">

# FedSSL Unlearning

### Does unlabeled data make a client harder to forget?

Measuring how pseudo-labels keep a departed client's influence alive in federated learning.

[![Report](https://img.shields.io/badge/report-PDF-bf4520?style=for-the-badge)](report/main.pdf)
[![Python](https://img.shields.io/badge/python-3.10+-3776ab?style=for-the-badge&logo=python&logoColor=white)](#-run-it)
[![PyTorch](https://img.shields.io/badge/pytorch-CUDA-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![Dataset](https://img.shields.io/badge/dataset-CIFAR--10-4f5d75?style=for-the-badge)](fedssl/data.py)
[![Model](https://img.shields.io/badge/model-WRN--28--2-4f5d75?style=for-the-badge)](fedssl/models.py)

<img src="https://skillicons.dev/icons?i=py,pytorch,latex" alt="Python, PyTorch and LaTeX" height="48">

[Findings](#-findings) · [Demo](#-demo) · [Run it](#-run-it) · [Layout](#-layout) · [Prior work](docs/related_work.md) · [Analysis plan](docs/analysis_plan.md)

</div>

---

In semi-supervised federated learning, the shared model labels each client's unlabeled data. So what one client taught the model can end up in every other client's training, and removing that client may not remove its influence. This repo tests that in a small, controlled setup.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.png">
  <img src="docs/pipeline.png" width="900" alt="Client 0 holds 450 of the 500 class 0 labels and shapes the global model through FedAvg. The global model's pseudo-labels carry class 0 knowledge into the training of clients 1 to 9. Retrain, FedEraser and PGA then unlearn client 0, and each is scored by its forget gap: class 0 accuracy minus retrain's.">
</picture>
</div>

## 🔍 Findings

In this setup, **yes**, if the remaining clients keep labeling their data with the original model.

<div align="center">

| Forget gap (0 = perfect unlearning) | Semi-supervised | Supervised |
|:---|:---:|:---:|
| Before unlearning | **+0.208 ± 0.070** | −0.006 ± 0.042 |
| PGA, clients label with the original model | **+0.183 ± 0.012** | −0.005 ± 0.011 |
| PGA, no unlabeled data during recovery | +0.019 ± 0.086 | (never uses unlabeled data) |
| FedEraser, best variant | −0.268 ± 0.038 | −0.125 ± 0.023 |

<sub>Class 0 accuracy minus that of a model retrained without client 0. Mean ± standard deviation over 3 seeds.</sub>

</div>

- **Pseudo-labels spread the forgotten class.** Late in training, the semi-supervised model puts 816 confident class 0 labels on other clients' data (94% correct), against 142 for the retrained model.
- **The knowledge outlasts its source.** Without client 0, class 0 fades within one round in supervised training. In semi-supervised training it is still well above the retrained model after three or more rounds.
- **Who labels the data during unlearning appears to matter.** The original model gave the largest gap in every seed compared with a clean labeler or none. Three seeds support the direction but don't settle the size.
- **FedEraser forgets by damaging the model.** It loses 11 to 41 points of overall accuracy.

> [!NOTE]
> **Limits:** one dataset, one forgotten class, one data split and three seeds. The supervised models had already lost the class before unlearning, because client 0 was absent from the last rounds. More seeds, new data splits and a direct causal test are planned in [docs/analysis_plan.md](docs/analysis_plan.md).

## 📊 Demo

What the experiment shows, in three plots. All are generated from the run logs by `analysis/main_figure.py`.

<div align="center">

<img src="report/figures/gap.png" width="860" alt="Bar chart of the forget gap for each unlearning method, semi-supervised in blue and supervised in orange, with one dot per seed">

**After unlearning:** how much of the forgotten class is left, by method

<table>
<tr>
<td width="50%" align="center"><img src="report/figures/persistence.png" alt="Class 0 accuracy against rounds since client 0 last took part, for semi-supervised and supervised training"></td>
<td width="50%" align="center"><img src="report/figures/recovery.png" alt="Class 0 accuracy through the stages of PGA and its five recovery rounds, by which model labels the data"></td>
</tr>
<tr>
<td align="center"><b>During training:</b> the class fades slowly with unlabeled data, at once without it</td>
<td align="center"><b>During recovery:</b> the class looks forgotten, then comes back</td>
</tr>
</table>

</div>

## 🚀 Run it

Needs Python 3.10+ and a CUDA GPU. CIFAR-10 downloads on first use. The experiments ran on one laptop GPU with 8 GB of memory.

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
python run.py --config configs/smoke.yaml    # quick end-to-end check
python run_final.py                          # every experiment, with progress bars
python -m analysis.main_figure               # figures and tables for the report
```

`run_final.py` can be stopped with Ctrl+C; the same command continues from the last checkpoint. Use `--stages` to run only part of it.

<details>
<summary><b>Run one step by hand</b></summary>

```bash
python run.py --config configs/excl_class_ssl.yaml --seed 0
python unlearn.py --run results/<name>/<run> --method pga --labeler original
```

| Option | Choices |
|:---|:---|
| `--method` | `retrain`, `federaser`, `pga` |
| `--labeler` (who labels the data while unlearning) | `current`, `original`, `filtered`, `unfiltered`, `retrain`, `none` |

</details>

## 🗂 Layout

```text
fedssl/       data split, WRN-28-2, FixMatch, local training, FedAvg, unlearn/ (retrain, federaser, pga)
configs/      one YAML per experiment; the arms differ in a single training setting
run.py        train one federated run
unlearn.py    unlearn client 0 from a finished run
run_final.py  every experiment, resumable
analysis/     figures and tables from results/
report/       LaTeX source, figures and PDF
docs/         analysis plan, prior work, diagram
tests/
```
