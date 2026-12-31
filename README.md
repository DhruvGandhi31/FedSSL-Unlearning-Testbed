# FedSSL Unlearning

**Does a client's influence survive federated unlearning more when training used unlabeled data?**

In semi-supervised federated learning, the shared model labels each client's unlabeled data. So what one client taught the model can end up in every other client's training, and removing that client may not remove its influence. This repo tests that in a small, controlled setup.

📄 **Full report: [report/main.pdf](report/main.pdf)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.png">
  <img src="docs/pipeline.png" alt="Client 0 holds 450 of the 500 class 0 labels and shapes the global model through FedAvg. The global model's pseudo-labels carry class 0 knowledge into the training of clients 1 to 9. Retrain, FedEraser and PGA then unlearn client 0, and each is scored by its forget gap: class 0 accuracy minus retrain's.">
</picture>

## Findings

In this setup, **yes**, if the remaining clients keep labeling their data with the original model.

![Forget gap by unlearning method, semi-supervised vs. supervised](report/figures/gap.png)

*Forget gap: class 0 accuracy minus that of a model retrained without client 0. Zero is perfect unlearning. Mean ± standard deviation over 3 seeds.*

| | Semi-supervised | Supervised |
|---|---|---|
| Before unlearning | **+0.208 ± 0.070** | −0.006 ± 0.042 |
| PGA, clients label with the original model | **+0.183 ± 0.012** | −0.005 ± 0.011 |
| PGA, no unlabeled data during recovery | +0.019 ± 0.086 | (never uses unlabeled data) |
| FedEraser, best variant | −0.268 ± 0.038 | −0.125 ± 0.023 |

- **Pseudo-labels spread the forgotten class.** Late in training, the semi-supervised model puts 816 confident class 0 labels on other clients' data (94% correct), against 142 for the retrained model.
- **The knowledge outlasts its source.** Without client 0, class 0 fades within one round in supervised training. In semi-supervised training it is still well above the retrained model after three or more rounds.
- **Who labels the data during unlearning appears to matter.** The original model gave the largest gap in every seed compared with a clean labeler or none. Three seeds support the direction but don't settle the size.
- **FedEraser forgets by damaging the model.** It loses 11 to 41 points of overall accuracy.

**Limits:** one dataset (CIFAR-10), one forgotten class, one data split and three seeds. The supervised models had already lost the class before unlearning, because client 0 was absent from the last rounds. The report covers this and the failed experiments along the way.

## Run it

Needs Python 3.10+ and a CUDA GPU. CIFAR-10 downloads on first use.

```
pip install -r requirements.txt
python -m pytest tests/ -q
python run.py --config configs/smoke.yaml        # quick end-to-end check
python run_final.py --seeds 0 1 2 --workers 3    # full experiment, about 10 h on an RTX 4060 laptop GPU
python -m analysis.main_figure                   # figures and tables for the report
```

`run_final.py` can be stopped with Ctrl+C; the same command continues from the last checkpoint.

To run one step by hand:

```
python run.py --config configs/excl_class_ssl.yaml --seed 0
python unlearn.py --run results/<name>/<run> --method retrain|federaser|pga --labeler current|original|retrain|none
```

## Layout

```
fedssl/       # data split, WRN-28-2, FixMatch, local training, FedAvg, unlearn/ (retrain, federaser, pga)
configs/      # excl_class_ssl and excl_class_sup differ only in lambda_u
run.py        # train one federated run
unlearn.py    # unlearn client 0 from a finished run
run_final.py  # the full experiment
analysis/     # figures and tables from results/
report/       # LaTeX source, figures and PDF
tests/
```
