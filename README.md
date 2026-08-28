# Cross-Hospital Generalization Test — Does Physics Survive a Domain Shift?

**A model was right almost as often in a new hospital's data as it was at home — and still became dangerously unreliable. Here's the difference between those two things, and why it matters.**

A model trained on one ECG dataset is tested zero-shot — no retraining, no fine-tuning — on a completely different one. Which features hold up, and which fall apart?

A follow-up to the [ECG Physics-Informed Anomaly Detection](../ecg-physics-informed-anomaly-detection) project, testing something almost no public ECG project reports: robustness across a real domain shift. Full pipeline: **Python → SQL → Power BI → a live API**.

## Why this project — and an honest note on the question being asked

This project does not introduce a new dataset-specific accuracy record — it asks a question that matters more to anyone actually deploying a model: **does this model work on data it has never seen, from a different hospital, device, and patient population?** Almost no public ECG project on Kaggle reports this. The result reported here is whichever way the data actually falls — the hypothesis (physics-informed features degrade less than classical statistical features) is stated up front and tested honestly, not assumed.

## Approach

1. Train the exact same feature-set comparison (classical → +RQA → +entropy → +physics-informed) from the original ECG project, on the **PTB Diagnostic ECG** dataset (source domain)
2. Fit the physics template (FitzHugh-Nagumo oscillator) **only** on PTB training-split normal beats
3. Apply the identical, frozen feature-extraction pipeline — same template, same definitions — to the **MIT-BIH Arrhythmia** dataset (target domain: different recording hardware and patient population), binarizing its 5-class labels to normal/abnormal
4. Evaluate the PTB-trained model on MIT-BIH **zero-shot**: no retraining, no fine-tuning, not even a re-fit scaler
5. Compare the relative AUC drop, feature set by feature set
6. Go beyond AUC: measure **calibration drift** (Brier score, reliability diagram) — a model can rank patients correctly while its predicted probabilities become unreliable in a new domain, a distinct failure mode that pure discrimination metrics miss
7. **Recalibrate with a small slice of target-domain data** (10% of MIT-BIH, no model retraining — only the probability mapping is refit) and measure the improvement on a held-out 90% split, turning "here's a problem" into "here's how much data it takes to fix it"
8. **Serve the recalibrated model as a live API** ([`05_api/`](05_api/)) — the piece that turns a notebook result into something callable from another system

## Results

Run on a balanced subsample of 1,500 beats/class from each dataset (PTB source, MIT-BIH target):

| Feature set | PTB in-domain AUC | MIT-BIH zero-shot AUC | Relative drop |
|---|---|---|---|
| Classical only | 0.823 | 0.667 | **18.9%** |
| Classical + RQA | 0.876 | 0.605 | 30.9% |
| Classical + RQA + Entropy | 0.902 | 0.618 | 31.5% |
| Full (+ Physics-informed) | 0.910 | 0.623 | 31.5% |

**Core question answered — hypothesis refuted, honestly reported:** the physics-informed feature set did *not* degrade less than classical-only features under the domain shift. It was the opposite: the simplest feature set (classical statistics only) generalized best, while every added layer of dataset-tuned complexity (RQA thresholds, entropy, the physics-model residual — all fit against PTB's specific signal characteristics) degraded *more* on MIT-BIH. This matches a documented pattern in clinical ML research: added domain-specific complexity does not reliably outperform simpler models under distribution shift.

**Zero-shot AUC 95% bootstrap CI:** [0.605, 0.643] (full model, on MIT-BIH).

**Calibration drift (beyond AUC):** the full model's predicted probabilities became substantially less trustworthy under the domain shift, even though AUC only dropped moderately — Brier score rose from **0.129** (PTB, in-domain) to **0.277** (MIT-BIH, zero-shot), a **+115% relative degradation**. This is the clearest finding in the whole project: a model can keep *ranking* patients reasonably well while its *probabilities* become unreliable in a new domain — exactly the failure mode raw AUC comparisons miss.

**Recalibration:** refitting only the probability mapping (not the model) using 300 MIT-BIH examples (10%), evaluated on the held-out 2,700 examples the recalibration never saw, improved the Brier score from 0.274 to 0.242 — an **11.8% improvement** from a small amount of target-domain data and zero model retraining.

![Hypothesis Test](screenshots/sql_hypothesis_test.png)
![Calibration Drift](screenshots/sql_calibration_drift.png)
![Recalibration Fix](screenshots/sql_recalibration_fix.png)
![Calibration Diagram](screenshots/calibration_diagram.png)

## Datasets

Both from the Kaggle mirror [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) — not included in this repo:
- `ptbdb_normal.csv`, `ptbdb_abnormal.csv` (source domain — PTB Diagnostic ECG)
- `mitbih_train.csv`, `mitbih_test.csv` (target domain — MIT-BIH Arrhythmia, originally 5-class, binarized to normal vs. abnormal here)

Download and place all four files in `./data/` before running.

## Setup

```bash
pip install -r requirements.txt
python generalization_test.py
```

Produces `final_results.txt` and `generalization_project.db`.

> Local working folders are named `01_python/`, `02_sql/`, `03_powerbi/`. When pushing to GitHub, place their contents directly under `generalization_test.py`, `sql/`, `powerbi/` (drop the numeric prefixes). Do not include `04_content/` (personal content drafts) in the repo.

## Repository structure

```
├── generalization_test.py
├── sql/
│   └── sql_learning_queries.sql
├── powerbi/
│   └── powerbi_setup_guide.md
├── api/
│   ├── app.py
│   └── README.md
├── screenshots/
├── requirements.txt
├── .gitignore
└── README.md
```

## Skills demonstrated

- Rigorous zero-shot / out-of-distribution model evaluation — not just a single train/test split
- Reusable, dataset-agnostic feature engineering pipeline (identical functions applied to two structurally different datasets)
- Framing a technical result (AUC drop) as an answer to a real deployment question ("will this work on our data?")
- Recalibration under distribution shift with minimal target-domain data
- Serving a trained model as a live API (FastAPI) — deployment, not just analysis
- Full analytics pipeline: Python → SQL (SQLite) → Power BI

## Author

Mohadeseh Mokhtari — Moha Data Lab | AI & Data Consultant, Healthcare AI & SciML
