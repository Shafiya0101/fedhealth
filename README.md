<div align="center">

# 🫀 FedHealth

### Federated Learning for Heart-Disease Risk Prediction

*Multiple hospitals train risk models on their own patients and share only model parameters — never records.*

[![CI](https://github.com/your-username/fedhealth/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/fedhealth/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

FedHealth simulates a **federated healthcare environment**. Two or more hospitals
independently train a heart-disease risk classifier on their own patient population.
Instead of pooling sensitive records into one place, they exchange only **model
parameters**, which a central server combines with **Federated Averaging (FedAvg)**
into a single, stronger global model.

The project ships three ways to explore it:

| | What | Where |
|---|---|---|
| 🖥️ | **Interactive Streamlit app** with a polished UI | [`app/streamlit_app.py`](app/streamlit_app.py) |
| 📓 | **Step-by-step notebook** walkthrough | [`notebooks/federated_learning_walkthrough.ipynb`](notebooks/federated_learning_walkthrough.ipynb) |
| ⌨️ | **CLI experiment runner** | [`scripts/run_experiments.py`](scripts/run_experiments.py) |

<div align="center">
<img src="assets/screenshot.png" alt="FedHealth app" width="80%">
</div>

---

## ✨ Features

- **Realistic clinical schema** — uses the standard UCI/Kaggle heart-disease features (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `thalach`, `exang`, `oldpeak`).
- **Bring your own data** — drop in a real `heart.csv`, or use the built-in reproducible synthetic generator.
- **Configurable federation** — number of hospitals, IID vs. non-IID splits, size-weighted FedAvg, rounds, local epochs, learning rate.
- **Three baselines side by side** — each hospital alone, the federated global model, and a centralized "pool everything" upper bound.
- **Live training UI** — convergence curves, per-hospital profiles, and metric cards update as the federation trains.
- **Tested** — a `pytest` suite and GitHub Actions CI.

---

## 🚀 Quick start

```bash
git clone https://github.com/your-username/fedhealth.git
cd fedhealth

python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

# launch the app
streamlit run app/streamlit_app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`),
set your parameters in the sidebar, and press **Run simulation**.

### Run the experiments from the terminal

```bash
python -m scripts.run_experiments                 # synthetic data
python -m scripts.run_experiments --csv heart.csv # your own data
```

### Use the library directly

```python
import fedhealth as fh

df     = fh.load_heart(n=2000)          # or fh.load_heart(csv_path="heart.csv")
splits = fh.prepare_splits(df)

# split the training data across 3 hospitals (IID)
parts  = fh.split_iid(splits.X_train, splits.y_train, k=3)

# federate
result = fh.run_federated(parts, splits.X_test, splits.y_test,
                          fh.FLConfig(rounds=15, local_epochs=3))
print(result.final_acc, result.final_auc)
```

---

## 🧪 How it works

Federated Averaging, each communication round:

1. **Broadcast** — the server sends the current global weights to every hospital.
2. **Local training** — each hospital trains on its *own* patients (`client_update`).
3. **Aggregate** — the server averages the returned weights, optionally weighted by each hospital's dataset size (`server_aggregate`).
4. **Repeat** for the configured number of rounds.

```
        ┌───────────── global model ─────────────┐
        │                                          │
   broadcast weights                          averaged weights
        │                                          ▲
        ▼                                          │
  ┌──────────┐   ┌──────────┐   ┌──────────┐       │
  │Hospital 1│   │Hospital 2│   │Hospital 3│  ── local training ──┘
  │ (private │   │ (private │   │ (private │
  │  data)   │   │  data)   │   │  data)   │
  └──────────┘   └──────────┘   └──────────┘
```

The model itself is a small PyTorch MLP suited to tabular clinical features
(`fedhealth/model.py`).

---

## 📊 Example results

A representative synthetic run (your numbers will vary with seed and settings):

| Setting | Accuracy | ROC-AUC |
|---|---|---|
| Best single hospital (local only) | ~0.66 | ~0.70 |
| **Federated (FedAvg)** | **~0.72** | **~0.74** |
| Centralized (all data pooled) | ~0.72 | ~0.73 |

<div align="center">
<img src="assets/screenshot_results.png" alt="FedHealth results view" width="80%">
</div>

**Takeaways**

- **Federation helps each hospital.** The shared model beats any hospital training alone and approaches the centralized upper bound — *without records ever leaving a site*.
- **More hospitals → more effective data.** Splitting the same data across more sites keeps the global model strong; in practice, more hospitals means more total data, which helps further.
- **Non-IID is the real challenge.** When hospitals serve very different populations, naive FedAvg degrades and converges more noisily — motivating methods like FedProx, per-site personalization, feature harmonization, and cross-site fairness audits.

---

## 🗂️ Project structure

```
fedhealth/
├── app/
│   └── streamlit_app.py        # interactive UI
├── fedhealth/                  # core library
│   ├── data.py                 # dataset loading + preprocessing
│   ├── model.py                # tabular MLP
│   └── federated.py            # FedAvg, splits, experiment drivers
├── notebooks/
│   └── federated_learning_walkthrough.ipynb
├── scripts/
│   └── run_experiments.py      # CLI experiment runner
├── tests/
│   └── test_fedhealth.py
├── assets/                     # screenshots
├── sample_heart.csv            # tiny example upload
├── requirements.txt
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

## 📥 Using real data

The Kaggle datasets
([heart disease](https://www.kaggle.com/code/farzadnekouei/heart-disease-prediction),
[diabetes](https://www.kaggle.com/code/mvanshika/diabetes-prediction)) require a login,
so the repo defaults to a synthetic dataset that mirrors the standard schema.
To use real data, download a `heart.csv` with the columns above plus a `target`
column, then either upload it in the app or pass `--csv heart.csv` to the CLI.

---

## 🧫 Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

---

## ⚠️ Disclaimer

This is an **educational project**, not a medical device. Results on synthetic data
are illustrative. Sharing model parameters is more private than sharing raw records,
but parameters/gradients can still leak information — production federated systems add
**secure aggregation** and/or **differential privacy**.

---

## 📄 License

[MIT](LICENSE)
