# GPU_Performance_Predictions
Predict Graphics Performance Index as a regression task.

### Setup

Run directory setup script `setup.py`, which creates data directory; data must be downloaded from Kaggle and unzipped here, expecting `train.csv` and `test.csv`.

Create virtual env with `python -m venv .venv`, then `pip install -r requirements.txt`.

### Model

`python train.py` cross-validates, fits on all of `train.csv`, and writes `outputs/predictions.csv` (`id`, `gpi_value`). Code lives in `gpu_model.py`.

**Duplicate specs.** The 10,000 training rows hold only 3,313 unique specs, and rows with the same spec almost always share the same `gpi_value`. The model handles this in three ways:

- **Grouped CV.** Folds are split by spec (`GroupKFold`), so no validation spec appears in training. A random split would leak copies of a spec across folds and overstate accuracy.
- **Deduplicated training.** Each unique spec is trained on once (target = mean), so popular specs don't dominate the loss.
- **Exact lookup.** 79% of test rows have a spec seen in train. These get the mean training target for that spec, and only unseen specs go through XGBoost.

Other choices: the target is `log1p`-transformed, `int8_performance` and `multi_gpu` are dropped (always null), and a few ratio/product features are added (memory bandwidth, fp64/fp32, etc.). Missing values are left as NaN for XGBoost to route.

**Results notebook.** `notebooks/results.ipynb` plots duplicate-spec structure, the tensor-core vs legacy comparison, out-of-fold predicted vs actual, residuals, error breakdowns, the training curve, feature importance, the lookup-vs-model comparison, and the test prediction distributions. It also fits a random forest (median-imputed, with the same spec-grouped folds, deduplication, features and lookup as the XGBoost model) and compares the two. It re-runs the CV and fits itself (under a minute), so it does not depend on `train.py` having been run.

**CV results** (5-fold, validation specs unseen): RMSE 0.360, R² 0.996 per unique spec; RMSE 0.262, R² 0.998 weighted by row count. Hyperparameters were picked from a small search against this same CV, so treat these numbers as slightly optimistic.
