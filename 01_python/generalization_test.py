"""
Cross-Hospital Generalization Test — Does Physics Survive a Domain Shift?
Moha Data Lab

CORE QUESTION: a model trained on one ECG dataset (PTB Diagnostic ECG) is
tested zero-shot (no retraining at all) on a completely different ECG
dataset (MIT-BIH Arrhythmia) — different recording hardware, different
patient population, different sampling conditions. Which features hold up,
and which fall apart?

HYPOTHESIS (not assumed true — this script tests it): classical statistical
features (mean, std, skew, spectral energy...) are tuned to the specific
noise/scale characteristics of the training dataset and should degrade more
under a domain shift. A physics-informed feature (residual against a fitted
FitzHugh-Nagumo oscillator) is measuring something about the underlying
physiology, not dataset-specific statistics, and may degrade less.

DATA SOURCE (download separately, not included in this repo):
Kaggle "ECG Heartbeat Categorization Dataset" (shayanfazeli/heartbeat)
https://www.kaggle.com/datasets/shayanfazeli/heartbeat
This single Kaggle dataset conveniently contains BOTH:
  - ptbdb_normal.csv, ptbdb_abnormal.csv   (source domain — same as the
    original ECG project)
  - mitbih_train.csv, mitbih_test.csv      (target domain — different
    hospital/recording setup, originally 5-class, binarized here to
    normal (class 0) vs abnormal (classes 1-4))
Both are already in the same 187-column-per-beat format, so no separate
signal-processing pipeline is needed for the second dataset.

Put all four CSVs in ./data/
"""

import os
import math
import numpy as np
import pandas as pd
import sqlite3
from datetime import datetime

from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
DATA_DIR = './data'
N_PER_CLASS = 1500   # cap per class per dataset, same as the original ECG project

# ============================================================================
# Shared feature-extraction functions (reused for BOTH datasets — this is
# the whole point: identical feature definitions, different data)
# ============================================================================

def extract_classical_features(signals):
    feats = pd.DataFrame({
        'mean': signals.mean(axis=1),
        'std': signals.std(axis=1),
        'skew': skew(signals, axis=1),
        'kurtosis': kurtosis(signals, axis=1),
        'max': signals.max(axis=1),
        'min': signals.min(axis=1),
        'range': signals.max(axis=1) - signals.min(axis=1),
    })
    freqs = rfftfreq(signals.shape[1])
    fft_mag = np.abs(rfft(signals, axis=1))
    dominant_freq = freqs[np.argmax(fft_mag, axis=1)]
    spectral_energy = (fft_mag ** 2).sum(axis=1)
    feats['dominant_freq'] = dominant_freq
    feats['spectral_energy'] = spectral_energy
    return feats


def recurrence_features(x, embed_dim=3, delay=2, threshold_frac=0.15):
    n = len(x) - (embed_dim - 1) * delay
    if n < 10:
        return dict(RR=np.nan, DET=np.nan, LAM=np.nan, ENTR=np.nan)
    emb = np.array([x[i:i + embed_dim * delay:delay] for i in range(n)])
    dists = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=-1)
    threshold = threshold_frac * dists.max()
    R = (dists <= threshold).astype(int)
    RR = R.mean()
    diag_lengths = []
    for k in range(-n + 1, n):
        diag = np.diagonal(R, offset=k)
        run = 0
        for v in diag:
            if v == 1:
                run += 1
            elif run > 0:
                diag_lengths.append(run)
                run = 0
        if run > 0:
            diag_lengths.append(run)
    diag_lengths = np.array([d for d in diag_lengths if d >= 2])
    DET = diag_lengths.sum() / R.sum() if R.sum() > 0 else 0
    LAM = DET  # simplified vertical-line proxy, consistent with the ECG project
    if len(diag_lengths) > 0:
        p = np.bincount(diag_lengths)[2:]
        p = p[p > 0] / p.sum()
        ENTR = -np.sum(p * np.log(p))
    else:
        ENTR = 0
    return dict(RR=RR, DET=DET, LAM=LAM, ENTR=ENTR)


def extract_rqa_features(signals):
    rows = [recurrence_features(row) for row in signals]
    return pd.DataFrame(rows)


def sample_entropy(x, m=2, r=0.2):
    r = r * np.std(x)
    n = len(x)
    def _count(m):
        templates = np.array([x[i:i + m] for i in range(n - m)])
        c = 0
        for i in range(len(templates)):
            dists = np.max(np.abs(templates - templates[i]), axis=1)
            c += np.sum(dists <= r) - 1
        return c
    b = _count(m)
    a = _count(m + 1)
    if b == 0 or a == 0:
        return 0.0
    return -np.log(a / b)


def permutation_entropy(x, order=3, delay=1):
    n = len(x)
    permutations = []
    for i in range(n - (order - 1) * delay):
        window = x[i:i + order * delay:delay]
        permutations.append(tuple(np.argsort(window)))
    _, counts = np.unique(permutations, axis=0, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log(probs)) / np.log(math.factorial(order))


def extract_entropy_features(signals):
    rows = []
    for row in signals:
        rows.append({
            'sample_entropy': sample_entropy(row),
            'permutation_entropy': permutation_entropy(row),
        })
    return pd.DataFrame(rows)


def fitzhugh_nagumo(t, y, a, b, tau, I):
    v, w = y
    dv = v - v**3 / 3 - w + I
    dw = (v + a - b * w) / tau
    return [dv, dw]


def fit_fhn_template(template_signal, t_eval):
    def residuals(params):
        a, b, tau, I = params
        sol = solve_ivp(fitzhugh_nagumo, (t_eval[0], t_eval[-1]), (-1.0, 1.0),
                         t_eval=t_eval, args=(a, b, tau, I), method='RK45')
        if not sol.success:
            return np.full_like(template_signal, 1e3)
        return sol.y[0] - template_signal
    result = least_squares(residuals, x0=[0.7, 0.8, 12.5, 0.5],
                            bounds=([-50, -50, 0.01, -50], [50, 50, 50, 50]))
    return result.x


def simulate_fhn(params, t_eval):
    a, b, tau, I = params
    sol = solve_ivp(fitzhugh_nagumo, (t_eval[0], t_eval[-1]), (-1.0, 1.0),
                     t_eval=t_eval, args=(a, b, tau, I), method='RK45')
    return sol.y[0] if sol.success else np.full_like(t_eval, np.nan)


def extract_physics_features(signals, fhn_params, t_eval):
    simulated = simulate_fhn(fhn_params, t_eval)
    residuals = np.mean((signals - simulated) ** 2, axis=1)
    return pd.DataFrame({'fhn_model_residual': residuals})


def load_beat_csv(path, label_col_is_last=True):
    df = pd.read_csv(path, header=None)
    if label_col_is_last:
        signals = df.iloc[:, :-1].values
        labels = df.iloc[:, -1].values
    return signals, labels


def subsample(signals, labels, n_per_class, random_state=RANDOM_STATE):
    rng = np.random.RandomState(random_state)
    idx_keep = []
    for c in np.unique(labels):
        idx_c = np.where(labels == c)[0]
        n = min(n_per_class, len(idx_c))
        idx_keep.extend(rng.choice(idx_c, n, replace=False))
    idx_keep = np.array(idx_keep)
    rng.shuffle(idx_keep)
    return signals[idx_keep], labels[idx_keep]


def build_all_features(signals, fhn_params, t_eval):
    classical = extract_classical_features(signals)
    rqa = extract_rqa_features(signals)
    entropy = extract_entropy_features(signals)
    physics = extract_physics_features(signals, fhn_params, t_eval)
    return {
        'Classical only': classical,
        'Classical + RQA': pd.concat([classical, rqa], axis=1),
        'Classical + RQA + Entropy': pd.concat([classical, rqa, entropy], axis=1),
        'Full (+ Physics-informed)': pd.concat([classical, rqa, entropy, physics], axis=1),
    }


# ============================================================================
# STEP 1 — Load the SOURCE domain (PTB) and build the physics template from
# its training-split normal beats only (same leakage-safe approach as the
# original ECG project)
# ============================================================================
print("=" * 70)
print("STEP 1: Loading source domain — PTB Diagnostic ECG")
print("=" * 70)

ptb_normal, _ = load_beat_csv(os.path.join(DATA_DIR, 'ptbdb_normal.csv'))
ptb_abnormal, _ = load_beat_csv(os.path.join(DATA_DIR, 'ptbdb_abnormal.csv'))
ptb_signals = np.vstack([ptb_normal, ptb_abnormal])
ptb_labels = np.concatenate([np.zeros(len(ptb_normal)), np.ones(len(ptb_abnormal))])
ptb_signals, ptb_labels = subsample(ptb_signals, ptb_labels, N_PER_CLASS)
print(f"PTB (source): {len(ptb_signals)} beats, "
      f"{int(ptb_labels.sum())} abnormal / {int((1 - ptb_labels).sum())} normal")

ptb_train_idx, ptb_test_idx = train_test_split(
    np.arange(len(ptb_signals)), test_size=0.25, random_state=RANDOM_STATE,
    stratify=ptb_labels
)

t_eval = np.linspace(0, 1, ptb_signals.shape[1])
template = ptb_signals[ptb_train_idx][ptb_labels[ptb_train_idx] == 0].mean(axis=0)
print("Fitting FitzHugh-Nagumo template to PTB training-set normal beats...")
fhn_params = fit_fhn_template(template, t_eval)
print(f"Fitted params: a={fhn_params[0]:.3f}, b={fhn_params[1]:.3f}, "
      f"tau={fhn_params[2]:.3f}, I={fhn_params[3]:.3f}")

# ============================================================================
# STEP 2 — Load the TARGET domain (MIT-BIH), binarize its 5-class label
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: Loading target domain — MIT-BIH Arrhythmia")
print("=" * 70)

mitbih_train, mitbih_train_labels = load_beat_csv(os.path.join(DATA_DIR, 'mitbih_train.csv'))
mitbih_test, mitbih_test_labels = load_beat_csv(os.path.join(DATA_DIR, 'mitbih_test.csv'))
mit_signals = np.vstack([mitbih_train, mitbih_test])
mit_labels_raw = np.concatenate([mitbih_train_labels, mitbih_test_labels])
# binarize: class 0 = normal, classes 1-4 = abnormal (matches PTB's framing)
mit_labels = (mit_labels_raw != 0).astype(float)
mit_signals, mit_labels = subsample(mit_signals, mit_labels, N_PER_CLASS)
print(f"MIT-BIH (target): {len(mit_signals)} beats, "
      f"{int(mit_labels.sum())} abnormal / {int((1 - mit_labels).sum())} normal")
print("NOTE: MIT-BIH beats are 187 samples/beat, same format as PTB in this "
      "Kaggle release — if your files differ in length, resample before use.")

# ============================================================================
# STEP 3 — Build all four feature sets for BOTH datasets, using the SAME
# PTB-fitted physics template for both (this is the critical design choice:
# we are testing whether ONE template, fit only on PTB, still measures
# something meaningful on a completely different dataset)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: Building features for both datasets (identical definitions)")
print("=" * 70)

ptb_features = build_all_features(ptb_signals, fhn_params, t_eval)
mit_features = build_all_features(mit_signals, fhn_params, t_eval)
print("Done. Same feature functions and the same physics template applied to both.")

# ============================================================================
# STEP 4 — In-domain PTB performance (train + test both on PTB) — this is
# the reference point ("how good is each feature set on the data it was
# tuned on")
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: In-domain performance on PTB (reference)")
print("=" * 70)

in_domain_results = []
fitted = {}
for name, feats in ptb_features.items():
    X = feats.fillna(0).values
    X_train, X_test = X[ptb_train_idx], X[ptb_test_idx]
    y_train, y_test = ptb_labels[ptb_train_idx], ptb_labels[ptb_test_idx]
    scaler = StandardScaler().fit(X_train)
    clf = RandomForestClassifier(n_estimators=200, max_depth=8,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    clf.fit(scaler.transform(X_train), y_train)
    proba = clf.predict_proba(scaler.transform(X_test))[:, 1]
    auc_in_domain = roc_auc_score(y_test, proba)
    in_domain_results.append({'feature_set': name, 'ptb_in_domain_auc': auc_in_domain})
    fitted[name] = (clf, scaler)
    print(f"  {name}: in-domain (PTB) AUC = {auc_in_domain:.4f}")

# ============================================================================
# STEP 5 — Zero-shot evaluation on MIT-BIH: apply the PTB-trained model
# DIRECTLY, no retraining, no fine-tuning, not even re-fitting the scaler.
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Zero-shot evaluation on MIT-BIH (no retraining)")
print("=" * 70)

zero_shot_results = []
for name, feats in mit_features.items():
    clf, scaler = fitted[name]
    X_mit = feats.fillna(0).values
    proba_mit = clf.predict_proba(scaler.transform(X_mit))[:, 1]
    auc_zero_shot = roc_auc_score(mit_labels, proba_mit)
    zero_shot_results.append({'feature_set': name, 'mitbih_zero_shot_auc': auc_zero_shot})
    print(f"  {name}: zero-shot (MIT-BIH) AUC = {auc_zero_shot:.4f}")

# ============================================================================
# STEP 6 — The core comparison: relative AUC drop per feature set. This is
# the headline result of the whole project.
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: Relative performance drop across the domain shift")
print("=" * 70)

comparison_df = pd.merge(
    pd.DataFrame(in_domain_results), pd.DataFrame(zero_shot_results), on='feature_set'
)
comparison_df['absolute_drop'] = (
    comparison_df['ptb_in_domain_auc'] - comparison_df['mitbih_zero_shot_auc']
)
comparison_df['relative_drop_pct'] = (
    100 * comparison_df['absolute_drop'] / comparison_df['ptb_in_domain_auc']
)
comparison_df = comparison_df.sort_values('relative_drop_pct')
print(comparison_df.to_string(index=False))

full_row = comparison_df[comparison_df['feature_set'] == 'Full (+ Physics-informed)']
classical_row = comparison_df[comparison_df['feature_set'] == 'Classical only']
if len(full_row) and len(classical_row):
    print(f"\nClassical-only relative drop: {classical_row['relative_drop_pct'].values[0]:.1f}%")
    print(f"Full (+physics) relative drop: {full_row['relative_drop_pct'].values[0]:.1f}%")

# ============================================================================
# STEP 7 — Bootstrap confidence interval on the full model's zero-shot AUC
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: Bootstrap CI on full-model zero-shot AUC")
print("=" * 70)

clf_full, scaler_full = fitted['Full (+ Physics-informed)']
X_mit_full = mit_features['Full (+ Physics-informed)'].fillna(0).values
proba_mit_full = clf_full.predict_proba(scaler_full.transform(X_mit_full))[:, 1]

rng = np.random.RandomState(RANDOM_STATE)
boot_aucs = []
for _ in range(500):
    idx = rng.randint(0, len(mit_labels), len(mit_labels))
    if len(np.unique(mit_labels[idx])) < 2:
        continue
    boot_aucs.append(roc_auc_score(mit_labels[idx], proba_mit_full[idx]))
ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])
print(f"Zero-shot AUC 95% bootstrap CI: [{ci_low:.4f}, {ci_high:.4f}]")

fpr_ptb, tpr_ptb, _ = roc_curve(
    ptb_labels[ptb_test_idx],
    clf_full.predict_proba(scaler_full.transform(
        ptb_features['Full (+ Physics-informed)'].fillna(0).values[ptb_test_idx]
    ))[:, 1]
)
fpr_mit, tpr_mit, _ = roc_curve(mit_labels, proba_mit_full)

with open('final_results.txt', 'w') as f:
    f.write("Cross-Hospital Generalization Test — Results\n")
    f.write("=" * 50 + "\n\n")
    f.write(comparison_df.to_string(index=False) + "\n\n")
    f.write(f"Zero-shot AUC 95% bootstrap CI: [{ci_low:.4f}, {ci_high:.4f}]\n")
print("\nSaved final_results.txt")

# ============================================================================
# STEP 8 — Calibration drift. AUC only measures ranking/discrimination — a
# model can rank patients correctly while its predicted PROBABILITIES become
# unreliable in a new domain (e.g. it says "30% risk" when the true rate is
# actually 60%). This is a distinct, clinically important failure mode that
# a pure AUC comparison misses entirely, and it's what current clinical-AI
# literature flags as a primary risk under domain/distribution shift.
# ============================================================================
print("\n" + "=" * 70)
print("STEP 8: Calibration drift — PTB (in-domain) vs MIT-BIH (zero-shot)")
print("=" * 70)

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

proba_ptb_full = clf_full.predict_proba(scaler_full.transform(
    ptb_features['Full (+ Physics-informed)'].fillna(0).values[ptb_test_idx]
))[:, 1]
y_ptb_test = ptb_labels[ptb_test_idx]

brier_ptb = brier_score_loss(y_ptb_test, proba_ptb_full)
brier_mit = brier_score_loss(mit_labels, proba_mit_full)
print(f"Brier score — PTB (in-domain):    {brier_ptb:.4f}  (lower is better-calibrated)")
print(f"Brier score — MIT-BIH (zero-shot): {brier_mit:.4f}")
print(f"Calibration got {'WORSE' if brier_mit > brier_ptb else 'better or unchanged'} "
      f"under the domain shift ({100 * (brier_mit - brier_ptb) / brier_ptb:+.1f}% relative change).")

# reliability diagram points: predicted probability vs observed frequency,
# binned into deciles, for both domains — this is what a calibration plot
# in the Power BI dashboard will visualize
ptb_frac_pos, ptb_mean_pred = calibration_curve(y_ptb_test, proba_ptb_full, n_bins=10, strategy='quantile')
mit_frac_pos, mit_mean_pred = calibration_curve(mit_labels, proba_mit_full, n_bins=10, strategy='quantile')

calibration_df = pd.concat([
    pd.DataFrame({'dataset': 'PTB (in-domain)', 'mean_predicted_prob': ptb_mean_pred,
                  'observed_frequency': ptb_frac_pos}),
    pd.DataFrame({'dataset': 'MIT-BIH (zero-shot)', 'mean_predicted_prob': mit_mean_pred,
                  'observed_frequency': mit_frac_pos}),
], ignore_index=True)

with open('final_results.txt', 'a') as f:
    f.write(f"\nBrier score — PTB (in-domain): {brier_ptb:.4f}\n")
    f.write(f"Brier score — MIT-BIH (zero-shot): {brier_mit:.4f}\n")
    f.write(f"Relative calibration change: {100 * (brier_mit - brier_ptb) / brier_ptb:+.1f}%\n")
print("Appended calibration results to final_results.txt")

# ============================================================================
# STEP 9 — Recalibration with a small slice of target-domain data. This
# turns the previous step from "here's a problem" into "here's how much
# data it takes to fix it". We use ONLY 10% of the MIT-BIH data to refit
# the probability mapping (NOT to retrain the model itself), and measure
# the Brier score on the REMAINING 90% — a held-out set the recalibration
# step never saw, so this is an honest, leakage-safe before/after comparison.
# ============================================================================
print("\n" + "=" * 70)
print("STEP 9: Recalibration using 10% of target-domain data")
print("=" * 70)

from sklearn.calibration import CalibratedClassifierCV

recal_idx, eval_idx = train_test_split(
    np.arange(len(mit_labels)), test_size=0.90, random_state=RANDOM_STATE,
    stratify=mit_labels
)
print(f"Recalibration slice: {len(recal_idx)} beats ({len(recal_idx) / len(mit_labels) * 100:.0f}% of MIT-BIH)")
print(f"Held-out evaluation slice: {len(eval_idx)} beats (never used for recalibration)")

# Brier score on the held-out slice BEFORE recalibration (using the
# original PTB-trained, uncalibrated model — the zero-shot baseline)
brier_before = brier_score_loss(mit_labels[eval_idx], proba_mit_full[eval_idx])

# Refit ONLY the probability mapping (sigmoid/Platt scaling) using the
# small recalibration slice — the underlying RandomForest is NOT retrained.
# NOTE: cv='prefit' was removed in newer scikit-learn versions (>=1.6) in
# favor of wrapping the already-fitted estimator with FrozenEstimator. We
# try the new API first and fall back to the old one for older sklearn.
try:
    from sklearn.frozen import FrozenEstimator
    calibrated_clf = CalibratedClassifierCV(FrozenEstimator(clf_full), method='sigmoid')
except ImportError:
    calibrated_clf = CalibratedClassifierCV(clf_full, method='sigmoid', cv='prefit')
X_mit_full_scaled = scaler_full.transform(X_mit_full)
calibrated_clf.fit(X_mit_full_scaled[recal_idx], mit_labels[recal_idx])
proba_recalibrated = calibrated_clf.predict_proba(X_mit_full_scaled[eval_idx])[:, 1]
brier_after = brier_score_loss(mit_labels[eval_idx], proba_recalibrated)

improvement_pct = 100 * (brier_before - brier_after) / brier_before
print(f"Brier score on held-out MIT-BIH data — before recalibration: {brier_before:.4f}")
print(f"Brier score on held-out MIT-BIH data — after recalibration:  {brier_after:.4f}")
print(f"Calibration improvement: {improvement_pct:+.1f}% "
      f"(using only {len(recal_idx)} target-domain examples, no model retraining)")

with open('final_results.txt', 'a') as f:
    f.write(f"\nRecalibration (using {len(recal_idx)} MIT-BIH examples, "
            f"evaluated on {len(eval_idx)} held-out examples):\n")
    f.write(f"  Brier before: {brier_before:.4f}\n")
    f.write(f"  Brier after:  {brier_after:.4f}\n")
    f.write(f"  Improvement:  {improvement_pct:+.1f}%\n")
print("Appended recalibration results to final_results.txt")

import joblib
joblib.dump(clf_full, 'generalization_model.pkl')
joblib.dump(scaler_full, 'generalization_scaler.pkl')
joblib.dump(calibrated_clf, 'generalization_calibrated_model.pkl')
print("Saved generalization_model.pkl, generalization_scaler.pkl, "
      "generalization_calibrated_model.pkl (used by the API in ../05_api)")

# ============================================================================
# STEP 10 — Export everything to SQLite
# ============================================================================
print("\n" + "=" * 70)
print("STEP 10: Exporting results to SQLite (generalization_project.db)")
print("=" * 70)

conn = sqlite3.connect('generalization_project.db')

comparison_export = comparison_df.copy()
comparison_export['run_timestamp'] = datetime.now().isoformat(timespec='seconds')
comparison_export.to_sql('domain_shift_comparison', conn, if_exists='replace', index=False)

pd.DataFrame({'dataset': 'PTB (source, in-domain)', 'fpr': fpr_ptb, 'tpr': tpr_ptb}).to_sql(
    'roc_curve_points', conn, if_exists='replace', index=False)
pd.DataFrame({'dataset': 'MIT-BIH (target, zero-shot)', 'fpr': fpr_mit, 'tpr': tpr_mit}).to_sql(
    'roc_curve_points', conn, if_exists='append', index=False)

calibration_df.to_sql('calibration_curve', conn, if_exists='replace', index=False)

recalibration_summary = pd.DataFrame([{
    'n_recalibration_examples': len(recal_idx),
    'n_eval_examples': len(eval_idx),
    'brier_before': brier_before,
    'brier_after': brier_after,
    'improvement_pct': improvement_pct,
}])
recalibration_summary.to_sql('recalibration_results', conn, if_exists='replace', index=False)

summary = pd.DataFrame([{
    'zero_shot_auc': roc_auc_score(mit_labels, proba_mit_full),
    'zero_shot_ci_low': ci_low,
    'zero_shot_ci_high': ci_high,
    'ptb_n_beats': len(ptb_signals),
    'mitbih_n_beats': len(mit_signals),
    'brier_score_ptb': brier_ptb,
    'brier_score_mitbih': brier_mit,
    'calibration_relative_change_pct': 100 * (brier_mit - brier_ptb) / brier_ptb,
    'recalibration_improvement_pct': improvement_pct,
    'fhn_a': fhn_params[0], 'fhn_b': fhn_params[1],
    'fhn_tau': fhn_params[2], 'fhn_I': fhn_params[3],
    'run_timestamp': datetime.now().isoformat(timespec='seconds'),
}])
summary.to_sql('model_summary', conn, if_exists='replace', index=False)

conn.commit()
conn.close()
print("Exported tables: domain_shift_comparison, roc_curve_points, calibration_curve, "
      "recalibration_results, model_summary")
print("\nAll steps completed successfully.")
