import os, json, time, platform, joblib, numpy as np, pandas as pd, sys, xgboost, sklearn

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")

bundle = joblib.load(f"{SCRATCH}/models_full45/fused_refined_0.5s_XGBoost.joblib")
clf, feat_cols = bundle["model"], bundle["feature_cols"]

with open(f"{ML_DIR}/outputs/feature_sets.json") as f:
    fs = json.load(f)
cols = fs["fused_refined"]

# grab one real Lobby-2 track with >=3 consecutive rows
needed = ["seq_id","pid","source_lobby"] + cols
df = pd.read_parquet(f"{ML_DIR}/outputs/cleaned_data.parquet", columns=needed)
df_l2 = df[df["source_lobby"]=="lobby_2"]
g = df_l2.groupby(["seq_id","pid"], sort=False)
track = None
for key, tdf in g:
    if len(tdf) >= 3:
        track = tdf
        break
raw_window = track[cols].values.astype(np.float32)[:3]  # one real 0.5s window, 3 rows x 351 cols
print("raw window shape:", raw_window.shape)
del df, df_l2, g

def featurize(raw3x351):
    mean = raw3x351.mean(axis=0)
    std = raw3x351.std(axis=0)
    delta = raw3x351[-1] - raw3x351[0]
    return np.concatenate([mean, std, delta]).reshape(1, -1).astype(np.float32)

# warm up
for _ in range(20):
    fv = featurize(raw_window)
    clf.predict_proba(fv)

N = 500
feat_times, pred_times, total_times = [], [], []
for _ in range(N):
    t0 = time.perf_counter()
    fv = featurize(raw_window)
    t1 = time.perf_counter()
    clf.predict_proba(fv)
    t2 = time.perf_counter()
    feat_times.append((t1-t0)*1000)
    pred_times.append((t2-t1)*1000)
    total_times.append((t2-t0)*1000)

def stats(a):
    a = np.array(a)
    return dict(mean_ms=round(float(a.mean()),4), std_ms=round(float(a.std()),4), min_ms=round(float(a.min()),4), max_ms=round(float(a.max()),4))

result = {
    "repetitions": N,
    "feature_prep": stats(feat_times),
    "xgboost_predict": stats(pred_times),
    "total_inference": stats(total_times),
    "hardware": platform.platform(),
    "cpu": "13th Gen Intel(R) Core(TM) i5-13450HX (user's device, single-threaded predict_proba call measured; XGBoost n_jobs not pinned for this measurement, reflects clf's saved config)",
    "python_version": sys.version.split()[0],
    "xgboost_version": xgboost.__version__,
    "sklearn_version": sklearn.__version__,
    "sampling_rate_hz": 5,
    "sampling_interval_ms": 200,
    "observation_window_sec": 0.5,
    "observation_window_rows": 3,
}
print(json.dumps(result, indent=2))
with open(f"{ML_DIR}/outputs/inference_latency_results.json","w") as f:
    json.dump(result, f, indent=2)
