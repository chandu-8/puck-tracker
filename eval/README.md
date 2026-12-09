# eval/ — evaluation harness (role 4)

Scores every tracker configuration from the proposal on the same test episodes
(episode number ending in 9), with hyper-parameters tuned on val (ending in 8).

```
# 0. smoke test on synthetic data (no real data needed)
python -m eval.make_fake_data --out fake
python -m eval.sweeps    --pred fake/vit_predictions --labels fake/labels --out results_fake --n 4
python -m eval.run_eval  --pred fake/vit_predictions --labels fake/labels --hp results_fake/best_hp.json --out results_fake
python -m eval.figures   --pred fake/vit_predictions --labels fake/labels --results results_fake

# 1. real data: predictions loader matches Jake's vit_predictions (predictions/ep_XXX.npz).
#    Labels: --labels points at a folder of ep_XXX/state.npz + derived.npz (see extract_labels.py).
#    Add KalmanNet / GRU once their per-episode estimates exist:
python -m eval.run_eval ... --external "KalmanNet=results/kalmannet" --external "GRU=results/gru"
```

| file | what it does |
|---|---|
| data.py | the only file that knows file formats; everything else uses `Episode` |
| filters.py | one gated CV Kalman filter with R/Q switches (fixed vs ViT), ViT-only baseline, oracle-Q upper bound |
| metrics.py | RMSE (all / visible / occluded / near hit), median, p95, lost %, NEES + 95% coverage, recovery steps, % hits gate-rejected, bootstrap CI |
| sweeps.py | per-method grid search on val, gate + visibility sensitivity, writes best_hp.json |
| run_eval.py | main results table (results/main_table.md/.csv) + per-step dumps |
| figures.py | trajectory, error-vs-time, error aligned on hits, error vs occlusion length, NEES histogram, sweep heat map, method bar chart |
