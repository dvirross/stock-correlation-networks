"""Direct pairwise volatility comparison of the four walk-forward rules (10 bps, next-close execution).

`walkforward_vol_difference_vs_equal_weight.json` (run_part4.py) compares each rule only with equal weight. The null stated in
METHODOLOGY.md section 6 is about the classical baselines in general (equal weight, minimum variance, HRP), so this script adds the
direct comparisons, in particular MST inverse degree against minimum variance and against HRP.

Runs on the committed daily net returns (results/walkforward_daily_net_10bps.csv, no price data needed) with exactly the bootstrap
of run_part4.py: stocknet.metrics.block_bootstrap_diff, annualized volatility, moving blocks of 21 days, B=2000, seed 11.
Re-running it on the equal-weight pairs reproduces walkforward_vol_difference_vs_equal_weight.json to about 1e-8 (the daily file is
rounded to 7 decimals). Descriptive only: survivor panel, one universe, one lookback; no performance claim.

    python scripts/compare_vol_pairwise.py
"""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stocknet import metrics as mt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
RULES = ("equal_weight", "min_variance", "hrp", "mst_inverse_degree")
BLOCK, N_BOOT, SEED = 21, 2000, 11


def vol_stat(x):
    return x.std(ddof=1) * np.sqrt(252)


def main():
    net = pd.read_csv(R / "walkforward_daily_net_10bps.csv", index_col=0, parse_dates=True)
    out = {"_note": "estimate = ann_vol(first) - ann_vol(second); 95% moving-block bootstrap percentile interval on the paired "
                    "daily net returns (10 bps, execution_lag=1); same bootstrap as run_part4.py",
           "_volatility": {n: float(vol_stat(net[n])) for n in RULES}}
    for a, b in itertools.combinations(RULES[::-1], 2):          # MST first, then HRP, then min variance
        r = mt.block_bootstrap_diff(net[a], net[b], stat=vol_stat, block=BLOCK, n_boot=N_BOOT, seed=SEED)
        r["seed"] = SEED
        out[f"{a}_minus_{b}"] = r
        print(f"{a} - {b}: {r['estimate']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
    (R / "walkforward_vol_difference_pairwise.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
