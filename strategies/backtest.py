"""Walk-forward backtests of two strategies built from qtmath parts.

1. Regime filter (Level 10): fit a 2-state Gaussian HMM on past SPY returns,
   filter forward, hold SPY when the calm/bull state probability > 0.5, else cash.
2. Pairs (Level 5): KO/PEP log-price spread with hedge ratio fit on past data,
   rolling z-score; enter at |z|>2, exit at |z|<0.5.

Every test block uses only parameters fitted on data before it. Costs 5 bp per unit traded.
Usage: python strategies/backtest.py SPY.json KO.json PEP.json
"""
import json, sys
import numpy as np
import qtmath as qm
from qtmath import level10_research_ml as R, level05_time_series as T

COST = 0.0005
TRAIN, TEST = 504, 63


def splits(n, expanding):
    """Walk-forward blocks, plus a final shorter block so the most recent days are not dropped."""
    blocks = list(R.walk_forward_splits(n, TRAIN, TEST, expanding=expanding))
    end = blocks[-1][1][-1] + 1
    if end < n:
        blocks.append((np.arange(0 if expanding else end - TRAIN, end), np.arange(end, n)))
    return blocks


def load(path):
    raw = json.load(open(path))
    d = json.loads(raw[0]["text"]) if isinstance(raw, list) else raw
    return {t[:10]: c for t, c in zip(d["time"], d["close"])}


def regime(spy_close):
    r = np.diff(np.log(spy_close))
    sig = np.full(r.size, np.nan)
    for tr, te in splits(r.size, expanding=True):
        P, mu, sd, _ = R.fit_gaussian_hmm(r[tr], 2)
        # filter through train+test so the test block starts from a warm prior; signal at t uses r[..t]
        probs = R.hmm_filter(r[: te[-1] + 1], P, mu, sd)
        sig[te] = (probs[te, 1] > 0.5).astype(float)  # state 1 = higher-mean state
    m = ~np.isnan(sig)
    simple = np.exp(r) - 1
    return R.strategy_returns(sig[m], simple[m], cost=COST, lag=1), simple[m], sig[m]


def pairs(a_close, b_close, entry=2.0, exit_=0.5, win=60):
    la, lb = np.log(a_close), np.log(b_close)
    n = la.size
    pos = np.full(n, np.nan)
    state = 0.0
    for tr, te in splits(n, expanding=False):
        beta, alpha = T.hedge_ratio(la[tr], lb[tr])
        s = la - beta * lb
        for t in te:
            w = s[t - win + 1 : t + 1]
            z = (s[t] - w.mean()) / w.std()
            if state == 0 and abs(z) > entry:
                state = -np.sign(z)  # spread high -> short A / long B
            elif state != 0 and abs(z) < exit_:
                state = 0.0
            pos[t] = state
    ra, rb = np.diff(a_close) / a_close[:-1], np.diff(b_close) / b_close[:-1]
    p = pos[:-1]
    m = ~np.isnan(p)
    # dollar-neutral: +1 unit in A, -1 unit in B (halves), position at t earns return t->t+1
    gross = p[m] * 0.5 * (ra[m] - rb[m])
    trades = np.abs(np.diff(np.r_[0, p[m]]))
    return gross - COST * trades, p[m]


def summary(name, rets):
    eq = np.cumprod(1 + rets)
    sr = qm.sharpe_ratio(rets) * np.sqrt(252)
    yrs = rets.size / 252
    print(f"{name:28s} CAGR {eq[-1] ** (1 / yrs) - 1:7.1%}  Sharpe {sr:5.2f}  MaxDD {qm.max_drawdown(eq):6.1%}  final x{eq[-1]:.2f}")


if __name__ == "__main__":
    spy, ko, pep = (load(p) for p in sys.argv[1:4])
    dates = sorted(set(spy) & set(ko) & set(pep))
    S = np.array([spy[d] for d in dates]); A = np.array([ko[d] for d in dates]); B = np.array([pep[d] for d in dates])
    print(f"{len(dates)} days {dates[0]} -> {dates[-1]}; test period starts {dates[TRAIN + 1]}\n")

    reg, bh, sig = regime(S)
    pr, ppos = pairs(A, B)
    k = min(reg.size, pr.size)
    summary("SPY buy & hold (benchmark)", bh[-k:])
    summary("HMM regime filter on SPY", reg[-k:])
    summary("KO/PEP pairs", pr[-k:])
    print(f"\nRegime filter in market {sig.mean():.0%} of days; pairs in a trade {np.mean(ppos != 0):.0%} of days")
    print(f"KO/PEP cointegration on full sample: {T.coint_test(np.log(A), np.log(B))}")
    np.savetxt("strategies/regime_returns.csv", reg, fmt="%.8f")
    np.savetxt("strategies/pairs_returns.csv", pr, fmt="%.8f")
    np.savetxt("strategies/spy_returns.csv", bh, fmt="%.8f")
