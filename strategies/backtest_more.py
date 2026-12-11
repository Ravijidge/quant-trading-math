"""Backtest five classic rule-based strategies on IBKR daily data, same test window as backtest.py.

Signals at close t are traded at close t+1 (qtmath strategy_returns, lag=1). Costs 5 bp per unit traded.
Cash earns 0% (conservative). Usage:
  python strategies/backtest_more.py SPY.json QQQ.json IWM.json GLD.json TLT.json
"""
import sys
import numpy as np
import qtmath as qm
from qtmath import level10_research_ml as R
from backtest import load, summary, TRAIN

COST = 0.0005


def sma(x, n):
    out = np.full(x.size, np.nan)
    c = np.cumsum(np.r_[0, x])
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def rsi(x, n=2):
    d = np.diff(x, prepend=x[0])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    a_up, a_dn = np.zeros_like(x), np.zeros_like(x)
    for t in range(1, x.size):  # Wilder smoothing
        a_up[t] = (a_up[t - 1] * (n - 1) + up[t]) / n
        a_dn[t] = (a_dn[t - 1] * (n - 1) + dn[t]) / n
    return 100 - 100 / (1 + a_up / np.maximum(a_dn, 1e-12))


def portfolio_returns(W, rets):
    """W[t] = weights decided at close t, earned over t->t+1, minus turnover cost."""
    gross = (W[:-1] * rets[1:]).sum(axis=1)
    turn = np.abs(np.diff(W, axis=0)).sum(axis=1)
    return np.r_[0.0, gross - COST * turn]


if __name__ == "__main__":
    names = ["SPY", "QQQ", "IWM", "GLD", "TLT"]
    data = [load(p) for p in sys.argv[1:6]]
    dates = sorted(set.intersection(*(set(d) for d in data)))
    P = np.array([[d[k] for k in dates] for d in data]).T          # T x 5
    rets = np.vstack([np.zeros(5), P[1:] / P[:-1] - 1])             # simple returns, rets[t] = t-1 -> t
    spy, spy_r = P[:, 0], rets[:, 0]
    start = len(dates) - 693                                        # same 693-day window as backtest.py
    print(f"{len(dates)} days; test window {dates[start]} -> {dates[-1]}\n")
    out = {"SPY buy & hold": spy_r}

    # 1. Trend: hold SPY above its 200-day average
    sig = (spy > sma(spy, 200)).astype(float)
    out["Trend: SPY > 200-day avg"] = np.r_[0, R.strategy_returns(sig, spy_r, cost=COST, lag=1)[1:]]

    # 2. Mean reversion (Connors RSI-2): buy dips in an uptrend, exit on a bounce above the 5-day avg
    r2, s200, s5 = rsi(spy), sma(spy, 200), sma(spy, 5)
    pos = np.zeros(spy.size)
    for t in range(1, spy.size):
        if pos[t - 1] == 0 and r2[t] < 10 and spy[t] > s200[t]:
            pos[t] = 1
        elif pos[t - 1] == 1 and spy[t] > s5[t]:
            pos[t] = 0
        else:
            pos[t] = pos[t - 1]
    out["Mean reversion: RSI-2 dips"] = np.r_[0, R.strategy_returns(pos, spy_r, cost=COST, lag=1)[1:]]

    # 3. Dual momentum rotation: monthly, hold the ETF with the best 6-month return if positive, else cash
    W = np.zeros_like(P)
    month = np.array([d[:7] for d in dates])
    w = np.zeros(5)
    for t in range(126, len(dates)):
        if t == 126 or month[t] != month[t - 1]:
            mom = P[t] / P[t - 126] - 1
            w = np.zeros(5)
            if mom.max() > 0:
                w[mom.argmax()] = 1.0
        W[t] = w
    out["Momentum rotation (5 ETFs)"] = portfolio_returns(W, rets)

    # 4. Inverse-volatility blend of SPY / TLT / GLD, rebalanced monthly (no timing)
    W = np.zeros_like(P)
    idx = [0, 4, 3]
    for t in range(63, len(dates)):
        if t == 63 or month[t] != month[t - 1]:
            vol = rets[t - 62:t + 1, idx].std(axis=0)
            w = np.zeros(5); w[idx] = (1 / vol) / (1 / vol).sum()
        W[t] = w
    out["Inverse-vol SPY/TLT/GLD"] = portfolio_returns(W, rets)

    # 5. Volatility targeting: scale SPY exposure to 15% annual vol (20-day realized), max 1x
    rv = np.array([qm.annualize_vol(spy_r[max(1, t - 19):t + 1].std()) if t >= 20 else np.nan for t in range(spy.size)])
    lev = np.nan_to_num(np.minimum(1.0, 0.15 / rv))
    out["Vol target 15% on SPY"] = np.r_[0, R.strategy_returns(lev, spy_r, cost=COST, lag=1)[1:]]

    for k, v in out.items():
        summary(k, v[start:])
        np.savetxt(f"strategies/ret_{k.split(':')[0].split(' ')[0].lower()}.csv", v[start:], fmt="%.8f")
    print(f"\nCurrent signals ({dates[-1]}): trend {'IN' if sig[-1] else 'OUT'} (SPY {spy[-1]:.1f} vs 200d {s200[-1]:.1f}), "
          f"RSI-2 {r2[-1]:.1f} -> {'IN' if pos[-1] else 'OUT'}, momentum holds {names[int(np.argmax(W[-1]))] if W[-1].sum() else 'cash'}"
          f" (6m: {dict(zip(names, np.round(P[-1] / P[-127] - 1, 3)))}), vol-target exposure {lev[-1]:.2f}x")
