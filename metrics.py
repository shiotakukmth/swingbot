"""成績の計算と表示。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(equity: pd.Series, trades: pd.DataFrame, bench: pd.Series | None = None) -> dict:
    r = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    dd = equity / equity.cummax() - 1
    m = {
        "期間": f"{equity.index[0].date()} 〜 {equity.index[-1].date()}",
        "最終資産": f"{equity.iloc[-1]:,.0f} 円",
        "トータルリターン": f"{total * 100:+.1f}%",
        "年率リターン": f"{((1 + total) ** (1 / years) - 1) * 100:+.1f}%",
        "最大ドローダウン": f"{dd.min() * 100:.1f}%",
        "シャープレシオ": f"{(r.mean() / r.std() * np.sqrt(245)) if r.std() > 0 else 0:.2f}",
    }
    if bench is not None and len(bench) > 1:
        b = bench.reindex(equity.index).ffill().dropna()
        bt = b.iloc[-1] / b.iloc[0] - 1
        bdd = (b / b.cummax() - 1).min()
        m["比較: TOPIX(1306)持ちっぱなし"] = f"{bt * 100:+.1f}%（最大DD {bdd * 100:.1f}%）"
    if len(trades):
        w = trades[trades.pnl > 0]
        l = trades[trades.pnl <= 0]
        pf = w.pnl.sum() / abs(l.pnl.sum()) if len(l) and l.pnl.sum() != 0 else float("inf")
        m.update({
            "取引回数": f"{len(trades)} 回（年 {len(trades) / years:.0f} 回）",
            "勝率": f"{len(w) / len(trades) * 100:.1f}%",
            "平均利益 / 平均損失": f"{w.return_pct.mean() if len(w) else 0:+.2f}% / {l.return_pct.mean() if len(l) else 0:+.2f}%",
            "プロフィットファクター": f"{pf:.2f}",
            "平均保有日数": f"{trades.days.mean():.1f} 日",
            "決済理由": ", ".join(f"{k} {v}" for k, v in trades.reason.value_counts().items()),
        })
    else:
        m["取引回数"] = "0 回"
    return m


def print_summary(m: dict, title: str = "成績") -> str:
    lines = [f"===== {title} ====="] + [f"{k:<16}: {v}" for k, v in m.items()]
    text = "\n".join(lines)
    print(text)
    return text


def plot(equity: pd.Series, bench: pd.Series | None, path: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(equity.index, equity / equity.iloc[0] * 100, label="Strategy", color="#2563eb", lw=1.5)
    if bench is not None and len(bench):
        b = bench.reindex(equity.index).ffill().dropna()
        a1.plot(b.index, b / b.iloc[0] * 100, label="TOPIX ETF (1306) buy&hold", color="#9ca3af", lw=1.2)
    a1.set_ylabel("Value (start = 100)")
    a1.set_title(title)
    a1.legend(loc="upper left")
    a1.grid(alpha=0.3)
    dd = (equity / equity.cummax() - 1) * 100
    a2.fill_between(dd.index, dd, 0, color="#ef4444", alpha=0.4)
    a2.set_ylabel("Drawdown %")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
