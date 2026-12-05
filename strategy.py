"""売買ルール。config.json の strategy.name で切り替える。

どの手法も「大引け後に判断 → 翌営業日の寄付で売買」。共通の条件:
  - 20日平均売買代金が min_turnover 以上（流動性）
  - 1枠の予算で100株買える銘柄だけ

■ pullback（押し目買い）
  買い: 終値 > 200日線、RSI(2) < rsi_entry（短期の売られすぎ）、過去100日の上昇率 >= min_mom
  売り: 終値 > exit_sma日線（リバウンド）／損切り（買値−ATR×stop_atr）／max_hold_days 経過

■ breakout（高値ブレイク＋トレーリングストップ。順張り）
  買い: 終値 > 200日線、終値が過去 breakout_days 日の最高値を更新
  売り: 終値 < 保有中の最高終値 − ATR×trail_atr（上昇が止まって下がり始めたら手じまい）

■ rotation（モメンタム入替。月1回）
  毎月最初の営業日に、200日線より上の銘柄を過去 mom_days 日の上昇率で並べ、上位 max_positions 銘柄を保有。
  上位から外れた銘柄は売り、新しく入った銘柄を買う。

候補が多いときは、どの手法も過去の上昇率が高い順に買う。
max_new_per_day: 1日に新しく買う銘柄数の上限。相場が崩れたときに一斉に損切りになるのを防ぐ（0 = 上限なし）。
市場フィルター（market_filter）: TOPIX ETF が200日線より下のときは新規買いをしない。
"""
from __future__ import annotations

import pandas as pd

DEFAULTS = {
    "name": "pullback",
    "trend_sma": 200, "rsi_period": 2, "rsi_entry": 10, "exit_sma": 5, "atr_period": 14,
    "stop_atr": 2.5, "max_hold_days": 10, "min_turnover": 1e9, "rank_lookback": 100,
    "min_mom": -9.0, "market_filter": True,
    "max_new_per_day": 0,  # 1日に新しく買う銘柄数の上限（0 = 上限なし）
    "breakout_days": 50, "trail_atr": 3.0,
    "mom_days": 126,
}


def params(p: dict) -> dict:
    return {**DEFAULTS, **p}


# ---------- 指標 ----------
def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    p = params(p)
    df = df.copy()
    c = df["Close"]
    df["sma_trend"] = c.rolling(p["trend_sma"]).mean()
    df["sma_exit"] = c.rolling(p["exit_sma"]).mean()
    df["rsi"] = rsi(c, p["rsi_period"])
    df["atr"] = atr(df, p["atr_period"])
    df["turnover"] = (c * df["Volume"]).rolling(20).mean()
    lb = p["mom_days"] if p["name"] == "rotation" else p["rank_lookback"]
    df["mom"] = c.pct_change(lb)
    df["prev_high"] = c.shift(1).rolling(p["breakout_days"]).max()
    return df


# ---------- 手法 ----------
class Strategy:
    periodic = False  # True なら context() の rebalance 日にだけ判定

    def __init__(self, p: dict):
        self.p = params(p)

    def _base_ok(self, row) -> bool:
        return (pd.notna(row["sma_trend"]) and pd.notna(row["mom"])
                and row["Close"] > row["sma_trend"] and row["turnover"] >= self.p["min_turnover"])

    def context(self, date, prev_date, bars: dict) -> dict:
        return {}

    def is_entry(self, t, row, ctx) -> bool:
        raise NotImplementedError

    def exit_reason(self, t, row, pos, ctx) -> str | None:
        raise NotImplementedError

    def entry_label(self, row) -> str:
        return ""

    def initial_stop(self, price, atr_value) -> float:
        return 0.0


class Pullback(Strategy):
    def is_entry(self, t, row, ctx):
        return self._base_ok(row) and row["rsi"] < self.p["rsi_entry"] and row["mom"] >= self.p["min_mom"]

    def exit_reason(self, t, row, pos, ctx):
        if row["Close"] < pos["stop"]:
            return "損切り"
        if row["Close"] > row["sma_exit"]:
            return "リバウンド"
        if pos["days_held"] >= self.p["max_hold_days"]:
            return "時間切れ"
        return None

    def entry_label(self, row):
        return f"押し目 RSI={row['rsi']:.1f}"

    def initial_stop(self, price, atr_value):
        return price - self.p["stop_atr"] * atr_value


class Breakout(Strategy):
    def is_entry(self, t, row, ctx):
        return self._base_ok(row) and pd.notna(row["prev_high"]) and row["Close"] > row["prev_high"]

    def exit_reason(self, t, row, pos, ctx):
        trail = max(pos["stop"], pos["highest"] - self.p["trail_atr"] * row["atr"])
        pos["stop"] = trail  # ストップは上にだけ動かす
        if row["Close"] < trail:
            return "利確" if row["Close"] > pos["entry_price"] else "損切り"
        return None

    def entry_label(self, row):
        return f"{self.p['breakout_days']}日高値更新"

    def initial_stop(self, price, atr_value):
        return price - self.p["trail_atr"] * atr_value


class Rotation(Strategy):
    periodic = True

    def __init__(self, p, max_positions, affordable):
        super().__init__(p)
        self.n = max_positions
        self.affordable = affordable

    def context(self, date, prev_date, bars):
        rebalance = prev_date is None or date.month != prev_date.month
        if not rebalance:
            return {"rebalance": False}
        ok = [(row["mom"], t) for t, row in bars.items() if self._base_ok(row) and self.affordable(row)]
        top = {t for _, t in sorted(ok, reverse=True)[: self.n]}
        return {"rebalance": True, "top": top}

    def is_entry(self, t, row, ctx):
        return ctx.get("rebalance", False) and t in ctx["top"]

    def exit_reason(self, t, row, pos, ctx):
        if ctx.get("rebalance") and t not in ctx["top"]:
            return "入替"
        return None

    def entry_label(self, row):
        return f"上昇率上位 {row['mom'] * 100:+.0f}%"


def make(cfg: dict, affordable) -> Strategy:
    p = params(cfg["strategy"])
    name = p["name"]
    if name == "pullback":
        return Pullback(p)
    if name == "breakout":
        return Breakout(p)
    if name == "rotation":
        return Rotation(p, cfg["max_positions"], affordable)
    raise ValueError(f"unknown strategy: {name}")


def market_ok(row, p: dict) -> bool:
    if not params(p).get("market_filter", True):
        return True
    return row is not None and pd.notna(row["sma_trend"]) and row["Close"] > row["sma_trend"]
