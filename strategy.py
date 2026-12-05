"""戦略: 上昇トレンド銘柄の「押し目買い」（短期の売られすぎを拾ってリバウンドで売る）

買い条件（大引け後に判定 → 翌日の寄付で買い）
  1. 市場（TOPIX ETF 1306）が200日移動平均より上（地合いが崩れているときは新規買いしない）
  2. 銘柄の終値が200日移動平均より上（長期では上昇トレンド）
  3. RSI(2) が 10 未満（ここ数日で急に売られた＝連れ安・押し目）
  4. 20日平均の売買代金が10億円以上（流動性）
  5. 候補が多いときは、過去100日の上昇率が高い（強い）銘柄から優先

売り条件（大引け後に判定 → 翌日の寄付で売り）
  - 終値が5日移動平均を上回った（リバウンドした）
  - 終値が損切りライン（買値 − ATR×2.5）を下回った
  - 保有10営業日を超えた（時間切れ）

数値は config.json の "strategy" で変更できる。
"""
from __future__ import annotations

import pandas as pd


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
    df = df.copy()
    df["sma_trend"] = df["Close"].rolling(p["trend_sma"]).mean()
    df["sma_exit"] = df["Close"].rolling(p["exit_sma"]).mean()
    df["rsi"] = rsi(df["Close"], p["rsi_period"])
    df["atr"] = atr(df, p["atr_period"])
    df["turnover"] = (df["Close"] * df["Volume"]).rolling(20).mean()
    df["mom"] = df["Close"].pct_change(p["rank_lookback"])
    return df


def market_ok(row, p: dict) -> bool:
    if not p.get("market_filter", True):
        return True
    return row is not None and pd.notna(row["sma_trend"]) and row["Close"] > row["sma_trend"]


def is_entry(row, p: dict) -> bool:
    return (pd.notna(row["sma_trend"]) and pd.notna(row["mom"])
            and row["Close"] > row["sma_trend"]
            and row["rsi"] < p["rsi_entry"]
            and row["turnover"] >= p["min_turnover"])


def exit_reason(row, pos: dict, p: dict) -> str | None:
    if row["Close"] < pos["stop"]:
        return "損切り"
    if row["Close"] > row["sma_exit"]:
        return "リバウンド"
    if pos["days_held"] >= p["max_hold_days"]:
        return "時間切れ"
    return None


def stop_price(fill_price: float, atr_value: float, p: dict) -> float:
    return fill_price - p["stop_atr"] * atr_value
