"""株価データの取得。

- yfinance: Yahoo Finance から日足を取得（Mac で使う本番用）
- synthetic: 乱数で作った架空の株価（動作確認用）

返り値はどちらも {ticker: DataFrame(Open, High, Low, Close, Volume, index=日付)}。
株価は株式分割で調整済み・配当は未調整（実際の約定値に近い値）を使う。
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["Open", "High", "Low", "Close", "Volume"]
JST = dt.timezone(dt.timedelta(hours=9))
MARKET_CLOSE_READY = dt.time(15, 45)  # 東証の大引け15:30＋余裕


def load(tickers: list[str], start: str, end: str | None = None,
         source: str = "yfinance", cache_dir: str | None = "data_cache") -> dict[str, pd.DataFrame]:
    if source == "synthetic":
        return _synthetic(tickers, start, end)
    if source == "yfinance":
        data = _yfinance(tickers, start, end)
    else:
        raise ValueError(f"unknown source: {source}")
    data = {t: _drop_incomplete_today(df) for t, df in data.items()}
    if cache_dir:
        p = Path(cache_dir)
        p.mkdir(exist_ok=True)
        for t, df in data.items():
            df.to_csv(p / f"{t}.csv")
    return data


def _yfinance(tickers, start, end):
    try:
        import yfinance as yf
    except ImportError as e:
        raise SystemExit("yfinance が入っていません: pip install yfinance") from e

    end_arg = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if end else None
    raw = yf.download(tickers, start=start, end=end_arg, auto_adjust=False,
                      group_by="ticker", threads=True, progress=False)
    out = {}
    for t in tickers:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df[COLS].dropna(subset=["Open", "Close"])
            df = df[df["Volume"] > 0]
        except KeyError:
            continue
        if len(df):
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            out[t] = df.astype(float)
        else:
            print(f"[warn] {t}: データなし（上場廃止・コード変更の可能性）")
    return out


def _drop_incomplete_today(df: pd.DataFrame) -> pd.DataFrame:
    """取引時間中に実行した場合、確定していない当日の足を捨てる。"""
    now = dt.datetime.now(JST)
    if len(df) and df.index[-1].date() == now.date() and now.time() < MARKET_CLOSE_READY:
        return df.iloc[:-1]
    return df


def _synthetic(tickers, start, end, seed=7):
    """上昇・下落・横ばいの局面を混ぜた架空の日足データ。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", "2026-12-31")  # 期間に関係なく同じ系列を作ってから切り出す
    n = len(idx)
    # 市場全体の動き（局面ごとにドリフトが変わる）
    regime = np.repeat(rng.choice([0.0006, 0.0, -0.0008], size=n // 120 + 1, p=[0.5, 0.3, 0.2]), 120)[:n]
    mkt = regime + rng.normal(0, 0.011, n)
    out = {}
    for i, t in enumerate(tickers):
        beta = rng.uniform(0.6, 1.4)
        own = rng.normal(rng.uniform(-0.0002, 0.0005), rng.uniform(0.012, 0.022), n)
        # 短期の行き過ぎが戻る性質を少し入れる
        r = beta * mkt + own
        r[1:] -= 0.08 * r[:-1]
        close = rng.uniform(500, 6000) * np.exp(np.cumsum(r))
        gap = rng.normal(0, 0.004, n)
        open_ = np.r_[close[0], close[:-1]] * np.exp(gap)
        hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
        lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
        vol = rng.uniform(1e6, 2e7) * np.exp(rng.normal(0, 0.3, n))
        df = pd.DataFrame({"Open": open_, "High": hi, "Low": lo, "Close": close, "Volume": vol}, index=idx)
        out[t] = df.loc[pd.Timestamp(start):pd.Timestamp(end or dt.date.today())]
    return out
