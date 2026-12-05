"""J-Quants API（JPX）からバリュエーション指標（PER・PBR・ROE・時価総額）を取得する。

- API キーは環境変数 JQUANTS_API_KEY（GitHub では Secrets に登録）
- 無料プランは「過去2年分・12週間遅れ」「1分間に5リクエストまで」なので、月初の1日分ずつ取得し、間隔を空ける
- 取得したデータは data_cache/jq/ に保存して使い回す（J-Quants のデータは再配布できないので、リポジトリには保存しない）
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://api.jquants.com/v2"
CACHE = Path("data_cache/jq")
FIELDS = ["PBR", "PER", "ROE", "FwdROE", "FwdPER", "MktCap"]
RANGE = {}  # 契約で使える期間（最初の問い合わせで分かる）
_last_call = [0.0]


def _get(path: str, params: dict, key: str, min_interval: float) -> dict:
    import requests

    wait = _last_call[0] + min_interval - time.time()
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        r = requests.get(f"{BASE}{path}", params=params, headers={"x-api-key": key}, timeout=60)
        _last_call[0] = time.time()
        if r.status_code == 429:  # 回数制限 → 待って再試行
            time.sleep(65)
            continue
        if r.status_code in (400, 403, 404):
            return {"data": [], "_status": r.status_code, "_text": r.text[:200]}
        r.raise_for_status()
        return r.json()
    raise RuntimeError("J-Quants: 回数制限が解除されませんでした")


class OutOfRange(Exception):
    def __init__(self, start, end):
        self.start, self.end = start, end


def valuation_on(date: pd.Timestamp, key: str, min_interval: float = 13.0) -> pd.DataFrame:
    """指定日の全銘柄のバリュエーション指標。休場日なら空。契約期間外なら OutOfRange。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"valuation_{date:%Y-%m-%d}.json"
    if f.exists():
        return pd.DataFrame(json.loads(f.read_text()))
    rows, pkey, pages = [], None, 0
    while True:
        params = {"date": date.strftime("%Y-%m-%d")}
        if pkey:
            params["pagination_key"] = pkey
        js = _get("/equities/valuation", params, key, min_interval)
        if "_status" in js:
            m = re.search(r"(\d{4}-\d{2}-\d{2}) ~ (\d{4}-\d{2}-\d{2})", js.get("_text", ""))
            if m:
                raise OutOfRange(pd.Timestamp(m.group(1)), pd.Timestamp(m.group(2)))
            print(f"[J-Quants] {date.date()}: HTTP {js['_status']} {js.get('_text', '')}", flush=True)
            return pd.DataFrame()  # エラーはキャッシュしない
        rows += js.get("data", [])
        pages += 1
        pkey = js.get("pagination_key")
        if not pkey:
            break
    f.write_text(json.dumps(rows))  # 休場日（0件）もキャッシュして、次回は問い合わせない
    print(f"[J-Quants] {date.date()}: {len(rows)} 件（{pages} ページ）", flush=True)
    return pd.DataFrame(rows)


def monthly_valuations(start: str, end: str, key: str | None = None) -> pd.DataFrame:
    """start〜end の各月の最初の営業日のバリュエーション指標をまとめて返す（Date, Code, PBR, ...）。"""
    key = key or os.environ.get("JQUANTS_API_KEY", "").strip()
    if not key:
        raise SystemExit("JQUANTS_API_KEY が設定されていません（GitHub の Secrets に登録してください）")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    # 契約期間を最初に確かめる（期間外の日付を指定すると、使える期間がメッセージで返ってくる）
    try:
        valuation_on(pd.Timestamp("2000-01-04"), key)
    except OutOfRange as e:
        print(f"[J-Quants] 契約で使える期間: {e.start.date()} 〜 {e.end.date()}", flush=True)
        RANGE.update(start=e.start, end=e.end)
        start, end = max(start, e.start), min(end, e.end)
    out = []
    first = start if start.day == 1 else start + pd.offsets.MonthBegin(1)
    for m in pd.date_range(first, end, freq="MS"):
        for d in pd.bdate_range(m, m + pd.Timedelta(days=9))[:6]:  # 休場日なら次の営業日
            try:
                df = valuation_on(d, key)
            except OutOfRange:
                break
            if len(df):
                df["Date"] = d
                out.append(df)
                break
    if not out:
        raise SystemExit("J-Quants からデータが取れませんでした（無料プランの期間外の可能性）")
    v = pd.concat(out, ignore_index=True)
    for c in FIELDS:
        v[c] = pd.to_numeric(v.get(c), errors="coerce")
    return v[["Date", "Code"] + FIELDS]


def synthetic_valuations(tickers: list[str], start: str, end: str, seed: int = 3) -> pd.DataFrame:
    """動作確認用の架空データ。"""
    rng = np.random.default_rng(seed)
    rows = []
    base = {t: (rng.uniform(0.5, 4), rng.uniform(6, 40), rng.uniform(0.0, 0.2), rng.uniform(5e4, 5e6)) for t in tickers}
    for d in pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="BMS"):
        for t, (pbr, per, roe, cap) in base.items():
            k = rng.normal(1, 0.05)
            rows.append({"Date": d, "Code": to_jq(t), "PBR": pbr * k, "PER": per * k, "ROE": roe,
                         "FwdROE": roe * rng.normal(1, 0.1), "FwdPER": per * k * 0.95, "MktCap": cap * k})
    return pd.DataFrame(rows)


def to_ticker(code: str) -> str:
    """J-Quants の5桁コード → Yahoo Finance のティッカー（例: 72030 → 7203.T, 285A0 → 285A.T）。"""
    code = str(code)
    return (code[:4] if len(code) == 5 else code) + ".T"


def to_jq(ticker: str) -> str:
    return ticker.replace(".T", "") + "0"


def attach(data: dict[str, pd.DataFrame], vals: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """各銘柄の株価データに、月次のバリュエーション指標を日次で前方埋めして付ける（最大40日）。
    その日までに公表されていた数字だけを使うので、未来の情報は入らない。"""
    vals = vals.copy()
    vals["ticker"] = vals["Code"].map(to_ticker)
    out = {}
    for t, df in data.items():
        v = vals[vals.ticker == t].set_index("Date")[FIELDS].sort_index()
        df = df.copy()
        if len(v):
            v = v[~v.index.duplicated()]
            joined = v.reindex(df.index.union(v.index)).ffill(limit=40).reindex(df.index)
            for c in FIELDS:
                df[c] = joined[c]
        else:
            for c in FIELDS:
                df[c] = np.nan
        out[t] = df
    return out
