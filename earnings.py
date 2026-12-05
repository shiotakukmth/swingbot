"""決算短信のデータ（J-Quants /fins/summary）から、業績予想に関するイベントを作る。

作るイベント（開示日ごと）:
  - progress : 四半期決算での進捗率 = 期首からの累計営業利益 ÷ 会社の通期予想
  - rev_up   : 通期予想の修正率（前回の予想からの変化。+0.10 = 10%上方修正）
  - beats    : その時点までに確定した決算期で、実績が「最初に見えた予想」を3%以上上回った回数
  - misses   : 同じく、下回った（97%未満）回数
営業利益がない会社（銀行など）は経常利益で代用する。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import jquants as JQ

KEEP = ["DiscDate", "DiscTime", "Code", "DocType", "CurPerType", "CurFYEn", "NxtFYEn",
        "OP", "OdP", "FOP", "FOdP", "NxFOP", "NxFOdP"]


def fins_on(date: pd.Timestamp, key: str) -> pd.DataFrame:
    f = JQ.CACHE / f"fins_{date:%Y-%m-%d}.json"
    if f.exists():
        return pd.DataFrame(json.loads(f.read_text()))
    rows, pkey = [], None
    while True:
        params = {"date": date.strftime("%Y-%m-%d")}
        if pkey:
            params["pagination_key"] = pkey
        js = JQ._get("/fins/summary", params, key, 13.0)
        if "_status" in js:
            print(f"[J-Quants] fins {date.date()}: HTTP {js['_status']} {js.get('_text', '')}", flush=True)
            return pd.DataFrame()
        rows += [{k: r.get(k, "") for k in KEEP} for r in js.get("data", [])]
        pkey = js.get("pagination_key")
        if not pkey:
            break
    JQ.CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rows))
    print(f"[J-Quants] fins {date.date()}: {len(rows)} 件", flush=True)
    return pd.DataFrame(rows)


def fetch_fins(start: str, end: str, key: str) -> pd.DataFrame:
    out = []
    for d in pd.bdate_range(start, end):
        df = fins_on(d, key)
        if len(df):
            out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=KEEP)


def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def build_events(fins: pd.DataFrame) -> pd.DataFrame:
    """銘柄・開示日ごとのイベント表（ticker, date, after_close, quarter, progress, rev_up, beats, misses）。"""
    if fins.empty:
        return pd.DataFrame()
    f = fins.copy()
    f["op"] = [(_num(a) if pd.notna(_num(a)) else _num(b)) for a, b in zip(f.OP, f.OdP)]
    f["fop"] = [(_num(a) if pd.notna(_num(a)) else _num(b)) for a, b in zip(f.FOP, f.FOdP)]
    f["nxfop"] = [(_num(a) if pd.notna(_num(a)) else _num(b)) for a, b in zip(f.NxFOP, f.NxFOdP)]
    f = f.sort_values(["Code", "DiscDate", "DiscTime"])
    ev = []
    for code, g in f.groupby("Code"):
        first_fc, last_fc = {}, {}
        beats = misses = 0
        for r in g.itertuples():
            fy = r.CurFYEn
            rec = {"Code": code, "date": pd.Timestamp(r.DiscDate), "time": r.DiscTime or "",
                   "quarter": r.CurPerType or "", "progress": np.nan, "rev_up": np.nan}
            # 予想の修正（同じ決算期の予想が前回から変わった）
            if fy and pd.notna(r.fop) and r.fop > 0:
                if fy in last_fc and last_fc[fy] > 0 and abs(r.fop / last_fc[fy] - 1) > 0.005:
                    rec["rev_up"] = r.fop / last_fc[fy] - 1
                first_fc.setdefault(fy, r.fop)
                last_fc[fy] = r.fop
            # 四半期決算の進捗率
            if r.CurPerType in ("1Q", "2Q", "3Q") and pd.notna(r.op) and pd.notna(r.fop) and r.fop > 0:
                rec["progress"] = r.op / r.fop
            # 本決算：最初の予想と実績を比べて、上振れ・下振れを記録
            if r.CurPerType == "FY" and fy and pd.notna(r.op) and fy in first_fc and first_fc[fy] > 0:
                ratio = r.op / first_fc[fy]
                beats += ratio >= 1.03
                misses += ratio < 0.97
            if r.CurPerType == "FY" and r.NxtFYEn and pd.notna(r.nxfop) and r.nxfop > 0:
                first_fc.setdefault(r.NxtFYEn, r.nxfop)
                last_fc[r.NxtFYEn] = r.nxfop
            rec["beats"], rec["misses"] = beats, misses
            ev.append(rec)
    e = pd.DataFrame(ev)
    e["ticker"] = e.Code.map(JQ.to_ticker)
    return e


def attach(data: dict[str, pd.DataFrame], events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """イベントを株価データに付ける。開示日が休場日なら次の営業日の行に付ける。
    その日の大引け後に判断して翌朝買うので、取引時間中の開示でも未来の情報にはならない。"""
    cols = ["ev_quarter", "ev_progress", "ev_rev_up", "ev_beats", "ev_misses"]
    out = {}
    for t, df in data.items():
        df = df.copy()
        for c in cols:
            df[c] = np.nan if c != "ev_quarter" else ""
        e = events[events.ticker == t] if len(events) else events
        if len(e):
            idx = df.index.searchsorted(e.date.values)
            for i, r in zip(idx, e.itertuples()):
                if i >= len(df):
                    continue
                d = df.index[i]
                # 同じ日に複数の開示があれば、情報を合わせる
                if pd.notna(r.progress):
                    df.at[d, "ev_progress"] = r.progress
                    df.at[d, "ev_quarter"] = r.quarter
                if pd.notna(r.rev_up):
                    df.at[d, "ev_rev_up"] = r.rev_up
                df.at[d, "ev_beats"] = r.beats
                df.at[d, "ev_misses"] = r.misses
        out[t] = df
    return out
