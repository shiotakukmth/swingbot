"""複数の手法を同じデータで比較する。

  python compare.py --html docs/compare.html
  python compare.py --source synthetic          # 動作確認用

全期間と、前半・後半（--split の日付で分ける）をそれぞれ独立に検証する。
前半だけ良くて後半がダメな手法は「たまたま」の可能性が高い。
"""
from __future__ import annotations

import argparse
import os
import base64
import copy
import html
import json
import tempfile
from pathlib import Path

import pandas as pd

import data as D
import metrics as M
from backtest import run

SETS = {}
SETS["breakout"] = [
    (f"{d}日・{lab}", {"name": "breakout", "breakout_days": d, "trail_atr": 3.0, "max_new_per_day": m})
    for d in (40, 50, 60) for m, lab in ((0, "上限なし"), (2, "1日2銘柄まで"), (1, "1日1銘柄まで"))
]
def positions_set(cash, lot):
    ns = (4, 6, 8, 10) if cash >= 2_000_000 or lot == 1 else (3, 4, 5, 6)
    return [(f"{d}日・{n}銘柄", {"name": "breakout", "breakout_days": d, "trail_atr": 3.0, "max_positions": n})
            for d in (40, 50, 60) for n in ns]


SETS["dividend"] = (
    [(f"増配・{n}日前買い・{k}日前売り", {"name": "dividend", "div_buy_days": n, "div_sell_days": k,
                                     "div_growth": "1y", "market_filter": False})
     for n in (20, 40, 60) for k in (1, 5)]
    + [("2年連続増配・40日前買い・1日前売り", {"name": "dividend", "div_buy_days": 40, "div_sell_days": 1,
                                         "div_growth": "2y", "market_filter": False}),
       ("（比較）増配条件なし・40日前・1日前", {"name": "dividend", "div_buy_days": 40, "div_sell_days": 1,
                                         "div_growth": "none", "market_filter": False}),
       ("（比較）増配・40日前・1日前・地合いフィルターあり", {"name": "dividend", "div_buy_days": 40,
                                                "div_sell_days": 1, "div_growth": "1y", "market_filter": True}),
       ("（比較）現行D 高値ブレイク50日", {"name": "breakout", "breakout_days": 50, "trail_atr": 3.0})]
)

SETS["dividend_check"] = [
    (f"{lab}・{n}日前買い・{k}日前売り", {"name": "dividend", "div_buy_days": n, "div_sell_days": k,
                                     "div_growth": "1y", "market_filter": False, "div_month_shift": sh})
    for n, k in ((40, 1), (60, 5)) for sh, lab in ((0, "権利月"), (2, "2か月ずらし"), (3, "3か月ずらし"))
]

DG = {"name": "dgrowth", "market_filter": False, "max_positions": 20}
SETS["dgrowth"] = [
    ("連続増配3年・減配で売る", {**DG, "dg_min_years": 3, "dg_exit": "cut"}),
    ("連続増配3年・売らない", {**DG, "dg_min_years": 3, "dg_exit": "never"}),
    ("連続増配5年・減配で売る", {**DG, "dg_min_years": 5, "dg_exit": "cut"}),
    ("連続増配3年・3か月で売る", {**DG, "dg_min_years": 3, "dg_exit": "days", "dg_hold_days": 63}),
    ("連続増配3年・6か月で売る", {**DG, "dg_min_years": 3, "dg_exit": "days", "dg_hold_days": 126}),
    ("連続増配3年・1年で売る", {**DG, "dg_min_years": 3, "dg_exit": "days", "dg_hold_days": 245}),
    ("（比較）増配条件なし・高利回り順・減配で売る", {**DG, "dg_min_years": 0, "dg_rank": "yield", "dg_exit": "cut"}),
]

SECTOR_ETF = [f"{c}.T" for c in range(1617, 1634)]  # TOPIX-17 業種ETF（NEXT FUNDS）
TOPIX_ETF = ["1305.T"]
_ETF = {"min_turnover": 0, "market_filter": False}
SETS["extra"] = [
    ("業種ETF・上位3・6か月の勢い", {"name": "rotation", **_ETF, "mom_days": 126, "max_positions": 3, "_universe": SECTOR_ETF}),
    ("業種ETF・上位3・3か月の勢い", {"name": "rotation", **_ETF, "mom_days": 63, "max_positions": 3, "_universe": SECTOR_ETF}),
    ("業種ETF・上位3・6か月・200日線条件なし", {"name": "rotation", **_ETF, "mom_days": 126, "rot_trend": False,
                                       "max_positions": 3, "_universe": SECTOR_ETF}),
    ("TOPIX ETF・200日線で出し入れ", {"name": "timing", **_ETF, "timing_sma": 200, "max_positions": 1, "_universe": TOPIX_ETF}),
    ("TOPIX ETF・100日線で出し入れ", {"name": "timing", **_ETF, "timing_sma": 100, "max_positions": 1, "_universe": TOPIX_ETF}),
    ("TOPIX ETF・持ちっぱなし", {"name": "timing", **_ETF, "timing_sma": 0, "max_positions": 1, "_universe": TOPIX_ETF}),
    ("低ボラ株20銘柄（60日）", {"name": "rotation", "rot_key": "lowvol", "rot_vol_days": 60, "rot_trend": False,
                          "market_filter": False, "max_positions": 20}),
    ("低ボラ株20銘柄（250日）", {"name": "rotation", "rot_key": "lowvol", "rot_vol_days": 250, "rot_trend": False,
                           "market_filter": False, "max_positions": 20}),
    ("配当落ち後・増配・20日持つ", {"name": "exdiv", "div_growth": "1y", "exdiv_hold": 20, "market_filter": False}),
    ("配当落ち後・増配・40日持つ", {"name": "exdiv", "div_growth": "1y", "exdiv_hold": 40, "market_filter": False}),
    ("決算ギャップ・40日持つ", {"name": "gap", "gap_hold": 40, "market_filter": False}),
    ("決算ギャップ・60日持つ", {"name": "gap", "gap_hold": 60, "market_filter": False}),
    ("決算ギャップ・40日・地合いフィルターあり", {"name": "gap", "gap_hold": 40, "market_filter": True}),
    ("（比較）現行D 高値ブレイク50日", {"name": "breakout", "breakout_days": 50, "trail_atr": 3.0}),
]

FAC = {"name": "factor", "market_filter": False, "max_positions": 20, "min_turnover": 0}
SETS["value"] = [
    ("低PBR 20銘柄", {**FAC, "factor_key": "lowpbr"}),
    ("低PER 20銘柄", {**FAC, "factor_key": "lowper"}),
    ("割安×高ROE 20銘柄", {**FAC, "factor_key": "value_roe"}),
    ("PBR1倍割れ×ROE改善予想 20銘柄", {**FAC, "factor_key": "pbr1_improve"}),
    ("（比較）高ROE 20銘柄", {**FAC, "factor_key": "highroe"}),
    ("（比較）時価総額上位 20銘柄", {**FAC, "factor_key": "bigcap"}),
    ("（比較）現行D 高値ブレイク50日", {"name": "breakout", "breakout_days": 50, "trail_atr": 3.0, "_universe_n225": True}),
]

SETS["value_trap"] = [
    ("低PBR（元のルール）", {**FAC, "factor_key": "lowpbr"}),
    ("低PBR＋業績改善予想", {**FAC, "factor_key": "lowpbr", "factor_improve": True}),
    ("低PBR＋株価の勢いプラス", {**FAC, "factor_key": "lowpbr", "factor_mom_min": 0.0}),
    ("低PBR＋ROE5%以上", {**FAC, "factor_key": "lowpbr", "factor_roe_min": 0.05}),
    ("低PBR＋業績改善予想＋勢いプラス", {**FAC, "factor_key": "lowpbr", "factor_improve": True, "factor_mom_min": 0.0}),
    ("低PBR＋3条件すべて", {**FAC, "factor_key": "lowpbr", "factor_improve": True, "factor_mom_min": 0.0,
                       "factor_roe_min": 0.05}),
    ("（比較）PBR1倍割れ×ROE改善予想", {**FAC, "factor_key": "pbr1_improve"}),
]

ERN = {"name": "earn", "market_filter": False, "max_positions": 15, "min_turnover": 1e8}
SETS["earn"] = [
    ("進捗率が高い・60日持つ", {**ERN, "earn_mode": "progress", "earn_hold": 60}),
    ("進捗率が高い・40日持つ", {**ERN, "earn_mode": "progress", "earn_hold": 40}),
    ("進捗率が高い（厳しめ）・60日", {**ERN, "earn_mode": "progress", "earn_hold": 60, "earn_q2": 0.70, "earn_q3": 0.95}),
    ("上方修正の直後・40日持つ", {**ERN, "earn_mode": "revision", "earn_hold": 40}),
    ("上方修正の直後・60日持つ", {**ERN, "earn_mode": "revision", "earn_hold": 60}),
    ("上振れ常習×進捗率・60日", {**ERN, "earn_mode": "progress_beater", "earn_hold": 60}),
    ("（比較）上振れ常習×進捗率・条件ゆるめ", {**ERN, "earn_mode": "progress_beater", "earn_hold": 60,
                                    "earn_q2": 0.50, "earn_q3": 0.75}),
]

CIM = {"cash_in_market": True}
SETS["earn_cash"] = [
    ("上方修正の直後・60日＋空き資金TOPIX", {**ERN, **CIM, "earn_mode": "revision", "earn_hold": 60}),
    ("上方修正の直後・40日＋空き資金TOPIX", {**ERN, **CIM, "earn_mode": "revision", "earn_hold": 40}),
    ("進捗率が高い・60日＋空き資金TOPIX", {**ERN, **CIM, "earn_mode": "progress", "earn_hold": 60}),
    ("上振れ常習×進捗率・60日＋空き資金TOPIX", {**ERN, **CIM, "earn_mode": "progress_beater", "earn_hold": 60}),
    ("低PBR＋ROE5%以上＋空き資金TOPIX", {**FAC, **CIM, "factor_key": "lowpbr", "factor_roe_min": 0.05}),
    ("（比較）上方修正の直後・60日（現金のまま）", {**ERN, "earn_mode": "revision", "earn_hold": 60}),
    ("（比較）低PBR＋ROE5%以上（現金のまま）", {**FAC, "factor_key": "lowpbr", "factor_roe_min": 0.05}),
]

D1 = {"name": "breakout", "breakout_days": 50, "trail_atr": 3.0}
G3 = {"name": "gap", "gap_hold": 60, "market_filter": False}
SETS["improve_1"] = [
    ("1 高値ブレイク（今のルール）", {**D1}),
    ("A1 地合いフィルターなし", {**D1, "market_filter": False}),
    ("A2 空き資金をTOPIXで持つ", {**D1, "cash_in_market": True}),
    ("A3 地合いフィルターなし＋空き資金TOPIX", {**D1, "market_filter": False, "cash_in_market": True}),
    ("3 決算ギャップ（単独）", {**G3}),
    ("B1 1＋3を半分ずつ（今のルール）", {"_split": [{**D1}, {**G3}]}),
    ("B2 1＋3を半分ずつ（Aの改良を両方に）", {"_split": [{**D1, "market_filter": False, "cash_in_market": True},
                                              {**G3, "cash_in_market": True}]}),
]

D1A2 = {**D1, "cash_in_market": True}
SETS["gap_cash"] = [
    ("3 決算ギャップ（元のルール）", {**G3}),
    ("3' 決算ギャップ＋空き資金TOPIX", {**G3, "cash_in_market": True}),
    ("3'' 決算ギャップ＋空き資金TOPIX・40日持つ", {**G3, "gap_hold": 40, "cash_in_market": True}),
    ("（比較）1 高値ブレイクA2（今の仮想口座）", {**D1A2}),
    ("B3 1(A2)＋3'を半分ずつ", {"_split": [{**D1A2}, {**G3, "cash_in_market": True}]}),
]

TOP_LEVEL = ("max_positions", "cash_in_market")  # strategy ではなく config 直下の設定

VARIANTS = [
    ("A 押し目買い（現行）", {"name": "pullback"}),
    ("B 押し目買い・利益を伸ばす", {"name": "pullback", "exit_sma": 10, "max_hold_days": 20}),
    ("C 押し目買い・強い銘柄だけ", {"name": "pullback", "min_mom": 0.15}),
    ("D 高値ブレイク（50日）", {"name": "breakout", "breakout_days": 50, "trail_atr": 3.0}),
    ("E 高値ブレイク（100日・ゆったり）", {"name": "breakout", "breakout_days": 100, "trail_atr": 4.0}),
    ("F モメンタム入替（月1回）", {"name": "rotation", "mom_days": 126}),
]


def numbers(eq: pd.Series, trades: pd.DataFrame) -> dict:
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    total = eq.iloc[-1] / eq.iloc[0] - 1
    r = eq.pct_change().dropna()
    w, l = trades[trades.pnl > 0], trades[trades.pnl <= 0]
    return {
        "total": total * 100,
        "cagr": ((1 + total) ** (1 / years) - 1) * 100,
        "maxdd": (eq / eq.cummax() - 1).min() * 100,
        "sharpe": r.mean() / r.std() * 245 ** 0.5 if r.std() > 0 else 0,
        "trades": len(trades),
        "win": len(w) / len(trades) * 100 if len(trades) else 0,
        "pf": w.pnl.sum() / abs(l.pnl.sum()) if len(l) and l.pnl.sum() else float("nan"),
        "days": trades.days.mean() if len(trades) else 0,
    }


def bench_numbers(b: pd.Series, s, e) -> dict:
    b = b[b.index >= pd.Timestamp(s)]
    if e:
        b = b[b.index <= pd.Timestamp(e)]
    years = max((b.index[-1] - b.index[0]).days / 365.25, 1e-9)
    total = b.iloc[-1] / b.iloc[0] - 1
    r = b.pct_change().dropna()
    return {"total": total * 100, "cagr": ((1 + total) ** (1 / years) - 1) * 100,
            "maxdd": (b / b.cummax() - 1).min() * 100, "sharpe": r.mean() / r.std() * 245 ** 0.5,
            "trades": float("nan"), "win": float("nan"), "pf": float("nan"), "days": float("nan")}


def fmt(v, kind):
    if pd.isna(v):
        return "-"
    return {"pct": f"{v:+.1f}%", "dd": f"{v:.1f}%", "f2": f"{v:.2f}", "int": f"{v:.0f}", "f1": f"{v:.1f}"}[kind]


COLS = [("total", "リターン", "pct"), ("cagr", "年率", "pct"), ("maxdd", "最大DD", "dd"), ("sharpe", "シャープ", "f2"),
        ("trades", "取引数", "int"), ("win", "勝率%", "f1"), ("pf", "PF", "f2"), ("days", "保有日数", "f1")]


def table_text(title, rows):
    lines = [f"===== {title} =====", "手法 | " + " | ".join(c[1] for c in COLS)]
    for name, n in rows:
        lines.append(f"{name} | " + " | ".join(fmt(n[k], f) for k, _, f in COLS))
    return "\n".join(lines)


def table_html(title, rows):
    head = "<tr><th>手法</th>" + "".join(f"<th>{c[1]}</th>" for c in COLS) + "</tr>"
    body = ""
    for name, n in rows:
        body += f"<tr><td>{html.escape(name)}</td>" + "".join(
            f'<td class="{"pos" if f in ("pct",) and n[k] > 0 else "neg" if f in ("pct",) and n[k] < 0 else ""}">{fmt(n[k], f)}</td>'
            for k, _, f in COLS) + "</tr>"
    return f"<h2>{html.escape(title)}</h2><div class='scroll'><table>{head}{body}</table></div>"


_IND = {}


def indicators_for(cfg, data):
    """指標の計算は重いので、同じ条件なら使い回す。"""
    import strategy as S
    p = S.params(cfg["strategy"])
    k = (p["name"] == "rotation", p["mom_days"], p["rank_lookback"], p["exit_sma"], p["breakout_days"], p["trend_sma"],
         p["timing_sma"], p["atr_period"], p["rsi_period"], tuple(sorted(data)))
    if k not in _IND:
        _IND[k] = {t: S.add_indicators(df, p).to_dict("index") for t, df in data.items()}
    return _IND[k]


def synthetic_events(data, start):
    import numpy as np
    rng = np.random.default_rng(5)
    rows = []
    for t, df in data.items():
        for d in df.index[df.index >= pd.Timestamp(start)][::63]:
            rows.append({"ticker": t, "date": d, "quarter": rng.choice(["1Q", "2Q", "3Q", "FY"]),
                         "progress": rng.uniform(0.2, 1.1), "rev_up": rng.choice([np.nan, rng.normal(0, 0.1)]),
                         "beats": rng.integers(0, 2), "misses": rng.integers(0, 2)})
    return pd.DataFrame(rows)


def show_detail(name, cfg, data, s, e):
    from engine import Engine
    eng = Engine(cfg, data)
    days = [d for d in eng.calendar() if d >= pd.Timestamp(s) and (e is None or d <= pd.Timestamp(e))]
    for d in days:
        eng.step(d)
    st = eng.state
    pd.set_option("display.width", 250)
    tr = pd.DataFrame(st["trades"])
    print(f"===== 売買明細: {name} =====")
    if len(tr):
        tr = tr.sort_values("entry_date")
        print(tr[["ticker", "entry_date", "exit_date", "shares", "entry_price", "exit_price", "dividends", "pnl",
                  "return_pct", "days", "reason", "entry_reason"]].to_string(index=False))
    print(f"===== 期間の最後に保有中: {name} =====")
    rows = []
    for t, p in st["positions"].items():
        lc = p.get("last_close", p["entry_price"])
        rows.append({"ticker": t, "entry_date": p["entry_date"], "shares": p["shares"],
                     "entry_price": round(p["entry_price"], 1), "last_close": round(lc, 1),
                     "dividends": round(p.get("dividends", 0)),
                     "pnl": round((lc - p["entry_price"]) * p["shares"] + p.get("dividends", 0)),
                     "return_pct": round(((lc - p["entry_price"]) * p["shares"] + p.get("dividends", 0))
                                         / (p["entry_price"] * p["shares"]) * 100, 2),
                     "entry_reason": p.get("entry_reason", "")})
    if rows:
        print(pd.DataFrame(rows).sort_values("entry_date").to_string(index=False))
    print(f"現金: {st['cash']:,.0f} 円 / 最終資産: {eng.equity():,.0f} 円 / 最終日: {st['last_date']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--start", default=(pd.Timestamp.today() - pd.DateOffset(years=10)).strftime("%Y-%m-%d"))
    ap.add_argument("--split", default="2022-01-01")
    ap.add_argument("--end", default=None, help="検証の終わりの日（省略すると最新まで）")
    ap.add_argument("--source", default="yfinance", choices=["yfinance", "synthetic"])
    ap.add_argument("--html", default=None)
    ap.add_argument("--set", default="all", help="all / breakout / positions / dividend / dividend_check / dgrowth / extra / value / value_trap / earn / earn_cash / improve_1 / gap_cash")
    ap.add_argument("--cash", type=float, default=None)
    ap.add_argument("--detail", default="", help="この名前を含む手法の売買明細（全期間）を表示")
    a = ap.parse_args()

    base = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.cash:
        base["initial_cash"] = a.cash
    base["cash_in_market"] = False  # 仮想口座の設定に関係なく、比較では手法ごとに明示したときだけ使う
    variants = positions_set(base["initial_cash"], base["lot_size"]) if a.set == "positions" else SETS.get(a.set, VARIANTS)
    extra = sorted({t for _, sp in (positions_set(base["initial_cash"], base["lot_size"]) if a.set == "positions"
                                      else SETS.get(a.set, VARIANTS)) for t in sp.get("_universe", [])})
    tickers = sorted(set(base["universe"] + [base["market_ticker"]] + extra))
    days = 2600 if a.set == "dgrowth" else 400  # 連続増配の判定には過去6年の配当が必要
    warmup = (pd.Timestamp(a.start) - pd.DateOffset(days=days)).strftime("%Y-%m-%d")
    vals, value_end = None, None
    if a.set in ("value", "value_trap", "earn", "earn_cash"):
        import jquants as JQ
        end = (pd.Timestamp.today() - pd.Timedelta(weeks=12)).strftime("%Y-%m-%d")
        if a.source == "synthetic":
            vals = JQ.synthetic_valuations(base["universe"], a.start, end)
        else:
            vals = JQ.monthly_valuations(a.start, end)
        a.start = str(vals.Date.min().date())
        value_end = str((vals.Date.max() + pd.Timedelta(days=30)).date())  # データの最終月の1か月後まで
        if pd.Timestamp(a.split) <= pd.Timestamp(a.start):  # 2年しかないので、真ん中で前半・後半に分ける
            a.split = str((vals.Date.min() + (vals.Date.max() - vals.Date.min()) / 2).date())
        n_uni = 1000 if a.set in ("earn", "earn_cash") else 300  # 決算イベントは中小型株も含める
        top = vals.sort_values("MktCap", ascending=False).groupby("Date").head(n_uni)
        jq_tickers = sorted({JQ.to_ticker(c) for c in top.Code})
        print(f"J-Quants: {vals.Date.nunique()} か月分、対象 {len(jq_tickers)} 銘柄（各月の時価総額上位{n_uni}の合計）")
        tickers = sorted(set(tickers) | set(jq_tickers))
        warmup = (pd.Timestamp(a.start) - pd.DateOffset(days=400)).strftime("%Y-%m-%d")
    data = D.load(tickers, warmup, a.end if vals is None else None, source=a.source, cache_dir=None)
    if vals is not None:
        data = JQ.attach(data, vals)
    if a.set in ("earn", "earn_cash"):
        import earnings as EA
        if a.source == "synthetic":
            ev = synthetic_events(data, a.start)
        else:
            fs = JQ.RANGE.get("start", vals.Date.min() - pd.Timedelta(days=20))
            fe = JQ.RANGE.get("end", vals.Date.max())
            fins = EA.fetch_fins(str(pd.Timestamp(fs).date()), str(pd.Timestamp(fe).date()),
                                 os.environ.get("JQUANTS_API_KEY", "").strip())
            ev = EA.build_events(fins)
        print(f"決算イベント: {len(ev)} 件（進捗率あり {ev.progress.notna().sum()}、予想修正 {ev.rev_up.notna().sum()}、"
              f"上方修正5%以上 {(ev.rev_up >= 0.05).sum()}）")
        data = EA.attach(data, ev)
    mk = data[base["market_ticker"]]
    if "Dividends" in mk.columns:  # TOPIX も配当込み（受け取った配当を再投資した場合）
        bench = ((mk["Close"] + mk["Dividends"].fillna(0)) / mk["Close"].shift()).fillna(1).cumprod() * mk["Close"].iloc[0]
    else:
        bench = mk["Close"]

    end_all = value_end if vals is not None else a.end
    periods = [("全期間", a.start, end_all)]
    if pd.Timestamp(a.start) < pd.Timestamp(a.split):
        periods += [("前半", a.start, a.split), ("後半（前半とは別に検証）", a.split, end_all)]
    results = {p[0]: [] for p in periods}
    curves, yearly = {}, {}
    for name, sp in variants:
        cfg = copy.deepcopy(base)
        sp = dict(sp)
        uni = sp.pop("_universe", None)
        if sp.pop("_universe_n225", False):
            uni = base["universe"]
        if uni is None and a.set in ("value", "value_trap", "earn", "earn_cash"):
            uni = list(data.keys())
        dsub = {t: d for t, d in data.items() if t in uni or t == base["market_ticker"]} if uni else \
            {t: d for t, d in data.items() if t in base["universe"] or t == base["market_ticker"]}
        for k in TOP_LEVEL:
            if k in sp and "_split" not in sp:
                cfg[k] = sp.pop(k)
        cfg["strategy"] = {**base["strategy"], **sp}
        for pname, s, e in periods:
            if "_split" in sp:
                parts = []
                for sub in sp["_split"]:
                    c2 = copy.deepcopy(base)
                    sub = dict(sub)
                    for k in TOP_LEVEL:
                        if k in sub:
                            c2[k] = sub.pop(k)
                    c2["initial_cash"] = base["initial_cash"] / len(sp["_split"])
                    c2["strategy"] = {**base["strategy"], **sub}
                    parts.append(run(c2, dsub, s, e, indicators=indicators_for(c2, dsub)))
                eq = parts[0][0].add(parts[1][0], fill_value=0) if len(parts) == 2 else sum(p[0] for p in parts)
                trades = pd.concat([p[1] for p in parts], ignore_index=True)
            else:
                eq, trades = run(cfg, dsub, s, e, indicators=indicators_for(cfg, dsub))
            results[pname].append((name, numbers(eq, trades)))
            if pname == "全期間" and a.detail and a.detail in name:
                show_detail(name, cfg, dsub, s, e)
            if pname == "全期間":
                curves[name] = eq
                yearly[name] = eq.groupby(eq.index.year).apply(lambda x: x.iloc[-1]).pct_change()
                first = eq.groupby(eq.index.year).first().iloc[0]
                yearly[name].iloc[0] = eq.groupby(eq.index.year).last().iloc[0] / first - 1
        print(f"done: {name}")
    for pname, s, e in periods:
        results[pname].append(("TOPIX(1306) 持ちっぱなし・配当込み", bench_numbers(bench, s, e)))

    texts = [table_text(f"{p}（{s} 〜 {e or '最新'}）", results[p]) for p, s, e in periods]
    yb = bench[bench.index >= pd.Timestamp(a.start)]
    yb_last = yb.groupby(yb.index.year).last()
    yb_ret = yb_last.pct_change()
    yb_ret.iloc[0] = yb_last.iloc[0] / yb.iloc[0] - 1
    ydf = pd.DataFrame({**{(k.split()[0] if a.set == "all" else k): v * 100 for k, v in yearly.items()}, "TOPIX": yb_ret * 100}).round(1)
    texts.append("===== 年ごとのリターン(%) =====\n" + ydf.to_string())
    print("\n\n".join(texts))

    if a.html:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for name, eq in curves.items():
            ax.plot(eq.index, eq / eq.iloc[0] * 100, lw=1.3, label=name.split()[0] if a.set == "all" else name)
        b = bench.reindex(next(iter(curves.values())).index).ffill()
        ax.plot(b.index, b / b.iloc[0] * 100, color="black", lw=1.5, ls="--", label="TOPIX")
        ax.set_yscale("log")
        ax.set_ylabel("Value (start = 100, log)")
        ax.legend(ncol=4, fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "c.png"
            fig.savefig(png, dpi=120)
            img = base64.b64encode(png.read_bytes()).decode()
        legend = "".join(f"<li>{html.escape(n)}</li>" for n, _ in variants)
        yhtml = ydf.to_html(classes="y", na_rep="-", float_format=lambda x: f"{x:+.1f}")
        page = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>手法の比較</title>
<style>body{{margin:0;background:#f5f5f4;font-family:-apple-system,"Hiragino Sans",sans-serif;color:#1c1917}}
main{{max-width:760px;margin:0 auto;padding:16px}}h2{{font-size:16px;margin:24px 0 8px}}
img{{width:100%;background:#fff;border-radius:12px}}.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;background:#fff;font-size:13px;white-space:nowrap}}
th,td{{padding:6px 8px;border-bottom:1px solid #e7e5e4;text-align:right}}th:first-child,td:first-child{{text-align:left}}
.pos{{color:#15803d}}.neg{{color:#b91c1c}}li{{font-size:14px}}</style></head><body><main>
<h1 style="font-size:20px">手法の比較（実データ・直近10年・初期資金 {base['initial_cash']:,.0f} 円）</h1>
<ul>{legend}</ul>
<img src="data:image/png;base64,{img}">
{"".join(table_html(f"{p}（{s} 〜 {e or '最新'}）", results[p]) for p, s, e in periods)}
<h2>年ごとのリターン(%)</h2><div class="scroll">{yhtml}</div>
<p><a href="index.html">← 仮想口座へ</a></p></main></body></html>"""
        Path(a.html).parent.mkdir(parents=True, exist_ok=True)
        Path(a.html).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
