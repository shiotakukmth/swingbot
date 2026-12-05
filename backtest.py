"""バックテスト（過去データで戦略を試す）

例:
  python backtest.py                          # 直近10年
  python backtest.py --start 2015-01-01 --end 2020-12-31   # 期間を指定
  python backtest.py --split 2022-01-01       # 2022年より前と後で分けて比べる（過剰最適化のチェック）
  python backtest.py --source synthetic       # ネットなしの動作確認（架空データ）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import data as D
import metrics as M
from engine import Engine


def run(cfg, data, start, end, indicators=None):
    eng = Engine(cfg, data, indicators=indicators)
    days = [d for d in eng.calendar() if d >= pd.Timestamp(start) and (end is None or d <= pd.Timestamp(end))]
    for d in days:
        eng.step(d)
    st = eng.state
    eq = pd.Series({pd.Timestamp(d): v for d, v in st["equity"]})
    trades = pd.DataFrame(st["trades"], columns=["ticker", "entry_date", "exit_date", "shares", "entry_price",
                                                 "exit_price", "pnl", "return_pct", "days", "reason"])
    return eq, trades


def write_html(report, png, path):
    import base64, html
    img = f'<img src="data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}">' if png.exists() else ""
    body = "".join(f"<pre>{html.escape(r)}</pre>" for r in report)
    page = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>バックテスト</title>
<style>body{{margin:0;background:#f5f5f4;font-family:-apple-system,"Hiragino Sans",sans-serif}}
main{{max-width:640px;margin:0 auto;padding:16px}}img{{width:100%;border-radius:12px;background:#fff}}
pre{{background:#fff;border-radius:12px;padding:12px;white-space:pre-wrap;font-size:13px;line-height:1.6}}</style></head>
<body><main><h2>バックテスト結果</h2>{img}{body}<p><a href="index.html">← 仮想口座へ</a></p></main></body></html>"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(page, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--start", default=(pd.Timestamp.today() - pd.DateOffset(years=10)).strftime("%Y-%m-%d"))
    ap.add_argument("--end", default=None)
    ap.add_argument("--split", default=None, help="この日付の前後で成績を分けて表示")
    ap.add_argument("--source", default="yfinance", choices=["yfinance", "synthetic"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--detail-year", type=int, default=None, help="この年の取引明細と市場の様子を表示")
    ap.add_argument("--exclude", default="", help="除外する銘柄（カンマ区切り。例: 285A.T,6976.T）")
    ap.add_argument("--cash", type=float, default=None, help="初期資金（config.json より優先）")
    ap.add_argument("--html", default=None, help="結果をスマホ向けHTMLページとして保存する先（例: docs/backtest.html）")
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.cash:
        cfg["initial_cash"] = a.cash
    if a.exclude:
        ex = {t.strip() for t in a.exclude.split(",") if t.strip()}
        cfg["universe"] = [t for t in cfg["universe"] if t not in ex]
        print(f"除外: {sorted(ex)}")
    tickers = sorted(set(cfg["universe"] + [cfg["market_ticker"]]))
    warmup = (pd.Timestamp(a.start) - pd.DateOffset(days=int(cfg["strategy"]["trend_sma"] * 1.6))).strftime("%Y-%m-%d")
    print(f"データ取得中: {len(tickers)} 銘柄 ({a.source}) ...")
    data = D.load(tickers, warmup, a.end, source=a.source)
    print(f"取得できた銘柄: {len(data)}")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    bench = data.get(cfg["market_ticker"], pd.DataFrame()).get("Close")

    periods = [("全期間", a.start, a.end)]
    if a.split:
        periods += [("前半（検証用）", a.start, a.split), ("後半（未知の期間）", a.split, a.end)]

    report = []
    for name, s, e in periods:
        eq, trades = run(cfg, data, s, e)
        if len(eq) < 2:
            print(f"{name}: データ不足")
            continue
        m = M.summarize(eq, trades, bench)
        report.append(M.print_summary(m, f"バックテスト {name}（初期資金 {cfg['initial_cash']:,.0f} 円）"))
        if name == "全期間":
            ye = eq.groupby(eq.index.year).last()
            prev = pd.concat([pd.Series([eq.iloc[0]]), ye.iloc[:-1]]).values
            yt = pd.DataFrame({"年末資産(円)": ye.round(-3).astype(int), "損益(円)": (ye.values - prev).round(-3).astype(int),
                               "リターン(%)": ((ye.values / prev - 1) * 100).round(1)})
            if a.detail_year:
                y = a.detail_year
                td = trades[pd.to_datetime(trades.exit_date).dt.year == y].copy()
                print(f"===== {y}年の取引明細（売った日基準） =====")
                print(td[["ticker", "entry_date", "exit_date", "shares", "entry_price", "exit_price", "pnl", "return_pct", "days", "reason"]].to_string(index=False))
                print(f"合計損益: {td.pnl.sum():+,.0f} 円 / {len(td)} 回")
                mk = data[cfg["market_ticker"]]["Close"]
                sma = mk.rolling(200).mean()
                mm = pd.DataFrame({"TOPIX月末": mk, "200日線より上": mk > sma})
                mm = mm[mm.index.year == y].resample("ME").last()
                eqm = eq[eq.index.year == y].resample("ME").last()
                mm["資産"] = eqm.round(-3)
                print(mm.to_string())
            report.append(print(yt.to_string()) or "===== 年ごとの成績 =====\n" + yt.to_string())
        print()
        if name == "全期間":
            trades.to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
            eq.rename("equity").to_csv(out / "equity.csv")
            M.plot(eq, bench, str(out / "equity.png"), "Backtest: pullback swing strategy")
            if len(trades):
                by = trades.groupby("ticker").pnl.agg(["count", "sum"]).sort_values("sum")
                by.to_csv(out / "by_ticker.csv", encoding="utf-8-sig")
                tot = trades.pnl.sum()
                print("===== 損益への貢献が大きい銘柄（上位10） =====")
                top = by.sort_values("sum", ascending=False).head(10)
                top["全体の利益に占める割合%"] = (top["sum"] / tot * 100).round(1)
                print(top.to_string())
                print("===== 損失が大きい銘柄（下位5） =====")
                print(by.head(5).to_string())
    (out / "report.txt").write_text("\n\n".join(report), encoding="utf-8")
    if a.html:
        write_html(report, out / "equity.png", a.html)
    print(f"結果を {out}/ に保存しました（report.txt, trades.csv, equity.png ほか）")


if __name__ == "__main__":
    main()
