"""仮想口座で買いが出ない理由を調べる（直近の各営業日について条件ごとの該当数を出す）。"""
import sys
import pandas as pd
import paper as P
import strategy as S

for acc in ["main", "gap"]:
    cfg = P.load_cfg("config.json", acc)
    data = P.fetch(cfg, "yfinance", None)
    p = S.params(cfg["strategy"])
    ind = {t: S.add_indicators(df, p) for t, df in data.items()}
    mkt = ind[cfg["market_ticker"]]
    print(f"\n===== {cfg['_title']} =====")
    for d in mkt.index[-8:]:
        m = mkt.loc[d]
        print(f"{d.date()} TOPIX {m['Close']:.1f} 200日線 {m['sma_trend']:.1f} 相場OK={S.market_ok(m, p)}")
        rows = {t: df.loc[d] for t, df in ind.items() if d in df.index and t != cfg["market_ticker"]}
        if p["name"] == "breakout":
            a = [t for t, r in rows.items() if pd.notna(r["sma_trend"]) and r["Close"] > r["sma_trend"]]
            b = [t for t in a if rows[t]["turnover"] >= p["min_turnover"]]
            c = [t for t in b if pd.notna(rows[t]["prev_high"]) and rows[t]["Close"] > rows[t]["prev_high"]]
            print(f"   200日線より上 {len(a)} / 売買代金OK {len(b)} / 50日高値更新 {len(c)} {c[:8]}")
        else:
            g = [t for t, r in rows.items() if pd.notna(r["gap"]) and r["gap"] >= p["gap_min"]]
            g2 = [t for t in g if rows[t]["Close"] >= rows[t]["Open"]]
            g3 = [t for t in g2 if rows[t]["vol_ratio"] >= p["gap_volx"]]
            g4 = [t for t in g3 if rows[t]["turnover"] >= p["min_turnover"]]
            print(f"   窓+4%以上 {len(g)} {g[:6]} / 陽線 {len(g2)} / 出来高3倍 {len(g3)} / 売買代金OK {len(g4)} {g4}")
