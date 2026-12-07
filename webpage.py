"""仮想口座の結果を、スマホで見やすい1枚のHTMLページにする。"""
from __future__ import annotations

import base64
import html
import io
import tempfile
from pathlib import Path

import pandas as pd

import metrics as M

CSS = """
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Hiragino Sans",sans-serif;
background:#f5f5f4;color:#1c1917;font-size:15px;line-height:1.5}
main{max-width:640px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:4px 0}h2{font-size:16px;margin:24px 0 8px}
.sub{color:#78716c;font-size:13px}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px}
.card{background:#fff;border-radius:12px;padding:12px}
.card .k{font-size:12px;color:#78716c}.card .v{font-size:20px;font-weight:600}
.pos{color:#15803d}.neg{color:#b91c1c}
.list{background:#fff;border-radius:12px;padding:4px 12px}
.row{padding:10px 0;border-bottom:1px solid #e7e5e4}.row:last-child{border:none}
.row .t{font-weight:600}.row .d{font-size:13px;color:#57534e}
.empty{color:#a8a29e;padding:10px 0}
img{width:100%;border-radius:12px;background:#fff}
table{width:100%;border-collapse:collapse;background:#fff;border-radius:12px;overflow:hidden;font-size:14px}
td{padding:8px 12px;border-bottom:1px solid #e7e5e4}td:last-child{text-align:right}
"""


def _cls(x: float) -> str:
    return "pos" if x > 0 else "neg" if x < 0 else ""


def _rows(items: list[tuple[str, str]]) -> str:
    if not items:
        return '<div class="empty">なし</div>'
    return "".join(f'<div class="row"><div class="t">{t}</div><div class="d">{d}</div></div>' for t, d in items)


def write_html(eng, cfg, data, path: str):
    st = eng.state
    e = html.escape
    eq = pd.Series({pd.Timestamp(d): v for d, v in st["equity"]})
    init = cfg["initial_cash"]
    now_eq = eng.equity()
    ret = (now_eq / init - 1) * 100
    bench = data.get(cfg["market_ticker"], pd.DataFrame()).get("Close")
    b_ret = None
    if bench is not None and len(eq) >= 1:
        b = bench.reindex(eq.index).ffill().dropna()
        if len(b) >= 1:
            b_ret = (b.iloc[-1] / b.iloc[0] - 1) * 100
    trades = pd.DataFrame(st["trades"])
    n = len(trades)
    win = (trades.pnl > 0).mean() * 100 if n else 0

    cash_label = "（うちTOPIXで運用中 " + f"{st['cash']:,.0f}円）" if cfg.get("cash_in_market") else ""
    cards = [
        ("資産" + cash_label, f"{now_eq:,.0f}円", ""),
        ("開始からの損益", f"{ret:+.2f}%", _cls(ret)),
        ("同期間のTOPIX", f"{b_ret:+.2f}%" if b_ret is not None else "-", _cls(b_ret or 0)),
        ("取引回数 / 勝率", f"{n}回 / {win:.0f}%", ""),
    ]
    cards_html = "".join(f'<div class="card"><div class="k">{k}</div><div class="v {c}">{v}</div></div>' for k, v, c in cards)

    pos = []
    for t, p in st["positions"].items():
        lc = p.get("last_close", p["entry_price"])
        r = (lc / p["entry_price"] - 1) * 100
        pos.append((f'{e(t)} {p["shares"]}株 <span class="{_cls(r)}">{r:+.2f}%</span>',
                    f'買値 {p["entry_price"]:,.1f} → 現在 {lc:,.1f}／{'損切 ' + format(p['stop'], ',.1f') if p['stop'] > 0 else '損切ラインなし'}／保有 {p["days_held"]}日'))

    orders = []
    for o in st["pending"]:
        if o["side"] == "buy":
            orders.append((f'買 {e(o["ticker"])}', f'予算 {o["alloc"]:,}円まで（前日終値 {o["ref_close"]:,.1f}）{e(o["reason"])}'))
        else:
            orders.append((f'売 {e(o["ticker"])} {o["shares"]}株', e(o["reason"])))

    recent = []
    for tr in reversed(st["trades"][-20:]):
        recent.append((f'{e(tr["ticker"])} <span class="{_cls(tr["pnl"])}">{tr["pnl"]:+,}円 ({tr["return_pct"]:+.2f}%)</span>',
                       f'{tr["entry_date"]} → {tr["exit_date"]}／{tr["days"]}日／{e(tr["reason"])}'))

    chart = ""
    if len(eq) >= 2:
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "eq.png"
            M.plot(eq, bench, str(png), "Paper account")
            chart = f'<h2>資産の推移</h2><img alt="資産の推移" src="data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}">'

    stats = ""
    if len(eq) >= 2:
        t2 = trades if n else pd.DataFrame(columns=["pnl", "return_pct", "days", "reason"])
        m = M.summarize(eq, t2, bench)
        stats = "<h2>成績の詳細</h2><table>" + "".join(f"<tr><td>{e(k)}</td><td>{e(str(v))}</td></tr>" for k, v in m.items()) + "</table>"

    now = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M")
    page = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>仮想口座</title><style>{CSS}</style></head>
<body><main>
<h1>{e(cfg.get("_title", "仮想口座"))}</h1>
<div class="sub">{" ／ ".join(f'<a href="{e(h)}">{e(n)}</a>' for h, n in cfg.get("_nav", []))}</div><div class="sub">{e(str(st["last_date"]))} 大引け時点（更新 {now}）</div>
<div class="cards">{cards_html}</div>
<h2>次の寄付で出す注文</h2><div class="list">{_rows(orders)}</div>
<h2>保有中</h2><div class="list">{_rows(pos)}</div>
{chart}
<h2>最近の取引</h2><div class="list">{_rows(recent)}</div>
{stats}
<p><a href="compare.html">手法の比較を見る →</a>　<a href="backtest.html">バックテスト →</a></p>
<p class="sub">お金は動いていません。実際の株価で売買したことにして記録した仮想の成績です。</p>
</main></body></html>"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(page, encoding="utf-8")


def summary_line(eng, logs) -> str:
    """スマホ通知用の短い文。"""
    st = eng.state
    fills = [f for lg in logs for f in lg["fills"]]
    parts = [f"{st['last_date']} 資産 {eng.equity():,.0f}円"]
    for f in fills:
        if f["side"] == "buy":
            parts.append(f"買 {f['ticker']} {f['shares']}株")
        else:
            parts.append(f"売 {f['ticker']} {f['pnl']:+,}円")
    buys = [o["ticker"] for o in st["pending"] if o["side"] == "buy"]
    sells = [o["ticker"] for o in st["pending"] if o["side"] == "sell"]
    if buys:
        parts.append("明日買い: " + " ".join(buys))
    if sells:
        parts.append("明日売り: " + " ".join(sells))
    return "\n".join(parts)
