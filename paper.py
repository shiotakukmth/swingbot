"""仮想口座（ペーパートレード）。お金は動かさず、実際の株価で売買したことにして記録する。

毎営業日の夕方（16時以降）に1回 run するだけ:
  python paper.py run        # 前回から今日までの約定処理 → 明日の注文を作成
  python paper.py run --account gap   # config.json の accounts にある別の口座（例: 3 決算ギャップ）
  python paper.py status     # 現在の保有・注文・成績を表示
  python paper.py reset      # 口座を作り直す（初期資金は config.json）

Mac がスリープで何日か実行できなくても、次の run で抜けた日を順番に処理する。
状態は paper/state.json に保存される。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

import data as D
import metrics as M
from engine import Engine, new_state
import webpage

DIR = Path("paper")
STATE = DIR / "state.json"


def set_account(name: str):
    """口座ごとに保存先を分ける（main は従来どおり paper/、ほかは paper_<名前>/）。"""
    global DIR, STATE
    DIR = Path("paper") if name == "main" else Path(f"paper_{name}")
    STATE = DIR / "state.json"


def load_cfg(path, account="main"):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    accounts = cfg.get("accounts", {})
    cfg["_title"] = "仮想口座"
    if account != "main":
        if account not in accounts:
            raise SystemExit(f"config.json の accounts に {account} がありません")
        acc = accounts[account]
        for k, v in acc.items():
            if k == "strategy":
                cfg["strategy"] = {**cfg["strategy"], **v}
            elif k == "name":
                cfg["_title"] = f"仮想口座：{v}"
            else:
                cfg[k] = v
    else:
        cfg["_title"] = f"仮想口座：{cfg.get('main_name', '1 高値ブレイク')}"
    cfg["_nav"] = [("index.html", cfg.get("main_name", "1 高値ブレイク"))] + \
        [(f"{k}.html", v.get("name", k)) for k, v in accounts.items()]
    return cfg


def load_state(cfg):
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return None


def save_state(st):
    DIR.mkdir(exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    tmp.replace(STATE)
    pd.DataFrame(st["trades"]).to_csv(DIR / "trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(st["equity"], columns=["date", "equity"]).to_csv(DIR / "equity.csv", index=False)


def fetch(cfg, source, asof):
    tickers = sorted(set(cfg["universe"] + [cfg["market_ticker"]]))
    start = (pd.Timestamp.today() - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
    if source == "synthetic":
        start = "2018-01-01"
    data = D.load(tickers, start, asof, source=source, cache_dir=None)
    if asof:
        data = {t: df[df.index <= pd.Timestamp(asof)] for t, df in data.items()}
    return data


def report(eng: Engine, cfg, logs, data) -> str:
    st = eng.state
    L = [f"■ 仮想口座レポート（{st['last_date']} 大引け時点）"]

    fills = [f for lg in logs for f in lg["fills"]]
    if fills:
        L.append("\n【約定】")
        for f in fills:
            if f["side"] == "buy":
                L.append(f"  買 {f['date']} {f['ticker']} {f['shares']}株 @{f['price']:,.1f}  ({f['reason']})")
            else:
                L.append(f"  売 {f['exit_date']} {f['ticker']} {f['shares']}株 @{f['exit_price']:,.1f}  "
                         f"損益 {f['pnl']:+,}円 ({f['return_pct']:+.2f}%)  {f['reason']}")

    L.append("\n【保有】" + ("" if st["positions"] else " なし"))
    for t, p in st["positions"].items():
        lc = p.get("last_close", p["entry_price"])
        L.append(f"  {t} {p['shares']}株 買値{p['entry_price']:,.1f} 現在{lc:,.1f} "
                 f"({(lc / p['entry_price'] - 1) * 100:+.2f}%) {'損切' + format(p['stop'], ',.1f') if p['stop'] > 0 else ''} 保有{p['days_held']}日")

    L.append("\n【次の寄付で出す注文】" + ("" if st["pending"] else " なし"))
    for o in st["pending"]:
        if o["side"] == "buy":
            L.append(f"  買 {o['ticker']} 予算{o['alloc']:,}円まで（前日終値 {o['ref_close']:,.1f}） {o['reason']}")
        else:
            L.append(f"  売 {o['ticker']} {o['shares']}株 {o['reason']}")

    eq = pd.Series({pd.Timestamp(d): v for d, v in st["equity"]})
    if len(eq) >= 2:
        bench = data.get(cfg["market_ticker"], pd.DataFrame()).get("Close")
        trades = pd.DataFrame(st["trades"])
        if len(trades) == 0:
            trades = pd.DataFrame(columns=["pnl", "return_pct", "days", "reason"])
        m = M.summarize(eq, trades, bench)
        L.append("\n【開始からの成績】")
        L += [f"  {k}: {v}" for k, v in m.items()]
    else:
        L.append(f"\n資産: {eng.equity():,.0f} 円（現金 {st['cash']:,.0f} 円{'・TOPIXで運用中' if cfg.get('cash_in_market') else ''}）")
    return "\n".join(L)


def notify(text):
    if sys.platform == "darwin":
        msg = text.replace('"', "'")[:200]
        subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "仮想口座"'], check=False)


def cmd_run(a):
    cfg = load_cfg(a.config, a.account)
    st = load_state(cfg)
    data = fetch(cfg, a.source, a.asof)
    eng = Engine(cfg, data, st)
    cal = eng.calendar()
    if not cal:
        raise SystemExit("株価データが取れませんでした")

    if st is None:
        days = [cal[-1]]  # 初回: 最新日のシグナルだけ見て翌日の注文を作る
        print(f"仮想口座を開設しました（初期資金 {cfg['initial_cash']:,} 円）")
    else:
        last = pd.Timestamp(st["last_date"])
        days = [d for d in cal if d > last]
        if not days:
            print(f"新しい営業日のデータがありません（最終処理日 {st['last_date']}）。大引け後（16時以降）に実行してください。")
            print(report(eng, cfg, [], data))
            Path(DIR / "summary.txt").unlink(missing_ok=True)  # 通知しない
            if a.html:
                webpage.write_html(eng, cfg, data, a.html)
            return

    logs = [eng.step(d) for d in days]
    save_state(eng.state)
    text = report(eng, cfg, logs, data)
    print(text)
    with open(DIR / "log.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n\n" + "-" * 60 + "\n")
    (DIR / "summary.txt").write_text(webpage.summary_line(eng, logs), encoding="utf-8")
    if a.html:
        webpage.write_html(eng, cfg, data, a.html)
    if a.notify:
        n_f = sum(len(lg["fills"]) for lg in logs)
        notify(f"{eng.state['last_date']} 約定{n_f}件 / 注文{len(eng.state['pending'])}件 / 資産{eng.equity():,.0f}円")


def cmd_status(a):
    cfg = load_cfg(a.config, a.account)
    st = load_state(cfg)
    if st is None:
        raise SystemExit("まだ口座がありません。python paper.py run を実行してください。")
    data = fetch(cfg, a.source, a.asof)
    print(report(Engine(cfg, data, st), cfg, [], data))


def cmd_reset(a):
    if STATE.exists():
        backup = STATE.with_name(f"state_backup_{pd.Timestamp.now():%Y%m%d_%H%M%S}.json")
        STATE.rename(backup)
        print(f"以前の口座を {backup} に退避しました")
    print("次の run で新しい口座を開設します")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "status", "reset"])
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--account", default="main", help="口座の名前（config.json の accounts。省略すると main）")
    ap.add_argument("--source", default="yfinance", choices=["yfinance", "synthetic"])
    ap.add_argument("--asof", default=None, help="テスト用: この日付までのデータで実行")
    ap.add_argument("--notify", action="store_true", help="Mac の通知センターに結果を出す")
    ap.add_argument("--html", default=None, help="結果をスマホ向けHTMLページとして保存する先（例: docs/index.html）")
    a = ap.parse_args()
    set_account(a.account)
    {"run": cmd_run, "status": cmd_status, "reset": cmd_reset}[a.command](a)


if __name__ == "__main__":
    main()
