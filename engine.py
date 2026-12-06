"""売買エンジン。バックテストと仮想口座（ペーパートレード）で同じコードを使う。

1営業日ごとに step(date) を呼ぶと、次の順で処理する:
  1. 前日までに出した注文を、その日の寄付（始値）で約定させる（売り → 買いの順）
  2. 保有株を終値で評価する
  3. 終値を見て売りシグナルを判定 → 翌日の売り注文を出す
  4. 終値を見て買いシグナルを判定 → 翌日の買い注文を出す

その日の終値を見てから同じ日の値段で売買する「未来のぞき見」は起きない作り。
"""
from __future__ import annotations

import math

import pandas as pd

import strategy as S


def new_state(cash: float) -> dict:
    return {"cash": cash, "positions": {}, "pending": [], "trades": [], "equity": [], "last_date": None}


class Engine:
    def __init__(self, cfg: dict, data: dict[str, pd.DataFrame], state: dict | None = None, indicators=None):
        self.cfg = cfg
        self.p = S.params(cfg["strategy"])
        self.lot = cfg["lot_size"]
        self.slip = cfg["slippage"]
        self.mkt = cfg["market_ticker"]
        self.state = state or new_state(cfg["initial_cash"])
        self._alloc = cfg["initial_cash"] / cfg["max_positions"]
        self.strat = S.make(cfg, self._affordable)
        # 日付 → 行 の辞書にしておく（高速化）。比較のときは計算済みのものを使い回せる
        self.rows = indicators or {t: S.add_indicators(df, self.p).to_dict("index") for t, df in data.items()}
        self.last_close: dict[str, float] = {}
        for t, pos in self.state["positions"].items():
            self.last_close[t] = pos.get("last_close", pos["entry_price"])
            pos.setdefault("highest", pos.get("last_close", pos["entry_price"]))

    # ---------- ユーティリティ ----------
    def calendar(self) -> list[pd.Timestamp]:
        src = self.rows.get(self.mkt) or next(iter(self.rows.values()))
        return sorted(src.keys())

    def _bar(self, t, date):
        return self.rows.get(t, {}).get(date)

    def _affordable(self, row) -> bool:
        return row["Close"] * self.lot * (1 + self.slip) <= self._alloc

    def _commission(self, amount: float) -> float:
        if amount <= 0:
            return 0.0
        return max(self.cfg["commission_min"], amount * self.cfg["commission_rate"])

    def equity(self) -> float:
        st = self.state
        return st["cash"] + sum(p["shares"] * self.last_close.get(t, p["entry_price"]) for t, p in st["positions"].items())

    # ---------- 1日分の処理 ----------
    def step(self, date: pd.Timestamp) -> dict:
        st, p = self.state, self.p
        ds = date.strftime("%Y-%m-%d")
        prev = pd.Timestamp(st["last_date"]) if st["last_date"] else None
        log = {"date": ds, "fills": [], "orders": []}

        # 0. 空いている現金を TOPIX ETF で持っている扱いにする（cash_in_market）。
        #    前日の大引けから今日の大引けまでの TOPIX ETF の値動き（配当込み）を現金に反映する。
        if self.cfg.get("cash_in_market"):
            mb = self._bar(self.mkt, date)
            if mb is not None:
                prev_c = st.get("mkt_prev_close")
                if prev_c:
                    r = (mb["Close"] + (mb.get("Dividends", 0) or 0)) / prev_c - 1
                    st["cash"] *= 1 + r
                st["mkt_prev_close"] = mb["Close"]

        # 1. 寄付で約定（売り → 買い）
        keep = []
        for o in sorted(st["pending"], key=lambda o: o["side"] != "sell"):
            bar = self._bar(o["ticker"], date)
            if bar is None:  # 売買停止など → 持ち越し
                keep.append(o)
                continue
            if o["side"] == "sell":
                log["fills"].append(self._sell(o, bar, ds))
            else:
                f = self._buy(o, bar, ds)
                if f:
                    log["fills"].append(f)
        st["pending"] = keep

        # 2. 配当の受け取り（権利落ち日に保有していれば、配当金を現金に加える。税金は考慮しない）
        for t, pos in st["positions"].items():
            bar = self._bar(t, date)
            if bar is not None and bar.get("Dividends", 0) and pos.get("entry_date") != ds:
                amt = pos["shares"] * bar["Dividends"]
                st["cash"] += amt
                pos["dividends"] = pos.get("dividends", 0) + amt

        # 終値で評価
        for t, pos in st["positions"].items():
            bar = self._bar(t, date)
            if bar is not None:
                self.last_close[t] = bar["Close"]
                pos["last_close"] = bar["Close"]
                pos["highest"] = max(pos.get("highest", bar["Close"]), bar["Close"])
                pos["days_held"] += 1
        eq = self.equity()
        st["equity"].append([ds, round(eq, 1)])
        self._alloc = eq / self.cfg["max_positions"]

        bars = {t: r[date] for t, r in self.rows.items() if t != self.mkt and date in r}
        ctx = self.strat.context(date, prev, bars)

        # 3. 売りシグナル
        pending_sell = {o["ticker"] for o in st["pending"] if o["side"] == "sell"}
        for t, pos in st["positions"].items():
            bar = bars.get(t)
            if bar is None or t in pending_sell:
                continue
            reason = self.strat.exit_reason(t, bar, pos, ctx)
            if reason:
                o = {"side": "sell", "ticker": t, "shares": pos["shares"], "reason": reason, "created": ds}
                st["pending"].append(o)
                log["orders"].append(o)

        # 4. 買いシグナル
        held = set(st["positions"]) | {o["ticker"] for o in st["pending"]}
        n_sell = sum(o["side"] == "sell" for o in st["pending"])
        n_buy = sum(o["side"] == "buy" for o in st["pending"])
        slots = self.cfg["max_positions"] - (len(st["positions"]) - n_sell) - n_buy
        if p.get("max_new_per_day"):
            slots = min(slots, p["max_new_per_day"])
        if slots > 0 and S.market_ok(self._bar(self.mkt, date), p):
            cands = [(self.strat.rank(bar), t, bar) for t, bar in bars.items()
                     if t not in held and self._affordable(bar) and self.strat.is_entry(t, bar, ctx)]
            for _, t, bar in sorted(cands, key=lambda x: x[0], reverse=True)[:slots]:
                o = {"side": "buy", "ticker": t, "alloc": round(self._alloc), "atr": bar["atr"],
                     "reason": self.strat.entry_label(bar), "created": ds, "ref_close": bar["Close"],
                     "meta": self.strat.entry_meta(t, bar, ctx)}
                st["pending"].append(o)
                log["orders"].append(o)

        st["last_date"] = ds
        return log

    # ---------- 約定 ----------
    def _sell(self, o, bar, ds):
        st = self.state
        pos = st["positions"].pop(o["ticker"])
        price = bar["Open"] * (1 - self.slip)
        amount = price * pos["shares"]
        fee = self._commission(amount)
        st["cash"] += amount - fee
        cost = pos["entry_price"] * pos["shares"] + pos["entry_fee"]
        pnl = amount - fee - cost + pos.get("dividends", 0)
        tr = {"ticker": o["ticker"], "entry_date": pos["entry_date"], "exit_date": ds,
              "shares": pos["shares"], "entry_price": round(pos["entry_price"], 2), "exit_price": round(price, 2),
              "pnl": round(pnl), "return_pct": round(pnl / cost * 100, 2), "days": pos["days_held"],
              "reason": o["reason"], "entry_reason": pos.get("entry_reason", ""),
              "dividends": round(pos.get("dividends", 0))}
        st["trades"].append(tr)
        self.last_close.pop(o["ticker"], None)
        return {"side": "sell", **tr}

    def _buy(self, o, bar, ds):
        st = self.state
        price = bar["Open"] * (1 + self.slip)
        budget = min(o["alloc"], st["cash"])
        shares = math.floor(budget / (price * self.lot)) * self.lot
        while shares > 0 and shares * price + self._commission(shares * price) > st["cash"]:
            shares -= self.lot
        if shares <= 0:
            return None
        amount = shares * price
        fee = self._commission(amount)
        st["cash"] -= amount + fee
        st["positions"][o["ticker"]] = {
            "shares": shares, "entry_price": price, "entry_fee": fee, "entry_date": ds,
            "stop": self.strat.initial_stop(price, o["atr"]), "days_held": 0, "last_close": price,
            "highest": price,
            "entry_reason": o.get("reason", ""),
            **(o.get("meta") or {}),
        }
        self.last_close[o["ticker"]] = price
        return {"side": "buy", "ticker": o["ticker"], "date": ds, "shares": shares, "price": round(price, 2),
                "reason": o["reason"]}
