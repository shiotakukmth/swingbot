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
    def __init__(self, cfg: dict, data: dict[str, pd.DataFrame], state: dict | None = None):
        self.cfg = cfg
        self.p = cfg["strategy"]
        self.lot = cfg["lot_size"]
        self.slip = cfg["slippage"]
        self.mkt = cfg["market_ticker"]
        self.state = state or new_state(cfg["initial_cash"])
        # 日付 → 行 の辞書にしておく（高速化）
        self.rows = {t: S.add_indicators(df, self.p).to_dict("index") for t, df in data.items()}
        self.last_close: dict[str, float] = {}
        for t, pos in self.state["positions"].items():
            self.last_close[t] = pos.get("last_close", pos["entry_price"])

    # ---------- ユーティリティ ----------
    def calendar(self) -> list[pd.Timestamp]:
        src = self.rows.get(self.mkt) or next(iter(self.rows.values()))
        return sorted(src.keys())

    def _bar(self, t, date):
        return self.rows.get(t, {}).get(date)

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
        log = {"date": ds, "fills": [], "orders": []}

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

        # 2. 終値で評価
        for t, pos in st["positions"].items():
            bar = self._bar(t, date)
            if bar is not None:
                self.last_close[t] = bar["Close"]
                pos["last_close"] = bar["Close"]
                pos["days_held"] += 1
        eq = self.equity()
        st["equity"].append([ds, round(eq, 1)])

        # 3. 売りシグナル
        pending_sell = {o["ticker"] for o in st["pending"] if o["side"] == "sell"}
        for t, pos in st["positions"].items():
            bar = self._bar(t, date)
            if bar is None or t in pending_sell:
                continue
            reason = S.exit_reason(bar, pos, p)
            if reason:
                o = {"side": "sell", "ticker": t, "shares": pos["shares"], "reason": reason, "created": ds}
                st["pending"].append(o)
                log["orders"].append(o)

        # 4. 買いシグナル
        held = set(st["positions"]) | {o["ticker"] for o in st["pending"]}
        n_sell = sum(o["side"] == "sell" for o in st["pending"])
        n_buy = sum(o["side"] == "buy" for o in st["pending"])
        slots = self.cfg["max_positions"] - (len(st["positions"]) - n_sell) - n_buy
        if slots > 0 and S.market_ok(self._bar(self.mkt, date), p):
            alloc = eq / self.cfg["max_positions"]
            cands = []
            for t in self.rows:
                if t == self.mkt or t in held:
                    continue
                bar = self._bar(t, date)
                if bar is None or not S.is_entry(bar, p):
                    continue
                if bar["Close"] * self.lot * (1 + self.slip) > alloc:  # 100株も買えない
                    continue
                cands.append((bar["mom"], t, bar))
            for _, t, bar in sorted(cands, reverse=True)[:slots]:
                o = {"side": "buy", "ticker": t, "alloc": round(alloc), "atr": bar["atr"],
                     "reason": f"押し目 RSI={bar['rsi']:.1f}", "created": ds, "ref_close": bar["Close"]}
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
        pnl = amount - fee - cost
        tr = {"ticker": o["ticker"], "entry_date": pos["entry_date"], "exit_date": ds,
              "shares": pos["shares"], "entry_price": round(pos["entry_price"], 2), "exit_price": round(price, 2),
              "pnl": round(pnl), "return_pct": round(pnl / cost * 100, 2), "days": pos["days_held"],
              "reason": o["reason"]}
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
            "stop": S.stop_price(price, o["atr"], self.p), "days_held": 0, "last_close": price,
        }
        self.last_close[o["ticker"]] = price
        return {"side": "buy", "ticker": o["ticker"], "date": ds, "shares": shares, "price": round(price, 2),
                "reason": o["reason"]}
