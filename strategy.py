"""売買ルール。config.json の strategy.name で切り替える。

どの手法も「大引け後に判断 → 翌営業日の寄付で売買」。共通の条件:
  - 20日平均売買代金が min_turnover 以上（流動性）
  - 1枠の予算で100株買える銘柄だけ

■ pullback（押し目買い）
  買い: 終値 > 200日線、RSI(2) < rsi_entry（短期の売られすぎ）、過去100日の上昇率 >= min_mom
  売り: 終値 > exit_sma日線（リバウンド）／損切り（買値−ATR×stop_atr）／max_hold_days 経過

■ breakout（高値ブレイク＋トレーリングストップ。順張り）
  買い: 終値 > 200日線、終値が過去 breakout_days 日の最高値を更新
  売り: 終値 < 保有中の最高終値 − ATR×trail_atr（上昇が止まって下がり始めたら手じまい）

■ rotation（モメンタム入替。月1回）
  毎月最初の営業日に、200日線より上の銘柄を過去 mom_days 日の上昇率で並べ、上位 max_positions 銘柄を保有。
  上位から外れた銘柄は売り、新しく入った銘柄を買う。

■ rotation の拡張: rot_key=lowvol で「値動きが小さい順」（低ボラティリティ株）、rot_trend=False で200日線の条件なし
■ factor: 各月の時価総額上位の中から、低PBR・低PER・割安×高ROEなどで上位銘柄を持つ（J-Quants のデータが必要）
■ earn: 決算短信の進捗率・上方修正・過去の上振れ実績で買い、一定期間持つ（J-Quants のデータが必要）
■ timing: 1つのETFを移動平均（timing_sma）より上なら持ち、下なら現金
■ exdiv: 配当落ち日に増配銘柄を買い、exdiv_hold 営業日持つ
■ gap: 窓を開けて gap_min 以上上がり、出来高が gap_volx 倍以上で、陽線で引けた銘柄を買い、gap_hold 営業日持つ

■ dgrowth（配当太郎流：連続増配株を買って持つ）
  毎月最初の営業日に、dg_min_years 年以上連続で増配していて利回り dg_min_yield 以上の銘柄を、空き枠の分だけ買う。
  売るのは dg_exit に従う（cut = 減配したら / never = 売らない / days = 一定期間後）。配当は受け取って現金に加える。

■ dividend（配当の権利付最終日に向けた先回り買い）
  過去1年に配当を出した月を「権利確定月」とみなし、その月の権利付最終日の div_buy_days 営業日前に買い、
  div_sell_days 営業日前に売る（配当はもらわず、権利取りの買いで上がる分を狙う）。
  div_growth で増配銘柄に絞る。増配の判定は「その時点までに支払われた配当」だけで行う（直近1年の合計 > その前の1年）。
  候補が多いときは配当利回りが高い順。

候補が多いときは、dividend 以外は過去の上昇率が高い順に買う。
max_new_per_day: 1日に新しく買う銘柄数の上限。相場が崩れたときに一斉に損切りになるのを防ぐ（0 = 上限なし）。
市場フィルター（market_filter）: TOPIX ETF が200日線より下のときは新規買いをしない。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

DEFAULTS = {
    "name": "pullback",
    "trend_sma": 200, "rsi_period": 2, "rsi_entry": 10, "exit_sma": 5, "atr_period": 14,
    "stop_atr": 2.5, "max_hold_days": 10, "min_turnover": 1e9, "rank_lookback": 100,
    "min_mom": -9.0, "market_filter": True,
    "max_new_per_day": 0,  # 1日に新しく買う銘柄数の上限（0 = 上限なし）
    "breakout_days": 50, "trail_atr": 3.0,
    "mom_days": 126,
    # dividend（配当権利日の先回り）
    "div_buy_days": 40,     # 権利付最終日の何営業日前に買うか
    "div_sell_days": 1,     # 権利付最終日の何営業日前に売るか（0 = 権利付最終日の寄付で売る）
    "div_growth": "1y",     # none = 配当があれば対象 / 1y = 前年より増配 / 2y = 2年連続増配
    "div_month_shift": 0,
    # dgrowth（配当太郎流：連続増配株を買って持つ）
    "dg_min_years": 3,        # 何年連続増配を条件にするか
    "dg_min_yield": 0.02,     # 最低の配当利回り
    "dg_exit": "cut",         # cut = 減配したら売る / never = 売らない / days = dg_hold_days 営業日で売る
    "dg_hold_days": 245,
    "dg_rank": "streak",      # streak = 連続増配が長い順 / yield = 利回りが高い順
    # rotation の拡張
    "rot_key": "mom",         # mom = 上昇率が高い順 / lowvol = 値動きが小さい順
    "rot_trend": True,        # True なら200日線より上の銘柄だけ
    "rot_vol_days": 60,
    # timing（1つのETFを移動平均で出し入れ）
    "timing_sma": 200,        # 0 なら持ちっぱなし
    # factor（割安株など。J-Quants のバリュエーション指標を使う）
    "factor_key": "lowpbr",   # lowpbr / lowper / value_roe / pbr1_improve / highroe / bigcap
    "factor_universe": 300,   # 各月の時価総額上位何銘柄を対象にするか
    # バリュートラップ避け（保有中の銘柄にも毎月適用。外れたら売る）
    "factor_improve": False,  # True: 今期予想ROE > 実績ROE（業績が良くなる見込み）
    "factor_mom_min": None,   # 例 0.0: 過去100日の株価が上がっている（下げ続けている銘柄を避ける）
    "factor_roe_min": None,   # 例 0.05: 実績ROEが5%以上（稼ぐ力がある）
    # earn（業績予想のイベント）
    "earn_mode": "progress",  # progress = 進捗率が高い / revision = 上方修正の直後 / progress_beater = 前年に予想を上回った会社×進捗率
    "earn_hold": 60, "earn_q2": 0.60, "earn_q3": 0.85, "earn_rev_min": 0.05,
    # exdiv（配当落ち後に買う）
    "exdiv_hold": 20,
    # gap（決算などで窓を開けて上がった銘柄についていく）
    "gap_min": 0.04, "gap_volx": 3.0, "gap_hold": 40,   # 検証用: 権利確定月をずらす（3 なら権利と関係ない月に売買 → 効果が権利日によるものか確認）
}


def params(p: dict) -> dict:
    return {**DEFAULTS, **p}


# ---------- 指標 ----------
def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    p = params(p)
    df = df.copy()
    c = df["Close"]
    df["sma_trend"] = c.rolling(p["trend_sma"]).mean()
    df["sma_exit"] = c.rolling(p["exit_sma"]).mean()
    df["rsi"] = rsi(c, p["rsi_period"])
    df["atr"] = atr(df, p["atr_period"])
    df["turnover"] = (c * df["Volume"]).rolling(20).mean()
    lb = p["mom_days"] if p["name"] == "rotation" else p["rank_lookback"]
    df["mom"] = c.pct_change(lb)
    df["prev_high"] = c.shift(1).rolling(p["breakout_days"]).max()
    r = c.pct_change()
    df["vol60"] = r.rolling(60).std() * np.sqrt(245)
    df["vol250"] = r.rolling(250).std() * np.sqrt(245)
    df["gap"] = df["Open"] / c.shift(1) - 1
    df["vol_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean().shift(1)
    df["sma_timing"] = c.rolling(p["timing_sma"]).mean() if p["timing_sma"] else 0.0
    if "Dividends" in df.columns:
        d = df["Dividends"].fillna(0.0)
        ttm = d.rolling("365D").sum()
        df["div_ttm"] = ttm
        df["div_prev"] = ttm.reindex(df.index - pd.Timedelta(days=365), method="ffill").to_numpy()
        df["div_prev2"] = ttm.reindex(df.index - pd.Timedelta(days=730), method="ffill").to_numpy()
        df["div_yield"] = ttm / c
        # 連続増配年数（直近1年の配当合計を1年ずつさかのぼって比較。最大6年）
        lags = [ttm] + [pd.Series(ttm.reindex(df.index - pd.Timedelta(days=365 * k), method="ffill").to_numpy(),
                                  index=df.index) for k in range(1, 7)]
        streak = np.zeros(len(df), dtype=int)
        alive = np.ones(len(df), dtype=bool)
        for k in range(6):
            cur, old = lags[k].to_numpy(), lags[k + 1].to_numpy()
            ok = alive & (cur > old * 1.001) & (old > 0)
            streak += ok
            alive = ok
        df["div_streak"] = streak
        # 過去400日に配当落ちがあった月（ビット）= 権利確定月
        mask = np.zeros(len(df), dtype=np.int64)
        idx = df.index
        for e in idx[d.to_numpy() > 0]:
            sel = (idx >= e) & (idx <= e + pd.Timedelta(days=400))
            mask[sel] |= 1 << e.month
        df["div_mask"] = mask
    return df


# ---------- 権利付最終日 ----------
_T2_START = pd.Timestamp("2019-07-16")  # これ以降は受渡しが T+2（それ以前は T+3）


def last_cum_day(year: int, month: int) -> pd.Timestamp:
    """月末が権利確定日の場合の権利付最終日（土日のみ考慮。祝日は無視するので±1日ずれることがある）。"""
    days = pd.bdate_range(pd.Timestamp(year, month, 1), pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0))
    days = days[~((days.month == 12) & (days.day == 31))]  # 大みそかは休場
    off = 2 if days[-1] >= _T2_START else 3
    return days[-1 - off]


def bdays_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """a（含む）から b（含まない）までの平日の数。"""
    return int(np.busday_count(a.date(), b.date()))


# ---------- 手法 ----------
class Strategy:
    periodic = False  # True なら context() の rebalance 日にだけ判定

    def __init__(self, p: dict):
        self.p = params(p)

    def _base_ok(self, row) -> bool:
        return (pd.notna(row["sma_trend"]) and pd.notna(row["mom"])
                and row["Close"] > row["sma_trend"] and row["turnover"] >= self.p["min_turnover"])

    def context(self, date, prev_date, bars: dict) -> dict:
        return {}

    def is_entry(self, t, row, ctx) -> bool:
        raise NotImplementedError

    def exit_reason(self, t, row, pos, ctx) -> str | None:
        raise NotImplementedError

    def entry_label(self, row) -> str:
        return ""

    def rank(self, row) -> float:
        v = row["mom"]
        return v if pd.notna(v) else -9e9

    def entry_meta(self, t, row, ctx) -> dict:
        return {}

    def initial_stop(self, price, atr_value) -> float:
        return 0.0


class Pullback(Strategy):
    def is_entry(self, t, row, ctx):
        return self._base_ok(row) and row["rsi"] < self.p["rsi_entry"] and row["mom"] >= self.p["min_mom"]

    def exit_reason(self, t, row, pos, ctx):
        if row["Close"] < pos["stop"]:
            return "損切り"
        if row["Close"] > row["sma_exit"]:
            return "リバウンド"
        if pos["days_held"] >= self.p["max_hold_days"]:
            return "時間切れ"
        return None

    def entry_label(self, row):
        return f"押し目 RSI={row['rsi']:.1f}"

    def initial_stop(self, price, atr_value):
        return price - self.p["stop_atr"] * atr_value


class Breakout(Strategy):
    def is_entry(self, t, row, ctx):
        return self._base_ok(row) and pd.notna(row["prev_high"]) and row["Close"] > row["prev_high"]

    def exit_reason(self, t, row, pos, ctx):
        trail = max(pos["stop"], pos["highest"] - self.p["trail_atr"] * row["atr"])
        pos["stop"] = trail  # ストップは上にだけ動かす
        if row["Close"] < trail:
            return "利確" if row["Close"] > pos["entry_price"] else "損切り"
        return None

    def entry_label(self, row):
        return f"{self.p['breakout_days']}日高値更新"

    def initial_stop(self, price, atr_value):
        return price - self.p["trail_atr"] * atr_value


class Rotation(Strategy):
    periodic = True

    def __init__(self, p, max_positions, affordable):
        super().__init__(p)
        self.n = max_positions
        self.affordable = affordable

    def _key(self, row):
        if self.p["rot_key"] == "lowvol":
            v = row.get(f"vol{self.p['rot_vol_days']}")
            return -v if v is not None and pd.notna(v) else None
        v = row["mom"]
        return v if pd.notna(v) else None

    def _ok(self, row):
        if row["turnover"] < self.p["min_turnover"] or self._key(row) is None:
            return False
        if self.p["rot_trend"]:
            return pd.notna(row["sma_trend"]) and row["Close"] > row["sma_trend"]
        return True

    def rank(self, row):
        k = self._key(row)
        return k if k is not None else -9e9

    def context(self, date, prev_date, bars):
        rebalance = prev_date is None or date.month != prev_date.month
        if not rebalance:
            return {"rebalance": False}
        ok = [(self._key(row), t) for t, row in bars.items() if self._ok(row) and self.affordable(row)]
        top = {t for _, t in sorted(ok, reverse=True)[: self.n]}
        return {"rebalance": True, "top": top}

    def is_entry(self, t, row, ctx):
        return ctx.get("rebalance", False) and t in ctx["top"]

    def exit_reason(self, t, row, pos, ctx):
        if ctx.get("rebalance") and t not in ctx["top"]:
            return "入替"
        return None

    def entry_label(self, row):
        if self.p["rot_key"] == "lowvol":
            return f"低ボラ {row.get('vol' + str(self.p['rot_vol_days']), 0) * 100:.0f}%"
        return f"上昇率上位 {row['mom'] * 100:+.0f}%"


class Dividend(Strategy):
    def __init__(self, p):
        super().__init__(p)
        self._target = {}

    def context(self, date, prev_date, bars):
        nb = date + BDay(1)
        Ls = []
        for k in range(0, 4):
            m = date.replace(day=1) + pd.DateOffset(months=k)
            Ls.append((m.month, last_cum_day(m.year, m.month)))
        return {"nb": nb, "Ls": Ls}

    def _growth_ok(self, row) -> bool:
        g = self.p["div_growth"]
        ttm, p1, p2 = row.get("div_ttm", 0), row.get("div_prev", np.nan), row.get("div_prev2", np.nan)
        if not ttm or ttm <= 0:
            return False
        if g == "none":
            return True
        if pd.isna(p1) or p1 <= 0 or ttm <= p1 * 1.001:
            return False
        if g == "2y":
            return pd.notna(p2) and p2 > 0 and p1 > p2 * 1.001
        return True

    def is_entry(self, t, row, ctx):
        if row["turnover"] < self.p["min_turnover"] or "div_mask" not in row or not self._growth_ok(row):
            return False
        mask = int(row["div_mask"])
        for month, L in ctx["Ls"]:
            src = (month - 1 - self.p["div_month_shift"]) % 12 + 1
            if not mask & (1 << src):
                continue
            n = bdays_between(ctx["nb"], L)
            if self.p["div_sell_days"] < n <= self.p["div_buy_days"]:
                self._target[t] = L
                return True
        return False

    def exit_reason(self, t, row, pos, ctx):
        L = pd.Timestamp(pos["target_L"])
        if bdays_between(ctx["nb"], L) <= self.p["div_sell_days"]:
            return "権利日前に売却"
        return None

    def rank(self, row):
        v = row.get("div_yield", 0)
        return v if pd.notna(v) else 0

    def entry_meta(self, t, row, ctx):
        return {"target_L": self._target[t].strftime("%Y-%m-%d")}

    def entry_label(self, row):
        return f"配当先回り 利回り{row.get('div_yield', 0) * 100:.1f}%"


class DGrowth(Strategy):
    """配当太郎流: 連続増配の大型株を買って持つ。毎月最初の営業日に判定（買い・減配チェック）。"""
    periodic = True

    def context(self, date, prev_date, bars):
        return {"rebalance": prev_date is None or date.month != prev_date.month}

    def is_entry(self, t, row, ctx):
        if not ctx.get("rebalance"):
            return False
        if self.p["dg_min_years"] == 0:
            ok = row.get("div_ttm", 0) > 0
        else:
            ok = row.get("div_streak", 0) >= self.p["dg_min_years"]
        return bool(ok and row.get("div_yield", 0) >= self.p["dg_min_yield"]
                    and row["turnover"] >= self.p["min_turnover"])

    def rank(self, row):
        y = row.get("div_yield", 0)
        y = y if pd.notna(y) else 0
        return y if self.p["dg_rank"] == "yield" else row.get("div_streak", 0) + y

    def exit_reason(self, t, row, pos, ctx):
        mode = self.p["dg_exit"]
        if mode == "days":
            return "期間満了" if pos["days_held"] >= self.p["dg_hold_days"] else None
        if mode == "cut" and ctx.get("rebalance"):
            p1 = row.get("div_prev", np.nan)
            if pd.notna(p1) and p1 > 0 and row.get("div_ttm", 0) < p1 * 0.995:
                return "減配"
        return None

    def entry_label(self, row):
        return f"{int(row.get('div_streak', 0))}年連続増配 利回り{row.get('div_yield', 0) * 100:.1f}%"


def growth_ok(row, g) -> bool:
    ttm, p1, p2 = row.get("div_ttm", 0), row.get("div_prev", np.nan), row.get("div_prev2", np.nan)
    if not ttm or ttm <= 0:
        return False
    if g == "none":
        return True
    if pd.isna(p1) or p1 <= 0 or ttm <= p1 * 1.001:
        return False
    if g == "2y":
        return pd.notna(p2) and p2 > 0 and p1 > p2 * 1.001
    return True


class Timing(Strategy):
    """1つのETFを、終値が移動平均より上なら持ち、下なら手放す（timing_sma=0 なら持ちっぱなし）。"""

    def is_entry(self, t, row, ctx):
        if not self.p["timing_sma"]:
            return True
        return pd.notna(row["sma_timing"]) and row["Close"] > row["sma_timing"]

    def exit_reason(self, t, row, pos, ctx):
        if self.p["timing_sma"] and pd.notna(row["sma_timing"]) and row["Close"] < row["sma_timing"]:
            return f"{self.p['timing_sma']}日線割れ"
        return None

    def entry_label(self, row):
        return f"{self.p['timing_sma']}日線より上" if self.p["timing_sma"] else "持ちっぱなし"


class ExDiv(Strategy):
    """配当落ち日（権利落ち日）の終値を見て、増配銘柄を翌朝買い、exdiv_hold 営業日持つ。"""

    def is_entry(self, t, row, ctx):
        return bool(row.get("Dividends", 0) and row["turnover"] >= self.p["min_turnover"]
                    and growth_ok(row, self.p["div_growth"]))

    def exit_reason(self, t, row, pos, ctx):
        return "期間満了" if pos["days_held"] >= self.p["exdiv_hold"] else None

    def rank(self, row):
        y = row.get("div_yield", 0)
        return y if pd.notna(y) else 0

    def entry_label(self, row):
        return f"配当落ち後 利回り{row.get('div_yield', 0) * 100:.1f}%"


class Gap(Strategy):
    """出来高を伴って窓を開けて上がり、そのまま引けた銘柄（多くは好決算）を翌朝買い、gap_hold 営業日持つ。"""

    def is_entry(self, t, row, ctx):
        return bool(pd.notna(row["gap"]) and pd.notna(row["vol_ratio"])
                    and row["gap"] >= self.p["gap_min"] and row["Close"] >= row["Open"]
                    and row["vol_ratio"] >= self.p["gap_volx"] and row["turnover"] >= self.p["min_turnover"])

    def exit_reason(self, t, row, pos, ctx):
        return "期間満了" if pos["days_held"] >= self.p["gap_hold"] else None

    def rank(self, row):
        return row["vol_ratio"]

    def entry_label(self, row):
        return f"窓開け {row['gap'] * 100:+.1f}% 出来高{row['vol_ratio']:.1f}倍"


class Factor(Strategy):
    """毎月最初の営業日に、その時点の時価総額上位 factor_universe 銘柄の中から、指標で上位 max_positions 銘柄を選んで持つ。
    上位の2倍の順位までに残っていれば持ち続ける（売買を減らすため）。指標はその時点で公表済みの数字だけ。"""
    periodic = True
    LABEL = {"lowpbr": "低PBR", "lowper": "低PER", "value_roe": "割安×高ROE", "pbr1_improve": "PBR1倍割れ×ROE改善予想",
             "highroe": "高ROE", "bigcap": "大型株"}

    def __init__(self, p, n):
        super().__init__(p)
        self.n = n
        self._keys, self._cur = {}, None

    def context(self, date, prev_date, bars):
        if not (prev_date is None or date.month != prev_date.month):
            return {"rebalance": False}
        df = pd.DataFrame({t: {k: r.get(k, np.nan) for k in ("MktCap", "PBR", "PER", "ROE", "FwdROE", "mom")}
                           for t, r in bars.items()}).T.astype(float)
        df = df[df.MktCap.notna()].nlargest(self.p["factor_universe"], "MktCap")
        if self.p["factor_improve"]:
            df = df[df.FwdROE > df.ROE]
        if self.p["factor_mom_min"] is not None:
            df = df[df["mom"] > self.p["factor_mom_min"]]
        if self.p["factor_roe_min"] is not None:
            df = df[df.ROE >= self.p["factor_roe_min"]]
        k = self.p["factor_key"]
        if k == "lowpbr":
            df = df[df.PBR > 0]; key = -df.PBR
        elif k == "lowper":
            df = df[df.PER > 0]; key = -df.PER
        elif k == "value_roe":
            df = df[(df.PBR > 0) & df.ROE.notna()]
            key = -(df.PBR.rank(pct=True) + (-df.ROE).rank(pct=True))
        elif k == "pbr1_improve":
            df = df[(df.PBR > 0) & (df.PBR < 1) & (df.FwdROE > df.ROE)]; key = -df.PBR
        elif k == "highroe":
            df = df[df.ROE.notna()]; key = df.ROE
        else:
            key = df.MktCap
        order = key.sort_values(ascending=False).index.tolist()
        self._keys = {t: i for i, t in enumerate(order)}
        return {"rebalance": True, "top": set(order[: self.n]), "keep": set(order[: self.n * 2])}

    def is_entry(self, t, row, ctx):
        self._cur = t
        return ctx.get("rebalance", False) and t in ctx["top"]

    def rank(self, row):
        return -self._keys.get(self._cur, 9e9)

    def exit_reason(self, t, row, pos, ctx):
        if ctx.get("rebalance") and t not in ctx["keep"]:
            return "入替"
        return None

    def entry_label(self, row):
        return f"{self.LABEL.get(self.p['factor_key'], '')} PBR{row.get('PBR', np.nan):.2f} ROE{row.get('ROE', np.nan) * 100:.1f}%"


class Earn(Strategy):
    """決算短信のイベントで買い、earn_hold 営業日持つ。
    progress: 第2四半期で通期予想の earn_q2 以上、第3四半期で earn_q3 以上の営業利益を稼いでいる（上方修正の予備軍）
    revision: 通期予想を earn_rev_min 以上、上方修正した
    progress_beater: progress の条件に加えて、前の決算期に実績が最初の予想を上回り、下回ったことがない"""

    def _progress_ok(self, row):
        q, pr = row.get("ev_quarter", ""), row.get("ev_progress", np.nan)
        if pd.isna(pr):
            return False
        return (q == "2Q" and pr >= self.p["earn_q2"]) or (q == "3Q" and pr >= self.p["earn_q3"])

    def is_entry(self, t, row, ctx):
        if row["turnover"] < self.p["min_turnover"]:
            return False
        m = self.p["earn_mode"]
        if m == "revision":
            v = row.get("ev_rev_up", np.nan)
            return pd.notna(v) and v >= self.p["earn_rev_min"]
        if m == "progress_beater":
            return self._progress_ok(row) and row.get("ev_beats", 0) >= 1 and row.get("ev_misses", 0) == 0
        return self._progress_ok(row)

    def exit_reason(self, t, row, pos, ctx):
        return "期間満了" if pos["days_held"] >= self.p["earn_hold"] else None

    def rank(self, row):
        v = row.get("ev_rev_up") if self.p["earn_mode"] == "revision" else row.get("ev_progress")
        return v if v is not None and pd.notna(v) else 0

    def entry_label(self, row):
        if self.p["earn_mode"] == "revision":
            return f"上方修正 {row.get('ev_rev_up', 0) * 100:+.0f}%"
        return f"{row.get('ev_quarter', '')} 進捗率{row.get('ev_progress', 0) * 100:.0f}% 上振れ実績{int(row.get('ev_beats', 0) or 0)}回"


def make(cfg: dict, affordable) -> Strategy:
    p = params(cfg["strategy"])
    name = p["name"]
    if name == "pullback":
        return Pullback(p)
    if name == "breakout":
        return Breakout(p)
    if name == "rotation":
        return Rotation(p, cfg["max_positions"], affordable)
    if name == "dividend":
        return Dividend(p)
    if name == "dgrowth":
        return DGrowth(p)
    if name == "timing":
        return Timing(p)
    if name == "factor":
        return Factor(p, cfg["max_positions"])
    if name == "earn":
        return Earn(p)
    if name == "exdiv":
        return ExDiv(p)
    if name == "gap":
        return Gap(p)
    raise ValueError(f"unknown strategy: {name}")


def market_ok(row, p: dict) -> bool:
    if not params(p).get("market_filter", True):
        return True
    return row is not None and pd.notna(row["sma_trend"]) and row["Close"] > row["sma_trend"]
