#!/usr/bin/env python3
"""FlashAI ETF 2.0 | 三组指数与 ETF 收线观察，只有行情读取和可选的 Bark 通知。
Python 3.11.5+   python -m pip install akshare==1.20.81 "pandas>=2.2,<3"
用 --check 离线自检，--once 预览，--setup 绑定三只 ETF，--watch 常驻。
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    sys.exit('缺少依赖，请先运行 python -m pip install akshare==1.20.81 "pandas>=2.2,<3"')

BASE = Path(__file__).resolve().parent
HOME = Path(os.getenv("FLASH_ETF_HOME", str(BASE / "local"))).expanduser()
CN = timezone(timedelta(hours=8))
# 顺序为科创50、创业板指、上证综指。仅为示例，用户可用 --setup 替换。
BENCH = (("科创50", "sh000688"), ("创业板指", "sz399006"), ("上证综指", "sh000001"))
SAMPLE = ("588000", "159915", "510210")
CLOCKS = tuple(range(585, 691, 15)) + tuple(range(795, 901, 15))
FIELDS = ["open", "high", "low", "close", "volume"]
AGG = dict(zip(FIELDS, ["first", "max", "min", "last", "sum"]))
LABELS = ("15分", "30分", "60分", "日线", "周线", "月线")

LAG = 75
BARK = "BARK_KEY"
BARK_API = "https://api.day.app/push"


class Missing(ValueError):
    """缺行情时只挂起这一对，不在过期数据上产生新事件。"""


def now_cn():
    return datetime.now(CN).replace(tzinfo=None)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def validate(codes):
    if (
        len(codes) != 3
        or len(set(codes)) != 3
        or not all(re.fullmatch(r"(5[0-9]{5}|1[56][0-9]{4})", str(x)) for x in codes)
    ):
        raise ValueError("请按顺序填写 3 个不同的沪深场内 ETF 六位代码，勿填指数代码。")
    return tuple(codes)


def selected(codes=None):
    f = HOME / "etfs.json"
    if codes is not None:
        atomic(f, json.dumps(validate(codes), ensure_ascii=False))
    own = f.exists()
    vals = validate(json.loads(f.read_text(encoding="utf-8-sig"))) if own else SAMPLE
    pairs = [
        (name, idx, ("sh" if etf.startswith("5") else "sz") + etf)
        for (name, idx), etf in zip(BENCH, vals)
    ]
    return pairs, not own


def aklib():
    import akshare as ak

    if hasattr(ak, "set_timeout"):
        ak.set_timeout((10, 45))
    return ak


def calendar_days(today):
    cache = HOME / "sessions.txt"
    days = []
    if cache.exists():
        days = [date.fromisoformat(x) for x in cache.read_text().splitlines() if x]
    if (
        not days
        or days[-1] < today
        or (
            (days[-1] - today).days < 14
            and datetime.fromtimestamp(cache.stat().st_mtime, CN).date() != today
        )
    ):
        try:
            ak = aklib()
            fn = getattr(ak, "calendar_trade_date_hist_sina", None) or ak.tool_trade_date_hist_sina
            got = sorted(set(pd.to_datetime(fn()["trade_date"]).dt.date))
            if len(got) > 250 and (not days or got[-1] >= days[-1]):
                days = got
                atomic(cache, "\n".join(d.isoformat() for d in days))
        except Exception as err:
            print("交易日历更新失败", type(err).__name__, flush=True)
    if not days or today > days[-1]:
        raise Missing("交易日历未覆盖今天，暂停推送。请检查网络并更新 AKShare 或日历。")
    return days


def target(now, days):
    """按收盘端时间取最近完整的 15 分钟，留 75 秒给行情源。"""
    cut = now - timedelta(seconds=LAG)
    if cut.date() in days:
        ticks = [v for v in CLOCKS if v <= cut.hour * 60 + cut.minute]
        if ticks:
            return pd.Timestamp(cut.date()) + pd.Timedelta(minutes=ticks[-1])
    before = [d for d in days if d < cut.date()]
    if not before:
        raise Missing("找不到上一交易日")
    return pd.Timestamp(before[-1]) + pd.Timedelta(hours=15)


def clean(raw, daily):
    if raw is None or raw.empty:
        raise Missing("接口未返回行情")
    d = raw.rename(
        columns={
            "日期": "date",
            "时间": "day",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
        }
    ).copy()
    d.index = pd.to_datetime(d["date" if daily else "day"], errors="coerce")
    if daily:
        d.index = d.index.normalize() + pd.Timedelta(hours=15)
    d = d[FIELDS].apply(pd.to_numeric, errors="coerce")
    d = d.loc[~d.index.isna()].sort_index(kind="stable")
    d = d[~d.index.duplicated(keep="last")]
    # 冲突、无穷或缺损数据不向前填充。最近时段缺口由后续交易时钟检查。
    d = d.loc[
        np.isfinite(d).all(axis=1)
        & (d.volume >= 0)
        & (d.low > 0)
        & (d.high >= d[["open", "close"]].max(axis=1))
        & (d.low <= d[["open", "close"]].min(axis=1))
    ]
    d.index.name = "stamp"
    return d


def quote(code, daily, is_index, source):
    ak = aklib()
    if source == "sina":
        if daily:
            if is_index:
                fn = getattr(ak, "index_zh_daily_sina", None) or ak.stock_zh_index_daily
            else:
                fn = ak.fund_etf_hist_sina
            return clean(fn(symbol=code), True)
        fn = getattr(ak, "stock_zh_a_hist_min_sina", None) or ak.stock_zh_a_minute
        return clean(fn(symbol=code, period="15", adjust=""), False)
    if daily:
        fn = (
            (getattr(ak, "index_zh_hist_em", None) or ak.index_zh_a_hist)
            if is_index
            else ak.fund_etf_hist_em
        )
        return clean(fn(symbol=code[2:], period="daily"), True)
    fn = (
        (getattr(ak, "index_zh_hist_min_em", None) or ak.index_zh_a_hist_min_em)
        if is_index
        else ak.fund_etf_hist_min_em
    )
    return clean(fn(symbol=code[2:], period="15"), False)


def get_data(code, is_index, at, days, source):
    t = quote(code, False, is_index, source)
    if at not in t.index:
        last = t.index[-1] if len(t) else "空"
        raise Missing(f"{code} 缺 {at:%m-%d %H:%M}，源末条 {last}")
    cache = HOME / f"{source}_{code}_D.csv"
    hist = None
    if cache.exists():
        try:
            hist = pd.read_csv(cache, index_col=0, parse_dates=True)[FIELDS]
            if (
                hist.empty
                or hist.index[-1].date() != at.date()
                and (hist.index[-1].date() != days[days.index(at.date()) - 1] or at.hour == 15)
            ):
                hist = None
        except (OSError, ValueError, KeyError, AttributeError):
            hist = None
    refresh = hist is None
    if refresh:
        hist = quote(code, True, is_index, source)
        # 盘中不保存当日的动态日 K。
        hist = hist.loc[hist.index <= at].tail(3200)
    frames = build(t, hist, at, days)
    if refresh:
        atomic(cache, hist.to_csv())
    return frames


def fold(d, group):
    return (
        d.assign(end=d.index).groupby(group, sort=True).agg({**AGG, "end": "last"}).set_index("end")
    )


def period_closed(day, days, kind):
    pos = days.index(day)
    if pos + 1 < len(days):
        following = days[pos + 1]
    else:
        # 日历边界只有到下一个工作日已跨期时才视为结束。
        following = day + timedelta(days=1)
        while following.weekday() > 4:
            following += timedelta(days=1)
    return pd.Period(day, kind) != pd.Period(following, kind)


def build(t, hist, at, days):
    """按半日聚合，不跨午休。日周月仅保留已完成的时段。"""
    t = t.loc[t.index <= at]
    mins = t.index.hour * 60 + t.index.minute
    t = t.loc[mins.isin(CLOCKS) & (t.index.second == 0)]
    i = days.index(at.date())
    if i < 1:
        raise Missing("交易日历不足")
    expected = [
        pd.Timestamp(d) + pd.Timedelta(minutes=m)
        for d in days[max(0, i - 5) : i + 1]
        for m in CLOCKS
        if d != at.date() or m <= at.hour * 60 + at.minute
    ]
    if not t.index[-len(expected) :].equals(pd.DatetimeIndex(expected)) or t.volume.iloc[-1] <= 0:
        raise Missing("最近 15 分钟数据滞后、缺 K 或末根无量")
    if len(t) < 64:
        raise Missing("分钟历史不足")
    out = {"15分": t}
    for n, label in [(2, "30分"), (4, "60分")]:
        # 两个交易半日均从半点或整点起，上午的整小时收在 10:30、11:30。
        idx = t.index
        clock = idx.hour * 60 + idx.minute
        base = np.where(clock <= 690, 570, 780)
        serial = (clock - base - 1) // (n * 15)
        group = idx.normalize() + pd.to_timedelta(base + (serial + 1) * (n * 15), unit="m")
        count = t.groupby(group).size()
        k = fold(t, group)
        out[label] = k.loc[(count.to_numpy() == n) & (k.index == count.index)]
    history = hist.loc[hist.index <= at].copy()
    d0 = days[i] if at.hour == 15 else days[i - 1]
    today = t[t.index.date == at.date()]
    bar = pd.DataFrame(
        [
            [
                today.open.iloc[0],
                today.high.max(),
                today.low.min(),
                today.close.iloc[-1],
                today.volume.sum(),
            ]
        ],
        columns=FIELDS,
        index=[at],
    )
    if at.hour == 15:
        if at not in history.index:
            history = pd.concat([history, bar])
        elif not np.isclose(history.close.iloc[-1], bar.close.iloc[0], rtol=0.0004, atol=1e-6):
            raise Missing("日线与分钟线收盘价不一致")
    if (
        len(history) < 61
        or list(history.index[-20:].date) != days[days.index(d0) - 19 : days.index(d0) + 1]
    ):
        raise Missing("日线历史不足或最近20个交易日不完整")
    out["日线"] = history
    for label, freq in [("周线", "W-FRI"), ("月线", "M")]:
        k = fold(history, history.index.to_period(freq))
        if not period_closed(d0, days, freq):
            k = k.iloc[:-1]
        out[label] = k
    if at.hour != 15:
        out["日内"] = pd.concat([history, bar])
    return out


def indicators(data):
    x = data.copy()
    c = x.close
    for n in (12, 26):
        x[f"e{n}"] = c.ewm(span=n, adjust=False).mean()
    x["dif"] = x.e12 - x.e26
    x["dea"] = x.dif.ewm(span=9, adjust=False).mean()
    x["hist"] = 2 * (x.dif - x.dea)

    # Wilder 初始值取前 14 次变化的平均数。
    def wilder(s):
        s = s.copy()
        s.iloc[14] = s.iloc[1:15].mean()
        s.iloc[:14] = np.nan
        return s.ewm(alpha=1 / 14, adjust=False).mean()

    up = wilder(c.diff().clip(lower=0))
    down = wilder((-c.diff()).clip(lower=0))
    x["rsi"] = (100 * up / (up + down)).where((up + down) != 0, 50.0)
    x["ma20"] = c.rolling(20).mean()
    x["ma60"] = c.rolling(60).mean()
    x["floor20"] = x.low.shift().rolling(20).min()
    x["ceil20"] = x.high.shift().rolling(20).max()
    x["volavg"] = x.volume.shift().rolling(20).mean()
    return x


def axis(row):
    if min(row.dif, row.dea) > 0:
        return "零轴上"
    if max(row.dif, row.dea) < 0:
        return "零轴下"
    return "跨零轴"


def pivots(values):
    # 统一在处理后的低点序列上找左右各 2 根的拐点。平台低点取最右侧。
    return [
        i
        for i in range(2, len(values) - 2)
        if values[i] <= min(values[i - 2 : i]) and values[i] < min(values[i + 1 : i + 3])
    ]


# 价格型趋势状态只由历史行情重建。这里不读取用户交易信息，也不维护账户。


@dataclass(frozen=True)
class Rules:
    atr: float = 3.0
    volume: float = 1.0
    window: int = 3
    monthly: bool = True
    weekly: bool = True
    protect: bool = True
    impulse: bool = True
    low_only: bool = False
    slope: bool = True


def week_features(w):
    """当前周收盘时才确认两周前的转折，不把结果写回转折周。"""
    w = indicators(w)
    z = pd.DataFrame(index=w.index)
    e = w.close.ewm(span=10, adjust=False).mean()
    z["w_up"] = (w.close > e) & (e > e.shift()) & (w["hist"] > 0)
    z["w_down"] = (w.close < e) & (e < e.shift()) & (w["hist"] < 0)
    z["w_dif"] = w.dif
    z["w_dea"] = w.dea
    z["w_rsi"] = w.rsi
    z["w_note"] = ""
    z["w_side"] = 0
    z["w_div"] = 0
    # 左右各两根，转折点还须为当时的 13 周极值，或相对前转折点形成背离。
    for s, name in [(1, "底"), (-1, "顶")]:
        a = s * (w.low if s == 1 else w.high).to_numpy()
        pts = pivots(a)
        for k, j in enumerate(pts):
            t = w.index[j + 2]
            if j < 12:
                continue
            prev = [p for p in pts[:k] if 5 <= j - p <= 52]
            tags = []
            if prev and a[j] < a[prev[-1]]:
                p = prev[-1]
                for col in ("dif", "rsi"):
                    if s * (w[col].iloc[j] - w[col].iloc[p]) > 0:
                        tags.append(col.upper())
            if a[j] > min(a[j - 12 : j + 1]) and not tags:
                continue
            msg = "确认" + name + "背离 " + "+".join(tags) if tags else "确认阶段" + name + "部拐点"
            info = f"{msg}（{w.index[j]:%Y-%m-%d}，右侧两周确认）"
            if z.at[t, "w_note"]:
                z.at[t, "w_note"] += " / " + info
                z.at[t, "w_side"] = 0
                z.at[t, "w_div"] = 0
            else:
                z.at[t, "w_note"] = info
                z.at[t, "w_side"] = s
                z.at[t, "w_div"] = s if tags else 0
    side = z.w_side.where(z.w_note.ne("")).ffill(limit=5)
    div = z.w_div.where(z.w_note.ne("")).ffill(limit=5)
    z["w_bottom"] = side.eq(1)
    z["w_top"] = side.eq(-1)
    z["w_bull_div"] = div.eq(1)
    z["w_bear_div"] = div.eq(-1)
    z["w_context"] = z.w_note.astype("string").where(z.w_note.ne("")).ffill(limit=5).fillna("")
    z["w_date"] = w.index
    return z


def month_features(m):
    ma = m.close.rolling(10).mean()
    z = pd.DataFrame(index=m.index)
    z["m_ma"] = ma
    z["m_date"] = m.index
    z["m_regime"] = np.select(
        [
            ma.shift(3).isna(),
            (m.close >= ma) & (ma >= ma.shift(3)),
            (m.close < ma) & (ma < ma.shift(3)),
        ],
        ["预热", "偏强", "偏弱"],
        "过渡",
    )
    return z


def daily_engine(left, right, rule=Rules()):
    """月周按真实收盘日向前取最近值。在每日收盘生成信号及其对应的参考保护线。"""
    d = indicators(left["日线"])
    fund = indicators(right["日线"])
    if len(left["月线"]) < 13 or len(left["周线"]) < 26 or len(fund) < 61:
        raise Missing("历史不足，至少需要13个已结束月、26周和61个交易日")
    day = d.index.intersection(fund.index)
    if len(day) < 61 or not d.index[-20:].equals(fund.index[-20:]):
        raise Missing("指数与 ETF 日线不齐")
    z = month_features(left["月线"]).reindex(day, method="ffill")
    w = week_features(left["周线"]).reindex(day, method="ffill")
    z = z.join(w)
    z.loc[z.w_date != z.index, "w_note"] = ""
    z["m_change"] = (z.m_date == z.index) & (z.m_regime != z.m_regime.shift())
    for col in ["w_up", "w_down", "w_bottom", "w_top", "w_bull_div", "w_bear_div"]:
        z[col] = z[col].eq(True)
    z["close"] = fund.close
    z["index_close"] = d.close
    z["ma20"] = fund.ma20
    z["index_ma20"] = d.ma20
    z["index_ma60"] = d.ma60
    z["dif"] = d.dif
    z["dea"] = d.dea
    z["rsi"] = d.rsi
    prev = fund.close.shift()
    tr = pd.concat(
        [fund.high - fund.low, (fund.high - prev).abs(), (fund.low - prev).abs()], axis=1
    ).max(axis=1)
    z["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    z["v_ratio"] = fund.volume / fund.volavg.replace(0, np.nan)
    vol = (z.v_ratio >= rule.volume) & (fund.volume.rolling(21).min().reindex(day) > 0)
    high = d.close > d.ceil20
    recover = ((d.close > d.ma20) & (d.close.shift() <= d.ma20.shift())) | (
        (d["hist"] > 0) & (d["hist"].shift() <= 0)
    )
    rebound = recover.rolling(3, min_periods=1).max().eq(1)
    # 普通通道在弱月线下只允许周底配合放量突破。低位脉冲另行判断。
    z["reversal"] = z.w_bottom & (z.w_rsi > 35)
    z["month_ok"] = z.m_regime.isin(["过渡", "偏强"]) | (
        (z.m_regime == "偏弱") & z.reversal & high.reindex(day) & (z.v_ratio >= 1.2)
    )
    z["week_ok"] = (z.w_up | z.reversal) & ~z.w_bear_div
    if not rule.monthly:
        z["month_ok"] = True
    if not rule.weekly:
        z["week_ok"] = True
    z["trend_ok"] = z.month_ok & z.week_ok
    # 已收周线处于低位，且出现有量有幅度的转强。可在月趋势偏弱时发出风险更高的反转观察。
    z["impulse"] = (
        rule.impulse
        & (z.w_bottom | (z.w_rsi < 40))
        & ~z.w_bear_div
        & (z.v_ratio >= 1.5)
        & ((z.close - z.close.shift()) >= 1.5 * z.atr.shift())
    )
    z["pass_gate"] = z.impulse | (z.trend_ok & (z.reversal if rule.low_only else True))
    z["ma_rising"] = z.index_ma60 > z.index_ma60.shift(10)
    if rule.slope:
        z["pass_gate"] = z.impulse | (z.pass_gate & z.ma_rising & (z.index_close >= z.index_ma60))
    z["confirm"] = (
        z.pass_gate
        & vol
        & (d.close > d.ma20).reindex(day)
        & (fund.close > fund.ma20).reindex(day)
        & (d["hist"] > 0).reindex(day)
        & (d.close > d.close.shift()).reindex(day)
        & (high | rebound).reindex(day)
        & (z.atr > 0)
        & z.index_ma60.notna()
        & z.m_regime.ne("预热")
        & z.m_ma.notna()
        & z.w_rsi.notna()
    )
    z["breakout"] = high.reindex(day)
    z["weak"] = (d.close.lt(d.ma60) & d.close.shift().lt(d.ma60.shift()) & (d["hist"] < 0)).reindex(
        day
    )
    z["top_warning"] = (
        ((z.w_top | z.w_down) & (z.index_close < z.index_ma20) & (z.dif < z.dea))
        if rule.weekly
        else False
    )
    z["monthly_exit"] = (
        ((z.m_regime == "偏弱") & (z.index_close < z.index_ma20) & (z.dif < z.dea))
        if rule.monthly
        else False
    )
    state = []
    start = pd.NaT
    floor = peak = last_sent = base = unit = np.nan
    for r in z.itertuples():
        event = 0
        desc = ""
        before = floor
        old = start
        raised = False
        if pd.notna(start):
            if rule.protect and r.close <= floor:
                desc = "日线收盘触及移动保护线"
            elif r.weak:
                desc = "连续两日低于60日均线，日线动能偏弱"
            elif r.top_warning:
                desc = "周线转弱或顶部拐点后，日线失守20日均线"
            elif r.monthly_exit:
                desc = "月线偏弱且日线跌破20日均线"
            if desc:
                event = -1
                start = pd.NaT
                floor = peak = last_sent = base = unit = np.nan
            else:
                peak = max(peak, r.close)
                if rule.protect:
                    # 收盘后更新，次日生效。波动收窄也不把新线抬到当日收盘价上方。
                    floor = max(floor, min(peak - rule.atr * r.atr, r.close - r.atr))
                    if floor >= last_sent + r.atr and floor > last_sent:
                        raised = True
                        last_sent = floor
        elif r.confirm:
            event = 1
            start = r.Index
            peak = base = r.close
            unit = r.atr
            floor = last_sent = base - rule.atr * unit if rule.protect else np.nan
            desc = ("低位放量反转" if r.impulse else "周底回升" if r.reversal else "周线走强") + (
                "，突破前20日高点" if r.breakout else "，近日站回均线或MACD金叉"
            )
        state.append((event, desc, start, old, before, floor, base, unit, raised))
    for name, col in zip(
        [
            "event",
            "reason",
            "anchor",
            "previous_anchor",
            "prior_guard",
            "guard",
            "base",
            "unit",
            "raised",
        ],
        zip(*state),
    ):
        z[name] = col
    return z


def hourly_engine(left, right, z, rule=Rules()):
    """每个日线确认最多选一次。只读确认后的完整小时，午休断开。"""
    a, b = left["60分"], right["60分"]
    if len(a) < 24 or len(b) < 24 or not a.index[-24:].equals(b.index[-24:]):
        raise Missing("小时线未对齐或不足24根")
    h = pd.DataFrame(index=b.index.intersection(a.index))
    for code, frame in [("ix", a), ("etf", b)]:
        h[code] = frame.close
        h[code + "_ema"] = frame.close.ewm(span=20, adjust=False, min_periods=20).mean()
    h["low"] = b.low
    h["prev"] = b.close.shift()
    h["ix_prev"] = a.close.shift()
    h = h.join(z[["anchor", "guard", "base", "unit", "event"]].reindex(h.index, method="ffill"))
    h["age"] = z.index.normalize().searchsorted(
        h.index.normalize(), side="right"
    ) - z.index.normalize().searchsorted(h.anchor.dt.normalize(), side="right")
    # 盘中 z 只有昨日收盘，按交易日期修正当日序号。
    h.loc[h.index.normalize() > z.index[-1].normalize(), "age"] += 1
    h["eligible"] = h.anchor.notna() & (h.age >= 1) & (h.age <= rule.window)
    h["cap"] = h.base + h.unit
    h["bottom"] = np.maximum(h.guard, h.base - h.unit)
    h["ready"] = (
        h.eligible
        & (h.etf > h.bottom)
        & (h.etf <= h.cap)
        & (h.etf >= h.etf_ema)
        & (h.ix >= h.ix_ema)
        & (h.etf > h.prev)
        & (h.ix > h.ix_prev)
    )
    h["first"] = h.ready & (h.ready.groupby(h.anchor).cumsum() == 1)
    return h


def early_frame(left, right, z, tf):
    """只提示。用最近已结束的日线作参考，日线收盘时由日线信号接管。"""
    a, b = left[tf], right[tf]
    if len(a) < 32 or len(b) < 32 or not a.index[-24:].equals(b.index[-24:]):
        raise Missing(tf + "数据未对齐或不足32根")
    ix = a.index.intersection(b.index)
    u = z[
        [
            "anchor",
            "guard",
            "index_ma20",
            "ma20",
            "trend_ok",
            "w_rsi",
            "w_bottom",
            "atr",
            "index_close",
        ]
    ].reindex(ix, method="ffill")
    u["price"] = b.close
    ea = a.close.ewm(span=20, adjust=False, min_periods=20).mean()
    eb = b.close.ewm(span=20, adjust=False, min_periods=20).mean()
    ok = (a.close >= ea).reindex(ix) & (b.close >= eb).reindex(ix)
    neg = (a.close < ea).reindex(ix) & (b.close < eb).reindex(ix)
    ctx = u.trend_ok.eq(True) | u.w_bottom.eq(True) | (u.w_rsi < 40)
    near = abs(u.price - u.ma20) <= u.atr
    regain = ok & ~ok.shift(fill_value=False) & near & ctx & u.anchor.isna()
    risk = neg & ~neg.shift(fill_value=False) & (u.price <= u.guard + u.atr) & u.anchor.notna()
    pierce = (u.price <= u.guard) & (u.price.shift() > u.guard) & u.anchor.notna()
    u["side"] = np.select([risk | pierce, regain], [-1, 1], 0)
    u.loc[ix.hour == 15, "side"] = 0
    return u


def early_events(left, right, z):
    # 同一交易日先报一次 30 分钟变化，15 分钟单独变化仅在详细模式显示。
    # 两个周期同向时允许一次升级；冲突时保持静默。
    fifteen = early_frame(left, right, z, "15分")
    thirty = early_frame(left, right, z, "30分")
    same = fifteen.side.where(fifteen.side != 0).groupby(fifteen.index.normalize()).ffill(limit=1)
    joint = thirty.side.reindex(fifteen.index, fill_value=0)
    syn = (joint != 0) & (joint == same)
    conflict = (joint != 0) & (fifteen.side != 0) & (joint != fifteen.side)
    data = pd.DataFrame(index=fifteen.index)
    data["sign"] = joint.where(joint != 0, fifteen.side)
    data["tf"] = np.select([syn, joint != 0], ["15+30分", "30分"], "15分")
    data["silent"] = conflict | data.sign.eq(0)
    data["level"] = np.select([syn, joint != 0], [3, 2], 1)
    data.loc[data.silent, "level"] = 0
    prev = data.groupby([data.index.normalize(), data.sign])["level"].cummax()
    prev = prev.groupby([data.index.normalize(), data.sign]).shift(fill_value=0)
    return data[(data.level > prev) & ~data.silent]


def priority(events):
    return {k: v for k, v in events.items() if not k.startswith("detail|")}


def evaluate(name, idx, etf, left, right, at, sample=False):
    z = daily_engine(left, right)
    h = hourly_engine(left, right, z)
    a = early_events(left, right, z)
    r = z.iloc[-1]
    if pd.isna(r.m_ma) or pd.isna(r.atr) or pd.isna(r.w_rsi):
        raise Missing("长周期还未预热完成")
    lp = left["15分"].close.iloc[-1]
    fp = right["15分"].close.iloc[-1]
    if (
        z.index[-1] != (left["日线"].index[-1])
        or left["15分"].index[-1] != at
        or right["15分"].index[-1] != at
    ):
        raise Missing("时间不一致")
    if (right["日线"].tail(21).volume <= 0).any():
        raise Missing("最近21天的 ETF 成交量不完整")
    active = pd.notna(r.anchor)
    phase = "日线信号有效" if active else "等待日线确认"
    title = (
        f"{name} {idx[2:]} · {'示例' if sample else ''}ETF {etf[2:]}  {at:%Y-%m-%d %H:%M} 北京时间"
    )
    trend = "偏强" if r.w_up else "偏弱" if r.w_down else "震荡"
    structure = (
        "确认底背离"
        if r.w_bull_div
        else "确认顶背离"
        if r.w_bear_div
        else "底部拐点"
        if r.w_bottom
        else "顶部拐点"
        if r.w_top
        else "无近期确认拐点"
    )
    weekly = f"周线 {trend} · {structure} · RSI {r.w_rsi:.1f}"
    brief = [
        title,
        f"指数 {lp:.2f} ｜ ETF {fp:.3f} ｜ {phase}",
        f"月线{r.m_regime} ｜ {weekly}",
        f"日线 {r.name:%m-%d} · {axis(r)} MACD · RSI {r.rsi:.1f} · 量比 {r.v_ratio:.2f}",
    ]
    rows = [
        f"已收月线 {r.m_date:%Y-%m} · 指数10月均线 {r.m_ma:.2f}",
        f"已收周线 {r.w_date:%m-%d} · DIF {r.w_dif:.2f} · DEA {r.w_dea:.2f}",
        f"日线指数 MA20 {r.index_ma20:.2f} · MA60 {r.index_ma60:.2f} · ETF ATR14 {r.atr:.4f}",
    ]
    if r.w_context:
        rows.append("最近周线结构 · " + r.w_context)
    if not active:
        rows.append(
            "常规条件 · 月线"
            + ("通过" if r.month_ok else "受限")
            + " / 周线"
            + ("通过" if r.week_ok else "受限")
            + " / 60日线"
            + ("向上且已站回" if r.ma_rising and r.index_close >= r.index_ma60 else "未通过")
            + " / ETF量比"
            + ("达标" if r.v_ratio >= 1 else "不足")
        )
    events = {}
    if active:
        # 在日线确认当日收盘给出的保护线，从下一交易日生效。
        brief.append(f"信号起点 {r.anchor:%m-%d} · ETF {r.base:.3f} ｜ 收盘保护线 {r.guard:.4f}")
        hit = h[h["first"] & (h.anchor == r.anchor)]
        age = len(z.loc[r.anchor :]) - 1 + int(at.date() > r.name.date())
        lower = max(r.guard, r.base - r.unit)
        if not hit.empty:
            note = f"60分曾于 {hit.index[0]:%m-%d %H:%M} 企稳 · {hit.etf.iloc[0]:.3f}"
        elif r.anchor < h.index[0]:
            note = "60分观察早于可用行情，无法复核参考位置"
        elif age > 3 or (age == 3 and at.hour == 15):
            note = "60分观察期结束，未出现有效位置"
            if age == 3 and at.hour == 15:
                events[f"detail|expire|{r.anchor}"] = note
        else:
            note = f"60分等待企稳 · ETF 参考区 ({lower:.4f}, {r.base + r.unit:.4f}]"
        rows.append(note)
        if hit.empty and age <= 3 and age > 0 and fp <= r.guard and at.hour != 15:
            rows.append("盘中短暂失守保护线，等收盘复核")
    else:
        rows.append("60分尚未开启观察窗口")
    rows.append("15分、30分仅发预警，不改变日线信号")
    if at == r.name:
        if r.m_change:
            events[f"month|{at}"] = f"月线更新 · {r.m_regime}，10月均线 {r.m_ma:.2f}"
        if r.w_note:
            events[f"week|{at}"] = "周线" + r.w_note + "，仅作背景"
        if r.event == 1:
            events[f"confirm|{at}"] = f"日线转强确认 · {r.reason}。未来3个交易日另看60分，{note}。"
        elif r.event == -1:
            events[f"exit|{at}"] = (
                f"日线信号失效 · {r.reason}。ETF 收盘 {r.close:.3f}，此前保护线 {r.prior_guard:.4f}。"
            )
        elif r.raised:
            events[f"guard|{at}"] = f"移动保护线升至 {r.guard:.4f}，下个交易日按收盘价复核。"
    if at in h.index and h.at[at, "first"]:
        events[f"hour|{r.anchor}"] = (
            f"60分位置确认 · 指数与 ETF 同步企稳，ETF {fp:.3f}，参考区 ({lower:.4f}, {r.base + r.unit:.4f}]。不改变日线方向。"
        )
    if at in a.index:
        alert = a.loc[at]
        lead = "detail|" if alert.level == 1 else ""
        txt = "靠近20日线，短线同步回升" if alert.sign == 1 else "保护线附近走弱或盘中触线"
        events[f"{lead}early|{at.date()}|{alert.sign}|{alert.level}"] = (
            f"{alert.tf}提前预警 · {txt}，仅观察，等日线收盘。"
        )
    return "\n".join(brief), rows, events


def bark_send(message):
    key = os.getenv(BARK, "").strip()
    if not key:
        raise ValueError("需先设置环境变量 BARK_KEY（Bark 的设备密钥）")
    # 第一行当通知标题，其余当正文，避免每条通知顶着一大段文字
    head, _, rest = message.partition("\n")
    payload = {
        "device_key": key,
        "title": head[:60],
        "body": (rest.strip() or head)[:1500],
        "group": "FlashAI",
    }
    try:
        req = urllib.request.Request(
            BARK_API,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as reply:
            if json.load(reply).get("code") != 200:
                raise ValueError()
    except Exception:
        # 异常对象和 payload 都可能带设备密钥，禁止输出。
        raise RuntimeError("Bark 发送未确认，请检查网络与 BARK_KEY。") from None


def deliver(db, channel, pairkey, brief, events, send):
    if not events:
        return 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        new = {
            k: v
            for k, v in events.items()
            if not db.execute(
                "SELECT 1 FROM sent WHERE route=? AND pair=? AND event=?", (channel, pairkey, k)
            ).fetchone()
        }
        if not new:
            return 0
        send(
            "FlashAI ETF 2.0 · 仅提醒\n" + brief + "\n" + "\n".join("• " + x for x in new.values())
        )
        db.executemany(
            "INSERT INTO sent VALUES (?,?,?,?)",
            [(channel, pairkey, k, now_cn().isoformat()) for k in new],
        )
        return len(new)


def database(path):
    db = sqlite3.connect(path, timeout=25)
    db.execute(
        "CREATE TABLE IF NOT EXISTS sent(route TEXT,pair TEXT,event TEXT,stamp TEXT,"
        "PRIMARY KEY(route,pair,event))"
    )
    with db:
        db.execute(
            "DELETE FROM sent WHERE stamp<?", ((now_cn() - timedelta(days=400)).isoformat(),)
        )
    return db


def scan(pair, at, days, source, sample):
    name, idx, etf = pair
    left = get_data(idx, True, at, days, source)
    right = get_data(etf, False, at, days, source)
    return evaluate(name, idx, etf, left, right, at, sample)


def safe_error(exc):
    if isinstance(exc, (Missing, RuntimeError)):
        return str(exc)[:150]
    return type(exc).__name__ + "，请检查数据源、依赖版本和网络"


def preview(pairs, sample, source):
    now = now_cn()
    days = calendar_days(now.date())
    at = target(now, days)
    print(f"最近已完成时段 {at:%Y-%m-%d %H:%M} 北京时间 · 仅预览，不推送，不登记提醒。", flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=3 if source == "sina" else 1) as pool:
        jobs = [(p, pool.submit(scan, p, at, days, source, sample)) for p in pairs]
        for pair, job in jobs:
            try:
                summary, rows, events = job.result()
                print(
                    "\n" + summary,
                    *rows,
                    *(list(events.values()) or ["本时段无新增条件"]),
                    sep="\n",
                    flush=True,
                )
            except Exception as e:
                failed += 1
                print(pair[0], "跳过", safe_error(e), flush=True)
    if failed:
        print(f"{failed} 组数据未通过检查，已跳过。")
    return 2 if failed else 0


def watch(pairs, sample, source, push, detailed=False):
    send = bark_send if push else lambda s: print(s, flush=True)
    route = "bark" if push else "console"
    HOME.mkdir(parents=True, exist_ok=True)
    db = database(HOME / "v2_events.sqlite")
    checked, active, complete, tries = None, None, set(), 0
    print("观察中 · 北京时间每根15分钟线结束75秒后检查，午休和休市停查。Ctrl+C 结束。", flush=True)
    try:
        while True:
            now = now_cn()
            if checked != now.date():
                try:
                    days = calendar_days(now.date())
                    checked = now.date()
                except Exception as err:
                    print("暂停，5分钟后重试", safe_error(err), flush=True)
                    time.sleep(300)
                    continue
            if now.date() not in days:
                time.sleep(20)
                continue
            at = target(now, days)
            if at != active:
                active, complete, tries = at, set(), 0
            # 只处理最近一根，不在休市时补发旧消息。
            age = (now - at).total_seconds()
            if not (LAG <= age <= 600) or tries >= 3 or len(complete) == len(pairs):
                time.sleep(10)
                continue
            tries += 1
            for pair in pairs:
                if pair in complete:
                    continue
                key = "/".join(pair[1:])
                try:
                    brief, _, events = scan(pair, at, days, source, sample)
                    if (now_cn() - at).total_seconds() > 600:
                        raise Missing("获取用时过长，已跳过该时段")
                    wanted = events if detailed else priority(events)
                    n = deliver(db, route, key, brief, wanted, send)
                    complete.add(pair)
                    print(f"{at:%m-%d %H:%M} {pair[0]} 完成 · 新提醒 {n}", flush=True)
                except Exception as exc:
                    reason = safe_error(exc)
                    print(f"{at:%m-%d %H:%M} {pair[0]} 第 {tries} 次未完成 · {reason}", flush=True)
                    if tries == 3 and push and not isinstance(exc, RuntimeError):
                        try:
                            deliver(
                                db,
                                route,
                                key,
                                pair[0] + " · " + pair[2] + f" {at:%m-%d %H:%M}",
                                {
                                    "fault/" + str(at.date()): "行情未通过检查，该组暂停本次信号。"
                                    + reason
                                },
                                send,
                            )
                        except Exception:
                            print("状态通知未送达。", flush=True)
            if len(complete) < len(pairs) and tries < 3:
                time.sleep(60)
    finally:
        db.close()


def check():
    """离线、确定性测试，不读取用户配置。"""
    n = 0

    def ok(condition, text):
        nonlocal n
        if not condition:
            raise AssertionError(text)
        n += 1

    days = list(pd.bdate_range("2024-01-01", "2026-12-31").date)

    def at(s):
        return pd.Timestamp("2026-12-17 " + s)

    for stamp, want in [
        ("09:46:14", "2026-12-16 15:00"),
        ("09:46:15", at("09:45")),
        ("11:32", at("11:30")),
        ("13:14", at("11:30")),
        ("13:16:15", at("13:15")),
        ("15:02", at("15:00")),
    ]:
        ok(target(at(stamp), days) == pd.Timestamp(want), "交易时钟")
    ok(target(pd.Timestamp("2026-12-19 10:00"), days) == pd.Timestamp("2026-12-18 15:00"), "跨周末")
    dates = [d for d in days if d <= at("15:00").date()]

    def make(ix):
        seq = 100 + np.arange(len(ix)) * 0.01
        return pd.DataFrame(
            {"open": seq, "high": seq + 1, "low": seq - 1, "close": seq, "volume": 100.0}, index=ix
        )

    t = make(
        pd.DatetimeIndex(
            [pd.Timestamp(d) + pd.Timedelta(minutes=m) for d in dates[-24:] for m in CLOCKS]
        )
    )
    h = make(pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(hours=15) for d in dates[:-1]]))
    g = build(t, h, at("13:15"), days)
    ok(g["60分"].index[-1] == at("11:30"), "不跨午休")
    ok(g["日线"].index[-1].date() == dates[-2], "盘中不纳入日线")
    ok(g["周线"].index[-1].day == 11 and g["月线"].index[-1].month == 11, "未收周月线")
    g = build(t, h, at("15:00"), days)
    ok(g["60分"].volume.iloc[-1] == 400 and g["日线"].volume.iloc[-1] == 1600, "分钟合成")
    for gone in [at("14:15"), at("15:00")]:
        try:
            build(t.drop(gone), h, at("15:00"), days)
        except Missing:
            ok(True, "缺失拦截")
        else:
            ok(False, "未拦截缺失")
    x = indicators(t)
    ok(x.rsi.iloc[-1] == 100, "上涨 RSI")
    msg = []
    with database(":memory:") as db:
        args = (db, "mock", "组1", "测试", {"a": "信号"})
        deliver(*args, msg.append)
        deliver(*args, msg.append)
        ok(len(msg) == 1, "消息去重")
        try:
            deliver(db, "mock", "组1", "测试", {"b": "信号"}, lambda _: 1 / 0)
        except ZeroDivisionError:
            pass
        ok(deliver(db, "mock", "组1", "测试", {"b": "信号"}, msg.append) == 1, "失败可重试")
    brief, rows, _ = evaluate("离线样本", "sh000688", "sh588000", g, g, at("15:00"), True)
    ok("示例" in brief and any("60分" in s for s in rows), "观察预览")
    ok(priority({"detail|x": "短", "confirm|x": "日"}) == {"confirm|x": "日"}, "精简提醒")
    ok(period_closed(date(2026, 12, 18), days, "W-FRI"), "周末前确认")
    p = np.array([8, 7, 6, 5, 4, 5, 6])
    ok(pivots(p) == [4] and not pivots(p[:-1]), "等待两根确认")
    z = daily_engine(g, g)
    ok((z.loc[z.anchor.notna()].groupby("anchor").guard.diff().dropna() >= 0).all(), "保护线不下移")
    h1 = hourly_engine(g, g, z)
    ok(h1.loc[h1["first"], "age"].between(1, 3).all(), "观察窗口限制")
    ok(not early_events(g, g, z).index.isin([at("15:00")]).any(), "日收盘不发盘中提示")
    print(f"通过 {n} 项离线检查。未联网、未发送、未修改提醒状态。")


def main():
    ap = argparse.ArgumentParser(description="FlashAI ETF · 仅监测三组，无下单接口")
    mode = ap.add_mutually_exclusive_group()
    for arg, desc in [
        ("check", "离线自检"),
        ("once", "一次预览（默认）"),
        ("setup", "交互设置 ETF 代码"),
        ("watch", "持续观察"),
        ("test-push", "向 Bark 发送一条测试消息"),
    ]:
        mode.add_argument("--" + arg, action="store_true", help=desc)
    ap.add_argument(
        "--codes", nargs=3, metavar=("科创", "创业", "上证"), help="保存这三个 ETF 代码"
    )
    ap.add_argument(
        "--source", choices=["sina", "em"], default="sina", help="新浪（默认）或东方财富"
    )
    ap.add_argument("--push", action="store_true", help="仅配合 --watch 启用 Bark 推送")
    ap.add_argument("--detailed", action="store_true", help="额外推送单周期预警和观察窗口到期")
    args = ap.parse_args()
    if args.push and not args.watch:
        ap.error("--push 仅用于 --watch")
    if args.check:
        check()
        return 0
    if args.test_push:
        bark_send("FlashAI ETF · 通道测试成功。这是一条测试消息。")
        print("测试消息已提交。")
        return 0
    if args.setup:
        args.codes = input("依次输入科创50、创业板、上证综指 ETF 的六位代码，用空格分开\n").split()
    pairs, sample = selected(args.codes)
    print(" / ".join(n + "→" + e for n, _, e in pairs))
    if sample:
        print("正在使用示例 ETF，使用 --setup 修改观察代码。")
    if args.setup:
        print("已保存。请核对跟踪指数，运行 --once 预览。")
        return 0
    aklib()
    if args.watch:
        watch(pairs, sample, args.source, args.push, args.detailed)
        return 0
    return preview(pairs, sample, args.source)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("观察结束。")
    except ImportError:
        sys.exit('请先安装依赖 python -m pip install akshare==1.20.81 "pandas>=2.2,<3"')
    except (ValueError, RuntimeError) as err:
        sys.exit(str(err))
