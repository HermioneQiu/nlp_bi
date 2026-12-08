"""入口：每日监测 → 异常 → 按下钻维度归因。

与上一版的结构差别只在"判定"这一段被换成了可配置的三种方法，
归因部分完全复用 attribution.py（它的 groupby 求和天然支持多日窗口，
所以日粒度和周粒度共用同一套归因代码）。
"""
from __future__ import annotations

import argparse
import sqlite3
from datetime import date as Date, timedelta as TD
from pathlib import Path

import pandas as pd

import attribution
import detect
import rules as rules_mod
from metrics import MetricStore

BASE_DIR = Path(__file__).resolve().parent
DB = BASE_DIR / "bank_metric.db"

TYPE_LABEL = {"flow": "流量指标", "ratio": "转化率指标",
              "stock": "存量指标", "composite": "复合量指标"}


def _d(s: str) -> Date:
    return Date.fromisoformat(s)


def _shift(d: Date, days: int) -> str:
    return (d + TD(days=days)).isoformat()


def _dim(dim: str) -> str:
    return {"branch": "分行", "product": "授信产品", "stat_date": "日期"}.get(dim, dim)


def fmt_ratio(v: float) -> str:
    return f"{v * 100:.2f}%"


def window_bounds(day: str, period: str) -> dict:
    """当期/基期的起止日。日粒度是单日，周粒度是各 7 天。"""
    d = _d(day)
    if period == "day":
        return {"cur": (day, day), "base": (_shift(d, -1), _shift(d, -1))}
    return {"cur": (_shift(d, -6), day), "base": (_shift(d, -13), _shift(d, -7))}


def fetch_window(store, metric: dict, start: str, end: str) -> pd.DataFrame:
    fields = ([metric["numerator_field"], metric["denominator_field"]]
              if metric["type"] == "ratio" else [metric["field"]])
    cols = ", ".join([store.time_field, *store.dimensions, *fields])
    sql = (f"SELECT {cols} FROM {store.table} "
           f"WHERE {store.time_field} BETWEEN ? AND ?")
    conn = sqlite3.connect(DB)
    try:
        return pd.read_sql_query(sql, conn, params=[start, end])
    finally:
        conn.close()


def print_normal(r: dict) -> None:
    det = r["results"]
    head = f"[正常] {r['label']}（{TYPE_LABEL.get(r['type'], r['type'])}）"
    if r["type"] == "ratio":
        cur = fmt_ratio(r["cur"].value)
        med = fmt_ratio(_median(r))
    else:
        cur = f"{r['cur'].value:,.0f}"
        med = f"{_median(r):,.0f}"
    print(f"{head}：当期 {cur}，历史中位 {med}"
          "（" + r["period_label"] + "，n=" + str(len(r["hist"])) + "）")
    for x in det:
        print(f"        {x['text'] if x['hit'] is not None else '  ' + x['text']}")


def _median(r: dict) -> float:
    vals = sorted(p.value for p in r["hist"])
    if not vals:
        return float("nan")
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2


def print_abnormal(r: dict) -> None:
    print(f"\n[异常] {r['label']}（{TYPE_LABEL.get(r['type'], r['type'])}）  {r['date']}")
    cd = r["cur"]
    if r["type"] == "ratio":
        print(f"       当期 {fmt_ratio(cd.value)}（分子 {cd.num:,.0f} / 分母 {cd.den:,.0f}）")
    else:
        print(f"       当期 {cd.value:,.0f}（基数 {cd.den:,.0f}）")
    hist = sorted(p.value for p in r["hist"])
    if hist:
        lo, hi = hist[0], hist[-1]
        f = fmt_ratio if r["type"] == "ratio" else (lambda v: f"{v:,.0f}")
        print(f"       历史 {len(hist)} 期水平（{r['period_label']}）："
              f"中位 {f(_median(r))}，区间 {f(lo)} ~ {f(hi)}")
    hd = sorted(r["hist_delta"])
    if hd:
        unit = "pp" if r["type"] == "ratio" else "%"
        print(f"       历史同期变动 {len(hd)} 个："
              f"P10 {hd[max(0, int((len(hd)-1)*.1))]*100:+.2f}{unit} / "
              f"中位 {hd[len(hd)//2]*100:+.2f}{unit} / "
              f"P90 {hd[int((len(hd)-1)*.9)]*100:+.2f}{unit}")
    marks = ["①", "②", "③", "④"]
    for i, x in enumerate(r["results"]):
        mark = marks[i] if i < len(marks) else "·"
        flag = "命中" if x["hit"] else ("弃权" if x["hit"] is None else "未命中")
        print(f"       {mark} {x['text']}")
    print(f"       判定：combine={r.get('combine')}，"
          f"{r['n_hit']}/{r['n_used']} 个方法命中 → 异常")


def print_attr(store, metric: dict, r: dict) -> None:
    policy = store.attribution(metric["type"])
    if policy == "none":
        print(f"       归因：{store.type_label(metric['type'])}只监测不归因。")
        return

    b = window_bounds(r["date"], r["period"])
    cur_df = fetch_window(store, metric, *b["cur"])
    base_df = fetch_window(store, metric, *b["base"])
    if cur_df.empty or base_df.empty:
        print("       归因：窗口内无明细数据，跳过。")
        return

    if policy == "contribution":
        attr = attribution.attribute_flow(cur_df, base_df, metric["drill_dims"], metric["field"])
        print_flow_attr(attr)
    else:
        attr = attribution.attribute_ratio(
            cur_df, base_df, metric["drill_dims"],
            metric["numerator_field"], metric["denominator_field"])
        print_ratio_attr(attr)


def print_flow_attr(attr: dict) -> None:
    best = attr["best"]
    if not best or not best["items"]:
        print("       归因：下钻维度无有效数据。")
        return
    action = "拉动" if attr["total_delta"] >= 0 else "拖累"
    print(f"       归因：按「{_dim(best['dim'])}」下钻（贡献度最大的维度）")
    for x in best["items"][:3]:
        print(f"         · {x['value']}：{x['delta']:+,.0f}，贡献 {x['contribution']*100:+.1f}%")
    top = best["items"][0]
    print(f"       结论：主要{action}为「{top['value']}」"
          f"（{top['delta']:+,.0f}，贡献 {top['contribution']*100:+.1f}%）。")


def print_ratio_attr(attr: dict) -> None:
    print(f"       归因：整体 {attr['rate0']:.2f}% → {attr['rate1']:.2f}%"
          f"（{attr['delta_pp']:+.2f}pp）")
    for d in attr["dims"]:
        tag = "结构效应" if d["kind"] == "structure" else f"「{d['focus']}」组内效应"
        print(f"         · 按「{_dim(d['dim'])}」：结构 {d['struct_pp']:+.2f}pp / "
              f"组内 {d['within_pp']:+.2f}pp → 主导：{tag}")
    best = attr["best"]
    if not best:
        return
    if best["kind"] == "structure":
        print(f"       结论：按「{_dim(best['dim'])}」下钻，异常主要来自结构效应"
              f"（{best['struct_pp']:+.2f}pp），即各分组流量占比变化所致。")
    else:
        top = next(r for r in best["rows"] if r["value"] == best["focus"])
        print(f"       结论：按「{_dim(best['dim'])}」下钻，异常主要来自"
              f"「{best['focus']}」的组内效应（{best['within_pp']:+.2f}pp），"
              f"其转化率 {top['rate0']:.2f}% → {top['rate1']:.2f}%，"
              f"占比 {top['weight0']:.1f}% → {top['weight1']:.1f}%。")


def apply_overrides(cfg_by_name: dict, period: str | None, align: bool | None) -> None:
    """命令行强制覆盖，用来演示默认配置之外的组合。"""
    for cfg in cfg_by_name.values():
        if period:
            cfg["period"] = period
        if align is not None:
            cfg["align_weekday"] = align


def run_date(store, cfg_by_name: dict, day: str, show_rule: bool) -> int:
    print(f"\n{'=' * 22} 每日指标监测 {day} {'=' * 22}")
    results = detect.detect_all(store, cfg_by_name, day)
    abnormal = 0
    for r in results:
        if r["skipped"]:
            print(f"[跳过] {r['label']}：{r['skip_reason']}")
            continue
        if show_rule:
            print(f"       规则：{rules_mod.describe(cfg_by_name[r['name']])}")
        if not r["abnormal"]:
            print_normal(r)
            continue
        abnormal += 1
        print_abnormal(r)
        print_attr(store, store.get(r["name"]), r)
    print(f"\n共 {len(results)} 个指标，异常 {abnormal} 个。")
    return abnormal


def main() -> None:
    p = argparse.ArgumentParser(description="指标体系异动监测（v2：三方法 + 双粒度）")
    p.add_argument("date", nargs="?", help="YYYY-MM-DD，默认最新一天")
    p.add_argument("--from", dest="start")
    p.add_argument("--to", dest="end")
    p.add_argument("--period", choices=["day", "week"], help="强制覆盖粒度")
    p.add_argument("--no-align", action="store_true", help="日粒度不按同星期几对齐")
    p.add_argument("--rule", action="store_true", help="打印生效规则")
    a = p.parse_args()

    store = MetricStore()
    raw = rules_mod.load_rules()
    cfg_by_name = rules_mod.resolve(store, raw)
    apply_overrides(cfg_by_name, a.period, False if a.no_align else None)

    dates = [row[0] for row in store.daily_series(store.metrics[0]["name"])]
    if a.start or a.end:
        s = a.start or dates[0]
        e = a.end or dates[-1]
        pick = [d for d in dates if s <= d <= e]
    else:
        pick = [a.date] if a.date else [dates[-1]]

    total = 0
    for d in pick:
        total += run_date(store, cfg_by_name, d, a.rule)
    if len(pick) > 1:
        print(f"\n区间 {pick[0]} ~ {pick[-1]} 共 {len(pick)} 天，累计异常 {total} 个。")


if __name__ == "__main__":
    main()
