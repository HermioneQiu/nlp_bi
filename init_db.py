"""初始化演示库 bank_metric.db。

维度：日期（stat_date）/ 分行（branch）/ 授信产品（product）
指标：
  valid_credit_cust  有效授信客户数（流量，按日汇总）
  measure_apply      测额客户数（测额通过率的分母）
  measure_pass       测额通过客户数（测额通过率的分子）

刻意注入 4 个异常场景（均从当日开始持续，便于日环比只报一次）：
  2026-11-26  抵押贷有效客户数骤降        -> 流量异常，产品维度贡献最大
  2026-11-28  城东分行有效客户数骤降      -> 流量异常，分行维度贡献最大
  2026-11-27  城西分行测额量激增          -> 转化率异常，结构效应
  2026-11-30  高新分行信用贷通过率骤降    -> 转化率异常，组内效应
"""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "bank_metric.db"

BRANCHES = ["城东分行", "城西分行", "高新分行"]
PRODUCTS = ["信用贷", "抵押贷", "经营贷"]

BASE_CUST = {
    ("城东分行", "信用贷"): 900, ("城东分行", "抵押贷"): 620, ("城东分行", "经营贷"): 480,
    ("城西分行", "信用贷"): 780, ("城西分行", "抵押贷"): 700, ("城西分行", "经营贷"): 520,
    ("高新分行", "信用贷"): 830, ("高新分行", "抵押贷"): 560, ("高新分行", "经营贷"): 460,
}
BRANCH_RATE_MOD = {"城东分行": 1.00, "城西分行": 0.75, "高新分行": 1.15}
PRODUCT_RATE = {"信用贷": 0.42, "抵押贷": 0.30, "经营贷": 0.35}
APPLY_PER_CUST = 1.6  # 测额客户数 ≈ 有效授信客户数 × 1.6

START, END = date(2026, 10, 1), date(2026, 11, 30)

# field: cust=有效客户数, volume=测额量（分子分母同比例，制造结构效应）, pass=通过率
SHOCKS = [
    {"start": "2026-11-26", "branch": "*", "product": "抵押贷", "field": "cust", "factor": 0.55},
    {"start": "2026-11-28", "branch": "城东分行", "product": "*", "field": "cust", "factor": 0.45},
    {"start": "2026-11-27", "branch": "城西分行", "product": "*", "field": "volume", "factor": 2.8},
    {"start": "2026-11-30", "branch": "高新分行", "product": "信用贷", "field": "pass", "factor": 0.45},
]

DDL = """
DROP TABLE IF EXISTS metric_daily;
CREATE TABLE metric_daily (
    stat_date          TEXT    NOT NULL,
    branch             TEXT    NOT NULL,
    product            TEXT    NOT NULL,
    valid_credit_cust  INTEGER NOT NULL,
    measure_apply      INTEGER NOT NULL,
    measure_pass       INTEGER NOT NULL,
    PRIMARY KEY (stat_date, branch, product)
);
CREATE INDEX idx_metric_daily_date ON metric_daily(stat_date);
"""

def dates() -> list[date]:
    return [START + timedelta(days=i) for i in range((END - START).days + 1)]

def shock_factor(day: str, branch: str, product: str, field: str) -> float:
    factor = 1.0
    for s in SHOCKS:
        if field != s["field"] or day < s["start"]:
            continue
        if s["branch"] not in ("*", branch) or s["product"] not in ("*", product):
            continue
        factor *= s["factor"]
    return factor

def build_rows() -> list[tuple]:
    rng = random.Random(20261201)
    rows = []
    for i, d in enumerate(dates()):
        day = d.isoformat()
        trend = 1 + 0.0015 * i
        for branch in BRANCHES:
            for product in PRODUCTS:
                base_cust = BASE_CUST[(branch, product)]
                cust = round(
                    base_cust * trend * rng.uniform(0.97, 1.03)
                    * shock_factor(day, branch, product, "cust")
                )
                apply = round(
                    base_cust * APPLY_PER_CUST * trend * rng.uniform(0.96, 1.04)
                    * shock_factor(day, branch, product, "volume")
                )
                rate = PRODUCT_RATE[product] * BRANCH_RATE_MOD[branch]
                passed = round(
                    apply * rate * rng.uniform(0.996, 1.004)
                    * shock_factor(day, branch, product, "pass")
                )
                rows.append((day, branch, product, cust, apply, passed))
    return rows

def main() -> None:
    rows = build_rows()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(DDL)
        conn.executemany(
            "INSERT INTO metric_daily"
            "(stat_date, branch, product, valid_credit_cust, measure_apply, measure_pass) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        n, start, end = conn.execute(
            "SELECT COUNT(*), MIN(stat_date), MAX(stat_date) FROM metric_daily"
        ).fetchone()
        print(f"bank_metric.db 已生成：{n} 行，{start} ~ {end}，"
              f"{len(BRANCHES)} 分行 × {len(PRODUCTS)} 产品")

        line = conn.execute(
            "SELECT * FROM metric_daily limit 1"
        ).fetchone()
        print(line)
    finally:
        conn.close()

if __name__ == "__main__":
    main()
