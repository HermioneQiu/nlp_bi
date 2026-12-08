"""指标语义层：读取 metrics.yaml，把业务指标映射到物理表字段与 SQL 口径。"""
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parent

class MetricStore:
    def __init__(self, path=None):
        with open(path or BASE_DIR / "metrics.yaml", encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        self.table: str = doc["table"]
        self.time_field: str = doc["time_field"]
        self.dimensions: list[str] = doc["dimensions"]
        self.types: dict = doc.get("types", {})
        self.metrics: list[dict] = doc["metrics"]

    def get(self, name: str) -> dict:
        for m in self.metrics:
            if m["name"] == name:
                return m
        raise KeyError(f"未知指标：{name}")

    def type_label(self, type_name: str) -> str:
        return self.types.get(type_name, {}).get("label", type_name)

    def attribution(self, type_name: str) -> str:
        """归因策略：contribution / decompose / none。"""
        return self.types.get(type_name, {}).get("attribution", "none")

    def daily_series(self, name: str) -> list[tuple]:
        """统一的日序列接口，返回 [(stat_date, num, den)]。

        流量类 num=den=当日汇总值（den 兼作基数闸的判断依据）；
        转化率类 num=分子合计、den=分母合计。这样上层做窗口聚合时
        只需要一套规则：比率用 Σnum/Σden，流量用 Σnum。
        """
        m = self.get(name)
        tf = self.time_field
        if m["type"] == "ratio":
            sql = (f"SELECT {tf} AS d, SUM({m['numerator_field']}) AS num, "
                   f"SUM({m['denominator_field']}) AS den "
                   f"FROM {self.table} GROUP BY {tf} ORDER BY {tf}")
        else:
            sql = (f"SELECT {tf} AS d, {m['expr']} AS num, "
                   f"{m['expr']} AS den "
                   f"FROM {self.table} GROUP BY {tf} ORDER BY {tf}")
        return self._conn().execute(sql).fetchall()

    def _conn(self):
        if getattr(self, "_db", None) is None:
            import sqlite3
            self._db = sqlite3.connect(str(BASE_DIR / "bank_metric.db"))
        return self._db

    def series_sql(self, metric: dict) -> str:
        """按日期聚合的序列 SQL；转化率返回分子/分母，由调用方还原成率。"""
        if metric["type"] == "ratio":
            return (
                f"SELECT {self.time_field} AS d, "
                f"SUM({metric['numerator_field']}) AS num, "
                f"SUM({metric['denominator_field']}) AS den "
                f"FROM {self.table} GROUP BY {self.time_field} ORDER BY {self.time_field}"
            )
        return (
            f"SELECT {self.time_field} AS d, {metric['expr']} AS v "
            f"FROM {self.table} GROUP BY {self.time_field} ORDER BY {self.time_field}"
        )
