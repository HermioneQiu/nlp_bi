"""归因分析：流量指标拆维度贡献度，转化率指标拆结构效应 / 组内效应。

- 流量指标：对每个下钻维度计算各取值的增量与贡献度，贡献度绝对值最大的维度即
  解释力最强的维度。
- 转化率指标：rate = Σ(w_i × r_i)，Δr 拆成
    结构效应 Σ(Δw_i × r_i0) —— 流量占比变化
    组内效应 Σ(w_i0 × Δr_i) —— 各分组自身转化率变化
  交叉项 Δw×Δr 按 Shapley 对称平分给两项，保证两项之和等于总变动。
  每个维度比较 |结构效应| 与最大 |组内效应|，取解释力最强的维度作为结论。
"""
import pandas as pd

def attribute_flow(
    cur: pd.DataFrame, base: pd.DataFrame, dims: list[str], field: str) -> dict:
    total_delta = float(cur[field].sum()) - float(base[field].sum())
    results = []
    for dim in dims:
        c = cur.groupby(dim)[field].sum()
        b = base.groupby(dim)[field].sum()
        idx = c.index.union(b.index)
        delta = c.reindex(idx, fill_value=0) - b.reindex(idx, fill_value=0)
        contrib = delta / total_delta if total_delta else delta * 0.0
        items = [
            {"value": str(k), "delta": float(delta[k]), "contribution": float(contrib[k])}
            for k in idx
        ]
        items.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        results.append(
            {
                "dim": dim,
                "items": items,
                "score": abs(items[0]["contribution"]) if items else 0.0,
            }
        )
    best = max(results, key=lambda r: r["score"]) if results else None
    return {"kind": "flow", "total_delta": total_delta, "dims": results, "best": best}

def attribute_ratio(
    cur: pd.DataFrame,
    base: pd.DataFrame,
    dims: list[str],
    num_field: str,
    den_field: str,) -> dict:
    den0_all = float(base[den_field].sum())
    den1_all = float(cur[den_field].sum())
    rate0 = float(base[num_field].sum()) / den0_all if den0_all else 0.0
    rate1 = float(cur[num_field].sum()) / den1_all if den1_all else 0.0

    results = []
    for dim in dims:
        b = base.groupby(dim)[[num_field, den_field]].sum()
        c = cur.groupby(dim)[[num_field, den_field]].sum()
        idx = b.index.union(c.index)
        b, c = b.reindex(idx, fill_value=0), c.reindex(idx, fill_value=0)

        rows = []
        for k in idx:
            n0, d0 = float(b.loc[k, num_field]), float(b.loc[k, den_field])
            n1, d1 = float(c.loc[k, num_field]), float(c.loc[k, den_field])
            w0 = d0 / den0_all if den0_all else 0.0
            w1 = d1 / den1_all if den1_all else 0.0
            r0 = n0 / d0 if d0 else 0.0
            r1 = n1 / d1 if d1 else 0.0
            dw, dr = w1 - w0, r1 - r0
            rows.append(
                {
                    "value": str(k),
                    "weight0": w0 * 100,
                    "weight1": w1 * 100,
                    "rate0": r0 * 100,
                    "rate1": r1 * 100,
                    "struct_pp": (dw * r0 + dw * dr / 2) * 100,
                    "within_pp": (w0 * dr + dw * dr / 2) * 100,
                    "delta_pp": (r1 - r0) * 100,
                }
            )

        struct_pp = sum(r["struct_pp"] for r in rows)
        top_within = max(rows, key=lambda r: abs(r["within_pp"])) if rows else None
        within_pp = top_within["within_pp"] if top_within else 0.0
        if top_within and abs(within_pp) > abs(struct_pp):
            kind, focus, score = "within", top_within["value"], abs(within_pp)
        else:
            kind, focus, score = "structure", None, abs(struct_pp)

        results.append(
            {
                "dim": dim,
                "kind": kind,
                "focus": focus,
                "struct_pp": struct_pp,
                "within_pp": within_pp,
                "rows": sorted(rows, key=lambda r: abs(r["within_pp"]), reverse=True),
                "score": score,
            }
        )

    best = max(results, key=lambda r: r["score"]) if results else None
    return {
        "kind": "ratio",
        "rate0": rate0 * 100,
        "rate1": rate1 * 100,
        "delta_pp": (rate1 - rate0) * 100,
        "dims": results,
        "best": best,
    }
