"""Объединение i2i-источников в один набор пар (anchor, cand).

C(A) = ∪_m Candidates_m(A), дедупликация по паре, флаги источников сохраняются
(они нужны для отчёта, но в признаки моделей не идут: dense_rank выведен из
эмбеддингов учителя разметки).
"""
import numpy as np
import pandas as pd


def union_lists(sources: dict, k: dict | None = None) -> pd.DataFrame:
    """sources: {имя: DataFrame[anchor, cand, rank]}; k: {имя: сколько первых взять}."""
    parts = []
    for name, df in sources.items():
        d = df if k is None or name not in k else df[df["rank"] <= k[name]]
        parts.append(d[["anchor", "cand", "rank"]].rename(columns={"rank": f"{name}_rank"}))
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=["anchor", "cand"], how="outer")
    for name in sources:
        col = f"{name}_rank"
        out[f"in_{name}"] = out[col].notna()
        out[col] = out[col].fillna(0).astype(np.int16)        # 0 — источник пару не нашёл
    out["anchor"] = out["anchor"].astype(np.int32)
    out["cand"] = out["cand"].astype(np.int32)
    return out.sort_values(["anchor", "cand"], kind="stable").reset_index(drop=True)


def source_overlap(union: pd.DataFrame, names) -> pd.Series:
    """Сколько пар нашёл только один источник, два и т. д."""
    key = sum(union[f"in_{n}"].to_numpy().astype(np.int64) << i for i, n in enumerate(names))
    labels = {v: "+".join(n for i, n in enumerate(names) if v >> i & 1) for v in np.unique(key)}
    return pd.Series(key).map(labels).value_counts()
