"""Метрики качества.

Персональная выдача (пункт 5 задания):
    Recall@K = |top-K ∩ T_u| / |T_u|        — по ВСЕМ целевым объектам T_u пользователя
                                             (включая те, что не попали в пул кандидатов);
    NDCG@K   = DCG@K / IDCG@K, бинарная релевантность, IDCG по min(K, |T_u|) идеальным позициям.
    Пользователь без рекомендаций получает 0; пользователи без целевых объектов исключаются.

Ранжирование внутри групп (пункт 4): NDCG@K в группе «пользователь × опорный объект»
по отложенным оценкам 0/1; группы, где все оценки одинаковы, не информативны и исключаются.
"""
import numpy as np
import pandas as pd


def _keys(user, item, n_items: int) -> np.ndarray:
    return np.asarray(user, np.int64) * n_items + np.asarray(item, np.int64)


def personal_metrics(recs: pd.DataFrame, targets: pd.DataFrame, n_items: int,
                     k: int = 10) -> dict:
    """recs[user, item, rank] (rank с 1), targets[user, item]. Пользователи — те, у кого есть цели."""
    n_t = targets.groupby("user").size()
    r = recs[recs["rank"] <= k]
    hit = np.isin(_keys(r["user"], r["item"], n_items),
                  _keys(targets["user"], targets["item"], n_items))
    r = r.assign(hit=hit, gain=hit / np.log2(r["rank"].to_numpy() + 1.0))
    agg = r.groupby("user").agg(hits=("hit", "sum"), dcg=("gain", "sum"))
    agg = agg.reindex(n_t.index, fill_value=0)
    disc = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, k + 2)))]
    idcg = disc[np.minimum(n_t.to_numpy(), k)]
    ndcg = agg["dcg"].to_numpy() / idcg
    recall = agg["hits"].to_numpy() / n_t.to_numpy()
    return {f"NDCG@{k}": float(ndcg.mean()), f"Recall@{k}": float(recall.mean()),
            "users": int(len(n_t)), "targets": int(n_t.sum()),
            "users_with_recs": int(r["user"].nunique())}


def per_user(recs: pd.DataFrame, targets: pd.DataFrame, n_items: int, k: int = 10) -> pd.DataFrame:
    """NDCG@k и Recall@k по пользователям — для бутстрепа разностей."""
    n_t = targets.groupby("user").size()
    r = recs[recs["rank"] <= k]
    hit = np.isin(_keys(r["user"], r["item"], n_items),
                  _keys(targets["user"], targets["item"], n_items))
    r = r.assign(hit=hit, gain=hit / np.log2(r["rank"].to_numpy() + 1.0))
    agg = r.groupby("user").agg(hits=("hit", "sum"), dcg=("gain", "sum")).reindex(n_t.index,
                                                                                 fill_value=0)
    disc = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, k + 2)))]
    return pd.DataFrame({"ndcg": agg["dcg"] / disc[np.minimum(n_t, k)],
                         "recall": agg["hits"] / n_t}, index=n_t.index)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 42) -> tuple:
    """95 % ДИ разности средних (a − b) по пользователям."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def group_ndcg(df: pd.DataFrame, group: str, score: str, label: str = "label",
               k: int = 10) -> dict:
    """NDCG@k внутри групп; группы без разнообразия меток исключаются."""
    g = df.groupby(group)[label]
    keep = (g.transform("max") > g.transform("min")).to_numpy()
    d = df.loc[keep, [group, score, label]]
    d = d.assign(_r=d.groupby(group)[score].rank(method="first", ascending=False))
    d = d.assign(_ir=d.groupby(group)[label].rank(method="first", ascending=False))
    gain = lambda rel, rank: np.where(rank <= k, (2.0 ** rel - 1) / np.log2(rank + 1), 0.0)
    dcg = pd.Series(gain(d[label].to_numpy(), d["_r"].to_numpy())).groupby(d[group].to_numpy()).sum()
    idcg = pd.Series(gain(d[label].to_numpy(), d["_ir"].to_numpy())).groupby(d[group].to_numpy()).sum()
    v = (dcg / idcg).to_numpy()
    return {f"NDCG@{k}": float(v.mean()), "groups": int(len(v)),
            "groups_dropped": int(df[group].nunique() - len(v)), "pairs": int(keep.sum())}
