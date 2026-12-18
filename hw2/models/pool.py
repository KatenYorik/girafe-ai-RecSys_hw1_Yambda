"""Пользовательские кандидаты из готовых i2i-списков.

    C(u) = (∪_{A ∈ H(u)} items(L(A))) \\ known(u),

где H(u) — опорные объекты (единицы известной истории), L(A) — список опорного объекта
(после фильтра релевантности и упорядоченный по выбранному скору), known(u) — все
объекты, которые пользователь уже оценил. Списки разных опорных объектов смешиваются
Reciprocal Rank Fusion: rrf(u, i) = Σ_A 1 / (c + rank_A(i)). Скоры аттрактивности разных
опорных объектов напрямую не сравнимы (PairLogit/YetiRank учат только порядок внутри
группы), поэтому смешиваем по рангам, а не по скорам.
"""
import numpy as np
import pandas as pd

AGG_COLS = ["rel", "attr", "ppr_log", "title_cos", "cooc_log", "cf_sim"]


def keys(user, item, n_items: int) -> np.ndarray:
    return np.asarray(user, np.int64) * n_items + np.asarray(item, np.int64)


def rank_within_anchor(lists: pd.DataFrame, by: str) -> np.ndarray:
    """Ранг кандидата внутри списка опорного объекта по убыванию by (1 — лучший)."""
    return lists.groupby("anchor")[by].rank(method="first", ascending=False).to_numpy(np.int32)


def prepare_lists(lists: pd.DataFrame, order: str) -> pd.DataFrame:
    """Сортировка по anchor + ранг внутри списка по убыванию order — один раз на все порции."""
    lists = lists.sort_values("anchor", kind="stable").reset_index(drop=True)
    return lists.assign(_lrank=rank_within_anchor(lists, order))


def expand(ua_user: np.ndarray, ua_anchor: np.ndarray, list_anchor: np.ndarray):
    """Для пар (user, anchor) возвращает (user, номер строки списка) для всех кандидатов.
    list_anchor должен быть отсортирован."""
    start = np.searchsorted(list_anchor, ua_anchor, "left")
    length = np.searchsorted(list_anchor, ua_anchor, "right") - start
    total = int(length.sum())
    offs = np.arange(total) - np.repeat(np.cumsum(length) - length, length)
    return np.repeat(ua_user, length), np.repeat(start, length) + offs


def build_pool(user_anchor: pd.DataFrame, lists: pd.DataFrame, known: pd.DataFrame,
               n_items: int, m: int | None, order: str, c: float = 60.0,
               user_chunk: int = 1000, agg_cols=AGG_COLS) -> pd.DataFrame:
    """user_anchor[user, anchor]; lists[anchor, cand, ...] (сортировка по anchor);
    known[user, item] — исключаемые объекты; m — лимит кандидатов на пользователя (None — весь пул).
    Возвращает [user, cand, rrf, n_anchors, best_rank, <col>_max/_mean, pool_rank]."""
    if "_lrank" not in lists.columns:                 # иначе списки уже подготовлены prepare_lists
        lists = prepare_lists(lists, order)
    lrank = lists["_lrank"].to_numpy()
    la = lists["anchor"].to_numpy()
    lc = lists["cand"].to_numpy()
    agg_cols = [col for col in agg_cols if col in lists.columns]
    lv = {col: lists[col].to_numpy(np.float32) for col in agg_cols}
    known_keys = np.unique(keys(known["user"], known["item"], n_items))
    users = np.unique(user_anchor["user"])
    out = []
    for s in range(0, len(users), user_chunk):
        uc = users[s:s + user_chunk]
        ua = user_anchor[user_anchor["user"].isin(uc)]
        u, row = expand(ua["user"].to_numpy(), ua["anchor"].to_numpy(), la)
        key = keys(u, lc[row], n_items)
        keep = ~np.isin(key, known_keys)
        key, row = key[keep], row[keep]
        uk, inv = np.unique(key, return_inverse=True)
        rk = lrank[row].astype(np.float64)
        d = {"user": (uk // n_items).astype(np.int32), "cand": (uk % n_items).astype(np.int32),
             "rrf": np.bincount(inv, weights=1.0 / (c + rk)).astype(np.float32),
             "n_anchors": np.bincount(inv).astype(np.float32)}
        best = np.full(len(uk), np.inf)
        np.minimum.at(best, inv, rk)
        d["best_rank"] = best.astype(np.float32)
        for col in agg_cols:
            v = lv[col][row].astype(np.float64)
            mx = np.full(len(uk), -np.inf)
            np.maximum.at(mx, inv, v)
            d[f"{col}_max"] = mx.astype(np.float32)
            d[f"{col}_mean"] = (np.bincount(inv, weights=v) / d["n_anchors"]).astype(np.float32)
        p = pd.DataFrame(d)
        p = p.sort_values(["user", "rrf"], ascending=[True, False], kind="stable")
        p["pool_rank"] = p.groupby("user").cumcount().astype(np.int32) + 1
        if m is not None:
            p = p[p["pool_rank"] <= m]
        out.append(p.reset_index(drop=True))
    return pd.concat(out, ignore_index=True)


def pool_recall(pool: pd.DataFrame, targets: pd.DataFrame, n_items: int, ms=(None,)) -> dict:
    """Recall пула по всем целям пользователя (пользователи без кандидатов дают 0)."""
    n_t = targets.groupby("user").size()
    hit = np.isin(keys(pool["user"], pool["cand"], n_items),
                  keys(targets["user"], targets["item"], n_items))
    out = {}
    for m in ms:
        sel = hit if m is None else hit & (pool["pool_rank"].to_numpy() <= m)
        h = pd.Series(sel.astype(np.int64)).groupby(pool["user"].to_numpy()).sum()
        out["recall_pool" if m is None else f"Recall@{m}"] = float(
            (h.reindex(n_t.index, fill_value=0) / n_t).mean())
    sizes = pool.groupby("user").size().reindex(n_t.index, fill_value=0)
    out["pool_mean"], out["pool_median"] = float(sizes.mean()), float(sizes.median())
    out["users_empty_pool"] = int((sizes == 0).sum())
    return out


def to_recs(pool: pd.DataFrame, score: str, k: int = 10) -> pd.DataFrame:
    """top-k по score → recs[user, item, rank]."""
    p = pool.sort_values(["user", score], ascending=[True, False], kind="stable")
    p = p.assign(rank=p.groupby("user").cumcount() + 1)
    p = p[p["rank"] <= k]
    return pd.DataFrame({"user": p["user"].to_numpy(), "item": p["cand"].to_numpy(),
                         "rank": p["rank"].to_numpy()})
