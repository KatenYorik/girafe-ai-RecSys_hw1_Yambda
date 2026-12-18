"""Финальный ранжировщик пользовательских кандидатов (CatBoostRanker, YetiRank).

Кандидаты — пул из i2i-списков (pool.build_pool, top-M по RRF). Признаки:
  * агрегаты по опорным объектам, приведшим кандидата: rrf, n_anchors, best_rank,
    max/mean релевантности r, аттрактивности s, PPR, косинуса заголовков, совместных лайков;
  * кандидат: популярность (лайки и все оценки в HIST), сглаженная доля лайков;
  * пользователь: размер истории, доля лайков.
Разметка: единицы части C → 1, остальное → 0 (история при этом — только HIST).
На тесте пул собирается по всей известной истории (весь train), модель та же.
"""
import numpy as np
import pandas as pd

from models.pool import AGG_COLS

POOL_FEATURES = ["rrf", "n_anchors", "best_rank", "pool_rank"] + \
    [f"{c}_{a}" for c in AGG_COLS for a in ("max", "mean")]
ITEM_FEATURES = ["cand_deg_log", "cand_nrat_log", "cand_like_rate"]
USER_FEATURES = ["user_n_log", "user_pos_log", "user_like_rate"]
FEATURES = POOL_FEATURES + ITEM_FEATURES + USER_FEATURES


def add_context(pool: pd.DataFrame, item_stats: dict, history: pd.DataFrame) -> pd.DataFrame:
    """item_stats: deg, nrat, like_rate (массивы по объектам, посчитаны по HIST);
    history[user, item, rating] — известная история, по ней признаки пользователя."""
    c = pool["cand"].to_numpy()
    pool = pool.assign(cand_deg_log=np.log1p(item_stats["deg"][c]),
                       cand_nrat_log=np.log1p(item_stats["nrat"][c]),
                       cand_like_rate=item_stats["like_rate"][c])
    us = history.groupby("user")["rating"].agg(["size", "sum", "mean"])
    u = pool["user"].to_numpy()
    us = us.reindex(np.arange(max(u.max() + 1, us.index.max() + 1)), fill_value=0)
    return pool.assign(user_n_log=np.log1p(us["size"].to_numpy()[u]).astype(np.float32),
                       user_pos_log=np.log1p(us["sum"].to_numpy()[u]).astype(np.float32),
                       user_like_rate=us["mean"].to_numpy()[u].astype(np.float32))


def add_labels(pool: pd.DataFrame, positives: pd.DataFrame, n_items: int) -> pd.DataFrame:
    from models.pool import keys
    hit = np.isin(keys(pool["user"], pool["cand"], n_items),
                  keys(positives["user"], positives["item"], n_items))
    return pool.assign(label=hit.astype(np.int8))


class Ranker:
    def __init__(self, features=FEATURES, loss: str = "YetiRank", iterations: int = 1000,
                 depth: int = 6, learning_rate: float = 0.08, seed: int = 42):
        self.features = list(features)
        self.params = dict(loss_function=loss, eval_metric="NDCG:top=10", iterations=iterations,
                           depth=depth, learning_rate=learning_rate, random_seed=seed,
                           od_type="Iter", od_wait=100, verbose=100, thread_count=-1)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "Ranker":
        from catboost import CatBoostRanker, Pool
        tr = Pool(train[self.features], label=train["label"], group_id=train["user"])
        va = Pool(val[self.features], label=val["label"], group_id=val["user"])
        self.model = CatBoostRanker(**self.params)
        self.model.fit(tr, eval_set=va, use_best_model=True)
        return self

    def predict(self, pool: pd.DataFrame, chunk: int = 1_000_000) -> np.ndarray:
        out = np.empty(len(pool), np.float32)
        for s in range(0, len(pool), chunk):
            out[s:s + chunk] = self.model.predict(pool[self.features].iloc[s:s + chunk])
        return out

    def importance(self) -> pd.Series:
        return pd.Series(self.model.get_feature_importance(type="PredictionValuesChange"), self.features).sort_values(
            ascending=False)
