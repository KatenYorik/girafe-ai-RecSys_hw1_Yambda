"""Модель аттрактивности s(A, i).

Вопрос модели: какой из релевантных кандидатов поставить выше в списке опорного объекта A,
т. е. какой больше понравится пользователям, которым понравился A.

Обучающие группы (часть B): группа = (пользователь u, опорный объект A), где A — единица
из истории u; в группу входят кандидаты отфильтрованного списка L(A), которые u оценил в B;
таргет — оценка 0/1. Неоценённые кандидаты негативами не считаются (их не показывали).
Группы без разнообразия меток пар не дают и в обучение не идут.

Модель — CatBoostRanker (YetiRank) по признакам ATTR + rel. Скор s(A, i) не зависит от
пользователя: признаки только парные, пользователь лишь задаёт группы и метки. Скоры разных
опорных объектов сравнивать нельзя — ранжирующий лосс учит порядок внутри группы.
"""
import numpy as np
import pandas as pd

from models.features import ATTR
from models.pool import expand, keys


def build_groups(user_anchor: pd.DataFrame, lists: pd.DataFrame, rated: pd.DataFrame,
                 n_items: int, user_chunk: int = 2000) -> pd.DataFrame:
    """user_anchor[user, anchor]; lists[anchor, cand] (сортировка по anchor);
    rated[user, item, rating]. Возвращает [user, anchor, cand, label, row], где row —
    номер строки в lists (для признаков)."""
    la = lists["anchor"].to_numpy()
    assert (np.diff(la) >= 0).all(), "lists должен быть отсортирован по anchor"
    lc = lists["cand"].to_numpy()
    rk = keys(rated["user"], rated["item"], n_items)
    o = np.argsort(rk)
    rk, rv = rk[o], rated["rating"].to_numpy()[o]
    out = []
    users = np.unique(user_anchor["user"])
    for s in range(0, len(users), user_chunk):
        ua = user_anchor[user_anchor["user"].isin(users[s:s + user_chunk])]
        u, row = expand(ua["user"].to_numpy(), ua["anchor"].to_numpy(), la)
        key = keys(u, lc[row], n_items)
        pos = np.searchsorted(rk, key)
        pos = np.minimum(pos, len(rk) - 1)
        hit = rk[pos] == key
        out.append(pd.DataFrame({"user": u[hit].astype(np.int32), "anchor": la[row[hit]],
                                 "cand": lc[row[hit]], "label": rv[pos[hit]].astype(np.int8),
                                 "row": row[hit].astype(np.int64)}))
    g = pd.concat(out, ignore_index=True)
    g["group"] = keys(g["user"], g["anchor"], n_items)
    return g.sort_values(["group", "cand"], kind="stable").reset_index(drop=True)


def informative(groups: pd.DataFrame) -> pd.DataFrame:
    gl = groups.groupby("group")["label"]
    return groups[(gl.transform("max") > gl.transform("min")).to_numpy()]


class AttractivenessModel:
    def __init__(self, features=None, loss: str = "YetiRank", iterations: int = 800,
                 depth: int = 6, learning_rate: float = 0.08, seed: int = 42):
        self.features = list(features) if features is not None else ATTR + ["rel"]
        self.params = dict(loss_function=loss, eval_metric="NDCG:top=10", iterations=iterations,
                           depth=depth, learning_rate=learning_rate, random_seed=seed,
                           od_type="Iter", od_wait=80, verbose=100, thread_count=-1)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "AttractivenessModel":
        from catboost import CatBoostRanker, Pool
        tr = Pool(train[self.features], label=train["label"], group_id=train["group"])
        va = Pool(val[self.features], label=val["label"], group_id=val["group"])
        self.model = CatBoostRanker(**self.params)
        self.model.fit(tr, eval_set=va, use_best_model=True)
        return self

    def predict(self, feats: pd.DataFrame, chunk: int = 1_000_000) -> np.ndarray:
        out = np.empty(len(feats), np.float32)
        for s in range(0, len(feats), chunk):
            out[s:s + chunk] = self.model.predict(feats[self.features].iloc[s:s + chunk])
        return out

    def importance(self) -> pd.Series:
        return pd.Series(self.model.get_feature_importance(type="PredictionValuesChange"), self.features).sort_values(
            ascending=False)
