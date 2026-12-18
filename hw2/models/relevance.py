"""Модель релевантности r(A, i).

Разметка — автоматическая, по полному тексту («учитель»):
    1, если body_cos ≥ pos_body и tfidf_cos ≥ pos_tfidf   (близки и по смыслу, и по словам);
    0, если body_cos ≤ neg_body и tfidf_cos ≤ neg_tfidf;
    иначе пара не размечается (пограничная зона).
Модель («ученик») видит только признаки REL (заголовки + поведение), а не body_cos/tfidf_cos,
поэтому не может выучить правило разметки.

Разбиение размеченных пар — по опорным объектам (anchor целиком в одной части),
чтобы проверять обобщение на новые опорные объекты.

Ловушка источника. Метка строится по тексту, а dense-источник сам ищет похожие тексты:
среди размеченных dense-пар релевантны ~93 %, среди PPR-пар ~0,6 %. Поведенческие признаки
выдают источник (у dense-пар cooc и ppr обычно 0), и модель на «сырых» метках выучивает
источник, а не связь (AUC 0,998; один признак «пара из dense» даёт 0,98). Поэтому:
  * обучение — на выборке, сбалансированной по метке ВНУТРИ каждого источника;
  * признаки REL_STUDENT — только заголовки и аудитория, без популярности и длины текста
    (длина искусственно влияет на tfidf_cos учителя);
  * качество — ROC-AUC внутри источников и корреляция r с учителем на всех парах.
"""
import numpy as np
import pandas as pd

REL_STUDENT = ["title_cos", "title_jaccard", "title_len_min", "title_len_max",
               "cf_sim", "cooc_log", "ppr_sym_log"]


def label_pairs(feats: pd.DataFrame, pos_body: float, pos_tfidf: float,
                neg_body: float, neg_tfidf: float) -> np.ndarray:
    """float-массив: 1, 0 или NaN (не размечено)."""
    b, t = feats["body_cos"].to_numpy(), feats["tfidf_cos"].to_numpy()
    y = np.full(len(feats), np.nan, np.float32)
    y[(b >= pos_body) & (t >= pos_tfidf)] = 1
    y[(b <= neg_body) & (t <= neg_tfidf)] = 0
    return y


def split_by_anchor(anchors: np.ndarray, frac=(0.7, 0.15, 0.15), seed: int = 42) -> np.ndarray:
    """Возвращает для каждой строки 'train'/'val'/'test' по её anchor."""
    uniq = np.unique(anchors)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    cut1, cut2 = int(frac[0] * len(uniq)), int((frac[0] + frac[1]) * len(uniq))
    part_of = np.empty(len(uniq), dtype="<U5")
    part_of[perm[:cut1]], part_of[perm[cut1:cut2]], part_of[perm[cut2:]] = "train", "val", "test"
    return part_of[np.searchsorted(uniq, anchors)]


def balance_within_source(y: np.ndarray, source: np.ndarray, rng, cap: int | None = None,
                          skip=("ppr+dense",)) -> np.ndarray:
    """Индексы строк: в каждом источнике поровну меток 0 и 1 (не больше cap каждой).
    Источник skip не берём: в нём почти все пары релевантны, баланс невозможен."""
    out = []
    for s in np.unique(source):
        if s in skip:
            continue
        pos = np.flatnonzero((source == s) & (y == 1))
        neg = np.flatnonzero((source == s) & (y == 0))
        n = min(len(pos), len(neg), cap or np.inf)
        out += [rng.choice(pos, int(n), replace=False), rng.choice(neg, int(n), replace=False)]
    return np.sort(np.concatenate(out))


def source_of(in_ppr: np.ndarray, in_dense: np.ndarray) -> np.ndarray:
    return np.where(in_ppr & in_dense, "ppr+dense", np.where(in_ppr, "ppr", "dense"))


class RelevanceModel:
    def __init__(self, features=REL_STUDENT, iterations: int = 1500, depth: int = 6,
                 learning_rate: float = 0.08, seed: int = 42):
        self.features = list(features)
        self.params = dict(loss_function="Logloss", eval_metric="AUC", iterations=iterations,
                           depth=depth, learning_rate=learning_rate, random_seed=seed,
                           od_type="Iter", od_wait=100, verbose=200, thread_count=-1)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "RelevanceModel":
        from catboost import CatBoostClassifier
        self.model = CatBoostClassifier(**self.params)
        self.model.fit(train[self.features], train["label"],
                       eval_set=(val[self.features], val["label"]), use_best_model=True)
        return self

    def predict(self, feats: pd.DataFrame, chunk: int = 1_000_000) -> np.ndarray:
        out = np.empty(len(feats), np.float32)
        for s in range(0, len(feats), chunk):
            out[s:s + chunk] = self.model.predict_proba(feats[self.features].iloc[s:s + chunk])[:, 1]
        return out

    def importance(self) -> pd.Series:
        return pd.Series(self.model.get_feature_importance(), self.features).sort_values(
            ascending=False)


def threshold_for_precision(y: np.ndarray, p: np.ndarray, target: float = 0.8) -> float:
    """Наименьший порог τ, при котором precision на размеченных парах ≥ target."""
    o = np.argsort(-p)
    tp = np.cumsum(y[o] == 1)
    prec = tp / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(prec >= target)
    if len(ok) == 0:
        return 1.0
    # последняя позиция, где precision ещё ≥ target; порог = скор на этой позиции
    return float(p[o][ok.max()])


def classification_report(y: np.ndarray, p: np.ndarray, tau: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    pred = p >= tau
    tp, fp = int(((y == 1) & pred).sum()), int(((y == 0) & pred).sum())
    fn, tn = int(((y == 1) & ~pred).sum()), int(((y == 0) & ~pred).sum())
    return {"ROC-AUC": roc_auc_score(y, p), "AP": average_precision_score(y, p),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1), "n": len(y), "pos_rate": float(y.mean())}
