"""Шаги пайплайна с кешированием артефактов в data/. Каждый шаг — отдельная команда,
чтобы тяжёлые этапы перезапускались независимо (на ноутбуке мало памяти).

    python -m models.pipeline lists      # PPR + dense списки, объединение → data/union.npz
    python -m models.pipeline features   # признаки пар (+ учитель) → data/pair_feats.npz
    python -m models.pipeline relevance  # разметка, модель r, скоры → data/rel_*.{cbm,npz,json}
    python -m models.pipeline attract    # группы B, модель s, скоры → data/attr_*.{cbm,npz,json}
    python -m models.pipeline rank       # пулы, ранжировщик, тест → data/results.json

Параметры (CFG) фиксированы здесь и попадают в отчёт.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models.data import B, C, HIST, TEST, load_ratings, split_train

DATA = Path("data")
CFG = dict(
    seed=42, ratings="data/ratings_20k.npz",
    # PPR (подобран по Recall@M пула на C, models/tune_ppr.py → data/tune_ppr.csv)
    ppr_restart=0.7, ppr_n_iter=5, ppr_beta=0.0, ppr_k=50,
    dense_k=50,
    # разметка релевантности (пороги по квантилям учителя на объединённых парах)
    label_pos_q=0.85, label_neg_q=0.40, label_cap=150_000,
    rel_tau=0.7,   # минимальный τ таблицы, где доля связанных среди размеченных ≥ 0,8
    # аттрактивность
    attr_train_users=8000, attr_val_users=2000,
    # пул и ранжировщик
    rrf_c=60, pool_m=200, rank_train_users=6000, rank_val_users=2000,
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_split():
    df = load_ratings(CFG["ratings"])
    df["part"] = split_train(df, seed=CFG["seed"])
    return df, len(df.attrs["user_ids"]), len(df.attrs["item_ids"])


def save_df(df: pd.DataFrame, path: Path, **meta):
    arr = {c: df[c].to_numpy() for c in df.columns}
    arr = {c: v.astype(str) if v.dtype == object else v for c, v in arr.items()}  # без pickle
    np.savez_compressed(path, **arr,
                        _meta=np.array(json.dumps(meta, default=str)))


def load_df(path: Path) -> pd.DataFrame:
    z = np.load(path)
    return pd.DataFrame({c: z[c] for c in z.files if c != "_meta"})


def item_stats(hist: pd.DataFrame, n_items: int, w: float = 20.0) -> dict:
    deg = np.bincount(hist.loc[hist["rating"] == 1, "item"], minlength=n_items).astype(np.float32)
    nrat = np.bincount(hist["item"], minlength=n_items).astype(np.float32)
    prior = float(hist["rating"].mean())
    return {"deg": deg, "nrat": nrat, "like_rate": ((deg + w * prior) / (nrat + w)).astype(np.float32)}


# --------------------------------------------------------------------- шаги
def step_lists():
    from models.lists import source_overlap, union_lists
    from models.ppr import PPR
    from models.text import knn
    df, n_users, n_items = load_split()
    train = df[df["part"] != TEST]
    hp = df[(df["part"] == HIST) & (df["rating"] == 1)]
    # опорные объекты: всё, что хоть раз лайкнули в train (на тесте история = весь train)
    anchors = np.unique(train.loc[train["rating"] == 1, "item"]).astype(np.int32)
    log(f"опорных объектов {len(anchors):,}")
    ppr = PPR(CFG["ppr_restart"], CFG["ppr_n_iter"], CFG["ppr_beta"], block=768).fit(
        hp, n_users, n_items)
    with_edges = np.intersect1d(anchors, ppr.anchors_with_edges())
    ppr_lists = ppr.neighbors(with_edges, k=CFG["ppr_k"])
    log(f"PPR: якорей {ppr_lists['anchor'].nunique():,}, пар {len(ppr_lists):,}")
    E = np.load(DATA / "emb_body.npy")
    dense = knn(E, anchors, k=CFG["dense_k"], block=1024)
    log(f"dense: пар {len(dense):,}")
    union = union_lists({"ppr": ppr_lists, "dense": dense})
    union = union.merge(ppr_lists[["anchor", "cand", "ppr"]], on=["anchor", "cand"], how="left")
    union["ppr"] = union["ppr"].fillna(0).astype(np.float32)
    save_df(union, DATA / "union.npz", cfg=CFG)
    ov = source_overlap(union, ["ppr", "dense"])
    log(f"объединение: пар {len(union):,}\n{ov.to_string()}")


def step_features():
    import scipy.sparse as sp
    from models.features import PairFeaturizer
    from models.ppr import PPR
    df, n_users, n_items = load_split()
    hist = df[df["part"] == HIST]
    union = load_df(DATA / "union.npz")
    texts = pd.read_pickle(DATA / "texts.pkl")[["title", "content_len"]]
    ppr = PPR(CFG["ppr_restart"], CFG["ppr_n_iter"], CFG["ppr_beta"], block=512,
              verbose=False).fit(hist[hist["rating"] == 1], n_users, n_items)
    fz = PairFeaturizer(hist, n_users, n_items, texts, np.load(DATA / "emb_title.npy"),
                        np.load(DATA / "emb_body.npy"), sp.load_npz(DATA / "tfidf.npz"), ppr)
    feats = fz.transform(union[["anchor", "cand"]], teacher=True)
    for c in ["in_ppr", "in_dense", "ppr_rank", "dense_rank"]:
        feats[c] = union[c].to_numpy()
    log(f"признаки: {feats.shape}")
    save_df(feats, DATA / "pair_feats.npz", cfg=CFG)


def step_relevance():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from models.relevance import (REL_STUDENT, RelevanceModel, balance_within_source,
                                  classification_report, label_pairs, source_of, split_by_anchor)
    feats = load_df(DATA / "pair_feats.npz")
    q = [CFG["label_neg_q"], CFG["label_pos_q"]]
    qb, qt = feats["body_cos"].quantile(q).to_numpy(), feats["tfidf_cos"].quantile(q).to_numpy()
    th = dict(pos_body=float(qb[1]), pos_tfidf=float(qt[1]), neg_body=float(qb[0]),
              neg_tfidf=float(qt[0]))
    y = label_pairs(feats, **th)
    part = split_by_anchor(feats["anchor"].to_numpy(), seed=CFG["seed"])
    src = source_of(feats["in_ppr"].to_numpy(), feats["in_dense"].to_numpy())
    known = ~np.isnan(y)
    rng = np.random.default_rng(CFG["seed"])
    lab_stat = pd.DataFrame({"src": src[known], "y": y[known]}).groupby("src")["y"].agg(["size", "mean"])
    log(f"размечено {known.sum():,} из {len(y):,}\n{lab_stat.round(4).to_string()}")
    feats["label"] = y
    sets = {}
    for name in ("train", "val", "test"):
        idx = np.flatnonzero(known & (part == name))
        sets[name] = feats.iloc[idx[balance_within_source(y[idx], src[idx], rng, CFG["label_cap"])]]
    log({k: len(v) for k, v in sets.items()})
    model = RelevanceModel(REL_STUDENT, seed=CFG["seed"]).fit(sets["train"], sets["val"])
    r = model.predict(feats)
    tau = CFG["rel_tau"]
    rep = {"thresholds_teacher": th, "tau": tau, "features": REL_STUDENT,
           "labels_by_source": lab_stat.round(4).to_dict("index"),
           "n_labeled": int(known.sum()), "n_pairs": int(len(feats)),
           "importance": model.importance().round(2).to_dict()}
    for name in ("train", "val", "test"):
        rep[name] = classification_report(sets[name]["label"].to_numpy(),
                                          r[sets[name].index.to_numpy()], tau)
    te = known & (part == "test")
    rep["test_auc_by_source"] = {s: float(roc_auc_score(y[te & (src == s)], r[te & (src == s)]))
                                 for s in ("dense", "ppr")}
    samp = rng.choice(np.flatnonzero(part == "test"), 300_000, replace=False)
    rep["spearman_teacher_test"] = {
        s: {t: float(spearmanr(r[samp[src[samp] == s]], feats[t].to_numpy()[samp[src[samp] == s]])[0])
            for t in ("body_cos", "tfidf_cos")} for s in ("dense", "ppr")}
    rep["title_cos_spearman"] = {
        s: {t: float(spearmanr(feats["title_cos"].to_numpy()[samp[src[samp] == s]],
                               feats[t].to_numpy()[samp[src[samp] == s]])[0])
            for t in ("body_cos", "tfidf_cos")} for s in ("dense", "ppr")}
    n_anchor = feats["anchor"].nunique()
    rep["tau_table"] = {}
    for t in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        k = r >= t
        lk = known & k
        rep["tau_table"][str(t)] = {
            "пар": int(k.sum()), "доля dense": float((src[k] == "dense").mean()),
            "доля ppr": float((src[k] == "ppr").mean()),
            "ср. длина списка": float(k.sum() / n_anchor),
            "пустых списков": float(1 - len(np.unique(feats["anchor"].to_numpy()[k])) / n_anchor),
            "доля связанных (разметка)": float(y[lk].mean()),
            "ср. body_cos": float(feats["body_cos"].to_numpy()[k].mean())}
    log(json.dumps(rep, indent=1, ensure_ascii=False, default=float))
    model.model.save_model(str(DATA / "rel_model.cbm"))
    save_df(pd.DataFrame({"rel": r, "label": y, "label_part": part}), DATA / "rel_scores.npz")
    (DATA / "rel_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False,
                                                     default=float), encoding="utf-8")


def filtered_lists(feats=None, with_attr=True) -> tuple:
    """Пары после фильтра r ≥ τ (+ скор аттрактивности), отсортированные по anchor."""
    feats = load_df(DATA / "pair_feats.npz") if feats is None else feats
    rs = load_df(DATA / "rel_scores.npz")
    tau = json.loads((DATA / "rel_report.json").read_text(encoding="utf-8"))["tau"]
    feats = feats.assign(rel=rs["rel"].to_numpy())
    if with_attr and (DATA / "attr_scores.npz").exists():
        feats["attr"] = load_df(DATA / "attr_scores.npz")["attr"].to_numpy()
    keep = feats["rel"].to_numpy() >= tau
    return feats, keep, tau


def step_attract():
    from models.attractiveness import AttractivenessModel, build_groups, informative
    from models.metrics import group_ndcg
    df, n_users, n_items = load_split()
    feats, keep, tau = filtered_lists(with_attr=False)
    F = feats[keep].reset_index(drop=True)                   # уже отсортированы по anchor
    ua = df.loc[(df["part"] == HIST) & (df["rating"] == 1), ["user", "item"]].rename(
        columns={"item": "anchor"})
    rng = np.random.default_rng(CFG["seed"])
    users = rng.permutation(np.unique(ua["user"]))
    tr_u = users[:CFG["attr_train_users"]]
    va_u = users[CFG["attr_train_users"]:CFG["attr_train_users"] + CFG["attr_val_users"]]
    rated_b = df.loc[df["part"] == B, ["user", "item", "rating"]]
    gb = build_groups(ua[ua["user"].isin(np.r_[tr_u, va_u])], F[["anchor", "cand"]], rated_b,
                      n_items)
    gb = informative(gb)
    cols = [c for c in feats.columns if c not in ("anchor", "cand")]
    gb = pd.concat([gb.reset_index(drop=True), F.iloc[gb["row"].to_numpy()][cols].reset_index(drop=True)], axis=1)
    tr, va = gb[gb["user"].isin(tr_u)], gb[gb["user"].isin(va_u)]
    log(f"группы B: train {tr['group'].nunique():,} ({len(tr):,} строк), "
        f"val {va['group'].nunique():,} ({len(va):,}); доля 1 = {gb['label'].mean():.3f}")
    model = AttractivenessModel(seed=CFG["seed"]).fit(tr, va)
    s = model.predict(F)
    attr = np.full(len(feats), np.nan, np.float32)
    attr[np.flatnonzero(keep)] = s
    model.model.save_model(str(DATA / "attr_model.cbm"))
    save_df(pd.DataFrame({"attr": attr}), DATA / "attr_scores.npz")

    # пункт 4: на ОДНОМ наборе пар после фильтра сравниваем порядки по оценкам C
    F = F.assign(attr=s)
    rated_c = df.loc[df["part"] == C, ["user", "item", "rating"]]
    ev_u = users[CFG["attr_train_users"] + CFG["attr_val_users"]:]
    gc = build_groups(ua[ua["user"].isin(ev_u)], F[["anchor", "cand"]], rated_c, n_items)
    gc = pd.concat([gc.reset_index(drop=True),
                    F.iloc[gc["row"].to_numpy()][["rel", "attr", "ppr_log", "title_cos",
                                                  "cand_deg_log", "cand_like_rate"]].reset_index(drop=True)], axis=1)
    rep = {"tau": tau, "importance": model.importance().round(2).to_dict(),
           "groups_train": int(tr["group"].nunique()), "groups_val": int(va["group"].nunique()),
           "eval_users": int(len(ev_u)), "eval": {}}
    for name, col in [("relevance r", "rel"), ("attractiveness s", "attr"), ("PPR", "ppr_log"),
                      ("title cosine", "title_cos"), ("popularity", "cand_deg_log"),
                      ("like rate", "cand_like_rate")]:
        rep["eval"][name] = group_ndcg(gc, "group", col, k=10)
    rng2 = np.random.default_rng(CFG["seed"])
    rep["eval"]["random"] = group_ndcg(gc.assign(rnd=rng2.random(len(gc))), "group", "rnd", k=10)
    log(json.dumps(rep, indent=1, ensure_ascii=False, default=float))
    save_df(gc, DATA / "attr_eval_groups.npz")
    (DATA / "attr_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False,
                                                      default=float), encoding="utf-8")


def chunked_pool_stats(ua, lists, known, targets, n_items, order, c, ms, keep_m,
                       user_chunk: int = 1000) -> tuple:
    """Полный пул (без лимита) не держим в памяти: считаем recall по частям пользователей,
    сохраняем только top-keep_m. Пользователи — все, у кого есть цели."""
    from models.pool import build_pool, keys, prepare_lists
    lists = prepare_lists(lists, order)
    n_t = targets.groupby("user").size()
    tkeys = keys(targets["user"], targets["item"], n_items)
    hits = {m: pd.Series(0.0, index=n_t.index) for m in list(ms) + [None]}
    sizes = pd.Series(0, index=n_t.index)
    users = n_t.index.to_numpy()
    tops = []
    for s in range(0, len(users), user_chunk):
        uc = users[s:s + user_chunk]
        p = build_pool(ua[ua["user"].isin(uc)], lists, known[known["user"].isin(uc)], n_items,
                       m=None, order=order, c=c, user_chunk=user_chunk)
        hit = np.isin(keys(p["user"], p["cand"], n_items), tkeys)
        for m in hits:
            sel = hit if m is None else hit & (p["pool_rank"].to_numpy() <= m)
            h = pd.Series(sel.astype(float)).groupby(p["user"].to_numpy()).sum()
            hits[m] = hits[m].add(h, fill_value=0)
        sizes = sizes.add(p.groupby("user").size(), fill_value=0)
        tops.append(p[p["pool_rank"] <= keep_m])
        del p
    out = {("recall_pool" if m is None else f"Recall@{m}"): float((hits[m].reindex(n_t.index).fillna(0) / n_t).mean())
           for m in hits}
    sizes = sizes.reindex(n_t.index).fillna(0)
    out.update(pool_mean=float(sizes.mean()), pool_median=float(sizes.median()),
               users_empty_pool=int((sizes == 0).sum()), users=int(len(n_t)))
    return out, pd.concat(tops, ignore_index=True)


def popularity_recs(likes: np.ndarray, known: pd.DataFrame, users: np.ndarray, n_items: int,
                    k: int = 10) -> pd.DataFrame:
    from models.pool import keys
    top = np.argsort(-likes, kind="stable")[:k + 4000].astype(np.int64)
    u = np.repeat(users.astype(np.int64), len(top))
    it = np.tile(top, len(users))
    ok = ~np.isin(u * n_items + it, keys(known["user"], known["item"], n_items))
    r = pd.DataFrame({"user": u[ok], "item": it[ok]})
    r["rank"] = r.groupby("user").cumcount() + 1
    return r[r["rank"] <= k].reset_index(drop=True)


def step_rank():
    from models.metrics import paired_bootstrap, per_user, personal_metrics
    from models.pool import build_pool, pool_recall, to_recs
    from models.ranker import FEATURES, Ranker, add_context, add_labels
    df, n_users, n_items = load_split()
    feats, keep, tau = filtered_lists()
    cols = ["anchor", "cand", "rel", "attr", "ppr_log", "title_cos", "cooc_log", "cf_sim"]
    ALL = feats[cols].copy()                                  # до фильтра (attr = NaN у отсечённых)
    F = feats.loc[keep, cols].reset_index(drop=True)          # после фильтра
    del feats
    hist = df[df["part"] == HIST]
    train = df[df["part"] != TEST]
    stats = item_stats(hist, n_items)
    M, c = CFG["pool_m"], CFG["rrf_c"]
    res = {"cfg": CFG, "tau": tau}

    # ---------- валидация (история = HIST, цели = единицы C): пункт 3 и обучение ранжировщика
    ua_v = hist.loc[hist["rating"] == 1, ["user", "item"]].rename(columns={"item": "anchor"})
    tgt_v = df.loc[(df["part"] == C) & (df["rating"] == 1), ["user", "item"]]
    known_v = hist[["user", "item"]]
    res["val_pool"] = {}
    for name, lists, order in [("до фильтра, порядок r", ALL.drop(columns="attr"), "rel"),
                               ("после фильтра, порядок r", F, "rel"),
                               ("после фильтра, порядок s", F, "attr")]:
        res["val_pool"][name], top = chunked_pool_stats(ua_v, lists, known_v, tgt_v, n_items,
                                                        order, c, ms=(10, 50, 100, M), keep_m=M)
        log(name, res["val_pool"][name])
        if name == "после фильтра, порядок s":
            pool_v = top
        del top
    rng = np.random.default_rng(CFG["seed"])
    users = rng.permutation(np.unique(tgt_v["user"]))
    tr_u = users[:CFG["rank_train_users"]]
    va_u = users[CFG["rank_train_users"]:CFG["rank_train_users"] + CFG["rank_val_users"]]
    pv = add_labels(add_context(pool_v[pool_v["user"].isin(np.r_[tr_u, va_u])], stats, hist),
                    tgt_v, n_items)
    has_pos = pv.groupby("user")["label"].transform("max") > 0
    pv = pv[has_pos.to_numpy()]
    tr, va = pv[pv["user"].isin(tr_u)], pv[pv["user"].isin(va_u)]
    log(f"ранжировщик: train {tr['user'].nunique():,} польз. / {len(tr):,} строк, "
        f"val {va['user'].nunique():,} / {len(va):,}; доля 1 = {pv['label'].mean():.4f}")
    ranker = Ranker(FEATURES, seed=CFG["seed"]).fit(tr, va)
    ranker.model.save_model(str(DATA / "ranker.cbm"))
    res["ranker_importance"] = ranker.importance().round(2).to_dict()
    del pool_v, pv, tr, va

    # ---------- тест (история = весь train, цели = единицы теста)
    ua_t = train.loc[train["rating"] == 1, ["user", "item"]].rename(columns={"item": "anchor"})
    known_t = train[["user", "item"]]
    tgt_t = df.loc[(df["part"] == TEST) & (df["rating"] == 1), ["user", "item"]]
    all_users = np.arange(n_users)
    res["excluded_users_no_test_pos"] = int(n_users - tgt_t["user"].nunique())
    recs, res["test_pool"] = {}, {}
    likes_train = np.bincount(train.loc[train["rating"] == 1, "item"], minlength=n_items)
    recs["Популярное"] = popularity_recs(likes_train, known_t, all_users, n_items)
    for name, lists, order in [("i2i без фильтра, порядок r", ALL.drop(columns="attr"), "rel"),
                               ("i2i, фильтр r, порядок r", F, "rel"),
                               ("i2i, фильтр r, порядок s", F, "attr")]:
        p = build_pool(ua_t, lists, known_t, n_items, m=M, order=order, c=c)
        res["test_pool"][name] = pool_recall(p, tgt_t, n_items, ms=(10, M))
        recs[name] = to_recs(p, "rrf", k=10)
        if order == "attr":
            pt = add_context(p, stats, train)
            pt["score"] = ranker.predict(pt)
            recs["i2i, фильтр r, порядок s + CatBoost"] = to_recs(pt, "score", k=10)
            save_df(pt[["user", "cand", "rrf", "score", "rel_max", "attr_max"]],
                    DATA / "test_pool.npz")
            del pt
        del p
    res["test"] = {name: personal_metrics(r, tgt_t, n_items, k=10) for name, r in recs.items()}
    pu = {name: per_user(r, tgt_t, n_items, k=10) for name, r in recs.items()}
    names = list(recs)
    res["bootstrap"] = {}
    for a, b in [(names[3], names[2]), (names[4], names[3]), (names[2], names[1]),
                 (names[4], names[0])]:
        for m in ("ndcg", "recall"):
            res["bootstrap"][f"{a} − {b} [{m}]"] = paired_bootstrap(
                pu[a][m].to_numpy(), pu[b][m].to_numpy(), seed=CFG["seed"])
    for name, r in recs.items():
        save_df(r, DATA / f"recs_{names.index(name)}.npz", name=name)
    log(json.dumps({k: res[k] for k in ("test", "test_pool", "bootstrap")}, indent=1,
                   ensure_ascii=False, default=float))
    (DATA / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False,
                                                  default=float), encoding="utf-8")


STEPS = {"lists": step_lists, "features": step_features, "relevance": step_relevance,
         "attract": step_attract, "rank": step_rank}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        log(f"=== {name}")
        STEPS[name]()
