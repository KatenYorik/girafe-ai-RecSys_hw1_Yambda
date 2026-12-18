"""Подбор restart / beta / взвешивания PPR по Recall@M пользовательского пула на части C.

Протокол:
  * граф — единицы HIST всех 20k пользователей выборки;
  * оценочные пользователи — случайные n_users из тех, у кого есть единицы и в HIST, и в C;
  * опорные объекты пользователя — все его единицы в HIST;
  * список опорного объекта — top-K кандидатов по p · w(d), сам объект исключён;
  * пул — объединение списков опорных объектов пользователя, скоры по кандидату суммируются
    (сумма PPR из нескольких стартов = PPR со стартом, распределённым по истории);
    из пула удаляется вся известная история пользователя (HIST, оценки 0 и 1);
  * Recall@M = |top-M пула ∩ единицы C| / |единицы C|, среднее по пользователям.
beta на блуждание не влияет, поэтому propagate считается один раз на restart,
а все варианты взвешивания снимаются с одного и того же блока вероятностей.

Запуск из папки hw2:  python -m models.tune_ppr --out data/tune_ppr.csv
"""
import argparse
import time

import numpy as np
import pandas as pd

from models.data import C, HIST, load_ratings, split_train
from models.ppr import PPR


def weights(deg: np.ndarray, betas, min_deg: int, delta: float) -> dict:
    """Варианты множителя w(d) для ранжирования кандидатов внутри списка."""
    d = deg.astype(np.float64)
    out = {}
    for b in betas:
        base = np.where(d > 0, np.power(np.maximum(d, 1), -b), 0)
        out[f"pow b={b}"] = base
        out[f"pow b={b} d>={min_deg}"] = np.where(d >= min_deg, base, 0)
        if b > 0:
            out[f"(d+{delta:g})^-b b={b}"] = np.where(d > 0, np.power(d + delta, -b), 0)
    return {k: v.astype(np.float32) for k, v in out.items()}


def build_lists(model: PPR, anchors: np.ndarray, w: dict, k: int) -> dict:
    """Для каждого варианта w: (cand, score) формы (len(anchors), k), порядок внутри строки любой."""
    res = {name: (np.empty((len(anchors), k), np.int32), np.empty((len(anchors), k), np.float32))
           for name in w}
    t0 = time.time()
    for s in range(0, len(anchors), model.block):
        blk = anchors[s:s + model.block]
        pT = np.ascontiguousarray(model.propagate(blk).T)   # (b × n_items): топ по строкам быстрее
        pT[np.arange(len(blk)), blk] = 0.0
        for name, wv in w.items():
            sc = pT * wv[None, :]
            top = np.argpartition(sc, -k, axis=1)[:, -k:]
            res[name][0][s:s + len(blk)] = top
            res[name][1][s:s + len(blk)] = np.take_along_axis(sc, top, 1)
        print(f"\r    якорей {s + len(blk):>6,}/{len(anchors):,}  {time.time() - t0:5.0f} с",
              end="", flush=True)
    print()
    return res


def pool_recall(users, anchor_pos, cand, score, n_items, hist_keys, target_keys,
                n_targets, ms) -> dict:
    """users/anchor_pos — пары «пользователь → строка списка его опорного объекта»."""
    c = cand[anchor_pos].ravel()
    s = score[anchor_pos].ravel()
    u = np.repeat(users, cand.shape[1])
    keep = s > 0
    key = u[keep].astype(np.int64) * n_items + c[keep]
    uk, inv = np.unique(key, return_inverse=True)
    agg = np.bincount(inv, weights=s[keep])
    m = ~np.isin(uk, hist_keys)
    return rank_and_score(uk[m], agg[m], n_items, target_keys, n_targets, ms)


def rank_and_score(keys, scores, n_items, target_keys, n_targets, ms) -> dict:
    u = keys // n_items
    o = np.lexsort((-scores, u))
    keys, u = keys[o], u[o]
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(u)])
    rank = np.arange(len(u)) - np.repeat(starts, sizes)
    hit = np.isin(keys, target_keys)
    out = {"pool_median": float(np.median(sizes))}
    for m in list(ms) + [None]:
        sel = hit if m is None else hit & (rank < m)
        h = pd.Series(sel.astype(np.int64)).groupby(u).sum()
        r = (h.reindex(n_targets.index, fill_value=0) / n_targets).mean()
        out["recall_pool" if m is None else f"recall@{m}"] = float(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", default="data/ratings_20k.npz")
    ap.add_argument("--out", default="data/tune_ppr.csv")
    ap.add_argument("--n-users", type=int, default=2000)
    ap.add_argument("--restarts", default="0.15,0.3,0.5")
    ap.add_argument("--betas", default="0,0.25,0.5,0.75")
    ap.add_argument("--min-deg", type=int, default=3)
    ap.add_argument("--delta", type=float, default=10)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--n-iter", type=int, default=5)
    ap.add_argument("--block", type=int, default=512)   # 512 — пик памяти около 1 ГБ
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ms = (10, 50, 100, 200, 500)

    df = load_ratings(args.ratings)
    df["part"] = split_train(df, seed=args.seed)
    n_users, n_items = len(df.attrs["user_ids"]), len(df.attrs["item_ids"])
    hist = df[df["part"] == HIST]
    hp = hist[hist["rating"] == 1]
    cp = df[(df["part"] == C) & (df["rating"] == 1)]

    rng = np.random.default_rng(args.seed)
    ok = np.intersect1d(hp["user"].unique(), cp["user"].unique())
    eval_users = np.sort(rng.choice(ok, args.n_users, replace=False))
    ua = hp[hp["user"].isin(eval_users)]
    anchors = np.unique(ua["item"].to_numpy()).astype(np.int32)
    anchor_pos = np.searchsorted(anchors, ua["item"].to_numpy())
    hist_keys = np.unique(hist.loc[hist["user"].isin(eval_users), "user"].to_numpy(np.int64) * n_items
                          + hist.loc[hist["user"].isin(eval_users), "item"].to_numpy())
    tgt = cp[cp["user"].isin(eval_users)]
    target_keys = np.unique(tgt["user"].to_numpy(np.int64) * n_items + tgt["item"].to_numpy())
    n_targets = tgt.groupby("user").size()

    model = PPR(restart=0.3, n_iter=args.n_iter, block=args.block, verbose=False).fit(
        hp, n_users, n_items)
    deg = model.item_deg
    print(f"оценочных пользователей {len(eval_users):,}, опорных объектов {len(anchors):,}, "
          f"единиц C {len(tgt):,}; из них у объектов с лайками в HIST "
          f"{(deg[tgt['item']] > 0).mean():.3f} (потолок recall для PPR)")

    rows = []
    # бейзлайн: популярность по числу лайков в HIST, минус история пользователя
    top_pop = np.argsort(-deg)[:max(ms) + 4000].astype(np.int64)
    keys = (eval_users[:, None].astype(np.int64) * n_items + top_pop[None, :]).ravel()
    sc = np.tile(deg[top_pop].astype(np.float64), len(eval_users))
    m = ~np.isin(keys, hist_keys)
    rows.append({"restart": None, "variant": "popularity",
                 **rank_and_score(keys[m], sc[m], n_items, target_keys, n_targets, ms)})

    w = weights(deg, [float(b) for b in args.betas.split(",")], args.min_deg, args.delta)
    for restart in [float(r) for r in args.restarts.split(",")]:
        print(f"restart={restart}")
        model.restart = restart
        lists = build_lists(model, anchors, w, args.k)
        for name, (cand, score) in lists.items():
            r = pool_recall(ua["user"].to_numpy(), anchor_pos, cand, score, n_items,
                            hist_keys, target_keys, n_targets, ms)
            rows.append({"restart": restart, "variant": name, **r})
            print(f"    {name:<24} " + "  ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)

    res = pd.DataFrame(rows).sort_values("recall@100", ascending=False)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
