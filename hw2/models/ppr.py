"""Personalized PageRank на двудольном графе «пользователь — объект» для i2i-списков.

Граф строится только по единицам из части HIST (см. data.split_train).
Блуждание из опорного объекта A: с вероятностью restart возвращаемся в A,
иначе делаем два шага «объект → случайный лайкнувший пользователь → случайный
лайкнутый им объект»:

    p ← restart · e_A + (1 − restart) · M2 (M1 p),
    M1 = A D_i⁻¹  (users × items): шаг объект → пользователь,
    M2 = Aᵀ D_u⁻¹ (items × users): шаг пользователь → объект.

Вероятностная масса сохраняется (сумма p = 1). Чтобы хабы не попадали
в каждый список, кандидаты ранжируются по p_i / d_i^beta, где d_i — степень
объекта (число лайков в истории).

Запуск из папки hw2 (строит списки для всех объектов с лайками в истории):
    python -m models.ppr --ratings data/ratings_20k.npz --out data/i2i_ppr.npz
"""
import argparse
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp


class PPR:
    # Подобрано по Recall@M пула на C (models/tune_ppr.py): restart=0.7, beta=0.
    # n_iter=5: при этих параметрах top-100 совпадает с n_iter=30 на 99,98 % (1024 опорных объекта).
    def __init__(self, restart: float = 0.7, n_iter: int = 5, beta: float = 0.0,
                 block: int = 1024, verbose: bool = True):
        self.restart, self.n_iter, self.beta = restart, n_iter, beta
        self.block, self.verbose = block, verbose

    # ------------------------------------------------------------------ граф
    def fit(self, hist_pos: pd.DataFrame, n_users: int, n_items: int) -> "PPR":
        """hist_pos — строки (user, item) с rating = 1 из части HIST."""
        A = sp.csr_matrix((np.ones(len(hist_pos), np.float32),
                           (hist_pos["user"].to_numpy(), hist_pos["item"].to_numpy())),
                          shape=(n_users, n_items))
        A.sum_duplicates()
        A.data[:] = 1.0                                   # граф невзвешенный
        self.user_deg = np.asarray(A.sum(1)).ravel()
        self.item_deg = np.asarray(A.sum(0)).ravel()
        inv = lambda d: np.divide(1.0, d, out=np.zeros_like(d, dtype=np.float32), where=d > 0)
        self.M1 = (A @ sp.diags(inv(self.item_deg))).tocsr().astype(np.float32)
        self.M2 = (A.T @ sp.diags(inv(self.user_deg))).tocsr().astype(np.float32)
        # множитель для ранжирования кандидатов: 1 / d_i^beta, у объектов без лайков 0
        self.rank_weight = np.where(self.item_deg > 0,
                                    np.power(np.maximum(self.item_deg, 1), -self.beta), 0
                                    ).astype(np.float32)
        self.n_items = n_items
        return self

    def anchors_with_edges(self) -> np.ndarray:
        """Объекты, из которых PPR вообще может уйти (есть хотя бы один лайк)."""
        return np.flatnonzero(self.item_deg > 0).astype(np.int32)

    # --------------------------------------------------------------- расчёт
    def propagate(self, anchors: np.ndarray) -> np.ndarray:
        """Вероятности PPR (n_items × len(anchors)) для блока опорных объектов."""
        b, cols = len(anchors), np.arange(len(anchors))
        p = np.zeros((self.n_items, b), np.float32)
        p[anchors, cols] = 1.0
        for _ in range(self.n_iter):
            p = self.M2 @ (self.M1 @ p)
            p *= 1.0 - self.restart
            p[anchors, cols] += self.restart
        return p

    def run(self, anchors, k: int = 100, pairs: pd.DataFrame | None = None):
        """Один проход по блокам опорных объектов.

        Возвращает (lists, pair_ppr):
            lists    — DataFrame[anchor, cand, score, ppr, rank]: top-k кандидатов
                       по score = ppr / d^beta, сам опорный объект исключён,
                       кандидаты с нулевой вероятностью не возвращаются;
            pair_ppr — для pairs[anchor, cand] сырые вероятности ppr (или None).
                       Опорные объекты из pairs, которых нет в anchors, тоже считаются.
        """
        anchors = np.unique(np.asarray(anchors, np.int32))
        if pairs is not None:
            anchors = np.union1d(anchors, pairs["anchor"].to_numpy()).astype(np.int32)
            pa, pc = pairs["anchor"].to_numpy(), pairs["cand"].to_numpy()
            pair_ppr = np.zeros(len(pairs), np.float32)
            order = np.argsort(pa, kind="stable")         # пары, сгруппированные по anchor
            pa_sorted = pa[order]
        out, t0 = [], time.time()
        for s in range(0, len(anchors), self.block):
            blk = anchors[s:s + self.block]
            p = self.propagate(blk)
            if pairs is not None:
                lo = np.searchsorted(pa_sorted, blk[0], "left")
                hi = np.searchsorted(pa_sorted, blk[-1], "right")
                idx = order[lo:hi]
                col = np.searchsorted(blk, pa[idx])
                pair_ppr[idx] = p[pc[idx], col]
            out.append(self._topk(blk, p, k))
            if self.verbose:
                done = min(s + self.block, len(anchors))
                print(f"\r  PPR {done:>7,}/{len(anchors):,}  {time.time() - t0:6.0f} с",
                      end="", flush=True)
        if self.verbose:
            print()
        lists = pd.concat(out, ignore_index=True)
        return lists, (pair_ppr if pairs is not None else None)

    def _topk(self, blk: np.ndarray, p: np.ndarray, k: int) -> pd.DataFrame:
        rows = np.arange(len(blk))
        pT = np.ascontiguousarray(p.T)                    # (b × n_items): топ по строкам в 2+ раза быстрее
        score = pT * self.rank_weight[None, :]
        score[rows, blk] = 0.0                            # сам опорный объект не кандидат
        k = min(k, self.n_items - 1)
        top = np.argpartition(score, -k, axis=1)[:, -k:]  # (b × k), не упорядочено
        top_s = np.take_along_axis(score, top, axis=1)
        o = np.argsort(-top_s, axis=1, kind="stable")
        top, top_s = np.take_along_axis(top, o, 1), np.take_along_axis(top_s, o, 1)
        df = pd.DataFrame({
            "anchor": np.repeat(blk, k),
            "cand": top.ravel().astype(np.int32),
            "score": top_s.ravel(),
            "ppr": np.take_along_axis(pT, top, 1).ravel(),
            "rank": np.tile(np.arange(1, k + 1, dtype=np.int16), len(blk)),
        })
        return df[df["score"] > 0].reset_index(drop=True)

    def neighbors(self, anchors, k: int = 100) -> pd.DataFrame:
        return self.run(anchors, k)[0]

    def pair_scores(self, pairs: pd.DataFrame) -> np.ndarray:
        """Сырые вероятности PPR для произвольных пар (anchor, cand)."""
        return self.run(np.empty(0, np.int32), k=1, pairs=pairs)[1]


def save_lists(lists: pd.DataFrame, path, **params) -> None:
    np.savez_compressed(path, **{c: lists[c].to_numpy() for c in lists.columns},
                        params=np.array(repr(params)))


def load_lists(path) -> pd.DataFrame:
    z = np.load(path)
    return pd.DataFrame({c: z[c] for c in z.files if c != "params"})


def main() -> None:
    from models.data import HIST, load_ratings, split_train

    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", default="data/ratings_20k.npz")
    ap.add_argument("--out", default="data/i2i_ppr.npz")
    ap.add_argument("--restart", type=float, default=0.7)
    ap.add_argument("--n-iter", type=int, default=5)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_ratings(args.ratings)
    df["part"] = split_train(df, seed=args.seed)
    hist_pos = df[(df["part"] == HIST) & (df["rating"] == 1)]
    model = PPR(args.restart, args.n_iter, args.beta, args.block).fit(
        hist_pos, len(df.attrs["user_ids"]), len(df.attrs["item_ids"]))
    lists = model.neighbors(model.anchors_with_edges(), k=args.k)
    print(f"опорных объектов {lists['anchor'].nunique():,}, пар {len(lists):,}")
    save_lists(lists, args.out, restart=args.restart, n_iter=args.n_iter,
               beta=args.beta, k=args.k, seed=args.seed)


if __name__ == "__main__":
    main()
