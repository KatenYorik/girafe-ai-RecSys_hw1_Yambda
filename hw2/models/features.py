"""Признаки пар «опорный объект A — кандидат i».

Три группы (разделены, чтобы модель релевантности не выучила само правило разметки):
  TEACHER — сигналы автоматической разметки релевантности, в модели НЕ подаются:
      body_cos   косинус rubert-tiny2 по title + начало content,
      tfidf_cos  косинус TF-IDF по title + content;
  REL — симметричные признаки φ(A,i) = φ(i,A); модель релевантности берёт из них
      подмножество relevance.REL_STUDENT (без популярности и длины текста):
      заголовки (косинус эмбеддингов, Jaccard слов), аудитория (совместные лайки,
      сжатое аудиторное сходство, симметричный PPR = ppr_A(i) / d_i), min/max
      популярности, доли лайков и длин;
  ATTR = REL + направленные признаки кандидата и опорного объекта (для аттрактивности).

Все поведенческие величины считаются только по части HIST.

Про симметричный PPR: двухшаговое блуждание «объект → пользователь → объект»
обратимо со стационарным распределением ∝ d, поэтому ppr_A(i)/d_i = ppr_i(A)/d_A.
"""
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from models.ppr import PPR
from models.text import pair_cosine_dense, pair_cosine_sparse, tokens

TEACHER = ["body_cos", "tfidf_cos"]
REL = ["title_cos", "title_jaccard", "cooc_log", "cf_sim", "ppr_sym_log",
       "deg_min_log", "deg_max_log", "nrat_min_log", "nrat_max_log",
       "like_rate_min", "like_rate_max", "title_len_min", "title_len_max",
       "content_len_min_log", "content_len_max_log"]
DIRECTED = ["ppr_log", "cand_deg_log", "anchor_deg_log", "cand_nrat_log",
            "cand_like_rate", "anchor_like_rate", "cand_title_len", "cand_content_len_log"]
ATTR = REL + DIRECTED


class PairFeaturizer:
    """Готовит всё, что нужно для признаков, один раз; потом считает признаки для любых пар."""

    def __init__(self, hist: pd.DataFrame, n_users: int, n_items: int, texts: pd.DataFrame,
                 emb_title: np.ndarray, emb_body: np.ndarray | None = None,
                 tfidf: sp.csr_matrix | None = None, ppr: PPR | None = None,
                 like_prior_weight: float = 20.0, block: int = 512):
        """hist — все оценки части HIST (0 и 1); ppr — обученный на HIST-единицах PPR."""
        hp = hist[hist["rating"] == 1]
        self.A = sp.csr_matrix((np.ones(len(hp), np.float32), (hp["user"], hp["item"])),
                               shape=(n_users, n_items))
        self.A_csc = self.A.tocsc()
        self.deg = np.asarray(self.A.sum(0)).ravel().astype(np.float32)          # лайки
        self.nrat = np.bincount(hist["item"], minlength=n_items).astype(np.float32)  # все оценки
        prior = float(hist["rating"].mean())
        self.like_rate = ((self.deg + like_prior_weight * prior) /
                          (self.nrat + like_prior_weight)).astype(np.float32)
        self.title_len = texts["title"].str.len().to_numpy(np.float32)
        self.content_len_log = np.log1p(texts["content_len"].to_numpy(np.float32))
        from sklearn.feature_extraction.text import CountVectorizer
        T = CountVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None,
                            binary=True, dtype=np.float32).fit_transform(texts["title"])
        self.T = T.tocsr()
        self.T_size = np.asarray(T.sum(1)).ravel().astype(np.float32)
        self.emb_title, self.emb_body, self.tfidf = emb_title, emb_body, tfidf
        self.ppr, self.block = ppr, block

    # --------------------------------------------------- поведение (по блокам)
    def _behaviour(self, a: np.ndarray, c: np.ndarray, verbose: bool) -> tuple:
        """cooc = число пользователей, лайкнувших и A, и i; ppr = ppr_A(i)."""
        cooc = np.zeros(len(a), np.float32)
        pprv = np.zeros(len(a), np.float32)
        order = np.argsort(a, kind="stable")
        a_s = a[order]
        anchors = np.unique(a)
        t0 = time.time()
        for s in range(0, len(anchors), self.block):
            blk = anchors[s:s + self.block]
            lo, hi = np.searchsorted(a_s, blk[0], "left"), np.searchsorted(a_s, blk[-1], "right")
            idx = order[lo:hi]
            col = np.searchsorted(blk, a[idx])
            co = (self.A_csc[:, blk].T @ self.A).toarray()        # (b × n_items)
            cooc[idx] = co[col, c[idx]]
            if self.ppr is not None:
                p = self.ppr.propagate(blk)
                pprv[idx] = p[c[idx], col]
            if verbose:
                print(f"\r  поведенческие признаки {s + len(blk):>7,}/{len(anchors):,}"
                      f"  {time.time() - t0:5.0f} с", end="", flush=True)
        if verbose:
            print()
        return cooc, pprv

    def transform(self, pairs: pd.DataFrame, teacher: bool = False,
                  verbose: bool = True) -> pd.DataFrame:
        a = pairs["anchor"].to_numpy(np.int32)
        c = pairs["cand"].to_numpy(np.int32)
        f = {}
        cooc, pprv = self._behaviour(a, c, verbose)
        da, dc = self.deg[a], self.deg[c]
        f["title_cos"] = pair_cosine_dense(self.emb_title, a, c)
        inter = pair_cosine_sparse(self.T, a, c)                 # T бинарная, не нормирована
        union = self.T_size[a] + self.T_size[c] - inter
        f["title_jaccard"] = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        f["cooc_log"] = np.log1p(cooc)
        denom = np.sqrt(np.maximum(da * dc, 1))
        f["cf_sim"] = (cooc >= 2) * cooc / denom * cooc / (cooc + 10)
        f["ppr_sym_log"] = np.log(np.where(dc > 0, pprv / np.maximum(dc, 1), 0) + 1e-9)
        for key, v in {"deg_{}_log": np.log1p(self.deg), "nrat_{}_log": np.log1p(self.nrat),
                       "like_rate_{}": self.like_rate, "title_len_{}": self.title_len,
                       "content_len_{}_log": self.content_len_log}.items():
            f[key.format("min")] = np.minimum(v[a], v[c])
            f[key.format("max")] = np.maximum(v[a], v[c])
        # направленные
        f["ppr_log"] = np.log(pprv + 1e-9)
        f["cand_deg_log"], f["anchor_deg_log"] = np.log1p(dc), np.log1p(da)
        f["cand_nrat_log"] = np.log1p(self.nrat[c])
        f["cand_like_rate"], f["anchor_like_rate"] = self.like_rate[c], self.like_rate[a]
        f["cand_title_len"], f["cand_content_len_log"] = self.title_len[c], self.content_len_log[c]
        if teacher:
            f["body_cos"] = pair_cosine_dense(self.emb_body, a, c)
            f["tfidf_cos"] = pair_cosine_sparse(self.tfidf, a, c)
        out = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()})
        out.insert(0, "cand", c)
        out.insert(0, "anchor", a)
        missing = set(ATTR + (TEACHER if teacher else [])) - set(out.columns)
        assert not missing, missing
        return out
