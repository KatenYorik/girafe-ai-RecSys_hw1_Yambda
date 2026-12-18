"""Текстовые представления объектов и dense-источник i2i.

Два непересекающихся по смыслу набора текстовых сигналов (чтобы модель не выучила правило разметки):
  * «учитель» для автоматической разметки релевантности — по полному тексту:
      emb_body  — rubert-tiny2 по title + начало content (max_seq 256);
      tfidf     — TF-IDF по title + content (слова, обрезанные до 6 символов);
  * признаки модели — только заголовки: emb_title (rubert-tiny2 по title),
    токены заголовков для Jaccard.
dense-источник кандидатов ищет соседей по emb_body (полный перебор блоками, без FAISS).

Запуск из папки hw2:
    python -m models.text texts     # кеш текстов data/texts.pkl
    python -m models.text emb       # data/emb_title.npy, data/emb_body.npy
    python -m models.text tfidf     # data/tfidf.npz
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ENCODER = "cointegrated/rubert-tiny2"
TOKEN = re.compile(r"[а-яёa-z0-9]+")


# ------------------------------------------------------------------ тексты
def load_texts(raw, item_ids: np.ndarray, max_chars: int = 3000) -> pd.DataFrame:
    """title и content[:max_chars] в порядке индексов каталога. Читает по частям,
    чтобы полные тексты (медиана 3,8 тыс. символов, максимум 207 тыс.) не держать в памяти."""
    parts = []
    for ch in pd.read_csv(Path(raw) / "item_meta.gz", usecols=["itemId", "title", "content"],
                          dtype={"itemId": np.int64, "title": str, "content": str}, chunksize=10_000):
        ch["content_len"] = ch["content"].fillna("").str.len().astype(np.int32)
        ch["content"] = ch["content"].fillna("").str.slice(0, max_chars)
        ch["title"] = ch["title"].fillna("")
        parts.append(ch)
    meta = pd.concat(parts).set_index("itemId")
    return meta.loc[item_ids].reset_index(drop=True)


def tokens(text: str, stem: int = 6) -> list:
    """Слова в нижнем регистре длиной ≥ 3, обрезанные до stem символов (грубый стемминг)."""
    return [w[:stem] for w in TOKEN.findall(text.lower()) if len(w) >= 3]


# ----------------------------------------------------------------- энкодер
def encode(texts: list, max_seq: int, batch_size: int = 64, threads: int = 6) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(threads)
    model = SentenceTransformer(ENCODER, device="cpu")
    model.max_seq_length = max_seq
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    return emb.astype(np.float32)


# ------------------------------------------------------------------ TF-IDF
def build_tfidf(texts: list, min_df: int = 3, max_df: float = 0.3,
                max_features: int = 300_000) -> sp.csr_matrix:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None,
                          min_df=min_df, max_df=max_df, max_features=max_features,
                          sublinear_tf=True, dtype=np.float32)
    return vec.fit_transform(texts).tocsr()          # строки уже L2-нормированы


def pair_cosine_sparse(X: sp.csr_matrix, a: np.ndarray, b: np.ndarray,
                       chunk: int = 50_000) -> np.ndarray:
    """cos(X[a_j], X[b_j]) для пар; строки X L2-нормированы."""
    out = np.empty(len(a), np.float32)
    for s in range(0, len(a), chunk):
        A, B = X[a[s:s + chunk]], X[b[s:s + chunk]]
        out[s:s + chunk] = np.asarray(A.multiply(B).sum(1)).ravel()
    return out


def pair_cosine_dense(E: np.ndarray, a: np.ndarray, b: np.ndarray,
                      chunk: int = 500_000) -> np.ndarray:
    out = np.empty(len(a), np.float32)
    for s in range(0, len(a), chunk):
        out[s:s + chunk] = np.einsum("ij,ij->i", E[a[s:s + chunk]], E[b[s:s + chunk]])
    return out


# ----------------------------------------------------------- dense-источник
def knn(E: np.ndarray, anchors: np.ndarray, k: int = 100, block: int = 1024,
        allowed: np.ndarray | None = None, verbose: bool = True) -> pd.DataFrame:
    """Точные k ближайших по косинусу (E нормирован). allowed — маска допустимых кандидатов.
    Возвращает DataFrame[anchor, cand, score, rank], сам опорный объект исключён."""
    anchors = np.asarray(anchors, np.int32)
    out, t0 = [], time.time()
    for s in range(0, len(anchors), block):
        blk = anchors[s:s + block]
        sim = E[blk] @ E.T                                  # (b × n_items)
        sim[np.arange(len(blk)), blk] = -np.inf
        if allowed is not None:
            sim[:, ~allowed] = -np.inf
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        ts = np.take_along_axis(sim, top, 1)
        o = np.argsort(-ts, axis=1, kind="stable")
        top, ts = np.take_along_axis(top, o, 1), np.take_along_axis(ts, o, 1)
        out.append(pd.DataFrame({"anchor": np.repeat(blk, k), "cand": top.ravel().astype(np.int32),
                                 "score": ts.ravel().astype(np.float32),
                                 "rank": np.tile(np.arange(1, k + 1, dtype=np.int16), len(blk))}))
        if verbose:
            print(f"\r  dense {s + len(blk):>7,}/{len(anchors):,}  {time.time() - t0:5.0f} с",
                  end="", flush=True)
    if verbose:
        print()
    return pd.concat(out, ignore_index=True)


def main() -> None:
    from models.data import load_ratings

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["texts", "emb", "tfidf"])
    ap.add_argument("--raw", default="data/zen_dataset")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ratings", default="data/ratings_20k.npz")
    args = ap.parse_args()
    d = Path(args.data)

    if args.step == "texts":
        item_ids = np.load(args.ratings)["item_ids"]
        t = load_texts(args.raw, item_ids)
        t.to_pickle(d / "texts.pkl")
        print(f"текстов {len(t):,}, пустых заголовков {(t.title == '').sum()}, "
              f"пустых content {(t.content == '').sum()}")
    elif args.step == "emb":
        t = pd.read_pickle(d / "texts.pkl")
        np.save(d / "emb_title.npy", encode(t["title"].tolist(), max_seq=64, batch_size=256))
        body = (t["title"] + ". " + t["content"].str.slice(0, 1500)).tolist()
        np.save(d / "emb_body.npy", encode(body, max_seq=256, batch_size=64))
    elif args.step == "tfidf":
        t = pd.read_pickle(d / "texts.pkl")
        t0 = time.time()
        X = build_tfidf((t["title"] + " " + t["content"]).tolist())
        sp.save_npz(d / "tfidf.npz", X)
        print(f"TF-IDF {X.shape}, nnz {X.nnz:,}, {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
