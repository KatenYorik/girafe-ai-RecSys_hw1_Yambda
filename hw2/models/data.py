"""Подготовка данных Дзена: CSV со строками-словарями -> компактные массивы numpy.

Запуск из папки hw2:
    python -m models.data --raw data/zen_dataset --out data --n-users 20000 --seed 42

Результат:
    data/ratings_full.npz  все пользователи (для статистики «до фильтрации»)
    data/ratings_20k.npz   случайная подвыборка пользователей, тест сохранён как есть

Формат npz (одна строка = одна оценка):
    user     int32  индекс пользователя 0..n_users-1
    item     int32  индекс объекта в общем каталоге (порядок item_meta.gz)
    rating   int8   0 или 1
    is_test  bool   True — оценка из testRatings
    user_ids int64  исходный userId по индексу
    item_ids int64  исходный itemId по индексу (одинаков во всех файлах)
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

PAIR = re.compile(r"'(-?\d+)':\s*(\d)")


def read_item_ids(raw: Path) -> np.ndarray:
    """Каталог объектов в порядке item_meta.gz (тексты не читаем целиком в память)."""
    ids = [c["itemId"].to_numpy() for c in
           pd.read_csv(raw / "item_meta.gz", usecols=["itemId"], dtype={"itemId": np.int64},
                       chunksize=50_000)]
    return np.concatenate(ids)


def parse_ratings(raw: Path, item_ids: np.ndarray, chunksize: int = 2_000) -> dict:
    """Разбирает user_ratings.gz потоково. Маленькие чанки — чтобы промежуточные
    питоновские списки не съели память (у пользователя бывает до 3,7 тыс. оценок)."""
    item_index = {str(i): k for k, i in enumerate(item_ids)}
    users, items, ratings, is_test, user_ids = [], [], [], [], []
    t0, u = time.time(), 0
    for chunk in pd.read_csv(raw / "user_ratings.gz", chunksize=chunksize,
                             usecols=["userId", "trainRatings", "testRatings"],
                             dtype={"userId": np.int64, "trainRatings": str, "testRatings": str}):
        for uid, tr, te in zip(chunk["userId"], chunk["trainRatings"], chunk["testRatings"]):
            for part, flag in ((tr, False), (te, True)):
                pairs = PAIR.findall(part) if isinstance(part, str) else []
                if not pairs:
                    continue
                ids, vals = zip(*pairs)
                items.append(np.fromiter((item_index[s] for s in ids), np.int32, len(ids)))
                ratings.append(np.fromiter(map(int, vals), np.int8, len(vals)))
                users.append(np.full(len(ids), u, np.int32))
                is_test.append(np.full(len(ids), flag))
            user_ids.append(uid)
            u += 1
        print(f"\r  пользователей {u:>7,}  {time.time() - t0:5.0f} с", end="", flush=True)
    print()
    return dict(user=np.concatenate(users), item=np.concatenate(items),
                rating=np.concatenate(ratings), is_test=np.concatenate(is_test),
                user_ids=np.asarray(user_ids, np.int64), item_ids=item_ids)


def subsample_users(d: dict, n_users: int, seed: int) -> dict:
    """Случайные n_users пользователей (без учёта их теста). Все их оценки,
    включая testRatings, сохраняются без изменений; каталог объектов — общий."""
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(d["user_ids"]), size=n_users, replace=False))
    new_index = np.full(len(d["user_ids"]), -1, np.int32)
    new_index[chosen] = np.arange(n_users, dtype=np.int32)
    mask = new_index[d["user"]] >= 0
    return dict(user=new_index[d["user"][mask]], item=d["item"][mask],
                rating=d["rating"][mask], is_test=d["is_test"][mask],
                user_ids=d["user_ids"][chosen], item_ids=d["item_ids"])


def load_ratings(path) -> pd.DataFrame:
    """Загружает npz в DataFrame (user, item, rating, is_test) + атрибуты с исходными id."""
    z = np.load(path)
    df = pd.DataFrame({k: z[k] for k in ("user", "item", "rating", "is_test")})
    df.attrs["user_ids"], df.attrs["item_ids"] = z["user_ids"], z["item_ids"]
    return df


TEST, HIST, B, C = -1, 0, 1, 2  # коды частей; B — обучение аттрактивности, C — разметка ранжировщика
PART_NAMES = {TEST: "test", HIST: "hist", B: "B", C: "C"}


def split_train(df: pd.DataFrame, frac_b: float = 0.15, frac_c: float = 0.15,
                seed: int = 42) -> np.ndarray:
    """Делит train внутри пользователя на историю / B / C, стратифицируя по rating.

    В каждой группе «пользователь × rating» размера n:
        n_B = n_C = floor(frac · n + 0.5), n_hist = n − n_B − n_C,
    строки группы упорядочены случайным ключом из одного генератора (seed).
    Округляется размер части, а не позиция строки, поэтому B и C симметричны;
    при n ≤ 3 вся группа уходит в историю.

    Возвращает int8-массив длины len(df): TEST для тестовых строк, иначе HIST/B/C.
    Результат зависит только от seed и порядка строк df.
    """
    tr = np.flatnonzero(~df["is_test"].to_numpy())
    u, r = df["user"].to_numpy()[tr], df["rating"].to_numpy()[tr]
    key = np.random.default_rng(seed).random(len(tr))
    order = np.lexsort((key, r, u))                     # по user, затем rating, затем ключу
    us, rs = u[order], r[order]
    starts = np.r_[0, np.flatnonzero((us[1:] != us[:-1]) | (rs[1:] != rs[:-1])) + 1]
    sizes = np.diff(np.r_[starts, len(order)])
    pos = np.arange(len(order)) - np.repeat(starts, sizes)   # позиция внутри группы
    n = np.repeat(sizes, sizes)
    n_b = np.floor(frac_b * n + 0.5).astype(np.int64)
    n_c = np.floor(frac_c * n + 0.5).astype(np.int64)
    n_hist = n - n_b - n_c
    part_sorted = np.where(pos < n_hist, HIST, np.where(pos < n_hist + n_b, B, C)).astype(np.int8)
    part = np.full(len(df), TEST, np.int8)
    part[tr[order]] = part_sorted
    return part


def load_meta(raw, item_ids: np.ndarray, max_chars: int | None = None) -> pd.DataFrame:
    """Тексты объектов в порядке индексов каталога. max_chars обрезает content."""
    meta = pd.read_csv(Path(raw) / "item_meta.gz", usecols=["itemId", "title", "content"],
                       dtype={"itemId": np.int64, "title": str, "content": str})
    meta = meta.set_index("itemId").loc[item_ids].fillna("")
    if max_chars is not None:
        meta["content"] = meta["content"].str.slice(0, max_chars)
    return meta.reset_index(drop=True)


def describe(name: str, d: dict) -> None:
    test = d["is_test"]
    print(f"{name}: пользователей {len(d['user_ids']):,}, "
          f"объектов в оценках {len(np.unique(d['item'])):,} из {len(d['item_ids']):,}, "
          f"оценок train {(~test).sum():,} / test {test.sum():,}, "
          f"доля единиц train {d['rating'][~test].mean():.3f} / test {d['rating'][test].mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/zen_dataset", type=Path)
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--n-users", default=20_000, type=int)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    item_ids = read_item_ids(args.raw)
    full = parse_ratings(args.raw, item_ids)
    describe("full", full)
    np.savez_compressed(args.out / "ratings_full.npz", **full)

    sub = subsample_users(full, args.n_users, args.seed)
    describe(f"sample {args.n_users}", sub)
    np.savez_compressed(args.out / f"ratings_{args.n_users // 1000}k.npz", **sub)


if __name__ == "__main__":
    main()
