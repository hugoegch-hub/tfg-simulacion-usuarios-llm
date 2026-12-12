from pathlib import Path

import numpy as np
import pandas as pd

NEG_MAX, POS_MIN = 2, 4


def load(raw_dir: str | Path = "data/raw/ml-1m"):
    d = Path(raw_dir)
    kw = {"sep": "::", "engine": "python", "header": None}
    users = pd.read_csv(d / "users.dat", names=["user", "gender", "age", "occ", "zip"], **kw)
    movies = pd.read_csv(d / "movies.dat", names=["movie", "title", "genres"],
                         encoding="latin-1", **kw)
    ratings = pd.read_csv(d / "ratings.dat", names=["user", "movie", "rating", "ts"], **kw)
    return users, movies, ratings


def _split_user(df, user, seed, k, n_random, n_profile):
    """profile y test_random son muestras uniformes; test_negpos sale del resto."""
    rng = np.random.default_rng([seed, int(user)])
    df = df.sample(frac=1, random_state=rng)
    prof = df.iloc[:n_profile]
    rand = df.iloc[n_profile:n_profile + n_random]
    rest = df.iloc[n_profile + n_random:]
    neg = rest[rest.rating <= NEG_MAX].head(k)
    pos = rest[rest.rating >= POS_MIN].head(k)
    if len(neg) < k or len(pos) < k:
        return None
    return pd.concat([prof.assign(split="profile"), rand.assign(split="test_random"),
                      neg.assign(split="test_negpos"), pos.assign(split="test_negpos")])


def build_split(ratings: pd.DataFrame, seed: int = 42, min_n: int = 100, k: int = 5,
                n_random: int = 10, n_profile: int = 25) -> pd.DataFrame:
    """Válidos: >= min_n ratings y >= k negativas y positivas."""
    parts = (_split_user(g, u, seed, k, n_random, n_profile)
             for u, g in ratings.groupby("user") if len(g) >= min_n)
    return pd.concat([p for p in parts if p is not None], ignore_index=True)
