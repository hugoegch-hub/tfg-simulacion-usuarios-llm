import numpy as np
import pandas as pd

RATINGS = range(1, 6)


def spearman(x: pd.Series, y: pd.Series) -> float:
    x, y = x.align(y, join="inner")
    return float(x.rank().corr(y.rank()))


def spearman_ci(x: pd.Series, y: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Spearman con IC 95 % bootstrap sobre películas."""
    x, y = x.align(y, join="inner")
    rng = np.random.default_rng(seed)
    boots = [spearman(x.iloc[i].reset_index(drop=True), y.iloc[i].reset_index(drop=True))
             for i in rng.integers(0, len(x), size=(n, len(x)))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return spearman(x, y), float(lo), float(hi)


def ceiling(real: pd.DataFrame, n_votes: pd.Series, reps: int = 200, seed: int = 0) -> tuple[float, float, float]:
    """Techo de (a): Spearman entre la media de n_votes[m] votos reales al azar y la del resto de votos
    reales de cada película. Es lo que lograría un simulador perfecto con esos votos por película."""
    rng = np.random.default_rng(seed)
    by_movie = {m: g.to_numpy() for m, g in real.groupby("movie").rating}
    rhos = []
    for _ in range(reps):
        a, b = {}, {}
        for m, k in n_votes.items():
            v = rng.permutation(by_movie[m])
            a[m], b[m] = v[:k].mean(), v[k:].mean()
        rhos.append(spearman(pd.Series(a), pd.Series(b)))
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    return float(np.mean(rhos)), float(lo), float(hi)


def dist_by_movie(df: pd.DataFrame, col: str) -> pd.Series:
    """Distribución de notas (1-5) con el mismo peso para cada película."""
    per_movie = df.groupby("movie")[col].value_counts(normalize=True).unstack(fill_value=0)
    return per_movie.reindex(columns=RATINGS, fill_value=0).mean()


def emd_dist(p: pd.Series, q: pd.Series) -> float:
    return float(np.abs(p.cumsum() - q.cumsum()).sum())


def group_gap(df: pd.DataFrame, col: str, group: str, a, b, genres: pd.DataFrame) -> pd.Series:
    """Por género: nota media del grupo a menos la del grupo b."""
    g = df.merge(genres, on="movie")
    return g[g[group].isin(a)].groupby("genre")[col].mean() - g[g[group].isin(b)].groupby("genre")[col].mean()
