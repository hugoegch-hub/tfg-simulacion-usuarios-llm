from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

LOW = 2.5  # < 2.5 = nota baja


def auc(score: pd.Series, y: pd.Series) -> float:
    r = score.rank(method="average")
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def user_auc(df: pd.DataFrame, pred: str) -> pd.Series:
    """Por usuario, en test_negpos: probabilidad de puntuar más alto una película que le gustó
    (>=4) que una que no (<=2). 0.5 = azar."""
    t = df[df.split == "test_negpos"]
    return pd.Series({u: auc(g[pred], (g.rating >= 4).astype(int)) for u, g in t.groupby("user")})


def boot_ci(x: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    v = x.to_numpy()
    means = np.random.default_rng(seed).choice(v, size=(n, len(v))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def emd(pred: pd.Series, real: pd.Series) -> float:
    """Wasserstein sobre 1..5; la predicción se redondea."""
    p = pred.round().clip(1, 5).value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
    q = real.value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
    return float(np.abs(p.cumsum() - q.cumsum()).sum())


def evaluate(df: pd.DataFrame, pred: str) -> dict:
    neg_pos = df[df.split == "test_negpos"]
    rand = df[df.split == "test_random"]
    low, high = neg_pos[neg_pos.rating <= 2], neg_pos[neg_pos.rating >= 4]
    return {
        "auc_usuario": float(user_auc(df, pred).mean()),
        "recall_bajas": float((low[pred] < LOW).mean()),
        "sesgo_en_bajas": float((low[pred] - low.rating).mean()),
        "sesgo_en_altas": float((high[pred] - high.rating).mean()),
        "mae_random": float((rand[pred] - rand.rating).abs().mean()),
        "sesgo_random": float((rand[pred] - rand.rating).mean()),
        "emd_distribucion": emd(rand[pred], rand.rating),
    }


def consistency(votes: pd.DataFrame) -> pd.DataFrame:
    """Por condición, entre repeticiones del mismo (usuario, película): acuerdo exacto por pares,
    acuerdo esperado por azar con la distribución de notas de la condición, kappa de Fleiss y
    diferencia absoluta media por pares. Solo claves con todas las repeticiones."""
    rows = {}
    for cond, g in votes.groupby("cond"):
        x = g.pivot(index=["user", "movie"], columns="rep", values="pred").dropna().to_numpy()
        pairs = list(combinations(range(x.shape[1]), 2))
        if not pairs:
            continue
        agree = float(np.mean([(x[:, i] == x[:, j]).mean() for i, j in pairs]))
        chance = float((pd.Series(x.ravel()).value_counts(normalize=True) ** 2).sum())
        rows[cond] = {"claves": len(x), "reps": x.shape[1], "acuerdo": agree, "azar": chance,
                      "kappa": (agree - chance) / (1 - chance) if chance < 1 else np.nan,
                      "dif_abs": float(np.mean([np.abs(x[:, i] - x[:, j]).mean() for i, j in pairs]))}
    return pd.DataFrame(rows).T


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def jaccard_chance(n: int, k: int) -> float:
    """Jaccard esperado entre dos subconjuntos de tamaño k elegidos al azar entre n."""
    return sum(comb(k, i) * comb(n - k, k - i) / comb(n, k) * i / (2 * k - i) for i in range(k + 1))
