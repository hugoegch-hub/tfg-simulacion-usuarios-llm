import pandas as pd
import pytest

from tfg.eval.baselines import add_baselines
from tfg.eval.metrics import auc, emd


def test_auc_perfecto_y_empates():
    y = pd.Series([0, 0, 1, 1])
    assert auc(pd.Series([1.0, 2.0, 3.0, 4.0]), y) == 1.0
    assert auc(pd.Series([3.0, 3.0, 3.0, 3.0]), y) == 0.5


def test_emd():
    real = pd.Series([1, 2, 3, 4, 5])
    assert emd(pd.Series([1, 2, 3, 4, 5]), real) == 0.0
    assert emd(pd.Series([5, 5, 5, 5, 5]), real) > 0


def test_media_de_pelicula_excluye_al_propio_usuario():
    ratings = pd.DataFrame({"user": [1, 2, 3], "movie": [10, 10, 10], "rating": [1, 5, 3], "ts": 0})
    movies = pd.DataFrame({"movie": [10, 11], "title": ["a", "b"], "genres": ["Drama", "Drama"]})
    split = pd.DataFrame({"user": [1, 1], "movie": [10, 11], "rating": [1, 4],
                          "split": ["test_random", "profile"]})
    out = add_baselines(split, ratings, movies)
    assert out.loc[out.movie == 10, "pred_movie"].iloc[0] == 4.0  # (5 + 3) / 2, sin la nota 1


def test_boot_ci_de_constante():
    from tfg.eval.metrics import boot_ci
    lo, hi = boot_ci(pd.Series([0.7, 0.7, 0.7]))
    assert lo == pytest.approx(0.7) and hi == pytest.approx(0.7)


def test_consistencia_conocida():
    from tfg.eval.metrics import consistency
    # usuario 1: 3 repeticiones iguales; usuario 2: 4, 4, 2 -> pares iguales 1 de 3
    v = pd.DataFrame({"user": [1, 1, 1, 2, 2, 2], "movie": 10, "cond": "A",
                      "rep": [0, 1, 2, 0, 1, 2], "pred": [3, 3, 3, 4, 4, 2]})
    r = consistency(v).loc["A"]
    assert r.acuerdo == pytest.approx((1 + 1 / 3) / 2)
    assert r.azar == pytest.approx(0.5 ** 2 + (2 / 6) ** 2 + (1 / 6) ** 2)
    assert r.kappa == pytest.approx((r.acuerdo - r.azar) / (1 - r.azar))
    assert r.dif_abs == pytest.approx((0 + 4 / 3) / 2)


def test_consistencia_ignora_claves_incompletas_y_una_sola_rep():
    from tfg.eval.metrics import consistency
    v = pd.DataFrame({"user": [1, 1, 2], "movie": 10, "cond": "N", "rep": [0, 1, 0], "pred": [5, 5, 1]})
    assert consistency(v).loc["N", "claves"] == 1
    assert consistency(v[v.rep == 0]).empty


def test_jaccard_azar_exacto():
    from itertools import combinations

    from tfg.eval.metrics import jaccard, jaccard_chance
    subs = list(combinations(range(6), 2))
    exact = sum(jaccard(a, b) for a in subs for b in subs) / len(subs) ** 2
    assert jaccard_chance(6, 2) == pytest.approx(exact)
    assert jaccard_chance(5, 5) == 1.0
