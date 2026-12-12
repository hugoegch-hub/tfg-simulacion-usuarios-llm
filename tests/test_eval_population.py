import pandas as pd
import pytest

from tfg.eval import population as pop


def test_spearman_orden():
    x = pd.Series([1.0, 2.0, 3.0, 4.0], index=[10, 11, 12, 13])
    assert pop.spearman(x, x**3) == pytest.approx(1)
    assert pop.spearman(x, -x) == pytest.approx(-1)
    rho, lo, hi = pop.spearman_ci(x, x**3, n=50)
    assert rho == pytest.approx(1) and lo <= rho <= hi


def test_distribucion_con_el_mismo_peso_por_pelicula():
    df = pd.DataFrame({"movie": [1, 2, 2, 2], "r": [5, 1, 1, 1]})
    d = pop.dist_by_movie(df, "r")
    assert d[1] == pytest.approx(0.5) and d[5] == pytest.approx(0.5) and d.sum() == pytest.approx(1)


def test_emd():
    p = pd.Series([1.0, 0, 0, 0, 0], index=range(1, 6))
    q = pd.Series([0, 0, 0, 0, 1.0], index=range(1, 6))
    assert pop.emd_dist(p, p) == 0 and pop.emd_dist(p, q) == pytest.approx(4)


def test_techo_es_uno_sin_ruido():
    real = pd.DataFrame({"movie": [m for m in range(5) for _ in range(10)],
                         "rating": [m % 5 + 1 for m in range(5) for _ in range(10)]})
    rho, lo, _ = pop.ceiling(real, pd.Series(4, index=range(5)), reps=5)
    assert rho == pytest.approx(1) and lo == pytest.approx(1)


def test_diferencia_entre_grupos():
    df = pd.DataFrame({"movie": [1, 1, 2, 2], "g": ["F", "M", "F", "M"], "r": [5, 3, 2, 2]})
    genres = pd.DataFrame({"movie": [1, 2], "genre": ["Drama", "Horror"]})
    gap = pop.group_gap(df, "r", "g", ["F"], ["M"], genres)
    assert gap["Drama"] == 2 and gap["Horror"] == 0
