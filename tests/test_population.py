import numpy as np
import pandas as pd

from tfg.sim.population import FIRST_ID, build_population

KW = {"n_agents": 60, "n_items": 10, "n_catalog": 30, "min_votes": 150}


def _fake(n_users=300, n_movies=200, seed=0):
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({"user": np.arange(1, n_users + 1),
                          "gender": rng.choice(["F", "M"], n_users),
                          "age": rng.choice([1, 18, 25, 35, 45, 50, 56], n_users),
                          "occ": rng.integers(0, 21, n_users), "zip": "00000"})
    # La película m tiene m + 1 votos: solo 149-199 llegan a min_votes = 150.
    ratings = pd.DataFrame([(u, m, 3) for m in range(n_movies) for u in range(1, m + 2)],
                           columns=["user", "movie", "rating"])
    return users, ratings


def test_tamanos_y_sin_repetidos():
    agents, items = build_population(*_fake(), **KW)
    assert len(agents) == 60 and agents.user.is_unique
    assert items.groupby("user").size().eq(10).all()
    assert not items.duplicated(["user", "movie"]).any()
    assert set(items.user) == set(agents.user) and (items.split == "pop").all()


def test_catalogo_con_minimo_de_votos():
    _, items = build_population(*_fake(), **KW)
    assert items.movie.nunique() == 30 and (items.movie >= 149).all()


def test_ids_fuera_de_los_reales_y_demografia_copiada():
    users, ratings = _fake()
    agents, _ = build_population(users, ratings, **KW)
    assert agents.user.min() == FIRST_ID > users.user.max()
    m = agents.merge(users, left_on="source", right_on="user", suffixes=("", "_real"))
    for c in ("gender", "age", "occ"):
        assert (m[c] == m[f"{c}_real"]).all()


def test_reproducible_y_catalogo_estable():
    data = _fake()
    a1, i1 = build_population(*data, **KW)
    a2, i2 = build_population(*data, **KW)
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(i1, i2)
    _, i3 = build_population(*data, **{**KW, "n_agents": 200})
    assert set(i3.movie) == set(i1.movie)
