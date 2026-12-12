import numpy as np
import pandas as pd

from tfg.data.movielens import build_split

P = [0.056, 0.108, 0.261, 0.349, 0.226]  # ML-1M


def _fake(n_users=200, n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "user": np.repeat(np.arange(1, n_users + 1), n),
        "movie": np.tile(np.arange(n), n_users),
        "rating": rng.choice([1, 2, 3, 4, 5], size=n_users * n, p=P),
        "ts": 0,
    })


def test_estructura_sin_solapamiento():
    s = build_split(_fake())
    assert not s.duplicated(["user", "movie"]).any()
    c = s.groupby(["user", "split"]).size().unstack()
    assert (c.test_negpos == 10).all() and (c.test_random == 10).all() and (c.profile == 25).all()


def test_negpos_umbrales():
    s = build_split(_fake())
    t = s[s.split == "test_negpos"]
    assert ((t.rating <= 2) | (t.rating >= 4)).all()
    assert (t.rating <= 2).groupby(t.user).sum().eq(5).all()


def test_profile_y_random_son_representativos():
    s = build_split(_fake())
    for name in ("profile", "test_random"):
        d = s[s.split == name].rating.value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0)
        assert np.abs(d.to_numpy() - P).max() < 0.04, name


def test_reproducible_e_independiente_del_resto_de_usuarios():
    r = _fake()
    full = build_split(r)
    assert full.equals(build_split(r))
    sub = build_split(r[r.user <= 10])
    assert sub.equals(full[full.user <= 10].reset_index(drop=True))
