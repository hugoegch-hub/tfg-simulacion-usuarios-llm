"""Evaluación del modo población. Principales, fijados antes de ver resultados: (a) Spearman entre
la media sintética y la real por película, frente al techo; (b) distribución de notas y % <= 2
frente a la real del catálogo (mismo peso por película). (c), diferencias entre grupos: descriptivo."""
import argparse
from pathlib import Path

import pandas as pd

from tfg.data.movielens import load
from tfg.eval.metrics import boot_ci
from tfg.eval.population import ceiling, dist_by_movie, emd_dist, group_gap, spearman_ci
from tfg.sim.runner import load_votes

MIN_MOVIES = 5  # géneros con menos películas en el catálogo no se muestran en (c)
GROUPS = {"mujeres - hombres": ("gender", ["F"], ["M"]),
          "menores de 25 - mayores de 44": ("age", [1, 18], [45, 50, 56])}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/pop_7b")
args = ap.parse_args()
out = Path(args.out)

users, movies, ratings = load()
agents = pd.read_csv(out / "agents.csv")
votes = load_votes(out / "log.jsonl").merge(agents, on="user")
conds = [c for c in "NAB" if c in set(votes.cond)]
catalog = sorted(votes.movie.unique())
real = ratings[ratings.movie.isin(catalog)].merge(users, on="user")
genres = movies.assign(genre=movies.genres.str.split("|")).explode("genre")[["movie", "genre"]]
genres = genres[genres.movie.isin(catalog)]
print(f"Agentes: {len(agents)} | películas: {len(catalog)} | votos: "
      + ", ".join(f"{c} {(votes.cond == c).sum()}" for c in conds))

real_mean = real.groupby("movie").rating.mean()
print("\n(a) Spearman entre la media sintética y la real por película [IC 95 % bootstrap sobre películas]")
for c in conds:
    rho, lo, hi = spearman_ci(votes[votes.cond == c].groupby("movie").pred.mean(), real_mean)
    print(f"  {c:28s} {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]")
rho, lo, hi = spearman_ci(real.movie.value_counts(), real_mean)
print(f"  {'popularidad (nº de votos)':28s} {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]")
n_votes = votes[votes.cond == conds[0]].movie.value_counts()
rho, lo, hi = ceiling(real, n_votes)
print(f"  {'techo (muestra real)':28s} {rho:+.3f} [{lo:+.3f}, {hi:+.3f}] (percentiles 2,5-97,5)")

print("\n(b) Distribución de notas (%), mismo peso por película")
dist = pd.DataFrame({c: dist_by_movie(votes[votes.cond == c], "pred") for c in conds})
dist["real"] = dist_by_movie(real, "rating")
print((dist * 100).round(1).to_string())
real_low = (real.rating <= 2).groupby(real.movie).mean()
print("% notas <= 2 por película; diferencia sintética - real [IC 95 % bootstrap sobre películas]")
print(f"  real {real_low.mean() * 100:.1f}")
for c in conds:
    v = votes[votes.cond == c]
    low = (v.pred <= 2).groupby(v.movie).mean()
    d = (low - real_low).dropna() * 100
    lo, hi = boot_ci(d)
    bias = (v.groupby("movie").pred.mean() - real_mean).mean()
    print(f"  {c} {low.mean() * 100:.1f} | dif. {d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
          f" | sesgo medio {bias:+.2f} | EMD {emd_dist(dist[c], dist.real):.2f}")

print(f"\n(c) Diferencias entre grupos por género (descriptivo; géneros con >= {MIN_MOVIES} películas)")
counts = genres.genre.value_counts()
keep = counts[counts >= MIN_MOVIES].index
for name, (col, a, b) in GROUPS.items():
    t = pd.DataFrame({"real": group_gap(real, "rating", col, a, b, genres)})
    for c in conds:
        t[c] = group_gap(votes[votes.cond == c], "pred", col, a, b, genres)
    t = t.loc[t.index.intersection(keep)].sort_values("real")
    t.insert(0, "películas", counts[t.index])
    print(f"{name}:\n{t.round(2).to_string()}")
    print("  media de |diferencia|: " + ", ".join(f"{k} {t[k].abs().mean():.2f}" for k in ["real", *conds]))
