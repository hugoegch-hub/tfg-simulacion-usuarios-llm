"""Evaluación de B. Principales, fijados antes de ver resultados: dislikes frente a peores
géneros globales; B - A en ítems que no le gustan."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from tfg.data.movielens import build_split, load
from tfg.eval.metrics import boot_ci, jaccard, jaccard_chance
from tfg.profile.tastes import GENRES
from tfg.sim.runner import load_tastes, load_votes, read_log

MIN_N = 3  # mín. notas para dar por conocido un género

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/pilot_3b")
args = ap.parse_args()
out = Path(args.out)

_, movies, ratings = load()
split = build_split(ratings, seed=42)
tastes = load_tastes(out / "tastes.jsonl")
assert tastes, f"sin fichas válidas en {out / 'tastes.jsonl'}"
uids = sorted({u for u, _ in tastes})
gen = movies.assign(genre=movies.genres.str.split("|")).explode("genre")[["movie", "genre"]]


def ci(x: pd.Series, signed: bool = False) -> str:
    x = x.dropna()
    lo, hi = boot_ci(x)
    f = "+.3f" if signed else ".3f"
    return f"{x.mean():{f}} [{lo:{f}}, {hi:{f}}] (n={len(x)})"


# verdad: historial sin los ítems de test
test_keys = split.loc[split.split != "profile", ["user", "movie"]]
hist = ratings[ratings.user.isin(uids)].merge(test_keys, on=["user", "movie"], how="left", indicator=True)
hist = hist[hist._merge == "left_only"]
ug = hist.merge(gen, on="movie").groupby(["user", "genre"]).rating.agg(["mean", "count"])
known_ug = ug[ug["count"] >= MIN_N]["mean"]
umean = hist.groupby("user").rating.mean()
gmean = ratings.merge(gen, on="movie").groupby("genre").rating.mean().sort_values()
worst, best = list(gmean.index[:2]), list(gmean.index[-3:])


def rate(genres, mask: pd.Series) -> float:
    k = [g for g in genres if g in mask.index]
    return float(mask[k].mean()) if k else np.nan


rows = []
for (u, rep), t in tastes.items():
    known = known_ug.loc[u]
    below, above = known < umean[u], known > umean[u]
    rows.append({"user": u, "rep": rep,
                 "dis_llm": rate(t.dislikes, below), "dis_global": rate(worst, below),
                 "dis_azar": below.mean(),
                 "like_llm": rate(t.likes, above), "like_global": rate(best, above),
                 "like_azar": above.mean(),
                 "sin_dato": sum(g not in known.index for g in t.likes + t.dislikes)})
e2 = pd.DataFrame(rows).groupby("user").mean(numeric_only=True)

print(f"Fichas: {len(tastes)} | usuarios: {len(uids)} | mínimo de notas por género: {MIN_N}")
print(f"Géneros elegidos sin dato suficiente: {int(e2.sin_dato.sum())} de {5 * len(tastes)}")
print("Media global por género (de peor a mejor):")
print("  " + ", ".join(f"{g} {m:.2f}" for g, m in gmean.items()))
print("\nE2. Proporción de dislikes con media real del usuario por debajo de su media "
      "[IC 95 % bootstrap sobre usuarios]")
print(f"  LLM                    {ci(e2.dis_llm)}")
print(f"  peores globales {worst}  {ci(e2.dis_global)}")
print(f"  al azar (exacto)       {ci(e2.dis_azar)}")
print(f"  LLM - peores globales  {ci(e2.dis_llm - e2.dis_global, signed=True)}")
print(f"  LLM - azar             {ci(e2.dis_llm - e2.dis_azar, signed=True)}")
print("E2. Proporción de likes con media real del usuario por encima de su media")
print(f"  LLM                    {ci(e2.like_llm)}")
print(f"  mejores globales {best}  {ci(e2.like_global)}")
print(f"  al azar (exacto)       {ci(e2.like_azar)}")
print(f"  LLM - mejores globales {ci(e2.like_llm - e2.like_global, signed=True)}")
print(f"  LLM - azar             {ci(e2.like_llm - e2.like_azar, signed=True)}")

distinct = len({(frozenset(t.likes), frozenset(t.dislikes)) for t in tastes.values()})
freq = pd.DataFrame({side: Counter(g for t in tastes.values() for g in getattr(t, side))
                     for side in ("likes", "dislikes")}).reindex(list(GENRES)).fillna(0).astype(int)
print(f"\nHomogeneidad: {distinct} fichas distintas de {len(tastes)} (como conjuntos)")
print("Veces que se elige cada género (orden: más elegido como dislike):")
print(freq.sort_values(["dislikes", "likes"], ascending=False).T.to_string())

reps = sorted({r for _, r in tastes})
if len(reps) > 1:
    print(f"\nConsistencia de la ficha entre {len(reps)} repeticiones: Jaccard medio (1 = mismos géneros)")
    for side, k in (("likes", 3), ("dislikes", 2)):
        same = [jaccard(getattr(tastes[u, a], side), getattr(tastes[u, b], side))
                for u in uids for i, a in enumerate(reps) for b in reps[i + 1:]
                if (u, a) in tastes and (u, b) in tastes]
        other = [jaccard(getattr(tastes[u, r], side), getattr(tastes[v, r], side))
                 for r in reps for i, u in enumerate(uids) for v in uids[i + 1:]
                 if (u, r) in tastes and (v, r) in tastes]
        print(f"  {side:8s} mismo usuario {np.mean(same):.3f} (n={len(same)}) | "
              f"usuarios distintos {np.mean(other):.3f} (n={len(other)}) | "
              f"azar {jaccard_chance(len(GENRES), k):.3f}")

pos = {"likes": [], "dislikes": []}
for r in read_log(out / "tastes.jsonl"):
    if r["valid"]:
        order = r["user"].split(": ", 1)[1].split("; ")[0].split(", ")
        t = tastes[(r["key"][0], r["key"][2])]
        for side in pos:
            pos[side] += [order.index(g) for g in getattr(t, side)]
print("\nPosición (0-17) de los géneros elegidos en la lista barajada; sin sesgo: media 8.5, 33 % por tercio")
for side, p in pos.items():
    p = np.array(p)
    print(f"  {side:8s} media {p.mean():.1f} | primer tercio {(p < 6).mean():.0%} | "
          f"último tercio {(p >= 12).mean():.0%} | n={len(p)}")

votes = load_votes(out / "log.jsonl")
votes = votes[votes.cond.isin(["A", "B"])]
wide = votes.pivot_table(index=["user", "movie", "rep"], columns="cond", values="pred").dropna().reset_index()
if not {"A", "B"} <= set(wide.columns):
    raise SystemExit("\nSin votos A y B en el log: no se calcula el efecto de la ficha.")
wide = (wide.merge(split[["user", "movie", "rating", "split"]], on=["user", "movie"])
        .merge(movies[["movie", "genres"]], on="movie"))


def group(row) -> str:
    t, g = tastes[(row.user, row.rep)], set(row.genres.split("|"))
    like, dis = bool(g & set(t.likes)), bool(g & set(t.dislikes))
    return "ambos" if like and dis else "le gusta" if like else "no le gusta" if dis else "ninguno"


wide["grupo"] = wide.apply(group, axis=1)
summary = wide.groupby("grupo").agg(
    n=("rating", "size"), real=("rating", "mean"), A=("A", "mean"), B=("B", "mean"),
    real_bajas=("rating", lambda s: (s <= 2).mean()),
    A_bajas=("A", lambda s: (s < 2.5).mean()), B_bajas=("B", lambda s: (s < 2.5).mean()))
print("\nEfecto de la ficha: nota media y % de notas bajas (<=2) por grupo de ítems "
      "(test_random + test_negpos)")
print(summary.round(2).to_string())
print("B - A por grupo (media por usuario) [IC 95 % bootstrap sobre usuarios]")
for g, sub in wide.groupby("grupo"):
    d = sub.assign(d=sub.B - sub.A).groupby("user").d.mean()
    print(f"  {g:12s} {ci(d, signed=True)}")
