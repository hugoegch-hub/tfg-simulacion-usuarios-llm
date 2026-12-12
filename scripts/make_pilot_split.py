import numpy as np

from tfg.data.movielens import build_split, load

SEED, N_PILOT = 42, 50
_, _, ratings = load()
full = build_split(ratings, seed=SEED)
valid = full.user.unique()
pilot = np.random.default_rng(SEED).choice(valid, N_PILOT, replace=False)
split = full[full.user.isin(pilot)]
split.to_csv("data/processed/pilot_split.csv", index=False)

print("Usuarios válidos:", len(valid), "| piloto:", len(pilot))
print(split.groupby("split").size())
dist = (split.groupby("split").rating.value_counts(normalize=True).unstack() * 100).round(1)
dist.loc["global ML-1M"] = (ratings.rating.value_counts(normalize=True).sort_index() * 100).round(1)
print("\nDistribución de ratings (%):")
print(dist)
