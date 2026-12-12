import argparse
import shutil
from pathlib import Path

import numpy as np

from tfg.data.movielens import build_split, load
from tfg.llm.client import LLMClient, load_config
from tfg.sim.runner import run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/local.yaml")
ap.add_argument("--users", type=int, default=10)
ap.add_argument("--conditions", default="NAC")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--out", default="runs/pilot_3b")
args = ap.parse_args()

users, movies, ratings = load()
full = build_split(ratings, seed=42)
pilot = np.random.default_rng(42).choice(full.user.unique(), 50, replace=False)[: args.users]
subset = full[full.user.isin(pilot)]
split = subset.merge(movies, on="movie")
assert len(split) == len(subset), "hay películas sin entrada en movies.dat"

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
shutil.copy(args.config, out / "config.yaml")
client = LLMClient(load_config(args.config), out / "log.jsonl")
client.client.chat.completions.create(model=client.cfg["model"], max_tokens=1,
                                      messages=[{"role": "user", "content": "Hola"}])  # calentamiento
print(run(client, split, users, list(args.conditions), args.reps, workers=args.workers))
