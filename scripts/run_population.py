import argparse
import shutil
from pathlib import Path

from tfg.data.movielens import load
from tfg.llm.client import LLMClient, load_config
from tfg.sim.population import build_population
from tfg.sim.runner import run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/vllm_7b.yaml")
ap.add_argument("--agents", type=int, default=500)
ap.add_argument("--items", type=int, default=20)
ap.add_argument("--conditions", default="NAB")
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--out", default="runs/population")
args = ap.parse_args()
if "C" in args.conditions:
    ap.error("C necesita notas reales del agente: no existe en el modo población")

users, movies, ratings = load()
agents, items = build_population(users, ratings, n_agents=args.agents, n_items=args.items)
split = items.merge(movies, on="movie")
assert len(split) == len(items), "hay películas sin entrada en movies.dat"
print(f"agentes: {len(agents)} | películas: {split.movie.nunique()} | votos por variante: {len(split)}")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
shutil.copy(args.config, out / "config.yaml")
agents.to_csv(out / "agents.csv", index=False)
client = LLMClient(load_config(args.config), out / "log.jsonl")
client.client.chat.completions.create(model=client.cfg["model"], max_tokens=1,
                                      messages=[{"role": "user", "content": "Hola"}])  # calentamiento
print(run(client, split, agents, list(args.conditions), workers=args.workers))
