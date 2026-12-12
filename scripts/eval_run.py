import argparse
from pathlib import Path

import pandas as pd

from tfg.data.movielens import build_split, load
from tfg.eval.baselines import add_baselines
from tfg.eval.metrics import boot_ci, consistency, evaluate, user_auc
from tfg.sim.runner import load_votes

PAIRS = [("llm_A", "llm_N"), ("llm_C", "llm_N"), ("llm_N", "pred_movie"),
         ("llm_B", "llm_A"), ("llm_B", "llm_N"), ("llm_B", "pred_usergenre")]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/pilot_3b")
ap.add_argument("--rep", type=int, default=0, help="repetición de las tablas principales")
args = ap.parse_args()

_, movies, ratings = load()
test = add_baselines(build_split(ratings, seed=42), ratings, movies)
votes = load_votes(Path(args.out) / "log.jsonl")
reps = sorted(votes.rep.unique())


def table(rep: int) -> pd.DataFrame:
    wide = (votes[votes.rep == rep].pivot(index=["user", "movie"], columns="cond", values="pred")
            .dropna().add_prefix("llm_").reset_index())
    return test.merge(wide, on=["user", "movie"])


def ci(x: pd.Series, f: str) -> str:
    lo, hi = boot_ci(x)
    return f"{x.mean():{f}} [{lo:{f}}, {hi:{f}}]"


def print_pairs(aucs: dict) -> None:
    for x, y in PAIRS:
        if x in aucs and y in aucs:
            print(f"  {x} - {y}: {ci((aucs[x] - aucs[y]).dropna(), '+.3f')}")


df = table(args.rep)
llm = [c for c in df if c.startswith("llm_")]
cols = ["pred_movie", "pred_user", "pred_usergenre", *llm]

if len(reps) > 1:
    print(f"Repetición {args.rep} (de {len(reps)}) en las tablas principales")
print(f"Usuarios: {df.user.nunique()} | ítems evaluados: {len(df)}")
print(pd.DataFrame({c: evaluate(df, c) for c in cols}).T.round(3).to_string())

rand = df[df.split == "test_random"]
dist = pd.DataFrame({c: rand[c].round().clip(1, 5).astype(int).value_counts(normalize=True)
                     for c in llm}).reindex(range(1, 6))
dist["real"] = rand.rating.value_counts(normalize=True)
print("\nDistribución de notas (%) en test_random:")
print((dist.sort_index() * 100).round(1).to_string())

aucs = {c: user_auc(df, c) for c in cols}
print("\nAUC por usuario: media [IC 95 % bootstrap sobre usuarios]")
for c, a in aucs.items():
    print(f"  {c:15s} {ci(a, '.3f')}")
print("Diferencias pareadas de AUC [IC 95 %]:")
print_pairs(aucs)

if len(reps) > 1:
    tables = {r: table(r) for r in reps}
    per = {r: {c: user_auc(d, c) for c in llm} for r, d in tables.items()}
    print(f"\nRepeticiones ({len(reps)}). AUC por usuario [IC 95 %] y % de notas <=2 en test_random:")
    for c in llm:
        low = [(tables[r].loc[tables[r].split == "test_random", c] <= 2).mean() for r in reps]
        print(f"  {c:6s} " + " | ".join(f"rep {r}: {ci(per[r][c], '.3f')}, {lo:.1%}"
                                       for r, lo in zip(reps, low)))
    mean_auc = {c: pd.concat([per[r][c] for r in reps], axis=1).dropna().mean(axis=1) for c in llm}
    mean_auc.update({c: aucs[c].loc[mean_auc[llm[0]].index] for c in cols if c not in llm})
    print("AUC por usuario promediado entre repeticiones (no se promedian los votos):")
    for c in llm:
        print(f"  {c:15s} {ci(mean_auc[c], '.3f')}")
    print("Diferencias pareadas con ese promedio [IC 95 %]:")
    print_pairs(mean_auc)
    print("Diferencias pareadas por repetición [IC 95 %]:")
    for r in reps:
        print(f" rep {r}:")
        print_pairs({**per[r], **{c: aucs[c] for c in cols if c not in llm}})
    print("\nConsistencia entre repeticiones (mismo usuario y película, todos los ítems de test):")
    print("  acuerdo = % de pares con la misma nota; azar = acuerdo esperado con la distribución de"
          " la condición;\n  kappa = (acuerdo - azar) / (1 - azar); dif_abs = diferencia media de nota")
    print(consistency(votes.merge(test[["user", "movie"]], on=["user", "movie"]))
          .astype(float).round(3).to_string())
