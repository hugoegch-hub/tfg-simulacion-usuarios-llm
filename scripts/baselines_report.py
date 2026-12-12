import pandas as pd

from tfg.data.movielens import build_split, load
from tfg.eval.baselines import PRED_COLS, add_baselines
from tfg.eval.metrics import evaluate

_, movies, ratings = load()
df = add_baselines(build_split(ratings), ratings, movies)
print("Usuarios:", df.user.nunique(), "| filas de test:", len(df))
print(pd.DataFrame({c: evaluate(df, c) for c in PRED_COLS}).T.round(3).to_string())
