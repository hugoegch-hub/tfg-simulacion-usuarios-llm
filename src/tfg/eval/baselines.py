"""Baselines sin LLM; nunca ven el test del propio usuario."""
import pandas as pd

PRED_COLS = ["pred_global", "pred_movie", "pred_user", "pred_usergenre"]


def add_baselines(split: pd.DataFrame, ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    test = split[split.split != "profile"].copy()
    prof = split[split.split == "profile"]

    test["pred_global"] = ratings.rating.mean()

    # leave-one-out: sin la nota del propio usuario
    agg = ratings.groupby("movie").rating.agg(["sum", "count"])
    test = test.join(agg, on="movie")
    n = test["count"] - 1
    test["pred_movie"] = ((test["sum"] - test.rating) / n.where(n > 0)).fillna(test.pred_global)

    test["pred_user"] = test.user.map(prof.groupby("user").rating.mean())

    gen = movies.assign(genre=movies.genres.str.split("|")).explode("genre")[["movie", "genre"]]
    user_genre = prof.merge(gen, on="movie").groupby(["user", "genre"]).rating.mean().rename("gm")
    per_item = (test[["user", "movie"]].merge(gen, on="movie")
                .merge(user_genre, on=["user", "genre"], how="left")
                .groupby(["user", "movie"]).gm.mean())
    test = test.join(per_item, on=["user", "movie"])
    test["pred_usergenre"] = test.gm.fillna(test.pred_user)

    return test[["user", "movie", "rating", "split", *PRED_COLS]]
