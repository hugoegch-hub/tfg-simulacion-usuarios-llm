import pandas as pd

D = "data/raw/ml-1m/"
ratings = pd.read_csv(D + "ratings.dat", sep="::", engine="python",
                      names=["user", "movie", "rating", "ts"])
users = pd.read_csv(D + "users.dat", sep="::", engine="python",
                    names=["user", "gender", "age", "occ", "zip"])

print("Distribución de ratings (%):")
print((ratings.rating.value_counts(normalize=True).sort_index() * 100).round(1))

n = ratings.groupby("user").size()
print("\nRatings por usuario:", n.describe().round(1).to_dict())

neg = ratings[ratings.rating <= 2].groupby("user").size().reindex(n.index, fill_value=0)
pos = ratings[ratings.rating >= 4].groupby("user").size().reindex(n.index, fill_value=0)
print("\nUsuarios con >=100 ratings:", (n >= 100).sum())
for k in (3, 5, 10):
    print(f"Usuarios con >={k} ratings<=2 y >={k} ratings>=4:",
          ((neg >= k) & (pos >= k)).sum())
    print("  ...y además >=100 ratings en total:",
          ((neg >= k) & (pos >= k) & (n >= 100)).sum())

print("\nGénero:", users.gender.value_counts().to_dict())
print("Edad:", users.age.value_counts().sort_index().to_dict())
print("Ocupación 0 (sin info):", (users.occ == 0).sum())
print("\nRango de fechas:", pd.to_datetime(ratings.ts.min(), unit="s"),
      "->", pd.to_datetime(ratings.ts.max(), unit="s"))
