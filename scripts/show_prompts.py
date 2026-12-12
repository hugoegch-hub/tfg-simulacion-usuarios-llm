from tfg.data.movielens import build_split, load
from tfg.profile.prompts import build_system, item_prompt
from tfg.profile.tastes import Tastes, tastes_messages

users, movies, ratings = load()
split = build_split(ratings).merge(movies, on="movie")
uid = split.user.iloc[0]
rows = split[split.user == uid]
prof = rows[rows.split == "profile"]
user = users.set_index("user").loc[uid]
for cond in "NAC":
    print(f"===== {cond} =====\n{build_system(cond, user, prof)}\n")
system, prompt = tastes_messages(int(uid), user, rep=0)
print(f"===== B, llamada 1 (ficha) =====\n[system]\n{system}\n[user]\n{prompt}\n")
example = Tastes(likes=["Drama", "Comedy", "Thriller"], dislikes=["Horror", "Western"])
print(f"===== B, llamada 2 (voto; ficha de ejemplo, no generada) =====\n{build_system('B', user, tastes=example)}\n")
item = rows[rows.split == "test_negpos"].iloc[0]
print("===== ÍTEM =====\n" + item_prompt(item.title, item.genres), "| nota real:", item.rating)
