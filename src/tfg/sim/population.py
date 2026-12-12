import numpy as np
import pandas as pd

FIRST_ID = 100_001  # fuera de los ID reales: con el mismo ID, la semilla coincidiría con la del modo gemelo


def build_population(users: pd.DataFrame, ratings: pd.DataFrame, n_agents: int = 500, n_items: int = 20,
                     n_catalog: int = 100, min_votes: int = 300, seed: int = 42):
    """Catálogo al azar entre las películas con >= min_votes votos; cada agente copia la demografía
    de un usuario real (con reemplazo) y vota n_items películas distintas del catálogo."""
    # Un generador por paso: cambiar n_agents o n_items no cambia el catálogo.
    r_cat, r_src, r_items = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    counts = ratings.movie.value_counts()
    catalog = r_cat.choice(np.sort(counts.index[counts >= min_votes]), n_catalog, replace=False)
    src = r_src.choice(np.sort(users.user.unique()), n_agents)
    agents = users.set_index("user").loc[src, ["gender", "age", "occ"]].reset_index(names="source")
    agents.insert(0, "user", FIRST_ID + np.arange(n_agents))
    items = pd.DataFrame({
        "user": np.repeat(agents.user.to_numpy(), n_items),
        "movie": np.concatenate([r_items.choice(catalog, n_items, replace=False) for _ in range(n_agents)]),
        "split": "pop",
    })
    return agents, items
