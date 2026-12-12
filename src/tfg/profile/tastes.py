import random
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tfg.llm.client import response_format, seed_for
from tfg.profile.prompts import INTRO, _demographics

GENRES = ("Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
          "Thriller", "War", "Western")  # los 18 de ML-1M
Genre = Literal[GENRES]
N_LIKES, N_DISLIKES = 3, 2
TEMPERATURE = 0.7  # independiente de la de los votos


class Tastes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    likes: list[Genre] = Field(min_length=N_LIKES, max_length=N_LIKES)
    dislikes: list[Genre] = Field(min_length=N_DISLIKES, max_length=N_DISLIKES)

    @model_validator(mode="after")
    def _sin_repetidos(self):
        if len(set(self.likes) | set(self.dislikes)) != N_LIKES + N_DISLIKES:
            raise ValueError("géneros repetidos o en las dos listas")
        return self


FORMAT = response_format("ficha", Tastes)


def tastes_messages(uid: int, user: pd.Series, rep: int) -> tuple[str, str]:
    """Semilla (uid, "ficha", rep) sin el intento: un reintento ve la misma lista."""
    order = list(GENRES)
    random.Random(seed_for(uid, "ficha", rep)).shuffle(order)
    prompt = (f"De esta lista de géneros de cine: {', '.join(order)}; "
              f"elige los {N_LIKES} que más te gustan y los {N_DISLIKES} que menos te gustan.")
    return INTRO + "\n\n" + _demographics(user), prompt
