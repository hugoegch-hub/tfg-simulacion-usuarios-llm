from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from tfg.profile.tastes import Tastes

AGE = {1: "menos de 18 años", 18: "entre 18 y 24 años", 25: "entre 25 y 34 años",
       35: "entre 35 y 44 años", 45: "entre 45 y 49 años", 50: "entre 50 y 55 años",
       56: "56 años o más"}
OCC = {1: "académico/educador", 2: "artista", 3: "administrativo", 4: "estudiante universitario o de posgrado",
       5: "atención al cliente", 6: "médico/sanitario", 7: "directivo", 8: "agricultor", 9: "ama/o de casa",
       10: "estudiante de primaria o secundaria", 11: "abogado", 12: "programador", 13: "jubilado",
       14: "ventas/marketing", 15: "científico", 16: "autónomo", 17: "técnico/ingeniero",
       18: "artesano/obrero cualificado", 19: "desempleado", 20: "escritor"}  # 0 = sin dato

INTRO = "Eres un usuario de una plataforma de películas. Responde siempre en español."
INSTRUCTION = ("Valora la película que se te indique con una nota entera de 1 a 5 "
               "(1 = muy mala para ti, 5 = muy buena para ti) y da una razón breve.")


def _demographics(u: pd.Series) -> str:
    text = f"Eres {'un hombre' if u.gender == 'M' else 'una mujer'} de {AGE[u.age]}"
    if u.occ in OCC:
        text += f", con ocupación: {OCC[u.occ]}"
    return text + "."


def build_system(condition: str, user: pd.Series | None = None, profile: pd.DataFrame | None = None,
                 tastes: Tastes | None = None) -> str:
    if condition not in ("N", "A", "B", "C"):
        raise ValueError(f"Condición desconocida: {condition}")
    if condition == "B" and tastes is None:
        raise ValueError("La condición B necesita una ficha de gustos")
    parts = [INTRO]
    if condition != "N":
        parts.append(_demographics(user))
    if condition == "B":
        parts.append(f"Tus géneros favoritos son: {', '.join(tastes.likes)}. "
                     f"Los que menos te gustan son: {', '.join(tastes.dislikes)}.")
    if condition == "C":
        rated = "\n".join(f"- {t}: {r}" for t, r in zip(profile.title, profile.rating, strict=True))
        parts.append("Estas son las notas (de 1 a 5) que has dado a otras películas:\n" + rated)
    parts.append(INSTRUCTION)
    return "\n\n".join(parts)


def item_prompt(title: str, genres: str) -> str:
    return f"Película: {title}\nGéneros: {', '.join(genres.split('|'))}"
