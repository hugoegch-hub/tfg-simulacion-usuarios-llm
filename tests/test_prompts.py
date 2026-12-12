import pandas as pd
import pytest

from tfg.profile.prompts import INSTRUCTION, build_system, item_prompt
from tfg.profile.tastes import Tastes

U = pd.Series({"gender": "M", "age": 25, "occ": 12, "zip": "48067"})
P = pd.DataFrame({"title": ["Heat (1995)", "Babe (1995)"], "rating": [5, 2]})


def test_n_sin_demografia():
    s = build_system("N")
    assert "hombre" not in s and "años" not in s


def test_a_demografia_sin_zip_ni_ratings():
    s = build_system("A", U)
    assert "entre 25 y 34 años" in s and "programador" in s
    assert "48067" not in s and "Heat" not in s


def test_ocupacion_0_se_omite():
    u = U.copy()
    u["occ"] = 0
    assert "ocupación" not in build_system("A", u)


def test_c_incluye_ratings_del_perfil():
    s = build_system("C", U, P)
    assert "- Heat (1995): 5" in s and "- Babe (1995): 2" in s


def test_condicion_invalida():
    with pytest.raises(ValueError):
        build_system("Z")


def test_item_prompt():
    assert item_prompt("Heat (1995)", "Action|Crime") == "Película: Heat (1995)\nGéneros: Action, Crime"


T = Tastes(likes=["Drama", "Comedy", "Romance"], dislikes=["Horror", "War"])


def test_n_y_a_texto_exacto():
    intro = "Eres un usuario de una plataforma de películas. Responde siempre en español.\n\n"
    assert build_system("N") == intro + INSTRUCTION
    assert build_system("A", U) == (intro + "Eres un hombre de entre 25 y 34 años, con ocupación: "
                                    "programador.\n\n" + INSTRUCTION)


def test_b_es_a_con_la_ficha_antes_de_la_instruccion():
    linea = "Tus géneros favoritos son: Drama, Comedy, Romance. Los que menos te gustan son: Horror, War."
    esperado = build_system("A", U).replace(INSTRUCTION, linea + "\n\n" + INSTRUCTION)
    assert build_system("B", U, tastes=T) == esperado


def test_b_sin_ficha():
    with pytest.raises(ValueError):
        build_system("B", U)
