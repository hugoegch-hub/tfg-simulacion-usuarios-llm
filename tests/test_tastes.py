import pandas as pd
import pytest
from pydantic import ValidationError

from tfg.profile.prompts import INTRO, _demographics
from tfg.profile.tastes import FORMAT, GENRES, Tastes, tastes_messages

U = pd.Series({"gender": "F", "age": 25, "occ": 20})
OK = '{"likes": ["Drama", "Comedy", "Romance"], "dislikes": ["Horror", "War"]}'


def test_ficha_valida_conserva_el_orden():
    t = Tastes.model_validate_json(OK)
    assert t.likes == ["Drama", "Comedy", "Romance"] and t.dislikes == ["Horror", "War"]


@pytest.mark.parametrize("raw", [
    '{"likes": ["Drama", "Comedy"], "dislikes": ["Horror", "War"]}',
    '{"likes": ["Drama", "Comedy", "Romance"], "dislikes": ["Horror", "War", "Western"]}',
    '{"likes": ["Drama", "Drama", "Romance"], "dislikes": ["Horror", "War"]}',
    '{"likes": ["Drama", "Comedy", "Romance"], "dislikes": ["Drama", "War"]}',
    '{"likes": ["Drama", "Comedy", "Terror"], "dislikes": ["Horror", "War"]}',
    '{"likes": ["Drama", "Comedy", "Romance"], "dislikes": ["Horror", "War"], "x": 1}',
])
def test_ficha_invalida(raw):
    with pytest.raises(ValidationError):
        Tastes.model_validate_json(raw)


def test_mensajes_de_la_ficha():
    system, user = tastes_messages(7, U, 0)
    assert system == INTRO + "\n\n" + _demographics(U)
    listed = user.split(": ", 1)[1].split("; ")[0].split(", ")
    assert sorted(listed) == sorted(GENRES)
    assert user.endswith("elige los 3 que más te gustan y los 2 que menos te gustan.")


def test_barajado_estable_por_usuario_y_repeticion():
    assert tastes_messages(7, U, 0) == tastes_messages(7, U, 0)
    assert tastes_messages(7, U, 0)[1] != tastes_messages(7, U, 1)[1]
    assert tastes_messages(7, U, 0)[1] != tastes_messages(8, U, 0)[1]


def test_formato_ficha():
    assert FORMAT["json_schema"]["name"] == "ficha" and FORMAT["json_schema"]["strict"] is True
