import json
from types import SimpleNamespace as NS

from pydantic import BaseModel

from tfg.llm.client import RESPONSE_FORMAT, LLMClient, Vote, response_format, seed_for

CFG = {"base_url": "x", "api_key": "x", "model": "m", "temperature": 0.7,
       "max_tokens": 100, "timeout": 1, "max_attempts": 3}
OK = '{"rating": 4, "reason": "bien"}'


def _resp(content, finish="stop"):
    return NS(choices=[NS(message=NS(content=content), finish_reason=finish)],
              usage=NS(prompt_tokens=10, completion_tokens=5))


class Fake:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_voto_valido(tmp_path):
    c = LLMClient(CFG, tmp_path / "log.jsonl", client=Fake(_resp(OK)))
    assert c.vote("s", "u", (1, 2, "A", 0)).rating == 4
    assert [r["valid"] for r in _lines(tmp_path / "log.jsonl")] == [True]


def test_reintenta_con_otra_semilla(tmp_path):
    fake = Fake(_resp('{"rating": 7, "reason": "x"}'), _resp(OK, finish="length"), _resp(OK))
    c = LLMClient(CFG, tmp_path / "log.jsonl", client=fake)
    assert c.vote("s", "u", (1, 2, "A", 0)).rating == 4
    assert len({call["seed"] for call in fake.calls}) == 3
    assert [r["error"] for r in _lines(tmp_path / "log.jsonl")] == [
        "invalid_output", "finish_reason=length", None]


def test_agota_intentos(tmp_path):
    fake = Fake(*[_resp("basura")] * 3)
    c = LLMClient(CFG, tmp_path / "log.jsonl", client=fake)
    assert c.vote("s", "u", (1, 2, "A", 0)) is None
    assert len(_lines(tmp_path / "log.jsonl")) == 3


def test_seed_estable_y_en_rango():
    assert seed_for(1, 2, "A", 0) == seed_for(1, 2, "A", 0)
    assert seed_for(1, 2, "A", 0) != seed_for(1, 2, "A", 1)
    assert 0 <= seed_for("x") < 2**31


def test_vote_envia_formato_y_temperatura_de_siempre(tmp_path):
    fake = Fake(_resp(OK))
    LLMClient(CFG, tmp_path / "log.jsonl", client=fake).vote("s", "u", (1, 2, "A", 0))
    esperado = {"type": "json_schema",
                "json_schema": {"name": "voto", "strict": True,
                                "schema": Vote.model_json_schema()}}
    assert RESPONSE_FORMAT == esperado
    assert fake.calls[0]["response_format"] == esperado
    assert fake.calls[0]["temperature"] == CFG["temperature"]


class _Par(BaseModel):
    a: int


def test_ask_modelo_y_temperatura_propios(tmp_path):
    fake = Fake(_resp('{"a": 3}'))
    c = LLMClient(CFG, tmp_path / "log.jsonl", client=fake)
    fmt = response_format("par", _Par)
    assert c.ask("s", "u", (1, "tastes", 0), _Par, fmt, temperature=0.2).a == 3
    assert fake.calls[0]["temperature"] == 0.2
    assert fake.calls[0]["response_format"]["json_schema"]["name"] == "par"
    assert _lines(tmp_path / "log.jsonl")[0]["temperature"] == 0.2
