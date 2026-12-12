import pandas as pd
from test_client import CFG, OK, Fake, _resp

from tfg.llm.client import LLMClient
from tfg.profile.tastes import Tastes
from tfg.sim.runner import _tasks, load_tastes, load_votes, run


class AlwaysOK(Fake):
    def _create(self, **kw):
        self.calls.append(kw)
        return _resp(OK)


def test_reanuda_sin_repetir_llamadas(tmp_path):
    users = pd.DataFrame({"user": [1], "gender": ["M"], "age": [25], "occ": [12], "zip": ["x"]})
    split = pd.DataFrame({
        "user": [1, 1, 1], "movie": [1, 2, 3], "rating": [4, 2, 5],
        "split": ["profile", "test_random", "test_negpos"],
        "title": ["a (1990)", "b (1991)", "c (1992)"], "genres": ["Drama", "Comedy", "Action"]})
    fake = AlwaysOK()
    client = LLMClient(CFG, tmp_path / "log.jsonl", client=fake)
    run(client, split, users, ["N", "A", "C"])
    assert len(fake.calls) == 6  # 2 ítems de test x 3 condiciones
    run(client, split, users, ["N", "A", "C"])
    assert len(fake.calls) == 6  # la segunda ejecución no repite nada
    votes = load_votes(tmp_path / "log.jsonl")
    assert len(votes) == 6 and set(votes.cond) == {"N", "A", "C"}


def test_concurrente_sin_duplicados_ni_lineas_corruptas(tmp_path):
    import json
    users = pd.DataFrame({"user": [1], "gender": ["M"], "age": [25], "occ": [12], "zip": ["x"]})
    n = 30
    split = pd.DataFrame({
        "user": [1] * (n + 1), "movie": range(n + 1), "rating": [4] * (n + 1),
        "split": ["profile"] + ["test_random"] * n,
        "title": [f"t{i} (1990)" for i in range(n + 1)], "genres": ["Drama"] * (n + 1)})
    client = LLMClient(CFG, tmp_path / "log.jsonl", client=AlwaysOK())
    assert run(client, split, users, ["N", "A"], workers=8) == {"ok": 2 * n, "failed": 0}
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    assert len(lines) == 2 * n and all(json.loads(x)["valid"] for x in lines)
    assert len({tuple(json.loads(x)["key"]) for x in lines}) == 2 * n


FICHA = '{"likes": ["Drama", "Comedy", "Romance"], "dislikes": ["Horror", "War"]}'
USERS = pd.DataFrame({"user": [1], "gender": ["M"], "age": [25], "occ": [12], "zip": ["x"]})
SPLIT = pd.DataFrame({
    "user": [1, 1, 1], "movie": [1, 2, 3], "rating": [4, 2, 5],
    "split": ["profile", "test_random", "test_negpos"],
    "title": ["a (1990)", "b (1991)", "c (1992)"], "genres": ["Drama", "Comedy", "Action"]})


class Router(Fake):
    def __init__(self, ficha=FICHA):
        super().__init__()
        self.ficha = ficha

    def _create(self, **kw):
        self.calls.append(kw)
        return _resp(self.ficha if kw["response_format"]["json_schema"]["name"] == "ficha" else OK)


def _de_tipo(calls, name):
    return [c for c in calls if c["response_format"]["json_schema"]["name"] == name]


def test_tasks_b_usa_la_ficha_de_su_repeticion():
    t0 = Tastes(likes=["Drama", "Comedy", "Romance"], dislikes=["Horror", "War"])
    t1 = Tastes(likes=["Action", "Sci-Fi", "Thriller"], dislikes=["Musical", "Western"])
    tasks = list(_tasks(SPLIT, USERS, ["B"], 3, set(), {(1, 0): t0, (1, 1): t1}))
    assert len(tasks) == 4  # 2 ítems x 2 repeticiones con ficha; la 2 se salta
    by_rep = {key[3]: system for system, _, key in tasks}
    assert "Drama, Comedy, Romance" in by_rep[0] and "Action, Sci-Fi, Thriller" in by_rep[1]


def test_b_fichas_y_votos_reanudable(tmp_path):
    fake = Router()
    client = LLMClient(CFG, tmp_path / "log.jsonl", client=fake)
    assert run(client, SPLIT, USERS, ["A", "B"], reps=2) == {"ok": 8, "failed": 0, "tastes_missing": 0}
    fichas = _de_tipo(fake.calls, "ficha")
    assert len(fichas) == 2  # 1 usuario x 2 repeticiones
    assert fichas[0]["messages"][1]["content"] != fichas[1]["messages"][1]["content"]
    votos_b = [c for c in _de_tipo(fake.calls, "voto") if "Tus géneros" in c["messages"][0]["content"]]
    assert len(votos_b) == 4
    n = len(fake.calls)
    run(client, SPLIT, USERS, ["A", "B"], reps=2)
    assert len(fake.calls) == n
    assert set(load_tastes(tmp_path / "tastes.jsonl")) == {(1, 0), (1, 1)}
    assert set(load_votes(tmp_path / "log.jsonl").cond) == {"A", "B"}


def test_ficha_fallida_no_genera_votos_b(tmp_path):
    fake = Router(ficha="basura")
    client = LLMClient(CFG, tmp_path / "log.jsonl", client=fake)
    assert run(client, SPLIT, USERS, ["A", "B"]) == {"ok": 2, "failed": 0, "tastes_missing": 1}
    assert len(_de_tipo(fake.calls, "ficha")) == CFG["max_attempts"]
    assert set(load_votes(tmp_path / "log.jsonl").cond) == {"A"}
    n = len(fake.calls)
    run(client, SPLIT, USERS, ["A", "B"])
    assert len(fake.calls) == n
