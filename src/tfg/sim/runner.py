import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import pandas as pd

from tfg.llm.client import LLMClient
from tfg.profile.prompts import build_system, item_prompt
from tfg.profile.tastes import FORMAT, TEMPERATURE, Tastes, tastes_messages


def read_log(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def done_keys(records: list[dict], max_attempts: int) -> set[tuple]:
    """Resueltas: voto válido o intentos agotados."""
    return {tuple(r["key"]) for r in records if r["valid"] or r["attempt"] == max_attempts - 1}


def load_votes(path: str | Path) -> pd.DataFrame:
    rows = []
    for r in read_log(path):
        if r["valid"]:
            user, movie, cond, rep = r["key"]
            rows.append({"user": user, "movie": movie, "cond": cond, "rep": rep,
                         "pred": json.loads(r["content"])["rating"], "latency_s": r["latency_s"]})
    return pd.DataFrame(rows, columns=["user", "movie", "cond", "rep", "pred", "latency_s"])


def load_tastes(path: str | Path) -> dict[tuple[int, int], Tastes]:
    return {(r["key"][0], r["key"][2]): Tastes.model_validate_json(r["content"])
            for r in read_log(path) if r["valid"]}


def _tasks(split, users, conditions, reps, done, tastes):
    """Llamadas pendientes; B sin ficha se salta."""
    users_by_id = users.set_index("user")
    for uid, rows in split.groupby("user"):
        user = users_by_id.loc[uid]
        prof = rows[rows.split == "profile"]
        test = rows[rows.split != "profile"]
        for cond in conditions:
            for rep in range(reps):
                if cond == "B":
                    t = tastes.get((int(uid), rep))
                    if t is None:
                        continue
                    system = build_system("B", user, tastes=t)
                else:
                    system = build_system(cond, user, prof)
                for item in test.itertuples():
                    key = (int(uid), int(item.movie), cond, rep)
                    if key not in done:
                        yield system, item_prompt(item.title, item.genres), key


def _execute(fn, tasks: list, every: int, workers: int, label: str) -> tuple[int, int]:
    ok = failed = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, *t) for t in tasks]
        try:
            for n, f in enumerate(as_completed(futures), 1):
                if f.result() is not None:
                    ok += 1
                else:
                    failed += 1
                if n % every == 0:
                    rate = n / (time.perf_counter() - t0) * 60
                    print(f"{label}: {n}/{len(tasks)} | fallos: {failed} | {rate:.0f}/min", flush=True)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return ok, failed


def _run_tastes(client, split, users, reps, every, workers) -> dict[tuple[int, int], Tastes]:
    tc = LLMClient(client.cfg, client.log_path.with_name("tastes.jsonl"), client=client.client)
    done = done_keys(read_log(tc.log_path), tc.cfg["max_attempts"])
    users_by_id = users.set_index("user")
    tasks = [(*tastes_messages(uid, users_by_id.loc[uid], rep), (uid, "tastes", rep))
             for uid in map(int, split.user.unique()) for rep in range(reps)
             if (uid, "tastes", rep) not in done]
    ask = partial(tc.ask, model=Tastes, fmt=FORMAT, temperature=TEMPERATURE)
    _execute(ask, tasks, every, workers, "fichas")
    return load_tastes(tc.log_path)


def run(client, split: pd.DataFrame, users: pd.DataFrame, conditions: list[str],
        reps: int = 1, every: int = 50, workers: int = 1) -> dict:
    stats, tastes = {}, {}
    if "B" in conditions:
        tastes = _run_tastes(client, split, users, reps, every, workers)
        stats["tastes_missing"] = sum((int(u), r) not in tastes
                                      for u in split.user.unique() for r in range(reps))
    done = done_keys(read_log(client.log_path), client.cfg["max_attempts"])
    tasks = list(_tasks(split, users, conditions, reps, done, tastes))
    ok, failed = _execute(client.vote, tasks, every, workers, "votos")
    return {"ok": ok, "failed": failed, **stats}
