import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

M = TypeVar("M", bound=BaseModel)


class Vote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rating: Literal[1, 2, 3, 4, 5]
    reason: str


def response_format(name: str, model: type[BaseModel]) -> dict:
    return {"type": "json_schema",
            "json_schema": {"name": name, "strict": True,
                            "schema": model.model_json_schema()}}


RESPONSE_FORMAT = response_format("voto", Vote)


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def seed_for(*key) -> int:
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


class LLMClient:
    def __init__(self, cfg: dict, log_path: str | Path, client=None):
        self.cfg = cfg
        self.client = client or OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"],
                                       timeout=cfg["timeout"], max_retries=0)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def vote(self, system: str, user: str, key: tuple) -> Vote | None:
        """None si se agotan los intentos."""
        return self.ask(system, user, key, Vote, RESPONSE_FORMAT)

    def ask(self, system: str, user: str, key: tuple, model: type[M], fmt: dict,
            temperature: float | None = None) -> M | None:
        """None si se agotan los intentos. `temperature=None` usa la de la config."""
        temperature = self.cfg["temperature"] if temperature is None else temperature
        for attempt in range(self.cfg["max_attempts"]):
            seed = seed_for(*key, attempt)
            t0 = time.perf_counter()
            r = self.client.chat.completions.create(
                model=self.cfg["model"],
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=temperature, seed=seed,
                max_tokens=self.cfg["max_tokens"], response_format=fmt)
            latency = time.perf_counter() - t0
            choice = r.choices[0]
            out, error = None, None
            if choice.finish_reason != "stop":
                error = f"finish_reason={choice.finish_reason}"
            else:
                try:
                    out = model.model_validate_json(choice.message.content)
                except ValidationError:
                    error = "invalid_output"
            self._log({"key": list(key), "attempt": attempt, "seed": seed,
                       "model": self.cfg["model"], "temperature": temperature,
                       "system": system, "user": user, "content": choice.message.content,
                       "finish_reason": choice.finish_reason,
                       "prompt_tokens": r.usage.prompt_tokens,
                       "completion_tokens": r.usage.completion_tokens,
                       "latency_s": round(latency, 3), "valid": out is not None,
                       "error": error})
            if out is not None:
                return out
        return None

    def _log(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock, self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)
