import json
import re
import sys
from collections import Counter

CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")


def report(path: str, n_examples: int = 3) -> None:
    attempts, invalid = 0, Counter()
    keys, valid = set(), {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            k = tuple(r["key"])
            keys.add(k)
            attempts += 1
            if r["valid"]:
                valid[k] = r
            else:
                invalid[r["finish_reason"]] += 1
    total, cjk, examples = Counter(), Counter(), []
    for k, r in valid.items():
        reason = json.loads(r["content"]).get("reason")
        if reason is None:  # fichas de B: solo géneros del enum, sin texto libre
            continue
        total[k[2]] += 1
        if CJK.search(reason):
            cjk[k[2]] += 1
            if len(examples) < n_examples:
                examples.append((list(k), reason[:150]))
    retries = attempts - len(keys)
    n_cjk, n_reasons = sum(cjk.values()), sum(total.values())
    print(f"\n== {path}")
    print(f"intentos {attempts} | claves {len(keys)} | reintentos {retries} ({retries / len(keys):.2%})")
    print(f"inválidos {sum(invalid.values())} {dict(invalid)} | claves sin válido {len(keys) - len(valid)}")
    if not n_reasons:
        print("sin razones en el log (fichas de B)")
        return
    print(f"razones válidas con CJK: {n_cjk}/{n_reasons} ({n_cjk / n_reasons:.2%})")
    print("  por condición: " + ", ".join(f"{c} {cjk[c]}/{total[c]}" for c in sorted(total)))
    for k, reason in examples:
        print(f"  ej. {k}: {reason}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
