# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Evaluate accented Ukrainian output on a held-out target suite.

Input cases are JSON objects with `text`, `target`, `gold`, and `category`
(plus optional `accept` alternatives). Accented lines come from
`examples/accent_suite.rs`, one line per case.

This script reports target accuracy per run and category, clitic marking, and
optional dictionary coverage of targets and sentence words. It is intended for
held-out evaluation sets (`tests/data/stress_eval_uk.json`), not for tuning the
training hard-case suite (`stress_hard60_uk.json`).

Example:
  cargo run --release --example accent_suite -- \
      models/silero-v5-cis-base-nostress tests/data/stress_eval_uk.json ukr_igor \
      > /tmp/eval-ngram.txt
  cargo run --release --example accent_suite -- \
      models/mykyta-v2 tests/data/stress_eval_uk.json mykyta \
      > /tmp/eval-dict.txt
  python3 scripts/eval_stress_uk.py tests/data/stress_eval_uk.json \
      --dictionary models/mykyta-v2/stress_dict.tsv \
      --run ngram=/tmp/eval-ngram.txt --run dict=/tmp/eval-dict.txt
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
EDGE = re.compile(r"^[^\w'+-]+|[^\w'+-]+$", re.UNICODE)


def form(token: str) -> str:
    return EDGE.sub("", token.translate(APOSTROPHES)).lower()


def bare(token: str) -> str:
    return form(token).replace("+", "")


def load_dictionary(path: Path) -> set[str]:
    entries: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.rstrip("\n\r")
            if not line or line.startswith("#"):
                continue
            try:
                word, _position = line.split("\t")
            except ValueError as error:
                raise SystemExit(f"{path}:{line_no}: erwartet word<TAB>position") from error
            entries.add(form(word))
    return entries


def dictionary_coverage(cases: list[dict], dictionary: set[str]) -> dict:
    missing_targets = []
    target_present = 0
    for case in cases:
        target = form(case["target"])
        if target in dictionary:
            target_present += 1
        else:
            missing_targets.append(case["id"])

    token_total = 0
    token_hits = 0
    types: Counter[str] = Counter()
    for case in cases:
        for raw in case["text"].split():
            word = form(raw)
            if not word or not any(ch.isalpha() for ch in word):
                continue
            token_total += 1
            types[word] += 1
            if word in dictionary:
                token_hits += 1
    type_hits = sum(1 for word in types if word in dictionary)
    return {
        "entries": len(dictionary),
        "targets": {
            "covered": target_present,
            "total": len(cases),
            "rate": target_present / len(cases) if cases else None,
            "missing_ids": missing_targets,
        },
        "sentence_words": {
            "tokens_covered": token_hits,
            "tokens_total": token_total,
            "token_rate": token_hits / token_total if token_total else None,
            "types_covered": type_hits,
            "types_total": len(types),
            "type_rate": type_hits / len(types) if types else None,
        },
    }


def score_run(cases: list[dict], lines: list[str]) -> dict:
    if len(cases) != len(lines):
        raise SystemExit(f"{len(cases)} Fälle, aber {len(lines)} Ausgabezeilen")

    passed = 0
    errors = []
    categories: dict[str, dict] = {}
    clitic_total = 0
    clitic_marked = 0
    for case, line in zip(cases, lines):
        category = case["category"]
        bucket = categories.setdefault(category, {"passed": 0, "total": 0})
        bucket["total"] += 1

        target = form(case["target"])
        expected = [form(value) for value in [case["gold"], *case.get("accept", [])]]
        tokens = [form(token) for token in line.split()]
        candidates = [token for token in tokens if bare(token) == target]

        if category == "clitic":
            clitic_total += 1
            if any("+" in token for token in candidates):
                clitic_marked += 1

        if not candidates:
            errors.append({
                "id": case["id"],
                "category": category,
                "target": target,
                "reason": "target missing",
                "line": line,
            })
            continue
        if any(token in expected for token in candidates):
            passed += 1
            bucket["passed"] += 1
        else:
            errors.append({
                "id": case["id"],
                "category": category,
                "target": target,
                "expected": expected,
                "got": candidates,
                "line": line,
            })

    by_category = {
        name: {
            **bucket,
            "accuracy": bucket["passed"] / bucket["total"] if bucket["total"] else None,
        }
        for name, bucket in sorted(categories.items())
    }
    return {
        "cases": len(cases),
        "passed": passed,
        "accuracy": passed / len(cases) if cases else None,
        "by_category": by_category,
        "clitics": {"marked": clitic_marked, "total": clitic_total},
        "errors": errors,
    }


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("erwartet NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("erwartet NAME=PATH")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run,
        default=[],
        metavar="NAME=PATH",
        help="accented output from accent_suite; darf mehrfach angegeben werden",
    )
    parser.add_argument("--dictionary", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    result: dict = {"cases_file": str(args.cases), "cases": len(cases)}
    if args.dictionary is not None:
        result["dictionary"] = dictionary_coverage(cases, load_dictionary(args.dictionary))
    runs = {}
    for name, path in args.run:
        if name in runs:
            raise SystemExit(f"doppelter Run-Name {name!r}")
        lines = path.read_text(encoding="utf-8").splitlines()
        runs[name] = score_run(cases, lines)
    if runs:
        result["runs"] = runs

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
