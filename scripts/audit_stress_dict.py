# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Audit a stress dictionary against a second source and/or corpus text.

Input dictionary format: sorted `word<TAB>position`, position 1-based (the
crate's `stress_dict.tsv` contract). The comparison input may be another such
TSV or an acute-accented word list (for example lang-uk's `stress.txt`, with
U+0301 after the stressed vowel and optional multiple readings).

The script is read-only: it reports duplicate/conflicting entries, missing
words, position conflicts, comparison variants and high-frequency words missing
from the dictionary. It can be used offline to decide whether a dictionary
needs targeted corrections, a larger source or a curated homograph layer.

Example:
  python3 scripts/audit_stress_dict.py models/mykyta-v2/stress_dict.tsv \
      --corpus tests/data/stress_eval_uk.json \
      --compare /tmp/uk-stress.txt --compare-format acute \
      --output /tmp/uk-stress-audit.json
"""

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
WORD_RE = re.compile(r"[^\W\d_]+(?:['’ʼ-][^\W\d_]+)*", re.UNICODE)


def norm(word: str) -> str:
    return word.strip().lower().translate(APOSTROPHES)


@contextmanager
def open_text(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            yield handle
    else:
        with path.open(encoding="utf-8") as handle:
            yield handle


def read_tsv(path: Path) -> tuple[dict[str, set[int]], int]:
    entries: dict[str, set[int]] = {}
    conflicting_lines = 0
    with open_text(path) as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.rstrip("\n\r")
            if not line or line.startswith("#"):
                continue
            try:
                word, raw = line.split("\t")
                position = int(raw.strip()) - 1
            except ValueError as error:
                raise SystemExit(f"{path}:{line_no}: erwartet word<TAB>position") from error
            word = norm(word)
            if not word or position < 0:
                raise SystemExit(f"{path}:{line_no}: ungültiger Eintrag")
            positions = entries.setdefault(word, set())
            if positions and position not in positions:
                conflicting_lines += 1
            positions.add(position)
    return entries, conflicting_lines


def read_acute(path: Path) -> tuple[dict[str, set[int]], int]:
    entries: dict[str, set[int]] = {}
    unmarked = 0
    with open_text(path) as handle:
        for line in handle:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            base: list[str] = []
            positions: set[int] = set()
            for ch in raw:
                if ch == "\u0301":
                    if base:
                        positions.add(len(base) - 1)
                else:
                    base.append(ch)
            word = norm("".join(base))
            if not word:
                continue
            if not positions:
                unmarked += 1
                continue
            entries.setdefault(word, set()).update(positions)
    return entries, unmarked


def detect_format(path: Path) -> str:
    with open_text(path) as handle:
        for line in handle:
            line = line.rstrip("\n\r")
            if not line or line.startswith("#"):
                continue
            if "\t" in line:
                fields = line.split("\t")
                if len(fields) >= 2 and fields[1].strip().lstrip("+").isdigit():
                    return "tsv"
            return "acute"
    return "tsv"


def read_source(path: Path, fmt: str) -> tuple[dict[str, set[int]], int]:
    if fmt == "auto":
        fmt = detect_format(path)
    if fmt == "tsv":
        return read_tsv(path)
    if fmt == "acute":
        return read_acute(path)
    raise SystemExit(f"unbekanntes Vergleichsformat {fmt!r}")


def read_corpus(paths: list[Path]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in paths:
        if path.suffix == ".json":
            cases = json.loads(path.read_text(encoding="utf-8"))
            texts = [case.get("text", "") for case in cases if isinstance(case, dict)]
        else:
            texts = [path.read_text(encoding="utf-8")]
        for text in texts:
            for match in WORD_RE.findall(text):
                word = norm(match).strip("-")
                if word:
                    counts[word] += 1
    return counts


def read_frequency(paths: list[Path]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in paths:
        with open_text(path) as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split("\t")
                word = norm(fields[0])
                if not word:
                    continue
                try:
                    count = int(fields[1]) if len(fields) > 1 else 1
                except ValueError:
                    count = 1
                counts[word] += max(count, 0)
    return counts


def sample_words(words: list[str], counts: Counter[str] | None, top: int) -> list[str]:
    if counts:
        ordered = sorted(words, key=lambda word: (-counts.get(word, 0), word))
    else:
        ordered = sorted(words)
    return ordered[:top]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dictionary", type=Path, help="stress_dict.tsv")
    parser.add_argument("--compare", type=Path, default=None, help="zweite Stressquelle")
    parser.add_argument(
        "--compare-format",
        choices=["auto", "tsv", "acute"],
        default="auto",
        help="Format von --compare (Standard: auto)",
    )
    parser.add_argument(
        "--corpus",
        action="append",
        type=Path,
        default=[],
        help="Textdatei oder Fälle-JSON für Häufigkeit; darf mehrfach angegeben werden",
    )
    parser.add_argument(
        "--frequency",
        action="append",
        type=Path,
        default=[],
        help="Häufigkeitsliste word[<TAB>count]; darf mehrfach angegeben werden",
    )
    parser.add_argument("--top", type=int, default=40, help="Anzahl der Beispielwörter (Standard: 40)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    ours, our_conflicts = read_tsv(args.dictionary)
    result: dict = {
        "dictionary": {
            "path": str(args.dictionary),
            "entries": len(ours),
            "duplicate_conflicting_lines": our_conflicts,
            "words_with_variants": sum(1 for positions in ours.values() if len(positions) > 1),
        }
    }

    compare: dict[str, set[int]] | None = None
    if args.compare is not None:
        compare, compare_unmarked = read_source(args.compare, args.compare_format)
        common = ours.keys() & compare.keys()
        conflicts = [word for word in common if not (ours[word] & compare[word])]
        variants = [word for word in common if len(compare[word]) > 1]
        missing = compare.keys() - ours.keys()
        extra = ours.keys() - compare.keys()
        result["compare"] = {
            "path": str(args.compare),
            "entries": len(compare),
            "unmarked_or_unstressable_lines": compare_unmarked,
            "common": len(common),
            "conflicts": len(conflicts),
            "conflict_samples": [
                {
                    "word": word,
                    "dictionary": sorted(position + 1 for position in ours[word]),
                    "compare": sorted(position + 1 for position in compare[word]),
                }
                for word in sorted(conflicts)[: args.top]
            ],
            "compare_variants": len(variants),
            "variant_samples": [
                {
                    "word": word,
                    "dictionary": sorted(position + 1 for position in ours[word]),
                    "compare": sorted(position + 1 for position in compare[word]),
                }
                for word in sorted(variants)[: args.top]
            ],
            "missing_from_dictionary": len(missing),
            "extra_in_dictionary": len(extra),
        }

    counts = read_corpus(args.corpus) + read_frequency(args.frequency)
    if counts:
        total_tokens = sum(counts.values())
        covered_tokens = sum(count for word, count in counts.items() if word in ours)
        missing_words = [word for word in counts if word not in ours]
        missing_sorted = sorted(missing_words, key=lambda word: (-counts[word], word))
        result["corpus"] = {
            "tokens": total_tokens,
            "types": len(counts),
            "covered_tokens": covered_tokens,
            "token_coverage": covered_tokens / total_tokens if total_tokens else None,
            "covered_types": len(counts) - len(missing_words),
            "type_coverage": (len(counts) - len(missing_words)) / len(counts) if counts else None,
            "missing_top": [
                {
                    "word": word,
                    "count": counts[word],
                    "in_compare": (word in compare) if compare is not None else None,
                }
                for word in missing_sorted[: args.top]
            ],
        }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
