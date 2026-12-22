# /// script
# requires-python = ">=3.10"
# dependencies = ["silero-stress==1.5"]
# ///
"""Export the MIT-licensed `silero-stress` SimpleAccentor vocabularies.

The package bundles `vocab-<lang>.gz` files with one `word position` entry per
line, where `position` is the 0-based character index of the stressed vowel.
This script writes them as `vocab-<lang>.tsv` (`word<TAB>position`) into a model
directory. `Silero::load` discovers the optional files automatically; missing
files leave the voices unchanged.

Example:
  uv run scripts/export_simple_accentor.py models/silero-v5-cis-base-nostress
  uv run scripts/export_simple_accentor.py models/silero-v5-cis-ext \
      --langs aze_lat aze_cyr uzb_lat uzb_cyr kaz tat
"""

import argparse
import gzip
import sys
from importlib import resources
from pathlib import Path

LANGS = (
    "aze_cyr",
    "aze_lat",
    "uzb_cyr",
    "uzb_lat",
    "bak",
    "bel",
    "chv",
    "erz",
    "hye",
    "kat",
    "kaz",
    "kbd",
    "kir",
    "kjh",
    "mdf",
    "sah",
    "tat",
    "tgk",
    "udm",
    "xal",
)


def load_entries(lang: str) -> list[tuple[str, int]]:
    package = resources.files("silero_stress.data.vocabularies")
    path = package.joinpath(f"vocab-{lang}.gz")
    entries: dict[str, int] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                word, raw = line.rsplit(maxsplit=1)
                position = int(raw)
            except ValueError as error:
                raise SystemExit(f"{lang}:{line_no}: erwartet word position") from error
            if not word or word != word.lower():
                raise SystemExit(f"{lang}:{line_no}: Wort {word!r} ist ungültig")
            if position < 0 or position >= len(word):
                raise SystemExit(
                    f"{lang}:{line_no}: Position {position} außerhalb von {word!r}"
                )
            old = entries.get(word)
            if old is not None and old != position:
                raise SystemExit(f"{lang}:{line_no}: {word!r} hat {old} und {position}")
            entries[word] = position
    return sorted(entries.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Modellverzeichnis")
    parser.add_argument(
        "--langs",
        nargs="+",
        choices=LANGS,
        default=list(LANGS),
        help="Sprachen (Standard: alle)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for lang in args.langs:
        entries = load_entries(lang)
        path = args.output / f"vocab-{lang}.tsv"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for word, position in entries:
                handle.write(f"{word}\t{position}\n")
        print(f"{lang}: {len(entries)} Einträge -> {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
