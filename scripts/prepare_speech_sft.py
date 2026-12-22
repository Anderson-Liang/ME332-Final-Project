#!/usr/bin/env python3
"""Prepare family-disjoint chat SFT splits from the speech review TSV."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "data/speech_semantics/speech_commands_10000_review.tsv"
DEFAULT_OUTPUT = PROJECT / "data/speech_semantics/qwen3_5_4b_sft"
DEFAULT_BENCHMARKS = (
    PROJECT / "benchmarks/me332-semantic-heldout-dec9.json",
    PROJECT / "benchmarks/me332-semantic-model-eval/cases.json",
    PROJECT / "benchmarks/me332-nlu-comparison/comparison.json",
)
INTENTS = {"放下": "place", "保持夹持": "hold", "拒绝": "reject"}
COLORS = {"红色": "red", "绿色": "green", "蓝色": "blue"}
REVIEW_EXCLUSIONS = {
    "拒绝", "驳回", "不通过", "审核不通过", "已拒绝", "已驳回", "不采用", "排除", "作废",
    "reject", "rejected", "excluded",
}
REQUIRED_COLUMNS = {"编号", "控制文本", "预期意图", "目标颜色", "样本组", "审核状态"}
RATIOS = {"train": 0.90, "validation": 0.05, "test": 0.05}


@dataclass(frozen=True)
class Example:
    identifier: str
    family: str
    text: str
    intent: str
    color: str | None

    @property
    def stratum(self):
        return f"{self.intent}/{self.color}" if self.color else self.intent


def transcript_key(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text))


def artifact_path(path):
    path = path.resolve()
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else path.name


def benchmark_texts(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"text", "transcript", "utterance"} and isinstance(value, str):
                yield value
            else:
                yield from benchmark_texts(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from benchmark_texts(value)


def load_benchmarks(paths):
    keys = set()
    manifest = []
    for path in paths:
        source = path.read_bytes()
        texts = set(benchmark_texts(json.loads(source.decode("utf-8-sig"))))
        if not texts:
            raise ValueError(f"No benchmark transcripts in {path}")
        keys.update(map(transcript_key, texts))
        manifest.append({"path": artifact_path(path), "sha256": sha256(source).hexdigest(), "rows": len(texts)})
    return keys, manifest


def load_review(source, benchmark_keys):
    reader = csv.DictReader(StringIO(source.decode("utf-8-sig"), newline=""), delimiter="\t")
    missing = REQUIRED_COLUMNS.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"Missing review TSV columns: {', '.join(sorted(missing))}")

    examples = []
    exclusions = {"review_rejected": [], "benchmark_collision": []}
    identifiers, transcripts = set(), set()
    for row in reader:
        identifier = (row["编号"] or "").strip()
        if not identifier or identifier in identifiers:
            raise ValueError(f"Missing or repeated sample ID at TSV line {reader.line_num}")
        identifiers.add(identifier)
        if (row["审核状态"] or "").strip().casefold() in REVIEW_EXCLUSIONS:
            exclusions["review_rejected"].append(identifier)
            continue
        text = row["控制文本"]
        family = (row["样本组"] or "").strip()
        if not isinstance(text, str) or not text.strip() or not family:
            raise ValueError(f"Missing transcript or family in {identifier}")
        key = transcript_key(text)
        if key in benchmark_keys:
            exclusions["benchmark_collision"].append(identifier)
            continue
        if key in transcripts:
            raise ValueError(f"Duplicate normalized transcript in {identifier}")
        transcripts.add(key)

        intent = INTENTS.get((row["预期意图"] or "").strip())
        source_color = (row["目标颜色"] or "").strip()
        color = COLORS.get(source_color)
        if intent == "reject":
            if source_color not in {"", "—", "-", "无"}:
                raise ValueError(f"Reject sample {identifier} assigns a target color")
        elif intent is None or color is None:
            raise ValueError(f"Invalid intent or target color in {identifier}")
        examples.append(Example(identifier, family, text, intent, color))

    return examples, exclusions, len(identifiers)


def take_holdout(remaining, strata, target, minimum_remaining):
    """Select complete families that best approach the target label counts."""
    def loss(counts):
        return sum((counts[key] - want) ** 2 / want for key, want in target.items())

    chosen = set()
    current = Counter()
    while len(remaining) > minimum_remaining:
        family = min(remaining, key=lambda candidate: loss(current + strata[candidate]))
        candidate = current + strata[family]
        if chosen and loss(candidate) >= loss(current):
            break
        chosen.add(family)
        current = candidate
        remaining.remove(family)
    return chosen


def split_examples(examples, seed):
    groups = defaultdict(list)
    for example in sorted(examples, key=lambda item: item.identifier):
        groups[example.family].append(example)
    if len(groups) < 3:
        raise ValueError("The eligible dataset must contain at least three sample families")

    strata = {family: Counter(item.stratum for item in group) for family, group in groups.items()}
    total_strata = Counter(example.stratum for example in examples)
    rng = Random(seed)
    remaining = sorted(groups)
    rng.shuffle(remaining)
    validation = take_holdout(
        remaining, strata, {key: count * RATIOS["validation"] for key, count in total_strata.items()}, 2,
    )
    test = take_holdout(
        remaining, strata, {key: count * RATIOS["test"] for key, count in total_strata.items()}, 1,
    )
    splits = {}
    for split, families in (("train", remaining), ("validation", validation), ("test", test)):
        items = [item for family in sorted(families) for item in groups[family]]
        rng.shuffle(items)
        splits[split] = items
    return splits


def validate_splits(splits, examples, benchmark_keys):
    families, identifiers, transcripts = set(), set(), set()
    for split, items in splits.items():
        split_families = {item.family for item in items}
        split_ids = {item.identifier for item in items}
        split_texts = {transcript_key(item.text) for item in items}
        if not items or families & split_families or identifiers & split_ids or transcripts & split_texts:
            raise ValueError(f"Empty partition or split leakage in {split}")
        if len(split_ids) != len(items) or len(split_texts) != len(items) or split_texts & benchmark_keys:
            raise ValueError(f"Duplicate sample or benchmark leakage in {split}")
        families.update(split_families)
        identifiers.update(split_ids)
        transcripts.update(split_texts)
    if identifiers != {item.identifier for item in examples}:
        raise ValueError("Prepared splits do not cover exactly the eligible source rows")


def write_dataset(output, splits, system_prompt, manifest):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        stage = Path(directory)
        for split, items in splits.items():
            path = stage / f"{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as writer:
                for item in items:
                    response = json.dumps({"intent": item.intent, "color": item.color}, separators=(",", ":"))
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": item.text},
                        {"role": "assistant", "content": response},
                    ]
                    writer.write(json.dumps({"messages": messages}, ensure_ascii=False, separators=(",", ":")) + "\n")
            families = sorted({item.family for item in items})
            manifest["splits"][split] = {
                "file": path.name,
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "rows": len(items),
                "family_count": len(families),
                "families": families,
                "intent_counts": dict(sorted(Counter(item.intent for item in items).items())),
                "intent_color_counts": dict(sorted(Counter(item.stratum for item in items).items())),
            }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        # Publish the manifest last so its hashes identify a complete set.
        if not output.exists():
            stage.rename(output)
        else:
            for name in [*(f"{split}.jsonl" for split in splits), "manifest.json"]:
                (stage / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="review TSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="directory for prepared splits")
    parser.add_argument("--benchmark", type=Path, action="append", default=[], help="additional benchmark JSON")
    parser.add_argument("--seed", type=int, default=42, help="reproducible split seed")
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT / "src/me332_interaction"))
    from me332_interaction.semantic import _SYSTEM

    try:
        benchmark_paths = sorted({path.resolve() for path in args.benchmark + [
            path for path in DEFAULT_BENCHMARKS if path.is_file()
        ]})
        filenames = [*(f"{split}.jsonl" for split in RATIOS), "manifest.json"]
        if {args.input.resolve(), *benchmark_paths} & {(args.output / name).resolve() for name in filenames}:
            raise ValueError("The output must not replace a review or benchmark source")
        source = args.input.read_bytes()
        benchmark_keys, benchmark_manifest = load_benchmarks(benchmark_paths)
        examples, exclusions, source_count = load_review(source, benchmark_keys)
        splits = split_examples(examples, args.seed)
        validate_splits(splits, examples, benchmark_keys)
        manifest = {
            "format": "chat_sft_v1",
            "source": {"path": artifact_path(args.input), "sha256": sha256(source).hexdigest(), "rows": source_count},
            "system_prompt": {
                "path": "src/me332_interaction/me332_interaction/semantic.py",
                "sha256": sha256(_SYSTEM.encode("utf-8")).hexdigest(),
            },
            "benchmarks": benchmark_manifest,
            "exclusions": exclusions,
            "eligible_rows": len(examples),
            "seed": args.seed,
            "target_ratios": RATIOS,
            "group_by": "样本组",
            "stratify_by": ["intent", "color"],
            "transcript_comparison": "NFKC and removal of punctuation and whitespace",
            "checks": {"cross_split_family_overlap": 0, "benchmark_overlap": 0},
            "splits": {},
        }
        write_dataset(args.output, splits, _SYSTEM, manifest)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    for split, items in splits.items():
        print(f"{split}: {len(items)} examples in {manifest['splits'][split]['family_count']} families")
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
