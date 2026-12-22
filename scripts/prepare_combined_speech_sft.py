#!/usr/bin/env python3
"""Prepare family-disjoint chat SFT splits for the combined speech scene."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile, TemporaryDirectory

from prepare_speech_sft import (
    PROJECT,
    RATIOS,
    REVIEW_EXCLUSIONS,
    artifact_path,
    split_examples,
    transcript_key,
    validate_splits,
)


DATA = PROJECT / "data/speech_semantics"
DEFAULT_INPUT = DATA / "speech_commands_combined_30000_review.tsv"
DEFAULT_OUTPUT = DATA / "qwen3_5_4b_combined_sft"
PRIOR_REVIEWS = (
    DATA / "speech_commands_10000_review.tsv",
    DATA / "speech_commands_1000_review.tsv",
)
PRIOR_SFT = DATA / "qwen3_5_4b_sft"
REQUIRED_COLUMNS = {"编号", "控制文本", "预期JSON", "样本组", "审核状态"}
INTENTS = {"transport", "navigate", "clarify", "reject"}
COLORS = {"red", "green", "blue"}
SOURCES = {"start", "far", "maze"}
SYSTEM_PROMPT = (
    "解析Go2口令。每条从start朝+x重置。左台阶、中间平路、右迷宫仅一门。"
    "start/far/maze各有红绿蓝方块。只输出JSON(intent,target,actions,issue)。"
    "搬运transport的target含color和source，导航navigate的target=null。"
    "动作按序：pick、move(via,to)、place(at)。"
    "flat: start↔stairs_near/maze_entry，stairs: stairs_near↔stairs_far，"
    "bypass: start↔stairs_far，maze: maze_entry↔maze_red/maze_green/maze_blue且内部互通。"
    "保持夹持或未要求放下时省略place。缺信息clarify、不可执行reject，"
    "均target=null、actions=[]，issue写原因码；成功issue=null。"
)


@dataclass(frozen=True)
class Example:
    identifier: str
    family: str
    text: str
    label: dict

    @property
    def intent(self):
        return self.label["intent"]

    @property
    def stratum(self):
        if self.intent == "transport":
            target = self.label["target"]
            return f"transport/{target['source']}/{target['color']}"
        issue = self.label["issue"]
        return f"{self.intent}/{issue}" if issue else self.intent


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalized(text):
    return transcript_key(text).casefold()


def label_from_json(value, identifier):
    label = json.loads(value)
    if not isinstance(label, dict) or label.keys() != {"intent", "target", "actions", "issue"}:
        raise ValueError(f"Unexpected label fields in {identifier}")
    intent = label["intent"]
    target = label["target"]
    actions = label["actions"]
    issue = label["issue"]
    if not isinstance(intent, str) or intent not in INTENTS or not isinstance(actions, list):
        raise ValueError(f"Unexpected intent or action list in {identifier}")
    if intent == "transport":
        if (
            not isinstance(target, dict)
            or target.keys() != {"color", "source"}
            or target["color"] not in COLORS
            or target["source"] not in SOURCES
            or not actions
            or issue is not None
        ):
            raise ValueError(f"Unexpected transport label in {identifier}")
    elif intent == "navigate":
        if target is not None or not actions or issue is not None:
            raise ValueError(f"Unexpected navigation label in {identifier}")
    elif target is not None or actions or not isinstance(issue, str) or not issue:
        raise ValueError(f"Unexpected clarification or rejection label in {identifier}")
    return {key: label[key] for key in ("intent", "target", "actions", "issue")}


def load_review(source, prior_keys):
    reader = csv.DictReader(StringIO(source.decode("utf-8-sig"), newline=""), delimiter="\t")
    missing = REQUIRED_COLUMNS.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"Missing review columns: {', '.join(sorted(missing))}")
    examples, excluded = [], []
    identifiers, transcripts = set(), set()
    for row in reader:
        identifier = (row["编号"] or "").strip()
        if not identifier or identifier in identifiers:
            raise ValueError(f"Missing or repeated sample ID at TSV line {reader.line_num}")
        identifiers.add(identifier)
        if (row["审核状态"] or "").strip().casefold() in REVIEW_EXCLUSIONS:
            excluded.append(identifier)
            continue

        text = row["控制文本"]
        family = (row["样本组"] or "").strip()
        key = normalized(text or "")
        if not key or not family:
            raise ValueError(f"Missing transcript or family in {identifier}")
        if key in transcripts or key in prior_keys:
            raise ValueError(f"Duplicate or prior-dataset transcript in {identifier}")
        transcripts.add(key)
        examples.append(Example(identifier, family, text, label_from_json(row["预期JSON"], identifier)))
    return examples, excluded, len(identifiers)


def load_prior_transcripts():
    keys = set()
    sources = []
    for path in PRIOR_REVIEWS:
        data = path.read_bytes()
        reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""), delimiter="\t")
        texts = [row["控制文本"] for row in reader]
        keys.update(map(normalized, texts))
        sources.append({"path": artifact_path(path), "sha256": sha256(data).hexdigest(), "rows": len(texts)})
    return keys, sources


def select_benchmark(items, seed):
    """Sample train intents proportionally and include long navigation and transport routes."""
    groups = defaultdict(list)
    for item in items:
        groups[item.intent].append(item)
    if set(groups) != INTENTS or len(items) < 160:
        raise ValueError("A 160-example benchmark requires enough training rows across all four intents")

    goal = 160
    quotas = {intent: goal * len(group) // len(items) for intent, group in groups.items()}
    by_remainder = sorted(groups, key=lambda intent: (-(goal * len(groups[intent]) % len(items)), intent))
    for intent in by_remainder[:goal - sum(quotas.values())]:
        quotas[intent] += 1

    rng = Random(seed + 1)
    selected = []
    for intent, group in sorted(groups.items()):
        group = list(group)
        rng.shuffle(group)
        min_actions = {"navigate": 5, "transport": 8}.get(intent)
        long_rows = [row for row in group if len(row.label["actions"]) >= min_actions] if min_actions else []
        reserved = long_rows[:min(8, quotas[intent])]
        reserved_ids = {item.identifier for item in reserved}
        rest = [item for item in group if item.identifier not in reserved_ids]
        selected.extend(reserved + rest[:quotas[intent] - len(reserved)])
    rng.shuffle(selected)
    return selected


def write_chat(path, items, system_prompt=SYSTEM_PROMPT):
    with path.open("w", encoding="utf-8", newline="\n") as writer:
        for item in items:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": item.text},
                {"role": "assistant", "content": compact(item.label)},
            ]
            writer.write(compact({"messages": messages}) + "\n")


def write_benchmark(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".benchmark-", dir=path.parent, delete=False) as handle:
        stage = Path(handle.name)
    try:
        write_chat(stage, items)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def write_dataset(output, splits, manifest, system_prompt=SYSTEM_PROMPT):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        stage = Path(directory)
        prompt_path = stage / "system_prompt.txt"
        prompt_path.write_text(system_prompt + "\n", encoding="utf-8")
        manifest["system_prompt"] = {
            "file": prompt_path.name,
            "sha256": sha256(prompt_path.read_bytes()).hexdigest(),
            "message_sha256": sha256(system_prompt.encode("utf-8")).hexdigest(),
        }
        for split, items in splits.items():
            path = stage / f"{split}.jsonl"
            write_chat(path, items, system_prompt)
            families = sorted({item.family for item in items})
            manifest["splits"][split] = {
                "file": path.name,
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "rows": len(items),
                "family_count": len(families),
                "families": families,
                "intent_counts": dict(sorted(Counter(item.intent for item in items).items())),
                "stratum_counts": dict(sorted(Counter(item.stratum for item in items).items())),
            }

        manifest_path = stage / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if not output.exists():
            stage.rename(output)
        else:
            # Publish the manifest last so its hashes identify the complete set.
            for name in [*(f"{split}.jsonl" for split in splits), prompt_path.name, manifest_path.name]:
                (stage / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark-output", type=Path, help="optional 160-row sample drawn from train")
    args = parser.parse_args()

    try:
        output = args.output.resolve()
        if output == PRIOR_SFT.resolve():
            raise ValueError("Use an output directory distinct from the previous SFT dataset")
        output_names = [*(f"{split}.jsonl" for split in RATIOS), "system_prompt.txt", "manifest.json"]
        output_paths = {(output / name).resolve() for name in output_names}
        input_paths = {args.input.resolve(), *(path.resolve() for path in PRIOR_REVIEWS)}
        if output_paths & input_paths:
            raise ValueError("Output would overwrite an input review file")
        if args.benchmark_output:
            benchmark_path = args.benchmark_output.resolve()
            if benchmark_path in output_paths | input_paths or benchmark_path.is_relative_to(PRIOR_SFT.resolve()):
                raise ValueError("Benchmark output would overwrite an input or prepared dataset file")

        source = args.input.read_bytes()
        prior_keys, prior_sources = load_prior_transcripts()
        examples, excluded, source_count = load_review(source, prior_keys)
        splits = split_examples(examples, args.seed)
        validate_splits(splits, examples, set())
        if args.benchmark_output:
            benchmark = select_benchmark(splits["train"], args.seed)
            write_benchmark(args.benchmark_output, benchmark)
            print(f"Benchmark: {len(benchmark)} train examples in {args.benchmark_output}", flush=True)

        manifest = {
            "format": "chat_sft_v1",
            "source": {"path": artifact_path(args.input), "sha256": sha256(source).hexdigest(), "rows": source_count},
            "previous_reviews": prior_sources,
            "exclusions": {"review_rejected": excluded},
            "eligible_rows": len(examples),
            "seed": args.seed,
            "target_ratios": RATIOS,
            "group_by": "样本组",
            "stratify_by": ["intent", "target.source", "target.color", "issue"],
            "transcript_comparison": "NFKC, case-folding, and removal of punctuation and whitespace",
            "checks": {"cross_split_family_overlap": 0, "prior_review_transcript_overlap": 0},
            "splits": {},
        }
        write_dataset(output, splits, manifest)
    except (OSError, ValueError, TypeError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    for split, summary in manifest["splits"].items():
        print(f"{split}: {summary['rows']} examples in {summary['family_count']} families")
    print(f"Manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
