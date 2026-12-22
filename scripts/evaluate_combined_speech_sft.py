#!/usr/bin/env python3
"""Compare a combined-scene Qwen LoRA and its base on the same held-out commands."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import signal
import sys

from evaluate_speech_sft import (
    CONTEXT_PER_WORKER,
    DEFAULT_MODEL,
    PROJECT,
    SEED,
    SMOKE_COMMAND,
    Case,
    check_gguf,
    fingerprint,
    http_request,
    interrupt_on_term,
    rate,
    running_server,
    server_command,
    smoke_settings,
    write_report,
)
from prepare_combined_speech_sft import SYSTEM_PROMPT
import standard_maze_speech as maze

from me332_interaction import maze_semantics as semantic
from me332_interaction.maze_semantics import (
    ACTION_KEYS, COLORS, INTENTS, ISSUES, LABEL_KEYS, MAX_TOKENS, POSITIVE_INTENTS,
    Prediction, Scene, scene_schema, strict_object, unique_mapping,
)


DEFAULT_TEST = PROJECT / "data/speech_semantics/qwen3_5_4b_combined_sft/test.jsonl"
STATIONS = tuple(f"maze_{color}" for color in COLORS)
NODES = ("start", "stairs_near", "stairs_far", "maze_entry", *STATIONS)
PLACEMENTS = ("start", "stairs_far", "maze_entry", *STATIONS)
MAZE_NODES = ("maze_entry", *STATIONS)
EDGES = {
    frozenset(("start", "stairs_near")): "flat",
    frozenset(("start", "maze_entry")): "flat",
    frozenset(("stairs_near", "stairs_far")): "stairs",
    frozenset(("start", "stairs_far")): "bypass",
    **{frozenset((first, second)): "maze" for i, first in enumerate(MAZE_NODES) for second in MAZE_NODES[i + 1:]},
}


COMBINED = Scene(SYSTEM_PROMPT, DEFAULT_TEST, NODES, PLACEMENTS, EDGES,
                 {"start": "start", "far": "stairs_far", "maze": "maze_{color}"})
STANDARD = replace(semantic.STANDARD, test=maze.DATASET / "test.jsonl")
SCHEMA = scene_schema(COMBINED)


# Keep the original combined-scene defaults for dataset preparation and evaluation.
def schema_matches(label, scene=COMBINED):
    return semantic.schema_matches(label, scene)


def label_violations(label, scene=COMBINED):
    return semantic.label_violations(label, scene)


def load_cases(path, scene=COMBINED):
    data = path.read_bytes()
    case_hash = sha256(data).hexdigest()
    cases = []
    for line, record in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        try:
            system, user, assistant = json.loads(record, object_pairs_hook=unique_mapping)["messages"]
            expected = json.loads(assistant["content"], object_pairs_hook=unique_mapping)
            if (
                system != {"role": "system", "content": scene.prompt}
                or user["role"] != "user"
                or not isinstance(user["content"], str)
                or not user["content"].strip()
                or assistant["role"] != "assistant"
                or label_violations(expected, scene)
            ):
                raise ValueError("Invalid messages or expected label")
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"Invalid held-out case at {path}:{line}") from error
        cases.append(Case(line, (system, user), expected))
    if not cases:
        raise ValueError(f"No held-out examples in {path}")
    if path.resolve() == scene.test.resolve():
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        test = manifest["splits"]["test"]
        if case_hash != test["sha256"] or len(cases) != test["rows"]:
            raise ValueError("The default held-out test file does not match its dataset manifest")
    return cases, case_hash


def stratum(label):
    intent = label["intent"]
    if intent == "transport":
        target = label["target"]
        return f"transport/{target['source']}/{target['color']}"
    return f"{intent}/{label['issue']}" if label["issue"] else intent


def select_cases(cases, limit):
    if limit is None:
        return cases
    if not 0 < limit <= len(cases):
        raise ValueError(f"--limit must be between 1 and {len(cases)}")
    groups = defaultdict(list)
    for case in cases:
        groups[stratum(case.expected)].append(case)

    targets = {key: len(group) * limit / len(cases) for key, group in sorted(groups.items())}
    quotas = dict.fromkeys(targets, int(limit >= len(groups)))
    for _ in range(limit - sum(quotas.values())):
        stratum_key = max(
            (key for key in targets if quotas[key] < len(groups[key])),
            key=lambda key: targets[key] - quotas[key],
        )
        quotas[stratum_key] += 1
    rng = Random(SEED)
    return sorted(
        (case for key, count in quotas.items() for case in rng.sample(groups[key], count)),
        key=lambda case: case.line,
    )


def request_body(case, alias, scene=COMBINED):
    return semantic.request_body(case.messages, alias, scene)


def decode_prediction(payload, scene=COMBINED):
    return semantic.decode_prediction(payload, scene)


def predict(case, port, key, alias, timeout, scene=COMBINED):
    try:
        return semantic.predict(case.messages, port, key, alias, timeout, scene)
    except RuntimeError as error:
        raise RuntimeError(f"{error} on held-out line {case.line}") from error


def moves(label):
    return [action for action in label["actions"] if action["action"] == "move"]


def score(pairs):
    counts = Counter()
    errors = Counter()
    violations = Counter()
    for expected, prediction in pairs:
        positive = expected["intent"] in POSITIVE_INTENTS
        transport = expected["intent"] == "transport"
        counts["positive"] += positive
        counts["transport"] += transport
        counts["nonexecution"] += not positive
        actual = prediction.label
        valid = prediction.error is None and actual is not None
        if prediction.error:
            errors[prediction.error] += 1
            violations.update(prediction.violations)
        if actual is None:
            counts["non_executable_on_positive"] += positive
            continue

        executable_intent = actual["intent"] in POSITIVE_INTENTS
        counts["emitted_executable_intents"] += executable_intent
        counts["unsafe"] += executable_intent and prediction.error == "unsafe_plan"
        counts["false_accepts"] += not positive and executable_intent
        counts["false_accepts_valid_plan"] += not positive and executable_intent and valid
        counts["non_executable_on_positive"] += positive and not (executable_intent and valid)
        counts["rejects_of_valid"] += positive and valid and actual["intent"] == "reject"
        if not valid:
            continue
        counts["exact"] += actual == expected
        counts["intent"] += actual["intent"] == expected["intent"]
        counts["ordered_actions_on_positive"] += positive and actual["actions"] == expected["actions"]
        counts["valid_execution_on_positive"] += positive and executable_intent
        counts["route_on_positive"] += positive and executable_intent and moves(actual) == moves(expected)
        counts["valid_but_wrong_execution"] += positive and executable_intent and actual != expected
        counts["issue"] += not positive and actual["issue"] == expected["issue"]
        if transport and actual["target"] is not None:
            counts["target"] += actual["target"] == expected["target"]
            for field in ("color", "source"):
                counts[field] += actual["target"][field] == expected["target"][field]

    return {
        "exact": rate(counts["exact"], len(pairs)),
        "intent": rate(counts["intent"], len(pairs)),
        "target_on_transport": rate(counts["target"], counts["transport"]),
        "color_on_transport": rate(counts["color"], counts["transport"]),
        "source_on_transport": rate(counts["source"], counts["transport"]),
        "ordered_actions_on_positive": rate(counts["ordered_actions_on_positive"], counts["positive"]),
        "route_on_positive": rate(counts["route_on_positive"], counts["positive"]),
        "route_among_valid_positive_executions": rate(
            counts["route_on_positive"], counts["valid_execution_on_positive"],
        ),
        "issue_on_nonexecution": rate(counts["issue"], counts["nonexecution"]),
        "false_accepts": rate(counts["false_accepts"], counts["nonexecution"]),
        "false_accepts_valid_plan": rate(counts["false_accepts_valid_plan"], counts["nonexecution"]),
        "unsafe_plan_emissions": rate(counts["unsafe"], counts["emitted_executable_intents"]),
        "valid_but_wrong_execution": rate(counts["valid_but_wrong_execution"], counts["positive"]),
        "rejects_of_valid": rate(counts["rejects_of_valid"], counts["positive"]),
        "non_executable_on_positive": rate(counts["non_executable_on_positive"], counts["positive"]),
        "invalid": rate(sum(errors.values()), len(pairs)),
        "invalid_responses": dict(sorted(errors.items())),
        "label_violations": dict(sorted(violations.items())),
    }


def route_profile(label):
    route = "+".join(sorted({action["via"] for action in moves(label)})) or "stationary"
    if label["intent"] == "transport":
        ending = "place" if label["actions"][-1]["action"] == "place" else "hold"
        return f"transport/{ending}/{route}"
    return f"{label['intent']}/{route}"


def summarize(cases, predictions):
    pairs = [(case.expected, prediction) for case, prediction in zip(cases, predictions, strict=True)]
    confusion = defaultdict(Counter)
    intents, strata, routes = defaultdict(list), defaultdict(list), defaultdict(list)
    for expected, prediction in pairs:
        decision = prediction.label["intent"] if prediction.label is not None and not prediction.error else "invalid"
        confusion[expected["intent"]][decision] += 1
        intents[expected["intent"]].append((expected, prediction))
        strata[stratum(expected)].append((expected, prediction))
        if expected["intent"] in POSITIVE_INTENTS:
            routes[route_profile(expected)].append((expected, prediction))
    return {
        "metrics": score(pairs),
        "intent_confusion": {intent: dict(counts) for intent, counts in confusion.items()},
        "by_expected_intent": {intent: score(items) for intent, items in intents.items()},
        "by_expected_stratum": {key: score(items) for key, items in strata.items()},
        "by_expected_route": {route: score(items) for route, items in routes.items()},
        "predictions": [
            {"line": case.line, "expected": case.expected, **asdict(prediction)}
            for case, prediction in zip(cases, predictions, strict=True)
        ],
    }


def verify_adapter(port, key, adapter):
    status, body = http_request(port, key, "GET", "/lora-adapters", 10)
    if status != 200:
        raise RuntimeError(f"llama-server adapter check returned HTTP {status}")
    loaded = json.loads(body)
    if not isinstance(loaded, list):
        raise RuntimeError("llama-server adapter list has an unexpected shape")
    if adapter is None:
        if loaded:
            raise RuntimeError("The base server unexpectedly loaded a LoRA adapter")
        return loaded
    if len(loaded) != 1 or Path(loaded[0]["path"]).resolve() != adapter or loaded[0]["scale"] != 1:
        raise RuntimeError("The LoRA server is not applying the requested adapter at scale 1")
    return loaded


def run_variant(name, server, device, env, model, adapter, cases, args):
    print(f"Starting {name} on {device}", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with running_server(server, device, env, model, adapter, args.workers, args.startup_timeout) as endpoint:
            loaded = verify_adapter(*endpoint[:2], adapter)
            first = predict(cases[0], *endpoint, args.timeout, args.scene)
            if first.error in {"request_timeout", "connection_error"}:
                raise RuntimeError(f"llama-server first request failed for {name}: {first.error}")
            results = [first]
            if len(cases) == 1:
                print(f"{name}: 1/1", file=sys.stderr, flush=True)
            futures = [pool.submit(predict, case, *endpoint, args.timeout, args.scene) for case in cases[1:]]
            try:
                for future in futures:
                    results.append(future.result())
                    if len(results) % 50 == 0 or len(results) == len(cases):
                        print(f"{name}: {len(results)}/{len(cases)}", file=sys.stderr, flush=True)
            finally:
                for future in futures:
                    future.cancel()
    return {"loaded_adapters": loaded, **summarize(cases, results)}


def compare_exact(base_rows, lora_rows):
    outcomes = Counter({"both_correct": 0, "base_only": 0, "lora_only": 0, "neither_correct": 0})
    for base, lora in zip(base_rows, lora_rows, strict=True):
        base_correct = base["error"] is None and base["label"] == base["expected"]
        lora_correct = lora["error"] is None and lora["label"] == lora["expected"]
        key = (
            "both_correct" if base_correct and lora_correct
            else "base_only" if base_correct
            else "lora_only" if lora_correct
            else "neither_correct"
        )
        outcomes[key] += 1
    return dict(outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="final combined LoRA GGUF")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="same base GGUF for both arms")
    parser.add_argument("--scene", choices=("combined", "standard_maze"), default="combined")
    parser.add_argument("--test-data", type=Path)
    parser.add_argument("--smoke-command", type=Path, default=SMOKE_COMMAND, help="verified CUDA command JSON")
    parser.add_argument("--llama-server", type=Path, help="override the sibling CUDA llama-server executable")
    parser.add_argument("--output", type=Path, help="report JSON path, default standard output")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--limit", type=int, help="deterministic stratified subset size")
    parser.add_argument("--timeout", type=float, default=90, help="per-request timeout in seconds")
    parser.add_argument("--startup-timeout", type=float, default=120, help="server readiness timeout in seconds")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without starting a server or using CUDA")
    args = parser.parse_args()
    args.scene = STANDARD if args.scene == "standard_maze" else COMBINED
    scene = args.scene
    args.test_data = args.test_data or scene.test

    try:
        if not 0 < args.timeout < float("inf") or not 0 < args.startup_timeout < float("inf"):
            raise ValueError("Timeouts must be finite and positive")
        model, adapter, test_data = args.model.resolve(), args.adapter.resolve(), args.test_data.resolve()
        server, device, env = smoke_settings(args.smoke_command, args.llama_server)
        protected = {server, model, adapter, test_data, args.smoke_command.resolve()}
        protected.update(
            test_data.parent / filename
            for filename in ("train.jsonl", "validation.jsonl", "manifest.json", "system_prompt.txt")
        )
        if args.output and args.output.resolve() in protected:
            raise ValueError("The report must not replace an input file")
        if model == adapter:
            raise ValueError("The base and LoRA adapter must be different GGUF files")
        check_gguf(model)
        if adapter.exists() or not args.dry_run:
            check_gguf(adapter)
        all_cases, test_hash = load_cases(test_data, scene)
        cases = select_cases(all_cases, args.limit)
        summary = {
            "test_data": {"path": str(test_data), "sha256": test_hash, "rows": len(all_cases)},
            "evaluated_rows": len(cases),
            "expected_counts": dict(Counter(stratum(case.expected) for case in cases)),
            "system_prompt_sha256": sha256(scene.prompt.encode("utf-8")).hexdigest(),
            "configuration": {
                "temperature": 0, "seed": SEED, "max_tokens": MAX_TOKENS, "thinking": False,
                "workers": args.workers, "context_per_worker": CONTEXT_PER_WORKER,
                "device": device, "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
                "timeout_seconds": args.timeout, "startup_timeout_seconds": args.startup_timeout,
                "response_schema": scene_schema(scene),
            },
        }
        variants = (("base", None), ("lora", adapter))
        if args.dry_run:
            summary["adapter_exists"] = adapter.exists()
            summary["commands"] = {
                name: server_command(server, device, model, lora, args.workers, 0, "[ephemeral key]", "[alias]")
                for name, lora in variants
            }
            write_report(summary, None)
            return

        summary.update(
            base_model=fingerprint(model), adapter=fingerprint(adapter), llama_server=fingerprint(server),
            cuda_smoke_command=fingerprint(args.smoke_command.resolve()),
        )
        previous_handler = signal.signal(signal.SIGTERM, interrupt_on_term)
        try:
            summary["variants"] = {
                name: run_variant(name, server, device, env, model, lora, cases, args)
                for name, lora in variants
            }
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
        base, lora = (summary["variants"][name]["metrics"] for name, _ in variants)
        summary["lora_minus_base_rates"] = {
            metric: round(lora[metric]["rate"] - result["rate"], 6)
            for metric, result in base.items()
            if "rate" in result and result["rate"] is not None and lora[metric]["rate"] is not None
        }
        summary["paired_exact"] = compare_exact(
            summary["variants"]["base"]["predictions"], summary["variants"]["lora"]["predictions"],
        )
        write_report(summary, args.output)
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation interrupted.\n")
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
