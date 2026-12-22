#!/usr/bin/env python3
"""Compare the base speech GGUF with a LoRA adapter on the held-out SFT split."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
from http import client
import json
import os
from pathlib import Path
from random import Random
from secrets import token_hex
import signal
import socket
from subprocess import DEVNULL, STDOUT, Popen, TimeoutExpired
import sys
from tempfile import NamedTemporaryFile, TemporaryFile
from time import monotonic, sleep


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src/me332_interaction"))
from me332_interaction.semantic import _SCHEMA, _SYSTEM


DEFAULT_MODEL = PROJECT / "models/Qwen3.5-4B-Q4_K_M.gguf"
DEFAULT_TEST = PROJECT / "data/speech_semantics/qwen3_5_4b_sft/test.jsonl"
SMOKE_COMMAND = PROJECT / ".local/qwen-sm86-smoke/command.json"
SEED = 42
MAX_TOKENS = 35
CONTEXT_PER_WORKER = 1024


@dataclass(frozen=True)
class Case:
    line: int
    messages: tuple[dict, dict]
    expected: dict


@dataclass(frozen=True)
class Prediction:
    label: dict | None = None
    error: str | None = None


def schema_matches(label):
    properties = _SCHEMA["properties"]
    return (isinstance(label, dict) and label.keys() == properties.keys()
            and all(label[key] in prop["enum"] for key, prop in properties.items()))


def label_matches(label):
    return schema_matches(label) and (label["intent"] == "reject") == (label["color"] is None)


def stratum(label):
    return f"{label['intent']}/{label['color']}" if label["color"] else label["intent"]


def load_cases(path):
    encoded = path.read_bytes()
    cases = []
    for line_number, line in enumerate(encoded.decode("utf-8-sig").splitlines(), 1):
        try:
            system, user, assistant = json.loads(line)["messages"]
            expected = json.loads(assistant["content"])
            if (system != {"role": "system", "content": _SYSTEM}
                    or user["role"] != "user" or not isinstance(user["content"], str)
                    or not user["content"].strip() or assistant["role"] != "assistant"
                    or not label_matches(expected)):
                raise ValueError
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Invalid held-out case at {path}:{line_number}") from error
        cases.append(Case(line_number, (system, user), expected))
    if not cases:
        raise ValueError(f"No held-out examples in {path}")
    return cases, sha256(encoded).hexdigest()


def select_cases(cases, limit):
    if limit is None:
        return cases
    if not 0 < limit <= len(cases):
        raise ValueError(f"--limit must be between 1 and {len(cases)}")
    groups = defaultdict(list)
    for case in cases:
        groups[stratum(case.expected)].append(case)
    target = {label: len(group) * limit / len(cases) for label, group in sorted(groups.items())}
    minimum = int(limit >= len(groups))
    quotas = dict.fromkeys(target, minimum)
    for _ in range(limit - sum(quotas.values())):
        label = max((key for key in target if quotas[key] < len(groups[key])), key=lambda key: target[key] - quotas[key])
        quotas[label] += 1
    rng = Random(SEED)
    return sorted(
        (case for label, count in quotas.items() for case in rng.sample(groups[label], count)),
        key=lambda case: case.line,
    )


def request_body(case, alias):
    return {
        "model": alias,
        "messages": list(case.messages),
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "intent_color", "schema": _SCHEMA, "strict": True},
        },
    }


def decode_prediction(payload):
    try:
        choice = payload["choices"][0]
        if choice["finish_reason"] != "stop":
            return Prediction(error="incomplete")
        content = choice["message"]["content"]
    except (IndexError, KeyError, TypeError):
        return Prediction(error="invalid_envelope")
    try:
        label = json.loads(content)
    except (ValueError, TypeError):
        return Prediction(error="invalid_json")
    if not schema_matches(label):
        return Prediction(error="schema_error")
    if not label_matches(label):
        return Prediction(error="invalid_label")
    return Prediction(label)


def rate(count, total):
    return {"count": count, "total": total, "rate": round(count / total, 6) if total else None}


def score(pairs):
    exact = intent = color = valid_color = false_accepts = rejects_of_valid = 0
    rejected_cases = valid_cases = invalid_on_valid = 0
    errors = Counter()
    for expected, prediction in pairs:
        valid_target = expected["intent"] != "reject"
        valid_cases += valid_target
        rejected_cases += not valid_target
        actual = prediction.label
        if actual is None:
            errors[prediction.error] += 1
            invalid_on_valid += valid_target
            continue
        exact += actual == expected
        intent += actual["intent"] == expected["intent"]
        matching_color = actual["color"] == expected["color"]
        color += matching_color
        valid_color += valid_target and matching_color
        false_accepts += not valid_target and actual["intent"] != "reject"
        rejects_of_valid += valid_target and actual["intent"] == "reject"
    return {
        "exact": rate(exact, len(pairs)),
        "intent": rate(intent, len(pairs)),
        "color": rate(color, len(pairs)),
        "color_on_valid_targets": rate(valid_color, valid_cases),
        "false_accepts": rate(false_accepts, rejected_cases),
        "rejects_of_valid": rate(rejects_of_valid, valid_cases),
        "valid_nonaccepts_including_invalid": rate(rejects_of_valid + invalid_on_valid, valid_cases),
        "invalid_count": sum(errors.values()),
        "invalid_responses": dict(sorted(errors.items())),
    }


def summarize(cases, predictions):
    pairs = [(case.expected, result) for case, result in zip(cases, predictions, strict=True)]
    confusion, intents, strata = defaultdict(Counter), defaultdict(list), defaultdict(list)
    for expected, result in pairs:
        confusion[expected["intent"]][result.label["intent"] if result.label else "invalid"] += 1
        intents[expected["intent"]].append((expected, result))
        strata[stratum(expected)].append((expected, result))
    return {
        "metrics": score(pairs),
        "intent_confusion": {label: dict(counts) for label, counts in confusion.items()},
        "by_expected_intent": {label: score(items) for label, items in intents.items()},
        "by_expected_intent_color": {label: score(items) for label, items in strata.items()},
        "predictions": [
            {"line": case.line, "expected": case.expected, **asdict(result)}
            for case, result in zip(cases, predictions, strict=True)
        ],
    }


def smoke_settings(path, override):
    config = json.loads(path.read_text(encoding="utf-8"))
    args, environment = config["args"], config["environment"]
    server = override or Path(args[0]).with_name("llama-server")
    server = server.resolve()
    if not server.is_file() or not os.access(server, os.X_OK):
        raise ValueError(f"Missing executable llama-server at {server}")
    runtime = Path(environment["LD_LIBRARY_PATH"])
    for library in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"):
        if not (runtime / library).is_file():
            raise ValueError(f"Missing CUDA runtime library {runtime / library}")
    if not (server.parent / "libggml-cuda.so").is_file():
        raise ValueError(f"Missing CUDA backend next to {server}")
    device = args[args.index("--device") + 1]
    visible_devices = environment["CUDA_VISIBLE_DEVICES"]
    paths = [str(server.parent), str(runtime), os.environ.get("LD_LIBRARY_PATH", "")]
    # Ignore inherited llama options, including adapters or model overrides.
    env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_ARG_")}
    env.update(LD_LIBRARY_PATH=os.pathsep.join(filter(None, paths)),
               CUDA_VISIBLE_DEVICES=visible_devices, CUDA_CACHE_DISABLE="1")
    return server, device, env


def server_command(server, device, model, adapter, workers, port, key, alias):
    command = [
        str(server), "--offline", "-m", str(model), "--host", "127.0.0.1",
        "--port", str(port), "--api-key", key, "--alias", alias, "--no-webui",
        "--device", device, "-ngl", "99", "--fit", "off", "-t", "6",
        "--jinja", "--reasoning", "off", "--parallel", str(workers),
        "-c", str(workers * CONTEXT_PER_WORKER),
    ]
    if adapter is not None:
        command.extend(["--lora", str(adapter)])
    return command


def loopback_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_request(port, key, method, path, timeout, body=None):
    headers = {"Authorization": f"Bearer {key}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    with closing(client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        connection.request(method, path, body=body, headers=headers)
        with connection.getresponse() as response:
            return response.status, response.read()


def wait_for_server(process, port, key, alias, timeout):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited during startup ({process.returncode})")
        try:
            status, _ = http_request(port, key, "GET", "/health", 2)
            if status == 200:
                status, body = http_request(port, key, "GET", "/v1/models", 2)
                if status == 200 and any(model["id"] == alias for model in json.loads(body)["data"]):
                    return
        except (OSError, client.HTTPException, ValueError, TypeError, KeyError):
            pass
        sleep(0.25)
    raise RuntimeError("llama-server did not become ready with the requested model alias")


@contextmanager
def running_server(server, device, env, model, adapter, workers, startup_timeout):
    port, key = loopback_port(), token_hex(32)
    alias = "speech-sft-" + token_hex(8)
    command = server_command(server, device, model, adapter, workers, port, key, alias)
    with TemporaryFile() as log:
        process = Popen(command, env=env, stdin=DEVNULL, stdout=log, stderr=STDOUT, start_new_session=True)
        try:
            try:
                wait_for_server(process, port, key, alias, startup_timeout)
            except RuntimeError as error:
                end = log.seek(0, os.SEEK_END)
                log.seek(max(0, end - 6000))
                tail = log.read().decode(errors="replace").replace(key, "[redacted]")
                raise RuntimeError(f"{error}\n{tail}") from None
            yield port, key, alias
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except TimeoutExpired:
                    process.kill()
                    process.wait()


def predict(case, port, key, alias, timeout):
    try:
        status, body = http_request(port, key, "POST", "/v1/chat/completions", timeout, request_body(case, alias))
    except TimeoutError:
        return Prediction(error="request_timeout")
    except (OSError, client.HTTPException):
        return Prediction(error="connection_error")
    if status != 200:
        return Prediction(error=f"http_{status}")
    try:
        return decode_prediction(json.loads(body))
    except ValueError:
        return Prediction(error="invalid_envelope")


def run_variant(name, server, device, env, model, adapter, cases, args):
    print(f"Starting {name} on {device}", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with running_server(server, device, env, model, adapter, args.workers, args.startup_timeout) as endpoint:
            futures = [pool.submit(predict, case, *endpoint, args.timeout) for case in cases]
            results = []
            try:
                for future in futures:
                    results.append(future.result())
                    if len(results) % 50 == 0 or len(results) == len(cases):
                        print(f"{name}: {len(results)}/{len(cases)}", file=sys.stderr, flush=True)
            finally:
                for future in futures:
                    future.cancel()
    return summarize(cases, results)


def check_gguf(path):
    with path.open("rb") as source:
        if source.read(4) != b"GGUF":
            raise ValueError(f"Expected a GGUF file at {path}")


def fingerprint(path):
    with path.open("rb") as source:
        return {"path": str(path), "sha256": file_digest(source, "sha256").hexdigest()}


def write_report(report, output):
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output is None:
        sys.stdout.write(encoded)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", delete=False) as stage:
        staged = Path(stage.name)
        try:
            stage.write(encoded)
            stage.close()
            staged.replace(output)
        finally:
            staged.unlink(missing_ok=True)


def interrupt_on_term(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="trained LoRA GGUF checkpoint")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="same starting model for both arms")
    parser.add_argument("--test-data", type=Path, default=DEFAULT_TEST, help="held-out SFT JSONL")
    parser.add_argument("--smoke-command", type=Path, default=SMOKE_COMMAND, help="verified CUDA command JSON")
    parser.add_argument("--llama-server", type=Path, help="override the sibling llama-server executable")
    parser.add_argument("--output", type=Path, help="report JSON path (defaults to standard output)")
    parser.add_argument("--workers", type=int, choices=range(4, 9), default=4)
    parser.add_argument("--limit", type=int, help="deterministic stratified subset size")
    parser.add_argument("--timeout", type=float, default=90, help="per-request timeout seconds")
    parser.add_argument("--startup-timeout", type=float, default=120, help="server readiness timeout seconds")
    parser.add_argument("--dry-run", action="store_true", help="validate paths and print the plan without using CUDA")
    args = parser.parse_args()

    try:
        if not 0 < args.timeout < float("inf") or not 0 < args.startup_timeout < float("inf"):
            raise ValueError("Timeouts must be finite and positive")
        model, adapter, test_data = args.model.resolve(), args.adapter.resolve(), args.test_data.resolve()
        server, device, env = smoke_settings(args.smoke_command, args.llama_server)
        protected = {server, model, adapter, test_data, args.smoke_command.resolve()}
        if args.output is not None and args.output.resolve() in protected:
            raise ValueError("The report must not replace an input file")
        if model == adapter:
            raise ValueError("The base model and LoRA adapter must be different GGUF files")
        check_gguf(model)
        check_gguf(adapter)
        all_cases, test_hash = load_cases(test_data)
        cases = select_cases(all_cases, args.limit)
        summary = {
            "test_data": {"path": str(test_data), "sha256": test_hash, "rows": len(all_cases)},
            "evaluated_rows": len(cases),
            "expected_intent_color_counts": dict(Counter(stratum(case.expected) for case in cases)),
            "configuration": {
                "temperature": 0, "seed": SEED, "max_tokens": MAX_TOKENS, "thinking": False,
                "workers": args.workers, "context_per_worker": CONTEXT_PER_WORKER,
                "device": device, "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
                "timeout_seconds": args.timeout, "startup_timeout_seconds": args.startup_timeout,
            },
        }
        if args.dry_run:
            summary["commands"] = {
                name: server_command(server, device, model, lora, args.workers, 0, "[ephemeral key]", "[alias]")
                for name, lora in (("base", None), ("lora", adapter))
            }
            write_report(summary, None)
            return

        summary.update(base_model=fingerprint(model), adapter=fingerprint(adapter), llama_server=fingerprint(server))
        old_handler = signal.signal(signal.SIGTERM, interrupt_on_term)
        try:
            summary["variants"] = {}
            for name, lora in (("base", None), ("lora", adapter)):
                summary["variants"][name] = run_variant(name, server, device, env, model, lora, cases, args)
        finally:
            signal.signal(signal.SIGTERM, old_handler)
        base_scores = summary["variants"]["base"]["metrics"]
        lora_scores = summary["variants"]["lora"]["metrics"]
        summary["lora_minus_base_rates"] = {
            key: round(lora_scores[key]["rate"] - base_scores[key]["rate"], 6)
            for key in ("exact", "intent", "color")
        }
        write_report(summary, args.output)
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation interrupted.\n")
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
