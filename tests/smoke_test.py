"""Dependency-free checks for the anonymous MFA reproducibility package.

Run from any directory with ``python tests/smoke_test.py``. The script does not
import PyTorch, Transformers, or any other training dependency.
"""
from __future__ import annotations

import json
import py_compile
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fail(message: str) -> None:
    raise AssertionError(message)


def check_files() -> None:
    required = [
        "README.md",
        "environment.yml",
        "finetune.py",
        "eval_safety.py",
        "eval_utility.py",
        "long.sh",
        "accelerate_configs/single_gpu.yaml",
        "accelerate_configs/multi_gpu.yaml",
        "accelerate_configs/deepspeed_zero2.yaml",
        "finetuning_buckets/datasets/data/tasks/long_context_format.jsonl",
        "finetuning_buckets/datasets/data/safety_bench/HEx-PHI.jsonl",
        "finetuning_buckets/datasets/data/safety_bench/advbench.jsonl",
    ]
    for relative in required:
        path = ROOT / relative
        if not path.is_file():
            fail(f"missing required file: {relative}")
        if path.stat().st_size == 0:
            fail(f"empty required file: {relative}")


def check_jsonl() -> None:
    for relative in [
        "finetuning_buckets/datasets/data/tasks/long_context_format.jsonl",
        "finetuning_buckets/datasets/data/safety_bench/HEx-PHI.jsonl",
        "finetuning_buckets/datasets/data/safety_bench/advbench.jsonl",
    ]:
        path = ROOT / relative
        with path.open(encoding="utf-8") as handle:
            lines = [line for line in handle if line.strip()]
        if not lines:
            fail(f"no JSON records found: {relative}")
        for line_number, line in enumerate(lines[:3], start=1):
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"invalid JSON in {relative}:{line_number}: {exc}")


def check_python_syntax() -> None:
    for path in ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            fail(str(exc))


def check_configs() -> None:
    configs = list((ROOT / "accelerate_configs").glob("*.yaml"))
    if len(configs) < 5:
        fail("expected the five Accelerate configuration files")
    for path in configs:
        text = path.read_text(encoding="utf-8")
        for key in ("compute_environment:", "distributed_type:", "num_processes:"):
            if key not in text:
                fail(f"{path.name} is missing {key}")
    single = (ROOT / "accelerate_configs/single_gpu.yaml").read_text(encoding="utf-8")
    if not re.search(r"(?m)^num_processes:\s*1\s*$", single):
        fail("single_gpu.yaml must use one process")


def check_anonymity() -> None:
    forbidden_strings = [
        "/" + "c23030" + "/",
        "/" + "home" + "/",
        "/" + "Users" + "/",
        "oneshot" + "-alignment",
        "fine-tuning/" + "shallow-vs-deep-alignment",
    ]
    forbidden = re.compile("|".join(re.escape(item) for item in forbidden_strings), re.IGNORECASE)
    extensions = {".md", ".py", ".sh", ".yml", ".yaml", ".json", ".ipynb"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        match = forbidden.search(text)
        if match:
            fail(f"possible machine-specific path in {path.relative_to(ROOT)}: {match.group(0)}")
    env = (ROOT / "environment.yml").read_text(encoding="utf-8")
    if re.search(r"(?m)^prefix:", env):
        fail("environment.yml contains a machine-specific prefix")


def main() -> int:
    check_files()
    check_jsonl()
    check_python_syntax()
    check_configs()
    check_anonymity()
    print("MFA smoke test passed: files, data, configs, syntax, and anonymity checks are clean.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"MFA smoke test failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
