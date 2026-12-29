#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate Alpaca-format datasets for schema, required headings, and data leakage."""
from __future__ import annotations

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

REQUIRED_FIELDS = ("instruction", "input", "output")
REQUIRED_SECTIONS = ("【报错原因】", "【定位提示】", "【最小修改示例】")


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing for duplicate / leakage checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def load_json(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array.")
    return data


def check_dataset(name: str, items: list[dict], check_sections: bool = True) -> list[str]:
    errors: list[str] = []
    seen_inputs: set[str] = set()
    for idx, row in enumerate(items, start=1):
        if not isinstance(row, dict):
            errors.append(f"[{name} #{idx}] entry is not a JSON object")
            continue
        for field in REQUIRED_FIELDS:
            val = row.get(field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"[{name} #{idx}] missing or empty field: {field}")
        inp = normalize_text(str(row.get("input", "")))
        if inp in seen_inputs:
            errors.append(f"[{name} #{idx}] duplicate input within {name}")
        else:
            seen_inputs.add(inp)
        if check_sections:
            out = str(row.get("output", ""))
            missing = [sec for sec in REQUIRED_SECTIONS if sec not in out]
            if missing:
                errors.append(f"[{name} #{idx}] output missing sections: {missing}")
    return errors


def check_leakage(
    train_items: list[dict],
    eval_items: list[dict],
    sim_threshold: float = 0.85,
) -> tuple[list[str], float]:
    errors: list[str] = []
    train_norm = [normalize_text(r.get("input", "")) for r in train_items]
    train_set = set(train_norm)
    max_sim = 0.0

    for e_idx, e_row in enumerate(eval_items, start=1):
        e_inp = normalize_text(e_row.get("input", ""))
        if e_inp in train_set:
            errors.append(f"[LEAKAGE] eval #{e_idx} input exactly matches a training sample")
            max_sim = 1.0
            continue
        best_sim = 0.0
        best_t = -1
        for t_idx, t_inp in enumerate(train_norm, start=1):
            sim = SequenceMatcher(None, e_inp, t_inp).ratio()
            if sim > best_sim:
                best_sim = sim
                best_t = t_idx
        if best_sim > max_sim:
            max_sim = best_sim
        if best_sim >= sim_threshold:
            errors.append(
                f"[LEAKAGE] eval #{e_idx} too similar to train #{best_t} (similarity={best_sim:.3f} >= {sim_threshold})"
            )
    return errors, max_sim


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate C/Python bug tutor datasets.")
    parser.add_argument("--train", type=Path, default=Path("data/bug_tutor_train.json"))
    parser.add_argument("--eval", type=Path, default=Path("data/bug_tutor_eval.json"))
    parser.add_argument("--sim-threshold", type=float, default=0.85)
    args = parser.parse_args()

    train_items = load_json(args.train)
    eval_items = load_json(args.eval)

    errors: list[str] = []
    errors.extend(check_dataset("train", train_items, check_sections=True))
    errors.extend(check_dataset("eval", eval_items, check_sections=True))
    leak_errors, max_sim = check_leakage(train_items, eval_items, args.sim_threshold)
    errors.extend(leak_errors)

    print("=== Dataset Validation Report ===")
    print(f"Train file : {args.train} ({len(train_items)} samples)")
    print(f"Eval file  : {args.eval} ({len(eval_items)} samples)")
    print(f"Max train-eval input similarity: {max_sim:.3f} (threshold: {args.sim_threshold})")
    print(f"Required sections: {' / '.join(REQUIRED_SECTIONS)}")

    if errors:
        print(f"Status     : FAILED ({len(errors)} issue(s))")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("Status     : PASSED (all schema, section, duplicate, and leakage checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
