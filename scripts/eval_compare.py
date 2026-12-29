#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare base vs LoRA model outputs on the 3-section format compliance metric."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED_SECTIONS = ("【报错原因】", "【定位提示】", "【最小修改示例】")


def check_compliance(text: str) -> tuple[bool, list[str]]:
    """Return (is_compliant, missing_sections)."""
    missing = [sec for sec in REQUIRED_SECTIONS if sec not in text]
    return (len(missing) == 0, missing)


def load_predictions(path: Path) -> list[str]:
    """Load predictions from either JSONL (LlamaFactory style) or JSON array."""
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    if path.suffix.lower() == ".jsonl":
        preds = []
        for line in content.splitlines():
            row = json.loads(line)
            preds.append(str(row.get("predict", row.get("output", row.get("response", "")))))
        return preds
    data = json.loads(content)
    if isinstance(data, list):
        out = []
        for row in data:
            if isinstance(row, str):
                out.append(row)
            elif isinstance(row, dict):
                out.append(str(row.get("predict", row.get("output", row.get("response", "")))))
        return out
    raise ValueError(f"Unsupported format in {path}")


def _escape_md(text: str, max_len: int = 160) -> str:
    single = text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()
    if len(single) > max_len:
        return single[:max_len] + "..."
    return single


def build_report(
    eval_items: list[dict],
    base_preds: list[str],
    lora_preds: list[str],
) -> tuple[str, int, int]:
    total = len(eval_items)
    if len(base_preds) != total or len(lora_preds) != total:
        raise ValueError(
            f"Length mismatch: eval={total}, base={len(base_preds)}, lora={len(lora_preds)}"
        )

    base_ok_count = 0
    lora_ok_count = 0
    rows_md: list[str] = []

    for idx, (item, b_out, l_out) in enumerate(zip(eval_items, base_preds, lora_preds), start=1):
        b_ok, b_miss = check_compliance(b_out)
        l_ok, l_miss = check_compliance(l_out)
        base_ok_count += int(b_ok)
        lora_ok_count += int(l_ok)

        b_status = "✅ 合规" if b_ok else f"❌ 缺 {','.join(b_miss)}"
        l_status = "✅ 合规" if l_ok else f"❌ 缺 {','.join(l_miss)}"
        inp_preview = _escape_md(item.get("input", ""), max_len=100)
        b_preview = _escape_md(b_out, max_len=120)
        l_preview = _escape_md(l_out, max_len=120)
        rows_md.append(f"| {idx} | {inp_preview} | {b_status} | {l_status} | {b_preview} | {l_preview} |")

    base_pct = (base_ok_count / total * 100) if total else 0.0
    lora_pct = (lora_ok_count / total * 100) if total else 0.0

    report = "\n".join([
        "# 微调前后评估对比报告（Eval Comparison）",
        "",
        "## 汇总指标",
        "",
        "| 模型 | 三段式格式完全合规数 | 合规率 | 必填段落 |",
        "| --- | :---: | :---: | --- |",
        f"| Base (`Qwen/Qwen3-0.6B`) | {base_ok_count}/{total} | {base_pct:.1f}% | {' / '.join(REQUIRED_SECTIONS)} |",
        f"| LoRA 微调后 | {lora_ok_count}/{total} | {lora_pct:.1f}% | {' / '.join(REQUIRED_SECTIONS)} |",
        "",
        "## 逐题对比明细",
        "",
        "| # | 题目摘要 | Base 状态 | LoRA 状态 | Base 输出节选 | LoRA 输出节选 |",
        "| :---: | --- | --- | --- | --- | --- |",
        *rows_md,
        "",
    ])
    return report, base_ok_count, lora_ok_count


def run_self_test() -> int:
    sample_eval = [
        {"input": "int a = 1\nprintf(\"%d\", a);"},
        {"input": "d = {'a': 1}\nprint(d['b'])"},
    ]
    sample_base = [
        "你漏了分号，应该写 int a = 1;",
        "【报错原因】KeyError\n【定位提示】检查字典键\n【最小修改示例】d.get('b')",
    ]
    sample_lora = [
        "【报错原因】缺分号\n【定位提示】第 1 行末尾\n【最小修改示例】```c\nint a = 1;\n```",
        "【报错原因】键不存在\n【定位提示】d['b']\n【最小修改示例】```python\nprint(d.get('b'))\n```",
    ]
    _, b_ok, l_ok = build_report(sample_eval, sample_base, sample_lora)
    assert b_ok == 1 and l_ok == 2, f"Unexpected self-test counts: base={b_ok}, lora={l_ok}"
    print("[self-test] PASSED: compliance scoring & Markdown report generation verified.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare base vs LoRA inference outputs.")
    parser.add_argument("--eval", type=Path, default=Path("data/bug_tutor_eval.json"))
    parser.add_argument("--base", type=Path, help="Base model predictions (.json or .jsonl)")
    parser.add_argument("--lora", type=Path, help="LoRA model predictions (.json or .jsonl)")
    parser.add_argument("--out", type=Path, default=Path("results/eval_comparison.md"))
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit test without real predictions")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.base or not args.lora:
        parser.error("--base and --lora are required unless --self-test is set.")

    eval_items = json.loads(args.eval.read_text(encoding="utf-8"))
    base_preds = load_predictions(args.base)
    lora_preds = load_predictions(args.lora)
    report, b_ok, l_ok = build_report(eval_items, base_preds, lora_preds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote {args.out} | Base: {b_ok}/{len(eval_items)} -> LoRA: {l_ok}/{len(eval_items)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
