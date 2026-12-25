#!/usr/bin/env python3
"""
Build SFT data from OpenHands eval runs (oh_eval_runs/<run>/<instance>/try_N/).

Source of truth per try:
  - grading.json   : {"resolved": bool, ...}
  - llm_completions/<instance>/<...>.json : each is one LLM call dump from
        litellm logging callback. The LAST file (by timestamp) contains the
        cumulative `messages` list (system+user+assistant/tool ...) for the
        whole episode, plus the final `response`. We use that as the SFT sample.

Output format (ms-swift compatible, role:tool_call separate messages):
  {
    "messages": [
        {"role": "system",    "content": "..."},
        {"role": "user",      "content": "..."},
        {"role": "assistant", "content": "<reasoning + visible>"},
        {"role": "tool_call", "content": "{\"name\":\"...\", \"arguments\":{...}}"},
        {"role": "tool",      "content": "..."},
        ...
    ],
    "tools": "<json-encoded tools list>",
    "instance_id": "...",
    "try_idx": N
  }

Key design choices:
  - assistant.tool_calls (OpenAI format) is SPLIT into separate {role: tool_call}
    messages because ms-swift's _check_messages deletes the tool_calls field.
  - reasoning_content is concatenated into assistant.content (for non-thinking models)
    or kept separate (for thinking models like Qwen3.5, swift renders <think> tags).
  - tool_call content has arguments as DICT (not string) for agent_template rendering.
  - tools is JSON-string encoded to avoid HuggingFace datasets schema unification bugs.

Training config for ms-swift:
  --agent_template qwen3_5  (or qwen3_coder for Qwen3-Coder)
  --template_backend swift  (default)
  --packing true            (optional)

Usage:
  python build_sft_data.py \\
    --runs-dir /path/to/oh_eval_runs/<run-name> \\
    --out /path/to/output.jsonl \\
    [--no-reasoning] [--min-assistant-rounds 3] [--per-instance first-success]
"""
import argparse, json, os, sys
from pathlib import Path


def flatten_text(content):
    """OpenHands stores system/user/tool content as either str or [{type:text,text:...}, ...]."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    parts.append(b.get("text", ""))
                elif "text" in b:
                    parts.append(b["text"])
            elif isinstance(b, str):
                parts.append(b)
        return "".join(parts)
    return str(content)


def normalize_tool_calls(tcs):
    if not tcs:
        return []
    out = []
    for tc in tcs:
        fn = tc.get("function", {}) or {}
        args = fn.get("arguments", "")
        # arguments MUST be a dict for HF chat_template jinja to iterate with |items
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        out.append({
            "id": tc.get("id", ""),
            "type": tc.get("type", "function"),
            "function": {"name": fn.get("name", ""), "arguments": args},
        })
    return out


def convert_messages(msgs, include_reasoning=True):
    out = []
    for m in msgs:
        role = m.get("role")
        if role in ("system", "user"):
            out.append({"role": role, "content": flatten_text(m.get("content"))})
        elif role == "tool":
            out.append({
                "role": "tool",
                "content": flatten_text(m.get("content")),
            })
        elif role == "assistant":
            content = flatten_text(m.get("content"))
            reasoning = (m.get("reasoning_content") or "").strip()

            # For Qwen3.5 (thinking model): keep reasoning_content separate.
            # swift's qwen3_5 agent template handles <think>...</think> rendering.
            if include_reasoning and reasoning:
                merged = reasoning.strip() + (("\n\n" + content) if content else "")
            else:
                merged = content

            tcs = m.get("tool_calls") or []
            if tcs:
                # ms-swift requires tool_calls as separate {role: "tool_call"} messages.
                # The assistant.tool_calls field gets deleted by _check_messages.
                if merged:
                    out.append({"role": "assistant", "content": merged})
                for tc in tcs:
                    fn = (tc.get("function") or {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", "")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    tc_content = json.dumps(
                        {"name": name, "arguments": args},
                        ensure_ascii=False,
                    )
                    out.append({"role": "tool_call", "content": tc_content})
            else:
                out.append({"role": "assistant", "content": merged})
        else:
            continue
    return out


def append_final_response(msgs, response_msg, include_reasoning=True):
    """Append the final assistant response from the last LLM call.
    Splits tool_calls into separate {role: tool_call} messages for ms-swift.
    """
    if not response_msg:
        return msgs
    content = flatten_text(response_msg.get("content"))
    reasoning = (response_msg.get("reasoning_content") or "").strip()

    if include_reasoning and reasoning:
        merged = reasoning.strip() + (("\n\n" + content) if content else "")
    else:
        merged = content

    tcs = response_msg.get("tool_calls") or []
    if tcs:
        if merged:
            msgs.append({"role": "assistant", "content": merged})
        for tc in tcs:
            fn = (tc.get("function") or {})
            name = fn.get("name", "")
            args = fn.get("arguments", "")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            tc_content = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
            msgs.append({"role": "tool_call", "content": tc_content})
    else:
        msgs.append({"role": "assistant", "content": merged})
    return msgs


def find_last_completion(try_dir: Path):
    """Find the last (by timestamp) llm_completions json in this try."""
    lcd = try_dir / "llm_completions"
    if not lcd.is_dir():
        return None
    # Structure: llm_completions/<instance_id>/default-<ts>.json
    candidates = []
    for sub in lcd.iterdir():
        if sub.is_dir():
            for f in sub.iterdir():
                if f.suffix == ".json":
                    candidates.append(f)
        elif sub.suffix == ".json":
            candidates.append(sub)
    if not candidates:
        return None
    # name format default-<float>.json — sort by mtime as fallback, by name otherwise
    def key(f):
        stem = f.stem
        if "-" in stem:
            try:
                return float(stem.split("-", 1)[1])
            except Exception:
                pass
        return f.stat().st_mtime
    candidates.sort(key=key)
    return candidates[-1]


def is_resolved(try_dir: Path) -> bool:
    g = try_dir / "grading.json"
    if not g.is_file():
        return False
    try:
        d = json.load(open(g))
        return bool(d.get("resolved"))
    except Exception:
        return False


def count_assistant_rounds(msgs):
    return sum(1 for m in msgs if m.get("role") == "assistant")


def load_one_try(try_dir: Path, include_reasoning: bool, min_assistant_rounds: int):
    last = find_last_completion(try_dir)
    if last is None:
        return None, "no_completion"
    try:
        d = json.load(open(last))
    except Exception as e:
        return None, f"parse_error:{e}"

    raw_msgs = d.get("messages") or []
    msgs = convert_messages(raw_msgs, include_reasoning=include_reasoning)

    # Append final response as the last assistant turn
    resp = d.get("response") or {}
    choices = resp.get("choices") or []
    if choices:
        final_msg = choices[0].get("message") or {}
        append_final_response(msgs, final_msg, include_reasoning=include_reasoning)

    n_asst = count_assistant_rounds(msgs)
    if n_asst < min_assistant_rounds:
        return None, f"short:{n_asst}"

    tools = (d.get("kwargs") or {}).get("tools") or []
    return {"messages": msgs, "tools": json.dumps(tools, ensure_ascii=False)}, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True,
                    help="oh_eval_runs/<run-name> directory")
    ap.add_argument("--out", required=True, help="Output jsonl path")
    ap.add_argument("--include-reasoning", action="store_true", default=True)
    ap.add_argument("--no-reasoning", dest="include_reasoning", action="store_false")
    ap.add_argument("--min-assistant-rounds", type=int, default=3)
    ap.add_argument("--per-instance", choices=["first-success", "all-success"],
                    default="first-success")
    ap.add_argument("--max-instances", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=5,
                    help="Only consider first k tries per instance (default 5)")
    args = ap.parse_args()

    root = Path(args.runs_dir)
    if not root.is_dir():
        print(f"ERROR: {root} not a directory", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_inst = 0
    n_inst_ok = 0
    n_samples = 0
    n_skip_no_completion = 0
    n_skip_short = 0
    n_skip_parse = 0
    n_no_resolved_try = 0

    with open(out_path, "w") as fo:
        for inst_dir in sorted(root.iterdir()):
            if not inst_dir.is_dir():
                continue
            n_inst += 1
            tries = sorted(
                [d for d in inst_dir.iterdir() if d.is_dir() and d.name.startswith("try_")],
                key=lambda d: int(d.name.split("_")[1]) if d.name.split("_", 1)[1].isdigit() else 99,
            )
            if not tries:
                continue

            picked = 0
            had_resolved = False
            for t in tries:
                try_idx = int(t.name.split("_")[1])
                if try_idx >= args.max_tries:
                    continue
                
                if not is_resolved(t):
                    continue
                had_resolved = True
                sample, why = load_one_try(t, args.include_reasoning, args.min_assistant_rounds)
                if sample is None:
                    if why == "no_completion": n_skip_no_completion += 1
                    elif why.startswith("short"): n_skip_short += 1
                    elif why.startswith("parse_error"): n_skip_parse += 1
                    continue
                try_idx = int(t.name.split("_")[1])
                sample["instance_id"] = inst_dir.name
                sample["try_idx"] = try_idx
                fo.write(json.dumps(sample, ensure_ascii=False) + "\n")
                n_samples += 1
                picked += 1
                if args.per_instance == "first-success":
                    break
            if not had_resolved:
                n_no_resolved_try += 1
            elif picked > 0:
                n_inst_ok += 1
                if args.max_instances and n_inst_ok >= args.max_instances:
                    break

    print(f"instances scanned        : {n_inst}")
    print(f"instances with resolved  : {n_inst - n_no_resolved_try}")
    print(f"instances contributing   : {n_inst_ok}")
    print(f"samples written          : {n_samples}")
    print(f"skipped (no completion)  : {n_skip_no_completion}")
    print(f"skipped (parse error)    : {n_skip_parse}")
    print(f"skipped (<{args.min_assistant_rounds} asst rounds): {n_skip_short}")
    print(f"output                   : {out_path}")


if __name__ == "__main__":
    main()
