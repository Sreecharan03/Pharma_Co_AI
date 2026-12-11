"""Ask a large language model for the adverse effects of every active ingredient (independent of our labels).

Output: data/external/llm_ingredient_effects.jsonl (one JSON line per ingredient; resumable).
Needs the GROQ_API environment variable. Nothing here uses this project's severity labels.

    python scripts/generate_ingredient_effects.py --limit 5     # try a few
    python scripts/generate_ingredient_effects.py               # all ingredients (skips ones already done)
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ingredients as I  # noqa: E402

OUT = ROOT / "data" / "external" / "llm_ingredient_effects.jsonl"
PROMPT = (
    "List the adverse effects of the drug ingredient \"{name}\" as they appear in a patient information leaflet. "
    "Include both common and serious effects, 12 to 30 items, short plain terms in lower case "
    "(for example \"nausea\", \"liver damage\", \"abnormal heart rhythm\"). "
    "Reply with JSON only: {{\"adverse_effects\": [\"...\", \"...\"]}}. "
    "If you do not recognise the ingredient, reply {{\"adverse_effects\": []}}."
)


def ingredient_queue():
    m = pd.read_csv(ROOT / "data" / "processed" / "ingredient_map.csv")
    m = m.sort_values("medicines", ascending=False)
    seen, queue = set(), []
    for raw, canon in zip(m["ingredient"], m["canonical"]):
        if canon not in seen:
            seen.add(canon)
            queue.append((raw, canon))
    return queue


def parse_effects(text):
    """Pull the list of adverse effects out of a reply, tolerating text around the JSON."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = {}
        else:
            data = {}
        if not data:
            data = {"adverse_effects": re.findall(r'"([^"]{2,60})"', text)[1:]}
    return [str(x).strip().lower() for x in data.get("adverse_effects", []) if str(x).strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--pause", type=float, default=0.5)
    args = ap.parse_args()
    key = os.environ.get("GROQ_API")
    if not key:
        sys.exit("Set the GROQ_API environment variable.")

    from groq import Groq, RateLimitError, APIError, BadRequestError
    client = Groq(api_key=key, timeout=30, max_retries=0)

    done = set()
    if OUT.exists():
        done = {r["canonical"] for r in map(json.loads, OUT.open()) if r.get("effects") is not None}
    todo = [q for q in ingredient_queue() if q[1] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} done, {len(todo)} to do, model {args.model}", flush=True)

    t0 = time.time()
    with OUT.open("a") as handle:
        for n, (raw, canon) in enumerate(todo, 1):
            record = {"ingredient": raw, "canonical": canon, "model": args.model, "effects": None, "error": None}
            json_mode = True
            for attempt in range(5):
                try:
                    extra = {"reasoning_effort": "low"} if args.model.startswith("openai/gpt-oss") else {}
                    if json_mode:
                        extra["response_format"] = {"type": "json_object"}
                    reply = client.chat.completions.create(
                        model=args.model, temperature=0, max_tokens=1500,
                        messages=[{"role": "user", "content": PROMPT.format(name=canon)}], **extra)
                    record["effects"] = parse_effects(reply.choices[0].message.content or "")
                    break
                except BadRequestError as e:
                    json_mode = False      # the model could not produce valid JSON in JSON mode: ask for plain text
                except RateLimitError as e:
                    print(f"  {canon}: rate limited (attempt {attempt + 1}): {str(e)[:160]}", flush=True)
                    wait = 20
                    try:
                        wait = max(float(e.response.headers.get("retry-after", wait)), 5)
                    except Exception:
                        pass
                    time.sleep(min(wait + 1, 90))
                except (APIError, json.JSONDecodeError) as e:
                    record["error"] = type(e).__name__
                    print(f"  {canon}: {type(e).__name__} (attempt {attempt + 1}): {str(e)[:160]}", flush=True)
                    time.sleep(3)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"{n}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
            time.sleep(args.pause)


if __name__ == "__main__":
    main()
