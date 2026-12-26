"""Integrated Parallel Writers (research/23-parallel-writers.md Condition E/F).

Leverages GB10's 3-6x higher aggregate decode throughput across 4-8 concurrent slots to
write multi-file code or multi-section reports 2.5-5x faster in wall time for a single user:
  1. One short structured JSON outline call defines the parts, shared facts / interfaces, and
     a strict per-part word budget (preventing the 2x verbosity blowup observed without a plan).
  2. All parts are generated concurrently across the running Slipstream backend's batched slots
     (sharing weights & prompt prefix cache automatically) and capped at 1.5x planned words.
  3. Parts are assembled in order into a standard OpenAI chat.completion response.
"""
import concurrent.futures as cf
import json
import re
import time
import uuid

OUTLINE_PROMPT_SECTIONS = (
    "Create a concise JSON outline to split the following user task into {k} independent, "
    "non-overlapping sections that can be written in parallel and concatenated in order.\n"
    "Return ONLY valid JSON with this exact schema:\n"
    '{{"shared_facts": ["exact names, numbers, or conventions every section must follow"], '
    '"parts": [{{"title": "Section heading", "plan": "1-2 sentences of what this section covers", '
    '"words": 350}}]}}\n\nTask:\n{task}'
)

OUTLINE_PROMPT_FILES = (
    "Create a concise JSON outline to split the following coding task into {k} files that can be "
    "written in parallel and work together seamlessly.\n"
    "Return ONLY valid JSON with this exact schema:\n"
    '{{"shared_facts": ["exact class names, function signatures, imports, and data structures"], '
    '"parts": [{{"title": "filename.py", "plan": "exact responsibilities and exported interfaces", '
    '"words": 250}}]}}\n\nTask:\n{task}'
)


def parse_outline(text, max_parts=4):
    """Extract JSON outline dict from model output (tolerating code fences)."""
    raw = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        raw = m.group(1)
    else:
        a, b = raw.find("{"), raw.rfind("}")
        if a >= 0 and b > a:
            raw = raw[a:b + 1]
    obj = json.loads(raw)
    parts = obj.get("parts") or []
    if not isinstance(parts, list) or not parts:
        raise ValueError("outline contains no parts")
    cleaned = []
    for i, p in enumerate(parts[:max_parts]):
        if not isinstance(p, dict):
            continue
        cleaned.append({
            "title": str(p.get("title") or f"Part {i + 1}"),
            "plan": str(p.get("plan") or ""),
            "words": max(60, min(1500, int(p.get("words") or 300))),
        })
    if not cleaned:
        raise ValueError("outline produced empty parts")
    facts = [str(x) for x in (obj.get("shared_facts") or []) if x]
    return {"shared_facts": facts, "parts": cleaned}


def run_parallel_writers(call_backend, req, model_id, max_streams=4, mode="sections"):
    """Execute Parallel Writers using `call_backend(chat_req_dict) -> chat_resp_dict`.

    Returns a standard OpenAI chat.completion response dict plus `slipstream.parallel_writers` metrics.
    """
    t0 = time.perf_counter()
    msgs = req.get("messages") or []
    task = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs if isinstance(m, dict))
    k = max(2, min(8, int(max_streams)))
    base_temp = req.get("temperature", 0.3)
    base_seed = int(req.get("seed") or 1)

    tmpl = OUTLINE_PROMPT_FILES if mode == "files" else OUTLINE_PROMPT_SECTIONS
    outline_req = {
        "model": model_id,
        "messages": [{"role": "user", "content": tmpl.format(k=k, task=task)}],
        "max_tokens": 900,
        "temperature": 0.0,
        "seed": base_seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    outline_resp = call_backend(outline_req)
    outline_text = ((outline_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    outline_usage = outline_resp.get("usage") or {}
    t_outline = time.perf_counter() - t0

    try:
        plan = parse_outline(outline_text, max_parts=k)
    except Exception:
        # Clean fallback: if outline could not be parsed, run normal single-stream request
        fallback = dict(req)
        fallback.pop("parallel_writers", None)
        fallback["stream"] = False
        return call_backend(fallback)

    parts = plan["parts"]
    facts_block = "\n".join(f"- {f}" for f in plan["shared_facts"]) or "- Keep terminology and formatting consistent."
    toc_block = "\n".join(f"{i + 1}. {p['title']} (~{p['words']} words): {p['plan']}" for i, p in enumerate(parts))

    def write_part(idx, part):
        # Cap at ~1.5x planned words (~2.0 tokens/word budget -> 1.5 * 1.4 = 2.1 tokens/planned word)
        max_toks = max(128, int(part["words"] * 2.1))
        prompt = (
            f"Original task:\n{task}\n\n"
            f"Shared facts & interfaces (follow strictly):\n{facts_block}\n\n"
            f"Full outline (other writers are writing the other parts concurrently):\n{toc_block}\n\n"
            f"YOUR ASSIGNMENT — write ONLY part {idx + 1}: `{part['title']}`.\n"
            f"Plan: {part['plan']}\n"
            f"Target length: ~{part['words']} words (strictly do not exceed {int(part['words'] * 1.4)} words). "
            f"Do not repeat content belonging to other parts."
        )
        sub_req = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_toks,
            "temperature": base_temp,
            "seed": base_seed + idx + 1,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return call_backend(sub_req)

    with cf.ThreadPoolExecutor(max_workers=len(parts)) as ex:
        futs = [ex.submit(write_part, i, p) for i, p in enumerate(parts)]
        resps = [f.result() for f in futs]

    assembled = []
    tot_prompt = int(outline_usage.get("prompt_tokens") or 0)
    tot_comp = int(outline_usage.get("completion_tokens") or 0)
    part_tokens = []
    for p, r in zip(parts, resps):
        u = r.get("usage") or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        tot_prompt += pt
        tot_comp += ct
        part_tokens.append(ct)
        txt = (((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        heading = f"### `{p['title']}`" if mode == "files" else f"## {p['title']}"
        if txt and not txt.startswith("#"):
            assembled.append(f"{heading}\n\n{txt}")
        else:
            assembled.append(txt)

    wall_s = max(1e-6, time.perf_counter() - t0)
    content = "\n\n".join(x for x in assembled if x)
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": tot_prompt, "completion_tokens": tot_comp, "total_tokens": tot_prompt + tot_comp},
        "slipstream": {
            "parallel_writers": {
                "parts": len(parts),
                "mode": mode,
                "outline_s": round(t_outline, 3),
                "wall_s": round(wall_s, 3),
                "effective_tok_s": round(sum(part_tokens) / wall_s, 1),
                "part_tokens": part_tokens,
            }
        },
    }
