"""Optional LLM that rewrites a decision in plain language. It never makes or changes a decision.

Settings (environment variables):
    LLM_PROVIDER   none (default) | ollama | openai      "openai" = any compatible API, e.g. Groq or Hugging Face
    LLM_MODEL      model name at that provider
    LLM_BASE_URL   default http://localhost:11434/v1 for ollama; required for openai
    LLM_API_KEY    only for hosted providers
If the provider is missing, slow, fails, or states a number that is not in the facts,
the template text is used instead.
"""
import os
import re

import httpx

PROMPT = ("You explain decisions of a simulated hospital coordination system to a non-expert. "
          "Rewrite the facts in at most two short plain sentences. Use only these facts and numbers. "
          "Do not add medical advice, and do not question or change the decision.")


def config():
    provider = os.getenv("LLM_PROVIDER", "none").lower()
    base = os.getenv("LLM_BASE_URL") or ("http://localhost:11434/v1" if provider == "ollama" else "")
    model = os.getenv("LLM_MODEL", "")
    ready = provider in ("ollama", "openai") and bool(base and model)
    return {"provider": provider if ready else "none", "base": base.rstrip("/"), "model": model}


def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def explain(facts, timeout=12):
    """Returns (text, source); source is "template" or the model name."""
    c = config()
    if c["provider"] == "none":
        return facts, "template"
    key = os.getenv("LLM_API_KEY", "")
    try:
        r = httpx.post(f"{c['base']}/chat/completions", timeout=timeout,
                       headers={"Authorization": f"Bearer {key}"} if key else {},
                       json={"model": c["model"], "temperature": 0.2, "max_tokens": 160,
                             "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": facts}]})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"].strip()
    except (httpx.HTTPError, httpx.InvalidURL, KeyError, IndexError, TypeError, AttributeError, ValueError):
        return facts, "template"
    if not text or len(text) > 600 or not numbers(text) <= numbers(facts):
        return facts, "template"
    return text, c["model"]
