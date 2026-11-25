import hashlib
import json
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ecgdata.contract import Sample, Unit
from ecgdata.sources import DATA

CACHE = DATA / "gemini_cache"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
USD_PER_MILLION_TOKENS = {"input": float(os.environ.get("GEMINI_USD_PER_M_INPUT", "0.30")),
                          "output": float(os.environ.get("GEMINI_USD_PER_M_OUTPUT", "2.50"))}
NUMBER_TOL = {Unit.ms.value: 0.5, Unit.mV.value: 0.005, Unit.bpm.value: 0.5, "": 0.5}

LEAD = r"(?:aVR|aVL|aVF|III|II|I|V[1-6])"
LEAD_RE = re.compile(rf"\blead\s+({LEAD})\b|\b({LEAD})\s+lead\b")
BEAT_RE = re.compile(r"\bbeats?\s+(\d+)(?:\s+(?:and|to)\s+(\d+))?")
ORDINAL_RE = re.compile(r"\b(first|second|third|fourth|fifth)\s+beat\b")
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
QUANTITY_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*(ms|mV|bpm)\b")
BARE_NUMBER_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?!\w|\.\d)")


@dataclass(frozen=True)
class Facts:
    leads: frozenset[str]
    beats: frozenset[int]
    quantities: tuple[tuple[float, str], ...]


def facts(text: str) -> Facts:
    leads = {a or b for a, b in LEAD_RE.findall(text)}
    beats = {int(x) for pair in BEAT_RE.findall(text) for x in pair if x}
    beats |= {ORDINALS[o] for o in ORDINAL_RE.findall(text)}
    quantities = tuple(sorted((float(v), u) for v, u in QUANTITY_RE.findall(text)))
    return Facts(frozenset(leads), frozenset(beats), quantities)


def rephrase_problems(template: str, candidate: str) -> list[str]:
    want, got = facts(template), facts(candidate)
    problems = []
    if got.leads != want.leads:
        problems.append(f"leads {sorted(got.leads)} differ from {sorted(want.leads)}")
    if got.beats != want.beats:
        problems.append(f"beats {sorted(got.beats)} differ from {sorted(want.beats)}")
    if got.quantities != want.quantities:
        problems.append(f"numbers {got.quantities} differ from {want.quantities}")
    if Counter(BARE_NUMBER_RE.findall(candidate)) != Counter(BARE_NUMBER_RE.findall(template)):
        problems.append("bare numbers differ")
    return problems


def _close(value: float, unit: str, allowed: list[tuple[float, str]]) -> bool:
    return any(u == unit and abs(value - v) <= NUMBER_TOL.get(unit, 0.5) + 1e-9 for v, u in allowed)


def reasoning_problems(sample: Sample, text: str, measurements: list[tuple[float, str]]) -> list[str]:
    q, got = facts(sample.question.text), facts(text)
    problems = []
    if not got.leads <= q.leads:
        problems.append(f"leads {sorted(got.leads - q.leads)} are not in the question")
    if not got.beats <= q.beats:
        problems.append(f"beats {sorted(got.beats - q.beats)} are not in the question")
    a = sample.answer
    allowed = list(measurements)
    if a.unit is not None and isinstance(a.value, (int, float)):
        allowed.append((float(a.value), a.unit.value))
        if not _close(float(a.value), a.unit.value, got.quantities):
            problems.append(f"the answer {a.value} {a.unit.value} is missing")
    for value, unit in got.quantities:
        if not _close(value, unit, allowed):
            problems.append(f"{value:g} {unit} is not a true measurement")
    return problems


def cache_key(kind: str, prompt: str) -> str:
    return hashlib.sha256(f"{MODEL}\n{kind}\n{prompt}".encode()).hexdigest()


def generate(kind: str, prompt: str, api_key: str | None = None, cache: Path = CACHE) -> str:
    path = cache / kind / f"{cache_key(kind, prompt)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["text"]
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(ENDPOINT.format(model=MODEL), data=body,
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read())
    text = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
    usage = resp.get("usageMetadata", {})
    tokens_in, tokens_out = usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0)
    usd = (tokens_in * USD_PER_MILLION_TOKENS["input"] + tokens_out * USD_PER_MILLION_TOKENS["output"]) / 1e6
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kind": kind, "model": MODEL, "prompt": prompt, "text": text}), encoding="utf-8")
    with open(cache / "spend.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": kind, "model": MODEL, "input_tokens": tokens_in, "output_tokens": tokens_out,
                            "usd": usd}) + "\n")
    return text


def rephrase_prompt(template: str) -> str:
    return ("Rewrite this question about an ECG image in one different, natural way. Keep every lead name, beat "
            "number, number and unit exactly as written. Reply with the question only.\n\n" + template)


def reasoning_prompt(sample: Sample, measurements: list[tuple[float, str]]) -> str:
    facts_text = "; ".join(f"{v:g} {u}" for v, u in measurements)
    return ("Write two or three short sentences that explain, step by step, how to answer this question from the "
            "ECG image. Use only these true measurements, and end with the answer.\n"
            f"Question: {sample.question.text}\nTrue measurements: {facts_text}\nAnswer: {sample.answer.text}")
