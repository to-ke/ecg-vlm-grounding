import argparse
import hashlib
import json
import random
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from pipeline.contract import MEASURES, Measure, Reasoning, Sample, Task, Unit, Wording
from pipeline.sources import DATA

CACHE = DATA / "gemini_cache"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
USD_PER_MILLION_TOKENS = {"input": float(os.environ.get("GEMINI_USD_PER_M_INPUT", "0.75")),
                          "output": float(os.environ.get("GEMINI_USD_PER_M_OUTPUT", "3.75"))}
NUMBER_TOL = {Unit.ms.value: 0.5, Unit.mV.value: 0.005, Unit.bpm.value: 1.0, "": 0.5}

LEAD = r"(?:aVR|aVL|aVF|III|II|I|V[1-6])"
LEAD_RE = re.compile(rf"\blead\s+({LEAD})\b|\b({LEAD})\s+lead\b")
BEAT_RE = re.compile(r"\bbeats?\s+(\d+)(?:\s+(?:and|to)\s+(\d+))?")
ORDINAL_RE = re.compile(r"\b(first|second|third|fourth|fifth)\s+beat\b")
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
QUANTITY_RE = re.compile(r"(?<![\w.,])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*(ms|mV|bpm)\b")
MS_PER_MINUTE = 60000.0
BARE_NUMBER_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?!\w|\.\d)")
WORD_NUMBERS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split())}
BOXES_RE = re.compile(rf"\b(\d+(?:\.\d+)?|{'|'.join(WORD_NUMBERS)})(?:\s+and\s+a\s+half)?\s+small\s+(?:boxes|squares)\b",
                      re.IGNORECASE)
BOX_MS, BOX_MV, HALF_BOX = 40.0, 0.1, 0.5


@dataclass(frozen=True)
class Facts:
    leads: frozenset[str]
    beats: frozenset[int]
    quantities: tuple[tuple[float, str], ...]


def facts(text: str) -> Facts:
    leads = {a or b for a, b in LEAD_RE.findall(text)}
    beats = {int(x) for pair in BEAT_RE.findall(text) for x in pair if x}
    beats |= {ORDINALS[o] for o in ORDINAL_RE.findall(text)}
    quantities = tuple(sorted((float(v.replace(",", "")), u) for v, u in QUANTITY_RE.findall(text)))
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
    leads = q.leads | ({sample.answer.value} if sample.task is Task.layout else set())
    if leads and not got.leads <= leads:
        problems.append(f"leads {sorted(got.leads - leads)} are not in the question")
    if not got.beats <= q.beats:
        problems.append(f"beats {sorted(got.beats - q.beats)} are not in the question")
    a = sample.answer
    allowed = list(measurements) + list(q.quantities)
    allowed += [(c, spec.unit.value) for spec in MEASURES.values() for c in spec.cutoffs]
    allowed += [(MS_PER_MINUTE, Unit.ms.value)] + [
        (round(MS_PER_MINUTE / v), Unit.bpm.value) for v, u in measurements if u == Unit.ms.value and v > 0]
    if a.unit is not None and isinstance(a.value, (int, float)):
        allowed.append((float(a.value), a.unit.value))
        if not _close(float(a.value), a.unit.value, got.quantities):
            problems.append(f"the answer {a.value} {a.unit.value} is missing")
    for value, unit in got.quantities:
        if not _close(value, unit, allowed):
            problems.append(f"{value:g} {unit} is not a true measurement")
    for boxes in box_counts(text):
        if not any(abs(boxes - v / per) <= HALF_BOX + 1e-9
                   for v, u in allowed for unit, per in ((Unit.ms.value, BOX_MS), (Unit.mV.value, BOX_MV)) if u == unit):
            problems.append(f"{boxes:g} small boxes match no true measurement")
    return problems


def box_counts(text: str) -> list[float]:
    out = []
    for m in BOXES_RE.finditer(text):
        word = m.group(1).lower()
        n = float(WORD_NUMBERS[word]) if word in WORD_NUMBERS else float(word)
        out.append(n + (0.5 if "half" in m.group(0).lower() else 0.0))
    return out


def dotenv_value(name: str, path: Path = DATA.parent / ".env") -> str | None:
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            return value.strip().strip('"').strip("'") or None
    return None


def cache_key(kind: str, prompt: str) -> str:
    return hashlib.sha256(f"{MODEL}\n{kind}\n{prompt}".encode()).hexdigest()


def generate(kind: str, prompt: str, api_key: str | None = None, cache: Path = CACHE) -> str:
    path = cache / kind / f"{cache_key(kind, prompt)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["text"]
    key = api_key or os.environ.get("GEMINI_API_KEY") or dotenv_value("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(ENDPOINT.format(model=MODEL), data=body,
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read())
    text = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
    usage = resp.get("usageMetadata", {})
    tokens_in = usage.get("promptTokenCount", 0)
    tokens_out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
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
    return ("Write two or three short sentences that explain, step by step, how to answer this question by looking "
            "at the ECG image: where to look, what to measure on the grid, and what it shows. Use only these true "
            "measurements, never refer to them as a list or printout, and end with the answer.\n"
            f"Question: {sample.question.text}\nTrue measurements: {facts_text}\nAnswer: {sample.answer.text}")


def relevant_keys(sample: Sample) -> list[tuple[Measure, str]] | None:
    lead = sample.sample_id.split("__")[-1] if "__" in sample.sample_id else ""
    if sample.task in (Task.interval, Task.amplitude):
        return [(sample.answer.measure, lead if sample.task is Task.amplitude else "")]
    if sample.task is Task.comparison:
        measure = Measure(sample.question.template_id.removeprefix("comparison_").removesuffix("_v1"))
        return [(measure, lead if measure is Measure.st else "")]
    if sample.task in (Task.rate, Task.count):
        return [(Measure.rr, "")]
    if sample.task is Task.diagnosis:
        return None
    return []


def record_measurements(sample: Sample, table: dict) -> list[tuple[float, str]]:
    record = table.get(int(sample.source.record_id), {})
    keys = relevant_keys(sample)
    if keys is None:
        keys = sorted((k for k in record if k[1] == ""), key=lambda k: k[0].value)
    out = []
    for key in keys:
        if key in record:
            unit = MEASURES[key[0]].unit
            out.append((round(record[key], 2) if unit is Unit.mV else float(round(record[key])), unit.value))
    return out


def gemini_variants(sample: Sample, table: dict) -> dict:
    measurements = record_measurements(sample, table)
    out = {"sample_id": sample.sample_id, "task": sample.task.value}
    try:
        rephrased = generate("rephrase", rephrase_prompt(sample.question.text))
        out["rephrase"], out["rephrase_problems"] = rephrased, rephrase_problems(sample.question.text, rephrased)
        reasoning = generate("reasoning", reasoning_prompt(sample, measurements))
        out["reasoning"], out["reasoning_problems"] = reasoning, reasoning_problems(sample, reasoning, measurements)
    except urllib.error.HTTPError as e:
        out["error"] = f"HTTP {e.code}"
    return out


def with_gemini(sample: Sample, result: dict) -> list[Sample]:
    out = []
    if not result.get("rephrase_problems", ["missing"]):
        q = sample.question.model_copy(update={"text": result["rephrase"], "wording": Wording.gemini_rephrase})
        out.append(sample.model_copy(update={"sample_id": sample.sample_id + "__gr", "question": q, "group": None}))
    if not result.get("reasoning_problems", ["missing"]):
        out.append(sample.model_copy(update={"sample_id": sample.sample_id + "__rs", "group": None,
                                             "reasoning": Reasoning(text=result["reasoning"], origin="gemini")}))
    return out


def spend_summary(cache: Path = CACHE) -> dict:
    path = cache / "spend.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        k = [r for r in rows if r["kind"] == kind]
        out[kind] = {"calls": len(k), "usd": round(sum(r["usd"] for r in k), 4),
                     "usd_per_1k_calls": round(1000 * sum(r["usd"] for r in k) / len(k), 3)}
    return out


def main() -> None:
    from pipeline.build import SAMPLES, load_measurements, write_samples
    from pipeline.validate import validate_paths

    ap = argparse.ArgumentParser(description="Rephrase questions and write reasoning with Gemini, then filter.")
    ap.add_argument("--samples", type=Path, default=SAMPLES / "perception_check" / "samples.jsonl")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    pool = [Sample.model_validate_json(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line]
    chosen = random.Random(args.seed).sample(pool, min(args.n, len(pool)))
    table = load_measurements()
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda s: gemini_variants(s, table), chosen))
    out_dir = args.samples.parent
    lines = [json.dumps(r) + "\n" for r in results]
    (out_dir / "gemini_results.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    accepted = [v for s, r in zip(chosen, results) for v in with_gemini(s, r)]
    write_samples(accepted, out_dir / "gemini_samples.jsonl")
    issues = validate_paths([out_dir / "gemini_samples.jsonl"])
    for kind in ("rephrase", "reasoning"):
        done = [r for r in results if kind in r]
        ok = [r for r in done if not r[f"{kind}_problems"]]
        print(f"{kind}: {len(ok)}/{len(done)} pass ({len(ok) / max(1, len(done)):.1%})")
    print("errors:", Counter(r["error"] for r in results if "error" in r))
    print("accepted samples:", len(accepted), "| validator issues:", len(issues))
    for i in issues[:10]:
        print(i)
    print("spend:", json.dumps(spend_summary()))


if __name__ == "__main__":
    main()
