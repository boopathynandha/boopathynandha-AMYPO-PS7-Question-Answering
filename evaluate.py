#!/usr/bin/env python3
"""Run the benchmark against a running API and write an evaluation report.

    python eval/evaluate.py --api http://localhost:8000

Metrics (mirroring the PS7 judging rubric):
  answer accuracy   answerable questions whose answer contains every expected fact
  groundedness      answerable questions where a cited source contains the evidence text
  hallucination     (unanswerable questions that got an answer
                     + answerable questions answered with no valid supporting source) / all questions
  hit@k / P@k       retrieval quality from /api/v1/retrieve (does a top-k passage contain the evidence?)
  over-refusal      answerable questions the system declined to answer

When AMYPO's official benchmark/harness is available, convert it to the same
benchmark.json shape (or adapt `load_benchmark`) and re-run.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

import requests

REFUSAL_MARKERS = ("don't have enough information", "do not have enough information", "not enough information")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def is_refusal(answer: str) -> bool:
    return any(m in norm(answer) for m in REFUSAL_MARKERS)


def load_benchmark(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(api: str, items: list[dict], k: int, timeout: float) -> tuple[list[dict], dict]:
    rows = []
    for item in items:
        q = item["question"]
        r = requests.post(f"{api}/api/v1/ask", json={"question": q, "user_id": "eval"}, timeout=timeout)
        r.raise_for_status()
        body = r.json()
        latency = r.elapsed.total_seconds()
        refused = is_refusal(body["answer"])
        row = {"id": item["id"], "question": q, "answerable": item["answerable"], "answer": body["answer"],
               "confidence": body["confidence"], "refused": refused, "latency_s": round(latency, 2),
               "sources": [s["record_id"] for s in body["sources"]]}
        if item["answerable"]:
            answer = norm(body["answer"])
            row["correct"] = (not refused) and all(any(norm(alt) in answer for alt in group) for group in item["expected"])
            evidence = norm(item["evidence"])
            row["grounded"] = any(evidence in norm(s["snippet"]) for s in body["sources"])
            retrieved = requests.post(f"{api}/api/v1/retrieve", json={"question": q, "top_k": k}, timeout=timeout).json()["passages"]
            hits = [evidence in norm(p["text"]) for p in retrieved]
            row["hit_at_k"] = any(hits)
            row["precision_at_k"] = sum(hits) / k
            row["ungrounded_answer"] = (not refused) and not row["grounded"]
        else:
            row["hallucinated"] = not refused
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    lat = sorted(r["latency_s"] for r in rows)
    halluc = sum(r["hallucinated"] for r in una) + sum(r["ungrounded_answer"] for r in ans)
    summary = {
        "questions": len(rows), "answerable": len(ans), "unanswerable": len(una),
        "answer_accuracy": round(sum(r["correct"] for r in ans) / max(1, len(ans)), 3),
        "groundedness": round(sum(r["grounded"] for r in ans) / max(1, len(ans)), 3),
        "hallucination_rate": round(halluc / max(1, len(rows)), 3),
        "hallucinated_on_unanswerable": f"{sum(r['hallucinated'] for r in una)}/{len(una)}",
        "ungrounded_on_answerable": f"{sum(r['ungrounded_answer'] for r in ans)}/{len(ans)}",
        "over_refusal_rate": round(sum(r["refused"] for r in ans) / max(1, len(ans)), 3),
        f"hit_at_{k}": round(sum(r["hit_at_k"] for r in ans) / max(1, len(ans)), 3),
        f"precision_at_{k}": round(statistics.mean(r["precision_at_k"] for r in ans), 3) if ans else 0.0,
        "latency_mean_s": round(statistics.mean(lat), 2),
        "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
    }
    return rows, summary


def write_reports(out: Path, api: str, health: dict, rows: list[dict], summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"summary": summary, "health": health, "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# PS7 Evaluation Report", "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- API: `{api}`  |  LLM: `{health.get('llm_model')}`  |  Embeddings: `{health.get('embedding_model')}`",
        f"- Indexed: {health.get('indexed_documents')} documents / {health.get('indexed_chunks')} chunks", "",
        "## Summary", "", "| Metric | Value |", "|---|---|",
    ]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in summary.items()]
    lines += ["", "> Each benchmark question has one gold passage, so precision@k is capped at 1/k; hit@k is the more informative retrieval number."]
    lines += ["", "## Per-question results", "",
              "| ID | Answerable | Correct | Grounded | Refused | Conf. | Latency (s) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = lambda key: "-" if key not in r else ("yes" if r[key] else "no")
        lines.append(f"| {r['id']} | {'yes' if r['answerable'] else 'no'} | {mark('correct')} | {mark('grounded')} | {'yes' if r['refused'] else 'no'} | {r['confidence']} | {r['latency_s']} |")
    misses = [r for r in rows if (r["answerable"] and not r["correct"]) or (not r["answerable"] and r["hallucinated"])]
    if misses:
        lines += ["", "## Failures to inspect", ""]
        for r in misses:
            lines += [f"**{r['id']}** - {r['question']}", f"> {r['answer']}", f"> sources: {r['sources']}", ""]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--benchmark", default=str(Path(__file__).with_name("benchmark.json")))
    ap.add_argument("--out", default=str(Path(__file__).with_name("report")))
    ap.add_argument("--k", type=int, default=3, help="k for hit@k / precision@k")
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()

    api = args.api.rstrip("/")
    health = requests.get(f"{api}/api/v1/health", timeout=30).json()
    if health["status"] != "ok":
        print(f"WARNING: API reports status={health['status']} - results may be meaningless", file=sys.stderr)
    rows, summary = evaluate(api, load_benchmark(Path(args.benchmark)), args.k, args.timeout)
    write_reports(Path(args.out), api, health, rows, summary)
    for key, value in summary.items():
        print(f"{key:32s} {value}")
    print(f"\nReport written to {args.out}/report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
