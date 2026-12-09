"""Retrieval evaluation: does the right page appear in the top-k results?

Usage:
    python -m documind.evaluate --pdf sample_docs/model_evaluation_notes.pdf --questions eval/questions.example.json

Question file format: [{"question": "...", "source": "file.pdf", "page": 2}, ...]
Reports Hit@k and MRR for dense, keyword and hybrid retrieval.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List

from .config import SETTINGS
from .ingest import ingest_pdf
from .models import get_embeddings
from .retriever import Retriever
from .store import Library


def evaluate(retriever_factory, items: List[dict], ks=(1, 3, 5), modes=Retriever.MODES) -> Dict[str, dict]:
    report = {}
    for mode in modes:
        retriever = retriever_factory(mode)
        hits = {k: 0 for k in ks}
        rr_total = 0.0
        for item in items:
            results = retriever.retrieve(item["question"])
            rank = next((i for i, d in enumerate(results, start=1)
                         if d.metadata["source"] == item["source"] and d.metadata["page"] == item["page"]), None)
            if rank:
                rr_total += 1.0 / rank
                for k in ks:
                    hits[k] += rank <= k
        n = max(len(items), 1)
        report[mode] = {**{f"hit@{k}": round(hits[k] / n, 3) for k in ks}, "mrr": round(rr_total / n, 3), "n": len(items)}
    return report


def to_markdown(report: Dict[str, dict]) -> str:
    cols = [c for c in next(iter(report.values())) if c != "n"]
    lines = ["| mode | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for mode, row in report.items():
        lines.append(f"| {mode} | " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", nargs="+", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    library = Library(get_embeddings(), persist=False)
    for path in args.pdf:
        data = Path(path).read_bytes()
        _, _, chunks = ingest_pdf(data, Path(path).name)
        library.add(chunks)
    items = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    report = evaluate(lambda m: Retriever(library, mode=m, top_k=args.top_k, fetch_k=SETTINGS.fetch_k), items)
    print(to_markdown(report))


if __name__ == "__main__":
    main()
