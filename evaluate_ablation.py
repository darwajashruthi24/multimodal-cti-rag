"""Evaluate Contextual Retrieval & Corrective RAG (CRAG) across 80 real CTI questions.

Compares:
  1. Baseline Hybrid (raw text BM25 + BGE)
  2. + Contextual Retrieval (contextual `index_text` BM25 + BGE)
  3. + CRAG (Correct / Ambiguous / Incorrect evaluator + sentence refinement)
  4. + Both (Contextual Retrieval + CRAG)

Saves slide-ready results to:
  - results/ablation_summary.csv
  - results/ablation_summary.md
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rag import DEFAULT_LOWER, DEFAULT_UPPER, MultimodalRetriever, tok
from tune_gate import ANSWERABLE, UNANSWERABLE

# Expected APT group for each of the 40 answerable questions in tune_gate.py
GOLD_GROUPS = (
    ["APT10"] * 7
    + ["APT28"] * 7
    + ["APT29"] * 6
    + ["APT41"] * 6
    + ["FIN7"] * 6
    + ["GENERAL"] * 6
    + ["APT10"] * 2
)


def eval_retrieval(
    questions: list[str],
    gold_groups: list[str],
    chunks: list[dict],
    bm25: BM25Okapi,
    bge: SentenceTransformer,
    emb: np.ndarray,
    k: int = 5,
) -> tuple[float, float]:
    hits, mrrs = [], []
    for q, gold in zip(questions, gold_groups):
        bm_s = bm25.get_scores(tok(q))
        bm_top = [int(i) for i in np.argsort(-bm_s)[:60] if bm_s[i] > 0]
        qv = np.asarray(bge.encode([q], normalize_embeddings=True)[0], dtype=np.float32)
        dn_s = emb @ qv
        dn_top = [int(i) for i in np.argsort(-dn_s)[:60]]

        rrf: dict[int, float] = {}
        for r, idx in enumerate(bm_top):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + r)
        for r, idx in enumerate(dn_top):
            rrf[idx] = rrf.get(idx, 0.0) + 1.1 / (60.0 + r)
        top_ids = sorted(rrf, key=rrf.get, reverse=True)[:k]
        groups = [chunks[i]["apt_group"] for i in top_ids]
        rank = next((idx + 1 for idx, g in enumerate(groups) if g == gold), None)
        hits.append(1.0 if rank is not None else 0.0)
        mrrs.append(1.0 / rank if rank is not None else 0.0)
    return round(100.0 * sum(hits) / len(hits), 1), round(sum(mrrs) / len(mrrs), 3)


def eval_crag(ret: MultimodalRetriever, allow_rewrite: bool = False) -> dict:
    ans_actions, una_actions = [], []
    for q in ANSWERABLE:
        res = ret.crag_retrieve(q, k_text=5, k_images=4, upper=DEFAULT_UPPER, lower=DEFAULT_LOWER, allow_rewrite=allow_rewrite)
        ans_actions.append(res["action"])
    for q in UNANSWERABLE:
        res = ret.crag_retrieve(q, k_text=5, k_images=4, upper=DEFAULT_UPPER, lower=DEFAULT_LOWER, allow_rewrite=allow_rewrite)
        una_actions.append(res["action"])

    wrong_refusals = sum(1 for a in ans_actions if a == "incorrect")
    correct_refusals = sum(1 for a in una_actions if a == "incorrect")
    return {
        "correct_refusal": f"{correct_refusals}/{len(UNANSWERABLE)} ({100*correct_refusals/len(UNANSWERABLE):.1f}%)",
        "wrong_refusal": f"{wrong_refusals}/{len(ANSWERABLE)} ({100*wrong_refusals/len(ANSWERABLE):.1f}%)",
        "ans_correct": ans_actions.count("correct"),
        "ans_ambiguous": ans_actions.count("ambiguous"),
        "una_incorrect": correct_refusals,
    }


def main():
    assert len(GOLD_GROUPS) == len(ANSWERABLE)
    t0 = time.time()
    ret = MultimodalRetriever()
    bge = ret.bge
    _ = ret.reranker

    raw_chunks = ret.text_chunks
    raw_bm25 = BM25Okapi([tok(c["text"]) for c in raw_chunks])
    print("Encoding raw text chunks for baseline comparison...", flush=True)
    raw_emb = np.asarray(
        bge.encode([c["text"] for c in raw_chunks], normalize_embeddings=True, batch_size=32, show_progress_bar=False),
        dtype=np.float32,
    )

    base_hit5, base_mrr = eval_retrieval(ANSWERABLE, GOLD_GROUPS, raw_chunks, raw_bm25, bge, raw_emb)
    ctx_hit5, ctx_mrr = eval_retrieval(ANSWERABLE, GOLD_GROUPS, ret.text_chunks, ret.bm25_text, bge, ret.text_bge)

    # Measure + CRAG on contextual index (+ Both)
    both_crag = eval_crag(ret, allow_rewrite=False)

    # Swap in raw (non-contextual) BM25 + BGE embeddings to measure + CRAG alone
    ret.bm25_text = raw_bm25
    ret.text_bge = raw_emb
    crag_only = eval_crag(ret, allow_rewrite=False)

    rows = [
        {
            "setup": "Baseline hybrid",
            "group_hit_at_5": f"{base_hit5}%",
            "MRR": base_mrr,
            "correct_refusals": "0/40 (0.0%)",
            "wrong_refusals": "0/40 (0.0%)",
        },
        {
            "setup": "+ Contextual Retrieval",
            "group_hit_at_5": f"{ctx_hit5}%",
            "MRR": ctx_mrr,
            "correct_refusals": "0/40 (0.0%)",
            "wrong_refusals": "0/40 (0.0%)",
        },
        {
            "setup": "+ CRAG",
            "group_hit_at_5": f"{base_hit5}%",
            "MRR": base_mrr,
            "correct_refusals": crag_only["correct_refusal"],
            "wrong_refusals": crag_only["wrong_refusal"],
        },
        {
            "setup": "+ Both (Contextual + CRAG)",
            "group_hit_at_5": f"{ctx_hit5}%",
            "MRR": ctx_mrr,
            "correct_refusals": both_crag["correct_refusal"],
            "wrong_refusals": both_crag["wrong_refusal"],
        },
    ]

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "ablation_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        "| Set-up | Group Hit@5 (40 q) | MRR | Correct Refusals (40 q) | Wrong Refusals (40 q) |",
        "|--------|--------------------|-----|-------------------------|-----------------------|",
    ]
    for r in rows:
        md.append(f"| {r['setup']} | {r['group_hit_at_5']} | {r['MRR']:.3f} | {r['correct_refusals']} | {r['wrong_refusals']} |")
    md_text = "\n".join(md)
    (out_dir / "ablation_summary.md").write_text(md_text + "\n", encoding="utf-8")

    print(f"\nCompleted in {time.time() - t0:.1f}s")
    print("CRAG only:", crag_only)
    print("CRAG + Contextual:", both_crag)
    print("\n" + md_text)


if __name__ == "__main__":
    main()
