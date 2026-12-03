"""Technique 1: Contextual Retrieval (Anthropic, Sept 2024) for Multimodal CTI-RAG.

Generates a 1-2 sentence situating context for each chunk (naming threat actor,
malware, campaign, and section purpose) and stores `context` + `index_text`:
    index_text = context + "\\n" + text

BM25 and BGE embeddings are built from `index_text`, while original `text` and
`chunk_id` remain unchanged for LLM prompts, UI display, and evaluation.

Modes:
  --mode per-chunk   Full Anthropic Contextual Retrieval (1 LLM call per chunk,
                     checkpointed to data/index/chunks_ctx.jsonl so it can resume).
  --mode per-report  Fast mode (1 LLM call per PDF report + page metadata; runs in
                     ~2-3 min on CPU across 12 reports).

Usage:
  python contextualize.py --mode per-report
  python contextualize.py --mode per-chunk --model llama3:8b
"""
import argparse
import collections
import json
import os
import time
from pathlib import Path

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

IDX_DIR = Path("data/index")

CTX_PROMPT = """<document>
{doc}
</document>
Here is a chunk from that threat intelligence report:
<chunk>
{chunk}
</chunk>
Write 1-2 sentences that situate this chunk in the report: name the threat actor, malware or campaign, and what this part describes. Answer only with the context."""

REPORT_PROMPT = """<document>
{doc}
</document>
Write 1-2 concise sentences summarizing this cyber threat intelligence report: name the threat actor / APT group, primary malware or tools, and the main campaign or targets. Answer only with the summary."""


def build_docs_map(chunks: list[dict]) -> dict[str, str]:
    """Reconstruct ordered report text per doc_id from indexed chunks."""
    by_doc: dict[str, list[dict]] = collections.defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)
    docs = {}
    for doc_id, cs in by_doc.items():
        docs[doc_id] = "\n\n".join(c["text"] for c in cs)
    return docs


def add_context(
    chunks: list[dict],
    docs: dict[str, str],
    model: str = "llama3:8b",
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
    checkpoint_path: Path | None = None,
    limit: int = 0,
) -> list[dict]:
    """Anthropic Contextual Retrieval: 1 LLM call per chunk with resume support."""
    client = OpenAI(base_url=base_url, api_key=api_key)

    done_map: dict[str, dict] = {}
    if checkpoint_path and checkpoint_path.exists():
        for line in open(checkpoint_path, encoding="utf-8"):
            row = json.loads(line)
            done_map[row["chunk_id"]] = row

    processed = 0
    out: list[dict] = []
    for i, c in enumerate(chunks, 1):
        cid = c["chunk_id"]
        if cid in done_map and done_map[cid].get("context"):
            c_upd = dict(c)
            c_upd["context"] = done_map[cid]["context"]
            c_upd["index_text"] = c_upd["context"] + "\n" + c_upd["text"]
            out.append(c_upd)
            continue

        if limit > 0 and processed >= limit:
            out.append(dict(c))
            continue

        doc = docs[c["doc_id"]][:6000]
        r = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=80,
            messages=[{"role": "user", "content": CTX_PROMPT.format(doc=doc, chunk=c["text"])}],
        )
        ctx = r.choices[0].message.content.strip()
        c_upd = dict(c)
        c_upd["context"] = ctx
        c_upd["index_text"] = ctx + "\n" + c_upd["text"]
        out.append(c_upd)
        processed += 1

        if checkpoint_path:
            with open(checkpoint_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(c_upd, ensure_ascii=False) + "\n")
        if processed % 10 == 0 or processed == 1:
            print(f"  [contextualize {i}/{len(chunks)}] {cid} -> {ctx[:90]}...", flush=True)

    return out


def add_report_context(
    chunks: list[dict],
    docs: dict[str, str],
    model: str = "llama3:8b",
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
) -> list[dict]:
    """Fast contextualizer: 1 LLM summary per report + chunk metadata -> index_text."""
    client = OpenAI(base_url=base_url, api_key=api_key)
    summaries: dict[str, str] = {}
    doc_ids = sorted(docs)
    for i, doc_id in enumerate(doc_ids, 1):
        excerpt = docs[doc_id][:5000]
        r = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=80,
            messages=[{"role": "user", "content": REPORT_PROMPT.format(doc=excerpt)}],
        )
        summaries[doc_id] = r.choices[0].message.content.strip()
        print(f"  [report {i}/{len(doc_ids)}] {doc_id} -> {summaries[doc_id][:95]}...", flush=True)

    out = []
    for c in chunks:
        c_upd = dict(c)
        rep_ctx = summaries.get(c["doc_id"], "")
        ctx = (
            f"Report: {c.get('title', '')} | Group: {c.get('apt_group', '')} ({c.get('year', '')}) | Page {c.get('page', '')}. "
            f"{rep_ctx}"
        ).strip()
        c_upd["context"] = ctx
        c_upd["index_text"] = ctx + "\n" + c_upd["text"]
        out.append(c_upd)
    return out


def rebuild_contextual_embeddings(chunks: list[dict], idx_dir: Path = IDX_DIR):
    """Save chunks_ctx.jsonl & text_chunks.jsonl and re-encode text_bge.npy from index_text."""
    meta_path = idx_dir / "index_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bge_name = meta.get("text_embed_model", "BAAI/bge-small-en-v1.5")

    with open(idx_dir / "chunks_ctx.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(idx_dir / "text_chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    texts_to_embed = [c.get("index_text") or c["text"] for c in chunks]
    print(f"Re-encoding {len(texts_to_embed)} contextualized chunks with {bge_name}...", flush=True)
    bge = SentenceTransformer(bge_name)
    emb = np.asarray(
        bge.encode(texts_to_embed, normalize_embeddings=True, batch_size=32, show_progress_bar=True),
        dtype=np.float32,
    )
    np.save(idx_dir / "text_bge.npy", emb)

    meta["contextual_retrieval"] = True
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Contextualized index saved!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Add Contextual Retrieval headers to indexed chunks")
    ap.add_argument("--idx-dir", default=str(IDX_DIR))
    ap.add_argument("--mode", choices=["per-report", "per-chunk"], default="per-report")
    ap.add_argument("--model", default="llama3:8b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--api-key", default="ollama")
    ap.add_argument("--limit", type=int, default=0, help="Limit per-chunk LLM calls (0 = all)")
    args = ap.parse_args()

    idx_dir = Path(args.idx_dir)
    chunks = [json.loads(l) for l in open(idx_dir / "text_chunks.jsonl", encoding="utf-8")]
    docs = build_docs_map(chunks)

    t0 = time.time()
    if args.mode == "per-report":
        print(f"Running fast report-level contextualization on {len(docs)} reports ({len(chunks)} chunks)...", flush=True)
        ctx_chunks = add_report_context(chunks, docs, model=args.model, base_url=args.base_url, api_key=args.api_key)
    else:
        ckpt = idx_dir / "chunks_ctx_ckpt.jsonl"
        print(f"Running per-chunk Contextual Retrieval on {len(chunks)} chunks...", flush=True)
        ctx_chunks = add_context(chunks, docs, model=args.model, base_url=args.base_url, api_key=args.api_key, checkpoint_path=ckpt, limit=args.limit)

    rebuild_contextual_embeddings(ctx_chunks, idx_dir=idx_dir)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
