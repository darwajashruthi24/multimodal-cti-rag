"""Step 2: Multimodal CTI RAG with Contextual Retrieval + Corrective RAG (CRAG)."""
import base64
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from rank_bm25 import BM25Okapi

from ioc_utils import extract_iocs, merge_iocs

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

IDX_DIR = Path("data/index")
RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_UPPER = 0.60
DEFAULT_LOWER = 0.20
DEFAULT_TEXT_MIN = 0.25
DEFAULT_IMG_MIN = 0.25
REFUSAL_MSG = "Not found in the indexed reports."
CITE_RE = re.compile(r"\b[TI]\d+\b")


def tok(s: str) -> list[str]:
    """Tokenize text/CTI terms (preserving CVEs, hashes, IPs, domains) for BM25."""
    return re.findall(r"[a-z0-9][a-z0-9._\-:/]*", (s or "").lower())


def split_sentences(text: str) -> list[str]:
    """Split a chunk into meaningful sentences (>= 20 chars) for CRAG refinement."""
    normalized = re.sub(r"\s+", " ", text or "").strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if len(s.strip()) > 20]
    return sents if sents else ([normalized] if normalized else [])


def list_ollama_models(base_url: str = "http://localhost:11434/v1") -> list[str]:
    """Query local Ollama server for available models; returns empty list if unreachable."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        resp = requests.get(f"{root}/api/tags", timeout=1.5)
        if resp.ok:
            return [m["name"] for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        pass
    return []


def _image_to_data_url(img: Image.Image | str | Path, max_side: int = 768) -> str:
    """Convert PIL image or file path into a base64 PNG data URL for Vision LLMs."""
    if isinstance(img, (str, Path)):
        pil = Image.open(img).convert("RGB")
    else:
        pil = img.convert("RGB")
    w, h = pil.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        pil = pil.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class MultimodalRetriever:
    """Contextual Multimodal Retriever + Corrective RAG (CRAG) evaluator."""

    def __init__(
        self,
        idx_dir: str | Path = IDX_DIR,
        bge_model=None,
        clip_model=None,
        ocr_engine=None,
        reranker_model=None,
    ):
        self.idx_dir = Path(idx_dir)
        meta_path = self.idx_dir / "index_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Index not found at {self.idx_dir}. Run `python prepare_data.py` first."
            )

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ctx_path = self.idx_dir / "chunks_ctx.jsonl"
        chunks_file = ctx_path if ctx_path.exists() else (self.idx_dir / "text_chunks.jsonl")
        self.text_chunks: list[dict] = [
            json.loads(l) for l in open(chunks_file, encoding="utf-8")
        ]
        self.image_items: list[dict] = [
            json.loads(l)
            for l in open(self.idx_dir / "image_items.jsonl", encoding="utf-8")
        ]

        self.text_bge = np.load(self.idx_dir / "text_bge.npy")
        self.img_bge = np.load(self.idx_dir / "image_ocr_bge.npy")
        self.text_clip = np.load(self.idx_dir / "text_clip.npy")
        self.img_clip = np.load(self.idx_dir / "image_clip.npy")

        # Contextual BM25: uses `index_text` when available, else text + metadata
        self.bm25_text = (
            BM25Okapi([
                tok(c.get("index_text") or (c["text"] + " " + c.get("apt_group", "") + " " + c.get("title", "")))
                for c in self.text_chunks
            ])
            if self.text_chunks
            else None
        )
        self.bm25_img = (
            BM25Okapi([
                tok(f"{r.get('apt_group', '')} {r.get('title', '')} {r.get('ocr_text', '')} {r.get('page_context', '')}")
                for r in self.image_items
            ])
            if self.image_items
            else None
        )

        self._bge = bge_model
        self._clip = clip_model
        self._ocr = ocr_engine
        self._reranker = reranker_model

    @property
    def bge(self):
        if self._bge is None:
            from sentence_transformers import SentenceTransformer
            self._bge = SentenceTransformer(self.meta.get("text_embed_model", "BAAI/bge-small-en-v1.5"))
        return self._bge

    @property
    def clip(self):
        if self._clip is None:
            from sentence_transformers import SentenceTransformer
            self._clip = SentenceTransformer(self.meta.get("clip_model", "clip-ViT-B-32"))
        return self._clip

    @property
    def ocr(self):
        if self._ocr is None:
            from prepare_data import get_ocr_engine
            self._ocr = get_ocr_engine()
        return self._ocr

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANKER_MODEL)
        return self._reranker

    def extract_query_image_ocr(self, query_image: Image.Image) -> str:
        from prepare_data import run_ocr
        return run_ocr(self.ocr, query_image)

    def query_is_meaningful(self, question: str) -> tuple[bool, float]:
        """Reject gibberish queries whose tokens rarely appear in the corpus vocabulary."""
        toks = tok(question)
        if not toks or self.bm25_text is None:
            return False, 0.0
        vocab = self.bm25_text.idf
        known = sum(1 for t in toks if t in vocab)
        ratio = known / len(toks)
        return ratio >= 0.5, round(ratio, 3)

    def _allowed_mask(self, items: list[dict], apt_filter: str | None, year_filter: str | None) -> np.ndarray | None:
        if not items:
            return None
        if (not apt_filter or apt_filter == "All") and (not year_filter or year_filter == "All"):
            return None
        mask = np.ones(len(items), dtype=bool)
        if apt_filter and apt_filter != "All":
            mask &= np.array([r.get("apt_group") == apt_filter for r in items], dtype=bool)
        if year_filter and year_filter != "All":
            mask &= np.array([str(r.get("year", "")) == str(year_filter) for r in items], dtype=bool)
        return mask

    @staticmethod
    def _top_ranked(scores: np.ndarray, mask: np.ndarray | None, n: int) -> list[int]:
        if len(scores) == 0:
            return []
        s = scores.astype(np.float32).copy()
        if mask is not None:
            s[~mask] = -1e9
        valid_count = int(mask.sum()) if mask is not None else len(s)
        if valid_count == 0:
            return []
        take = min(n, valid_count)
        return [int(i) for i in np.argsort(-s)[:take] if s[i] > -1e8]

    def search(
        self,
        query_text: str = "",
        query_image: Image.Image | None = None,
        k_text: int = 5,
        k_images: int = 4,
        mode: str = "hybrid",
        apt_filter: str | None = None,
        year_filter: str | None = None,
    ) -> dict:
        """Search both text chunks and extracted images using text, an image, or both."""
        query_text = (query_text or "").strip()
        query_image_ocr = ""
        if query_image is not None:
            query_image_ocr = self.extract_query_image_ocr(query_image)

        combined_text_query = " ".join(p for p in [query_text, query_image_ocr] if p).strip()

        t_mask = self._allowed_mask(self.text_chunks, apt_filter, year_filter)
        i_mask = self._allowed_mask(self.image_items, apt_filter, year_filter)

        q_bge = None
        if combined_text_query and mode in ("hybrid", "dense"):
            q_bge = np.asarray(self.bge.encode([combined_text_query], normalize_embeddings=True)[0], dtype=np.float32)

        q_clip_txt = None
        if query_text and mode in ("hybrid", "visual"):
            q_clip_txt = np.asarray(self.clip.encode([query_text], normalize_embeddings=True)[0], dtype=np.float32)

        q_clip_img = None
        if query_image is not None:
            q_clip_img = np.asarray(self.clip.encode([query_image.convert("RGB")], normalize_embeddings=True)[0], dtype=np.float32)

        # ── 1. Retrieve Text Chunks ───────────────────────────────────────────
        text_scores_rrf: dict[int, float] = {}
        text_reasons: dict[int, list[str]] = {}

        def add_text_rank(ranked: list[int], tag: str, weight: float = 1.0):
            for rank, idx in enumerate(ranked):
                text_scores_rrf[idx] = text_scores_rrf.get(idx, 0.0) + weight / (60.0 + rank)
                text_reasons.setdefault(idx, [])
                if tag not in text_reasons[idx]:
                    text_reasons[idx].append(tag)

        if self.text_chunks and k_text > 0:
            if combined_text_query and mode in ("hybrid", "bm25") and self.bm25_text is not None:
                bm_s = np.asarray(self.bm25_text.get_scores(tok(combined_text_query)), dtype=np.float32)
                top_bm = [i for i in self._top_ranked(bm_s, t_mask, 60) if bm_s[i] > 0 or mode == "bm25"]
                add_text_rank(top_bm, "BM25", weight=1.0)

            if q_bge is not None and len(self.text_bge):
                bge_s = self.text_bge @ q_bge
                add_text_rank(self._top_ranked(bge_s, t_mask, 60), "BGE-Text", weight=1.1)

            if q_clip_img is not None and len(self.text_clip):
                clip_ts = self.text_clip @ q_clip_img
                add_text_rank(self._top_ranked(clip_ts, t_mask, 60), "CLIP-Image→Text", weight=1.0)

            if q_clip_txt is not None and mode == "visual" and len(self.text_clip):
                clip_ts = self.text_clip @ q_clip_txt
                add_text_rank(self._top_ranked(clip_ts, t_mask, 60), "CLIP-Text", weight=1.0)

        # Boost candidate chunks whose indexed apt_group explicitly appears in the query
        q_toks = set(tok(combined_text_query))
        matched_groups = {
            c.get("apt_group")
            for c in self.text_chunks
            if c.get("apt_group") and c["apt_group"].lower() in q_toks
        }
        if matched_groups:
            g_mask = np.array([c.get("apt_group") in matched_groups for c in self.text_chunks], dtype=bool)
            if t_mask is not None:
                g_mask &= t_mask
            if q_bge is not None and len(self.text_bge):
                add_text_rank(self._top_ranked(self.text_bge @ q_bge, g_mask, 20), "APT-Match", weight=1.5)
            for idx in list(text_scores_rrf):
                if g_mask[idx]:
                    text_scores_rrf[idx] += 0.02
                    if "APT-Match" not in text_reasons[idx]:
                        text_reasons[idx].append("APT-Match")

        top_text_ids = sorted(text_scores_rrf, key=text_scores_rrf.get, reverse=True)[:k_text]
        text_hits = []
        for idx in top_text_ids:
            rec = dict(self.text_chunks[idx])
            rec["score"] = round(float(text_scores_rrf[idx]), 5)
            rec["matched_via"] = text_reasons.get(idx, [])
            text_hits.append(rec)

        # ── 2. Retrieve Extracted Images ──────────────────────────────────────
        img_scores_rrf: dict[int, float] = {}
        img_reasons: dict[int, list[str]] = {}
        clip_raw: np.ndarray | None = None

        def add_img_rank(ranked: list[int], tag: str, weight: float = 1.0):
            for rank, idx in enumerate(ranked):
                img_scores_rrf[idx] = img_scores_rrf.get(idx, 0.0) + weight / (60.0 + rank)
                img_reasons.setdefault(idx, [])
                if tag not in img_reasons[idx]:
                    img_reasons[idx].append(tag)

        if self.image_items and k_images > 0:
            if q_clip_img is not None and len(self.img_clip):
                vis_s = self.img_clip @ q_clip_img
                clip_raw = vis_s if clip_raw is None else np.maximum(clip_raw, vis_s)
                add_img_rank(self._top_ranked(vis_s, i_mask, 50), "CLIP-Visual-Match", weight=1.3)

            if q_clip_txt is not None and len(self.img_clip):
                vis_ts = self.img_clip @ q_clip_txt
                clip_raw = vis_ts if clip_raw is None else np.maximum(clip_raw, vis_ts)
                add_img_rank(self._top_ranked(vis_ts, i_mask, 50), "CLIP-Text→Image", weight=1.0)
            elif query_text and len(self.img_clip) and mode in ("dense", "bm25"):
                qv_t = np.asarray(self.clip.encode([query_text], normalize_embeddings=True)[0], dtype=np.float32)
                clip_raw = self.img_clip @ qv_t

            if q_bge is not None and len(self.img_bge):
                ocr_bge_s = self.img_bge @ q_bge
                add_img_rank(self._top_ranked(ocr_bge_s, i_mask, 50), "BGE-OCR+Ctx", weight=1.0)

            if combined_text_query and mode in ("hybrid", "bm25") and self.bm25_img is not None:
                bm_is = np.asarray(self.bm25_img.get_scores(tok(combined_text_query)), dtype=np.float32)
                top_bm_i = [i for i in self._top_ranked(bm_is, i_mask, 50) if bm_is[i] > 0 or mode == "bm25"]
                add_img_rank(top_bm_i, "BM25-OCR", weight=0.9)

        top_img_ids = sorted(img_scores_rrf, key=img_scores_rrf.get, reverse=True)[:k_images]
        image_hits = []
        for idx in top_img_ids:
            rec = dict(self.image_items[idx])
            rec["score"] = round(float(img_scores_rrf[idx]), 5)
            rec["clip_score"] = round(float(clip_raw[idx]), 4) if clip_raw is not None else 0.0
            rec["matched_via"] = img_reasons.get(idx, [])
            image_hits.append(rec)

        all_evidence = text_hits + image_hits
        iocs = merge_iocs(all_evidence)
        if query_image_ocr:
            q_iocs = extract_iocs(query_image_ocr)
            for k, vals in q_iocs.items():
                existing = iocs.setdefault(k, [])
                seen = {v.lower() for v in existing}
                for v in vals:
                    if v.lower() not in seen:
                        existing.append(v)

        return {
            "text_hits": text_hits,
            "image_hits": image_hits,
            "query_image_ocr": query_image_ocr,
            "iocs": iocs,
        }

    def _score_chunks(self, query: str, hits: list[dict]) -> list[float]:
        if not query or not hits:
            return []
        pairs = [
            (query, f"[{h.get('apt_group', '')} | {h.get('year', '')} | {h.get('title', '')}]\n{h['text']}")
            for h in hits
        ]
        return [float(s) for s in self.reranker.predict(pairs)]

    def refine(self, query: str, hits: list[dict], keep: int = 8, max_chunks: int = 3) -> list[dict]:
        """CRAG Knowledge Refinement: decompose top chunks into sentences and keep top strips."""
        top_hits = sorted(hits, key=lambda h: h.get("rerank_score", h.get("score", 0.0)), reverse=True)[:max_chunks]
        strips: list[tuple[dict, str]] = [
            (h, s) for h in top_hits for s in split_sentences(h["text"])
        ][:24]
        if not strips:
            return []
        pairs = [
            (query, f"[{h.get('apt_group', '')} | {h.get('title', '')}]\n{s}")
            for h, s in strips
        ]
        scores = [float(sc) for sc in self.reranker.predict(pairs)]
        best = sorted(zip(scores, strips), key=lambda x: -x[0])[:keep]
        refined = []
        for sc, (h, s) in best:
            rec = dict(h)
            rec["full_text"] = h["text"]
            rec["text"] = s
            rec["rerank_score"] = round(sc, 4)
            rec["iocs"] = extract_iocs(s)
            refined.append(rec)
        return refined

    @staticmethod
    def rewrite_query(
        q: str,
        model: str = "llama3:8b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
    ) -> str:
        """CRAG Ambiguous action: rewrite query into a precise CTI search query."""
        try:
            from openai import OpenAI
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=25.0)
            r = client.chat.completions.create(
                model=model,
                temperature=0,
                max_tokens=60,
                messages=[{
                    "role": "user",
                    "content": (
                        "Rewrite this as a precise cyber-threat-intelligence search query "
                        "(actor, malware, technique names). Query only.\n" + q
                    ),
                }],
            )
            rewritten = r.choices[0].message.content.strip().strip('"')
            return rewritten or q
        except Exception:
            return q

    def crag_retrieve(
        self,
        query_text: str = "",
        query_image: Image.Image | None = None,
        k_text: int = 5,
        k_images: int = 4,
        mode: str = "hybrid",
        apt_filter: str | None = None,
        year_filter: str | None = None,
        upper: float = DEFAULT_UPPER,
        lower: float = DEFAULT_LOWER,
        img_min: float = DEFAULT_IMG_MIN,
        keep_strips: int = 8,
        allow_rewrite: bool = True,
        rewrite_model: str = "llama3:8b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
    ) -> dict:
        """Corrective RAG (CRAG): Correct -> refine; Incorrect -> refuse; Ambiguous -> rewrite + merge + refine."""
        q_clean = (query_text or "").strip()
        raw = self.search(
            query_text=q_clean,
            query_image=query_image,
            k_text=k_text,
            k_images=k_images,
            mode=mode,
            apt_filter=apt_filter,
            year_filter=year_filter,
        )
        hits = raw["text_hits"]
        img_hits = raw["image_hits"]
        q_ocr = raw["query_image_ocr"]

        vocab_ratio = 1.0
        if q_clean:
            ok_vocab, vocab_ratio = self.query_is_meaningful(q_clean)
            if not ok_vocab:
                return {
                    "action": "incorrect",
                    "evidence": [],
                    "raw_hits": [],
                    "image_hits": [],
                    "query_image_ocr": q_ocr,
                    "iocs": {},
                    "crag_info": {
                        "action": "incorrect",
                        "rejected": True,
                        "stage": "vocab_gate",
                        "conf": 0.0,
                        "vocab_ratio": vocab_ratio,
                        "rewritten_query": None,
                        "reason": f"Only {vocab_ratio:.0%} of query terms exist in corpus (< 50%).",
                    },
                }

        eval_q = q_clean if q_clean else (q_ocr or "").strip()[:300]
        scores = self._score_chunks(eval_q, hits)
        for h, sc in zip(hits, scores):
            h["rerank_score"] = round(sc, 4)
        conf = round(max(scores), 4) if scores else 0.0
        rewritten_query = None

        if conf >= upper:
            action = "correct"
            evidence = self.refine(eval_q, hits, keep=keep_strips)
        elif conf < lower:
            action = "incorrect"
            evidence = []
        else:
            action = "ambiguous"
            merged_hits = {h["chunk_id"]: h for h in hits}
            merged_imgs = {im["image_id"]: im for im in img_hits}
            if allow_rewrite and q_clean:
                rewritten_query = self.rewrite_query(
                    q_clean, model=rewrite_model, base_url=base_url, api_key=api_key
                )
                if rewritten_query and rewritten_query.lower() != q_clean.lower():
                    res2 = self.search(
                        query_text=rewritten_query,
                        query_image=query_image,
                        k_text=k_text,
                        k_images=k_images,
                        mode=mode,
                        apt_filter=apt_filter,
                        year_filter=year_filter,
                    )
                    for h in res2["text_hits"]:
                        merged_hits.setdefault(h["chunk_id"], h)
                    for im in res2["image_hits"]:
                        merged_imgs.setdefault(im["image_id"], im)

            candidate_hits = list(merged_hits.values())
            scores2 = self._score_chunks(eval_q, candidate_hits)
            for h, sc in zip(candidate_hits, scores2):
                h["rerank_score"] = round(sc, 4)
            conf = round(max(scores2), 4) if scores2 else conf
            img_hits = list(merged_imgs.values())
            evidence = self.refine(eval_q, candidate_hits, keep=keep_strips)

        if action == "incorrect":
            kept_imgs = []
        else:
            good_reports = {h["doc_id"] for h in evidence}
            if query_image is not None and not q_clean:
                kept_imgs = [
                    im for im in img_hits
                    if im.get("clip_score", 0.0) >= img_min
                    and (im["doc_id"] in good_reports or im.get("clip_score", 0.0) >= 0.72)
                ]
            else:
                kept_imgs = [
                    im for im in img_hits
                    if im.get("clip_score", 0.0) >= img_min and im["doc_id"] in good_reports
                ]

        iocs = merge_iocs(evidence + kept_imgs) if action != "incorrect" else {}
        if q_ocr and action != "incorrect":
            for k_ioc, vals_ioc in extract_iocs(q_ocr).items():
                bucket = iocs.setdefault(k_ioc, [])
                seen_ioc = {v.lower() for v in bucket}
                for v_ioc in vals_ioc:
                    if v_ioc.lower() not in seen_ioc:
                        bucket.append(v_ioc)

        return {
            "action": action,
            "evidence": evidence,
            "raw_hits": hits,
            "image_hits": kept_imgs,
            "query_image_ocr": q_ocr,
            "iocs": iocs,
            "crag_info": {
                "action": action,
                "rejected": action == "incorrect",
                "stage": f"crag_{action}",
                "conf": conf,
                "vocab_ratio": vocab_ratio,
                "rewritten_query": rewritten_query,
                "reason": (
                    f"CRAG={action.upper()} (conf={conf:.3f}, upper={upper:.2f}, lower={lower:.2f}, "
                    f"{len(evidence)} strips, {len(kept_imgs)} images)"
                ),
            },
        }

    def gate(
        self,
        query_text: str,
        text_hits: list[dict],
        image_hits: list[dict],
        query_image: Image.Image | None = None,
        query_image_ocr: str = "",
        text_min: float = DEFAULT_TEXT_MIN,
        img_min: float = DEFAULT_IMG_MIN,
    ) -> tuple[list[dict], list[dict], dict]:
        """Single-threshold gate kept for compatibility with threshold tuning scripts."""
        q_clean = (query_text or "").strip()
        vocab_ratio = 1.0
        if q_clean:
            ok_vocab, vocab_ratio = self.query_is_meaningful(q_clean)
            if not ok_vocab:
                return [], [], {
                    "rejected": True,
                    "stage": "vocab_gate",
                    "reason": f"Only {vocab_ratio:.0%} of query terms exist in the corpus (< 50%).",
                    "vocab_ratio": vocab_ratio,
                    "max_rerank": 0.0,
                }

        rerank_q = q_clean if q_clean else (query_image_ocr or "").strip()[:300]
        kept: list[dict] = []
        max_rerank = 0.0

        if rerank_q and text_hits:
            scores = self._score_chunks(rerank_q, text_hits)
            max_rerank = round(max(scores), 4)
            for h, s in sorted(zip(text_hits, scores), key=lambda x: x[1], reverse=True):
                if s >= text_min:
                    kept.append({**h, "rerank_score": round(s, 4)})

        good_reports = {h["doc_id"] for h in kept}
        if query_image is not None and not q_clean:
            imgs = [
                im for im in image_hits
                if im.get("clip_score", 0.0) >= img_min
                and (im["doc_id"] in good_reports or im.get("clip_score", 0.0) >= 0.72)
            ]
        else:
            imgs = [
                im for im in image_hits
                if im.get("clip_score", 0.0) >= img_min and im["doc_id"] in good_reports
            ]

        if not kept and not imgs:
            return [], [], {
                "rejected": True,
                "stage": "reranker_gate",
                "reason": f"Max reranker score {max_rerank:.3f} < TEXT_MIN ({text_min:.2f}).",
                "vocab_ratio": vocab_ratio,
                "max_rerank": max_rerank,
            }

        return kept, imgs, {
            "rejected": False,
            "stage": "passed",
            "reason": f"Passed gate (max_rerank={max_rerank:.3f}, kept {len(kept)} text, {len(imgs)} images).",
            "vocab_ratio": vocab_ratio,
            "max_rerank": max_rerank,
        }


SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. "
    "Answer ONLY from the numbered evidence ([T1], [T2], ... and [I1], [I2], ...) and cite each claim like [T1] or [I1]. "
    "If the evidence answers only part of the question, answer that part and state which part is not covered. "
    'Reply exactly "Not found in the indexed reports." ONLY if none of the evidence is relevant.'
)


class MultimodalGenerator:
    """OpenAI-compatible LLM/VLM generator with partial-answer + citation support."""

    def __init__(
        self,
        model: str = "llama3:8b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
    ):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def answer(
        self,
        question: str,
        text_hits: list[dict],
        image_hits: list[dict],
        query_image: Image.Image | None = None,
        query_image_ocr: str = "",
        use_vision: bool = False,
        max_tokens: int = 384,
    ) -> str:
        if not text_hits and not image_hits:
            return REFUSAL_MSG

        sections = []
        if query_image_ocr:
            sections.append(f"[Uploaded Query Image OCR]\n{query_image_ocr[:600]}")

        if text_hits:
            t_blocks = [
                f"[T{i}] ({c.get('apt_group')} | {c.get('year')} | {c.get('title')} | p.{c.get('page')})\n{c['text'][:550]}"
                for i, c in enumerate(text_hits, 1)
            ]
            sections.append("### Retrieved Text Passages\n" + "\n\n".join(t_blocks))

        if image_hits:
            i_blocks = []
            for i, im in enumerate(image_hits, 1):
                ocr_part = im.get("ocr_text") or "(no OCR text detected)"
                ctx_part = im.get("page_context") or ""
                i_blocks.append(
                    f"[I{i}] ({im.get('apt_group')} | {im.get('year')} | {im.get('title')} | p.{im.get('page')})\n"
                    f"Image OCR: {ocr_part[:450]}\n"
                    f"Page context: {ctx_part[:250]}"
                )
            sections.append("### Retrieved Report Images & OCR\n" + "\n\n".join(i_blocks))

        context_str = "\n\n".join(sections)
        user_prompt = (
            f"{context_str}\n\n"
            f"### Analyst Question\n{question or 'Analyze the uploaded image and summarize matching threat intelligence, APT attribution, TTPs, and IOCs.'}\n\n"
            f"### Answer:"
        )

        if use_vision:
            content: list[dict] = [{"type": "text", "text": user_prompt}]
            if query_image is not None:
                content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(query_image)}})
            for im in image_hits[:3]:
                p = Path(im["image_path"])
                if p.exists():
                    content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(p)}})
            user_message = {"role": "user", "content": content}
        else:
            user_message = {"role": "user", "content": user_prompt}

        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                user_message,
            ],
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()
