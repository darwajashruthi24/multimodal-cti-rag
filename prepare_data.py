"""Step 1: Multimodal PDF Extraction & Indexing for `chitti24/apt-cti-reports`.

Extracts:
  1. Text chunks per page (sentence-aware sliding window + metadata + IOCs).
  2. Embedded images (filtered for size, aspect ratio, variance, deduplicated).
  3. Scanned-page renders (when a page has little selectable text + images).
  4. RapidOCR text on every kept image + surrounding page context.

Encodes & persists to `data/index/`:
  - text_chunks.jsonl, image_items.jsonl
  - text_bge.npy, image_ocr_bge.npy   (BAAI/bge-small-en-v1.5)
  - text_clip.npy, image_clip.npy     (clip-ViT-B-32 cross-modal)
  - index_meta.json

Usage:
  python prepare_data.py                      # index all downloaded PDFs (incremental)
  python prepare_data.py --max-docs 60        # index up to 60 PDFs balanced across groups
  python prepare_data.py --rebuild            # rebuild index from scratch
"""
import argparse
import collections
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from sentence_transformers import SentenceTransformer

try:
    import winocr
    _HAS_WINOCR = True
except Exception:
    _HAS_WINOCR = False

from ioc_utils import extract_iocs, parse_report_filename

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

RAW_DIR = Path("data/apt_cti_reports")
IMG_DIR = Path("data/extracted_images")
IDX_DIR = Path("data/index")

TEXT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CLIP_MODEL = "clip-ViT-B-32"

MIN_IMG_W = 180
MIN_IMG_H = 140
MIN_IMG_BYTES = 10000
MAX_IMG_SIDE = 1024
OCR_MAX_SIDE = 960
MIN_IMG_STD = 10.0


def clean_text(text: str) -> str:
    """Normalize PDF text whitespace while preserving paragraph breaks."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, max_chars: int = 1000, overlap_chars: int = 160) -> list[str]:
    """Split text into sentence-aware overlapping chunks."""
    text = clean_text(text)
    if not text:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if not sents:
        return [text[:max_chars]]

    chunks, cur = [], ""
    for sent in sents:
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur.strip())
                cur = ""
            for i in range(0, len(sent), max_chars - overlap_chars):
                part = sent[i : i + max_chars].strip()
                if len(part) >= 40:
                    chunks.append(part)
            continue

        candidate = f"{cur} {sent}".strip() if cur else sent
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            chunks.append(cur.strip())
            tail = cur[-overlap_chars:] if len(cur) > overlap_chars else cur
            if " " in tail:
                tail = tail[tail.find(" ") + 1 :]
            cur = f"{tail} {sent}".strip()

    if cur and len(cur.strip()) >= 30:
        chunks.append(cur.strip())
    return chunks


def get_ocr_engine():
    """Return fast Windows native OCR marker if available, else RapidOCR engine."""
    if _HAS_WINOCR:
        return "winocr"
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _winocr_sync(rgb: Image.Image) -> str:
    """Invoke winocr safely even when an asyncio event loop (Jupyter/Streamlit) is active."""
    import asyncio
    import concurrent.futures

    def _call():
        res = winocr.recognize_pil_sync(rgb, "en")
        return res.get("text", "") if isinstance(res, dict) else ""

    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            txt = pool.submit(_call).result()
    except RuntimeError:
        txt = _call()
    return re.sub(r"\s+", " ", txt).strip()


def run_ocr(ocr_engine, img: Image.Image) -> str:
    """Run OCR on a PIL Image (fast Windows native winocr primary, RapidOCR fallback)."""
    rgb = img.convert("RGB")
    if ocr_engine == "winocr" and _HAS_WINOCR:
        try:
            return _winocr_sync(rgb)
        except Exception:
            pass

    w, h = rgb.size
    if max(w, h) > OCR_MAX_SIDE:
        scale = OCR_MAX_SIDE / max(w, h)
        ocr_img = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
    else:
        ocr_img = rgb

    if ocr_engine == "winocr":
        from rapidocr_onnxruntime import RapidOCR
        ocr_engine = RapidOCR()

    arr = np.array(ocr_img)
    result, _ = ocr_engine(arr, use_cls=False)
    if not result:
        return ""
    lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _is_meaningful_image(img_bytes: bytes) -> tuple[bool, Image.Image | None]:
    """Filter out tiny icons, thin dividers, and solid-color banners."""
    if len(img_bytes) < MIN_IMG_BYTES:
        return False, None
    try:
        img = Image.open(io.BytesIO(img_bytes))
        img.load()
        rgb = img.convert("RGB")
    except Exception:
        return False, None

    w, h = rgb.size
    if w < MIN_IMG_W or h < MIN_IMG_H:
        return False, None
    if max(w / h, h / w) > 8.0:
        return False, None

    thumb = np.asarray(rgb.resize((64, 64)), dtype=np.float32)
    if float(np.std(thumb)) < MIN_IMG_STD:
        return False, None

    if max(w, h) > MAX_IMG_SIDE:
        scale = MAX_IMG_SIDE / max(w, h)
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return True, rgb


def extract_pdf(
    pdf_path: Path,
    ocr_engine,
    root_dir: Path = RAW_DIR,
    img_out_dir: Path = IMG_DIR,
    max_images_per_doc: int = 20,
    seen_hashes: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Extract text chunks and meaningful OCR'd images from a single PDF."""
    meta = parse_report_filename(pdf_path, root_dir)
    doc_id = meta["doc_id"]
    doc_img_dir = img_out_dir / doc_id
    doc_seen = seen_hashes if seen_hashes is not None else set()

    text_records: list[dict] = []
    image_records: list[dict] = []

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        print(f"  [WARN] Could not open {pdf_path.name}: {exc}")
        return [], []

    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            raw_page_text = clean_text(page.get_text("text") or "")

            # 1. Selectable text chunks
            for c_idx, chunk in enumerate(chunk_text(raw_page_text)):
                text_records.append({
                    "chunk_id": f"{doc_id}#p{page_num}_t{c_idx}",
                    "modality": "text",
                    "page": page_num,
                    "text": chunk,
                    "iocs": extract_iocs(chunk),
                    **meta,
                })

            # 2. Embedded images
            page_images = page.get_images(full=True)
            is_scanned_page = len(raw_page_text) < 60 and len(page_images) > 0
            extracted_this_page = 0

            if len(image_records) < max_images_per_doc:
                for img_idx, img_info in enumerate(page_images):
                    if len(image_records) >= max_images_per_doc:
                        break
                    xref = img_info[0]
                    try:
                        base = doc.extract_image(xref)
                        img_bytes = base.get("image", b"")
                    except Exception:
                        continue

                    digest = hashlib.sha256(img_bytes).hexdigest()
                    if digest in doc_seen:
                        continue
                    ok, pil_img = _is_meaningful_image(img_bytes)
                    if not ok or pil_img is None:
                        continue

                    doc_seen.add(digest)
                    doc_img_dir.mkdir(parents=True, exist_ok=True)
                    img_path = doc_img_dir / f"p{page_num}_i{img_idx}.png"
                    pil_img.save(img_path, format="PNG", optimize=True)

                    ocr_txt = run_ocr(ocr_engine, pil_img)
                    page_ctx = raw_page_text[:600] if raw_page_text else ""
                    combined = f"{ocr_txt}\n{page_ctx}".strip()

                    image_records.append({
                        "image_id": f"{doc_id}#p{page_num}_i{img_idx}",
                        "modality": "image",
                        "page": page_num,
                        "image_path": str(img_path).replace("\\", "/"),
                        "width": pil_img.width,
                        "height": pil_img.height,
                        "ocr_text": ocr_txt,
                        "page_context": page_ctx,
                        "iocs": extract_iocs(combined),
                        **meta,
                    })
                    extracted_this_page += 1

                    # If scanned page had no selectable text, index OCR text as searchable text chunk too
                    if is_scanned_page and len(ocr_txt) >= 40:
                        for c_idx, chunk in enumerate(chunk_text(ocr_txt)):
                            text_records.append({
                                "chunk_id": f"{doc_id}#p{page_num}_ocr{img_idx}_{c_idx}",
                                "modality": "text_ocr",
                                "page": page_num,
                                "text": chunk,
                                "iocs": extract_iocs(chunk),
                                **meta,
                            })

            # Fallback: scanned page whose images didn't extract individually
            if is_scanned_page and extracted_this_page == 0 and len(image_records) < max_images_per_doc:
                pix = page.get_pixmap(dpi=150)
                pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                doc_img_dir.mkdir(parents=True, exist_ok=True)
                img_path = doc_img_dir / f"p{page_num}_page.png"
                pil_img.save(img_path, format="PNG", optimize=True)
                ocr_txt = run_ocr(ocr_engine, pil_img)
                image_records.append({
                    "image_id": f"{doc_id}#p{page_num}_page",
                    "modality": "image",
                    "page": page_num,
                    "image_path": str(img_path).replace("\\", "/"),
                    "width": pil_img.width,
                    "height": pil_img.height,
                    "ocr_text": ocr_txt,
                    "page_context": "",
                    "iocs": extract_iocs(ocr_txt),
                    **meta,
                })
                if len(ocr_txt) >= 40:
                    for c_idx, chunk in enumerate(chunk_text(ocr_txt)):
                        text_records.append({
                            "chunk_id": f"{doc_id}#p{page_num}_ocr_{c_idx}",
                            "modality": "text_ocr",
                            "page": page_num,
                            "text": chunk,
                            "iocs": extract_iocs(chunk),
                            **meta,
                        })
    finally:
        doc.close()

    return text_records, image_records


def select_pdfs_balanced(pdfs: list[Path], max_docs: int, root_dir: Path = RAW_DIR) -> list[Path]:
    """Select up to `max_docs` PDFs evenly distributed across APT groups."""
    if max_docs <= 0 or len(pdfs) <= max_docs:
        return sorted(pdfs)

    by_group: dict[str, list[Path]] = collections.defaultdict(list)
    for p in sorted(pdfs):
        grp = parse_report_filename(p, root_dir)["apt_group"]
        by_group[grp].append(p)

    selected: list[Path] = []
    groups = sorted(by_group)
    idx = 0
    while len(selected) < max_docs:
        added = False
        for g in groups:
            if idx < len(by_group[g]):
                selected.append(by_group[g][idx])
                added = True
                if len(selected) >= max_docs:
                    break
        if not added:
            break
        idx += 1
    return selected


def _image_search_text(rec: dict) -> str:
    parts = [rec.get("apt_group", ""), rec.get("title", ""), rec.get("ocr_text", ""), rec.get("page_context", "")]
    return " ".join(p for p in parts if p).strip()


def encode_images_clip(clip_model: SentenceTransformer, image_records: list[dict], batch_size: int = 16) -> np.ndarray:
    if not image_records:
        return np.zeros((0, 512), dtype=np.float32)

    vecs = []
    for i in range(0, len(image_records), batch_size):
        batch = image_records[i : i + batch_size]
        imgs = []
        for rec in batch:
            with Image.open(rec["image_path"]) as im:
                imgs.append(im.convert("RGB"))
        emb = clip_model.encode(imgs, normalize_embeddings=True, show_progress_bar=False)
        vecs.append(np.asarray(emb, dtype=np.float32))
    return np.vstack(vecs)


def build_index(
    raw_dir: Path = RAW_DIR,
    idx_dir: Path = IDX_DIR,
    max_docs: int = 0,
    max_images_per_doc: int = 8,
    rebuild: bool = False,
):
    t0 = time.time()
    idx_dir.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    all_pdfs = sorted(raw_dir.rglob("*.pdf"))
    if not all_pdfs:
        raise FileNotFoundError(f"No PDFs found in {raw_dir}. Run download_dataset.py first.")

    text_path = idx_dir / "text_chunks.jsonl"
    img_path = idx_dir / "image_items.jsonl"
    text_bge_path = idx_dir / "text_bge.npy"
    img_bge_path = idx_dir / "image_ocr_bge.npy"
    text_clip_path = idx_dir / "text_clip.npy"
    img_clip_path = idx_dir / "image_clip.npy"

    existing_texts: list[dict] = []
    existing_imgs: list[dict] = []
    indexed_docs: set[str] = set()

    if not rebuild and text_path.exists() and img_path.exists():
        existing_texts = [json.loads(l) for l in open(text_path, encoding="utf-8")]
        existing_imgs = [json.loads(l) for l in open(img_path, encoding="utf-8")]
        indexed_docs = {r["doc_id"] for r in existing_texts} | {r["doc_id"] for r in existing_imgs}

    pending_pdfs = [
        p for p in all_pdfs
        if rebuild or parse_report_filename(p, raw_dir)["doc_id"] not in indexed_docs
    ]
    target_pdfs = select_pdfs_balanced(pending_pdfs, max_docs, root_dir=raw_dir)

    if not target_pdfs and existing_texts:
        print(f"Index already up to date ({len(indexed_docs)} docs, {len(existing_texts)} text chunks, {len(existing_imgs)} images).")
        return

    print(f"Found {len(all_pdfs)} PDFs on disk | Processing {len(target_pdfs)} PDFs (already indexed: {len(indexed_docs)})", flush=True)
    ocr_engine = get_ocr_engine()
    seen_hashes: set[str] = set()

    new_texts: list[dict] = []
    new_imgs: list[dict] = []
    for i, pdf in enumerate(target_pdfs, 1):
        t_recs, i_recs = extract_pdf(
            pdf, ocr_engine, root_dir=raw_dir, img_out_dir=IMG_DIR,
            max_images_per_doc=max_images_per_doc, seen_hashes=seen_hashes,
        )
        new_texts.extend(t_recs)
        new_imgs.extend(i_recs)
        print(f"  [{i}/{len(target_pdfs)}] {pdf.name[:55]:55s} -> +{len(t_recs):3d} text, +{len(i_recs):2d} imgs", flush=True)

    all_texts = new_texts if rebuild else existing_texts + new_texts
    all_imgs = new_imgs if rebuild else existing_imgs + new_imgs

    print(f"Encoding {len(all_texts)} text chunks & {len(all_imgs)} images...")
    bge = SentenceTransformer(TEXT_EMBED_MODEL)
    clip = SentenceTransformer(CLIP_MODEL)

    if not rebuild and existing_texts and text_bge_path.exists() and text_clip_path.exists():
        if new_texts:
            new_tb = np.asarray(bge.encode([r["text"] for r in new_texts], normalize_embeddings=True, batch_size=32, show_progress_bar=True), dtype=np.float32)
            new_tc = np.asarray(clip.encode([r["text"][:240] for r in new_texts], normalize_embeddings=True, batch_size=32, show_progress_bar=True), dtype=np.float32)
            text_bge = np.vstack([np.load(text_bge_path), new_tb])
            text_clip = np.vstack([np.load(text_clip_path), new_tc])
        else:
            text_bge = np.load(text_bge_path)
            text_clip = np.load(text_clip_path)
    else:
        text_bge = np.asarray(bge.encode([r["text"] for r in all_texts], normalize_embeddings=True, batch_size=32, show_progress_bar=True), dtype=np.float32) if all_texts else np.zeros((0, 384), dtype=np.float32)
        text_clip = np.asarray(clip.encode([r["text"][:240] for r in all_texts], normalize_embeddings=True, batch_size=32, show_progress_bar=True), dtype=np.float32) if all_texts else np.zeros((0, 512), dtype=np.float32)

    if not rebuild and existing_imgs and img_bge_path.exists() and img_clip_path.exists():
        if new_imgs:
            new_ib = np.asarray(bge.encode([_image_search_text(r) for r in new_imgs], normalize_embeddings=True, batch_size=32, show_progress_bar=True), dtype=np.float32)
            new_ic = encode_images_clip(clip, new_imgs)
            img_bge = np.vstack([np.load(img_bge_path), new_ib])
            img_clip = np.vstack([np.load(img_clip_path), new_ic])
        else:
            img_bge = np.load(img_bge_path)
            img_clip = np.load(img_clip_path)
    else:
        img_bge = np.asarray(bge.encode([_image_search_text(r) for r in all_imgs], normalize_embeddings=True, batch_size=32, show_progress_bar=True), dtype=np.float32) if all_imgs else np.zeros((0, 384), dtype=np.float32)
        img_clip = encode_images_clip(clip, all_imgs)

    with open(text_path, "w", encoding="utf-8") as f:
        for r in all_texts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(img_path, "w", encoding="utf-8") as f:
        for r in all_imgs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    np.save(text_bge_path, text_bge)
    np.save(img_bge_path, img_bge)
    np.save(text_clip_path, text_clip)
    np.save(img_clip_path, img_clip)

    doc_ids = sorted({r["doc_id"] for r in all_texts} | {r["doc_id"] for r in all_imgs})
    groups = sorted({r["apt_group"] for r in all_texts} | {r["apt_group"] for r in all_imgs})
    meta = {
        "dataset": "chitti24/apt-cti-reports",
        "num_pdfs_on_disk": len(all_pdfs),
        "num_docs_indexed": len(doc_ids),
        "num_text_chunks": len(all_texts),
        "num_images": len(all_imgs),
        "apt_groups": groups,
        "text_embed_model": TEXT_EMBED_MODEL,
        "clip_model": CLIP_MODEL,
        "built_in_sec": round(time.time() - t0, 2),
    }
    with open(idx_dir / "index_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Index ready:", json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Build multimodal CTI RAG index from PDFs")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--idx-dir", default=str(IDX_DIR))
    ap.add_argument("--max-docs", type=int, default=0, help="Max new PDFs to process (0 = all)")
    ap.add_argument("--max-images-per-doc", type=int, default=8)
    ap.add_argument("--rebuild", action="store_true", help="Rebuild index from scratch")
    args = ap.parse_args()
    build_index(
        raw_dir=Path(args.raw_dir),
        idx_dir=Path(args.idx_dir),
        max_docs=args.max_docs,
        max_images_per_doc=args.max_images_per_doc,
        rebuild=args.rebuild,
    )


if __name__ == "__main__":
    main()
