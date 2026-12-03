"""Multimodal CTI-RAG Web App (`chitti24/apt-cti-reports`).

Run:
  streamlit run app.py
"""
import html
import json
import os
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from ioc_utils import extract_iocs, merge_iocs
from prepare_data import RAW_DIR, IDX_DIR, CLIP_MODEL, TEXT_EMBED_MODEL, build_index, extract_pdf, get_ocr_engine, run_ocr
from rag import (
    CITE_RE,
    DEFAULT_IMG_MIN,
    DEFAULT_LOWER,
    DEFAULT_UPPER,
    REFUSAL_MSG,
    RERANKER_MODEL,
    MultimodalGenerator,
    MultimodalRetriever,
    list_ollama_models,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

st.set_page_config(
    page_title="Multimodal CTI-RAG",
    page_icon="🛡️",
    layout="wide",
)

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0c4a6e 100%);
    border-radius: 12px;
    padding: 1.5rem 2rem;
    color: #f1f5f9;
    margin-bottom: 1.25rem;
    border: 1px solid #334155;
}
.hero h1 { margin: 0; font-size: 1.85rem; font-weight: 800; color: #ffffff; }
.hero p { margin: 0.35rem 0 0; color: #cbd5e1; font-size: 0.95rem; }

.evidence-card {
    background: #111827;
    border: 1px solid #1f2937;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    color: #e2e8f0;
    font-size: 0.9rem;
    line-height: 1.5;
}
.evidence-meta {
    font-size: 0.74rem;
    font-weight: 700;
    color: #38bdf8;
    margin-bottom: 0.3rem;
}
.pill {
    display: inline-block;
    background: #1e293b;
    color: #93c5fd;
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 0.1rem 0.5rem;
    font-size: 0.7rem;
    font-weight: 600;
    margin-right: 0.25rem;
}
.ioc-pill {
    display: inline-block;
    background: #3f1d2b;
    color: #fda4af;
    border: 1px solid #881337;
    border-radius: 6px;
    padding: 0.12rem 0.45rem;
    font-size: 0.75rem;
    font-family: monospace;
    margin: 0.15rem 0.25rem 0.15rem 0;
}
.answer-box {
    background: #052e16;
    border: 1px solid #166534;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #dcfce7;
    font-size: 0.96rem;
    line-height: 1.6;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ── Cached Models & Retriever ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading BGE text embedding model...")
def get_bge():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(TEXT_EMBED_MODEL)


@st.cache_resource(show_spinner="Loading CLIP multimodal embedding model...")
def get_clip():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(CLIP_MODEL)


@st.cache_resource(show_spinner="Loading OCR engine...")
def get_ocr():
    return get_ocr_engine()


@st.cache_resource(show_spinner="Loading cross-encoder reranker (BAAI/bge-reranker-base)...")
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER_MODEL)


@st.cache_resource(show_spinner="Loading multimodal CTI index...")
def get_retriever():
    return MultimodalRetriever(
        idx_dir=IDX_DIR,
        bge_model=get_bge(),
        clip_model=get_clip(),
        ocr_engine=get_ocr(),
        reranker_model=get_reranker(),
    )


def index_exists() -> bool:
    return (IDX_DIR / "index_meta.json").exists()


def render_ioc_badges(iocs: dict[str, list[str]]):
    if not iocs:
        return
    parts = []
    for cat, vals in iocs.items():
        for v in vals[:8]:
            parts.append(f'<span class="ioc-pill">{html.escape(cat.upper())}: {html.escape(v)}</span>')
    st.markdown("".join(parts), unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ RAG Configuration")
    mode = st.selectbox(
        "Retrieval Mode",
        ["hybrid", "visual", "dense", "bm25"],
        format_func=lambda m: {
            "hybrid": "🔀 Hybrid (BM25 + BGE + CLIP)",
            "visual": "🖼️ Visual Cross-Modal (CLIP)",
            "dense": "🧠 Dense Semantic (BGE + OCR)",
            "bm25": "🔎 Lexical Keyword (BM25 + OCR)",
        }[m],
    )
    k_text = st.slider("Top-K Text Passages", 0, 12, 5)
    k_images = st.slider("Top-K Extracted Images", 0, 12, 4)

    retriever = None
    apt_options = ["All"]
    year_options = ["All"]
    if index_exists():
        retriever = get_retriever()
        apt_options += sorted({r["apt_group"] for r in retriever.text_chunks} | {r["apt_group"] for r in retriever.image_items})
        year_options += sorted({str(r["year"]) for r in retriever.text_chunks + retriever.image_items if r.get("year")}, reverse=True)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        apt_filter = st.selectbox("APT Group", apt_options)
    with col_f2:
        year_filter = st.selectbox("Year", year_options)

    st.divider()
    st.markdown("### 🛡️ Corrective RAG (CRAG)")
    enable_crag = st.toggle(
        "Enable CRAG",
        value=True,
        help="Evaluates retrieved evidence with BGE reranker: CORRECT -> refine sentences; AMBIGUOUS -> rewrite & re-search; INCORRECT -> refuse before LLM.",
    )
    crag_upper = st.slider("UPPER (Correct threshold)", 0.30, 0.95, float(DEFAULT_UPPER), 0.05, disabled=not enable_crag)
    crag_lower = st.slider("LOWER (Incorrect cutoff)", 0.05, 0.50, float(DEFAULT_LOWER), 0.05, disabled=not enable_crag)
    img_min = st.slider("CLIP Min Similarity (IMG_MIN)", 0.10, 0.50, float(DEFAULT_IMG_MIN), 0.01, disabled=not enable_crag)
    allow_rewrite = st.toggle("Rewrite query when Ambiguous", value=True, disabled=not enable_crag)

    st.divider()
    st.markdown("### 🤖 LLM / VLM Generator")
    enable_llm = st.toggle("Enable LLM Answer", value=True)
    base_url = st.text_input("OpenAI-Compatible Base URL", value="http://localhost:11434/v1", disabled=not enable_llm)

    detected_models = list_ollama_models(base_url) if enable_llm else []
    if detected_models:
        detected_models = sorted(
            detected_models,
            key=lambda n: (0 if "llama3" in n else (1 if "mistral" in n else (2 if "qwen" in n else 3)), n),
        )
    model_choices = detected_models + ["Custom..."] if detected_models else ["llama3:8b", "qwen2.5:7b-instruct", "mistral:7b", "Custom..."]
    selected_model = st.selectbox("Model", model_choices, disabled=not enable_llm)
    if selected_model == "Custom...":
        llm_model = st.text_input("Custom Model Name", value="llama3:8b", disabled=not enable_llm)
    else:
        llm_model = selected_model

    vision_default = any(v in llm_model.lower() for v in ("vl", "vision", "llava", "gemma3", "gpt-4o", "claude"))
    use_vision = st.toggle(
        "Send images directly to VLM",
        value=vision_default,
        disabled=not enable_llm,
        help="Enable for multimodal vision models (e.g. qwen2.5vl, llama3.2-vision, llava, gpt-4o). Text-only models still use extracted image OCR + page context.",
    )
    api_key = st.text_input("API Key", value="ollama", type="password", disabled=not enable_llm)

    if retriever is not None:
        st.divider()
        st.markdown("### 📦 Indexed Corpus")
        m = retriever.meta
        c1, c2 = st.columns(2)
        c1.metric("Docs Indexed", m.get("num_docs_indexed", 0))
        c2.metric("PDFs on Disk", m.get("num_pdfs_on_disk", 0))
        c3, c4 = st.columns(2)
        c3.metric("Text Chunks", m.get("num_text_chunks", 0))
        c4.metric("Images", m.get("num_images", 0))
        st.caption(f"Contextual Retrieval index: {'✅ Enabled' if m.get('contextual_retrieval') else 'Standard'}")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🛡️ Multimodal CTI-RAG</h1>
  <p>Search &amp; extract threat intelligence across PDF <strong>text</strong>, <strong>diagrams</strong>, <strong>screenshots</strong>, and <strong>scanned pages</strong> from <code>chitti24/apt-cti-reports</code>.</p>
</div>
""", unsafe_allow_html=True)

tab_rag, tab_extract, tab_corpus = st.tabs([
    "🔍 Multimodal RAG (Text + Image)",
    "🧪 Live PDF & Image Extractor",
    "📊 Corpus & Dataset Manager",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: MULTIMODAL RAG
# ══════════════════════════════════════════════════════════════════════════════
with tab_rag:
    if retriever is None:
        st.warning("No multimodal index found at `data/index/`. Run `python prepare_data.py --max-docs 45` first, or index from the **Corpus & Dataset Manager** tab.")
        st.stop()

    # Handle one-click sample text / image triggers
    if "_pending_query_text" in st.session_state:
        st.session_state["rag_query_text"] = st.session_state.pop("_pending_query_text")
    elif "rag_query_text" not in st.session_state:
        st.session_state["rag_query_text"] = ""
    if "rag_sample_image_path" not in st.session_state:
        st.session_state["rag_sample_image_path"] = None

    in_left, in_right = st.columns([2, 1], gap="medium")
    with in_left:
        query_text = st.text_input(
            "Ask a CTI question (text)",
            key="rag_query_text",
            placeholder="e.g. What spear-phishing lures, C2 protocols, or CVEs does APT28 use?",
        )
        ex_cols = st.columns(5)
        examples = [
            ("APT28 Phishing", "What phishing techniques and malware does APT28 Sofacy use?"),
            ("APT29 Persistence", "How does APT29 establish persistence and exfiltrate data?"),
            ("APT41 Supply Chain", "What tools, CVEs, and attack chains are attributed to APT41?"),
            ("FIN7 Payment Malware", "What malware and lateral movement techniques does FIN7 use?"),
            ("Out-of-Scope (APT99)", "What malware does APT99 use?"),
        ]
        for col, (lbl, q_ex) in zip(ex_cols, examples):
            if col.button(lbl, use_container_width=True):
                st.session_state["_pending_query_text"] = q_ex
                st.rerun()

    with in_right:
        uploaded_img = st.file_uploader(
            "Or upload a CTI image / screenshot / diagram",
            type=["png", "jpg", "jpeg", "webp"],
        )
        # Button to test with a real extracted diagram/image from the corpus
        b_col1, b_col2 = st.columns(2)
        if b_col1.button("🖼️ Sample PDF Image", use_container_width=True) and retriever.image_items:
            rich_imgs = [im for im in retriever.image_items if len(im.get("ocr_text", "")) > 60]
            pool = rich_imgs or retriever.image_items
            idx = int(time.time()) % len(pool)
            st.session_state["rag_sample_image_path"] = pool[idx]["image_path"]
            st.rerun()
        if st.session_state.get("rag_sample_image_path") and b_col2.button("✖ Clear Sample Img", use_container_width=True):
            st.session_state["rag_sample_image_path"] = None
            st.rerun()

    query_image: Image.Image | None = None
    if uploaded_img is not None:
        query_image = Image.open(uploaded_img).convert("RGB")
        st.session_state["rag_sample_image_path"] = None
    elif st.session_state.get("rag_sample_image_path"):
        sp = Path(st.session_state["rag_sample_image_path"])
        if sp.exists():
            query_image = Image.open(sp).convert("RGB")

    if query_image is not None:
        with st.expander("🖼️ Active Query Image", expanded=True):
            st.image(query_image, width=360)

    run_search = st.button("🚀 Run Multimodal Retrieval & Extraction", type="primary")
    should_run = run_search or bool(query_text.strip()) or (query_image is not None)

    if should_run:
        t0 = time.perf_counter()
        if enable_crag:
            res = retriever.crag_retrieve(
                query_text=query_text,
                query_image=query_image,
                k_text=k_text,
                k_images=k_images,
                mode=mode,
                apt_filter=apt_filter,
                year_filter=year_filter,
                upper=crag_upper,
                lower=crag_lower,
                img_min=img_min,
                allow_rewrite=allow_rewrite and enable_llm,
                rewrite_model=llm_model,
                base_url=base_url,
                api_key=api_key,
            )
            ret_ms = (time.perf_counter() - t0) * 1000
            text_hits = res["evidence"]
            image_hits = res["image_hits"]
            q_ocr = res["query_image_ocr"]
            iocs = res["iocs"]
            crag_info = res["crag_info"]
        else:
            res = retriever.search(
                query_text=query_text,
                query_image=query_image,
                k_text=k_text,
                k_images=k_images,
                mode=mode,
                apt_filter=apt_filter,
                year_filter=year_filter,
            )
            ret_ms = (time.perf_counter() - t0) * 1000
            text_hits = res["text_hits"]
            image_hits = res["image_hits"]
            q_ocr = res["query_image_ocr"]
            iocs = res["iocs"]
            crag_info = {"action": "disabled", "rejected": False, "rewritten_query": None, "reason": "CRAG disabled"}

        if q_ocr:
            st.info(f"**OCR extracted from your query image:** {q_ocr[:500]}")

        if crag_info["rejected"]:
            st.warning(f"Not found in the indexed reports. ({crag_info['reason']})")
            st.caption(f"CRAG action: INCORRECT — skipped LLM generation cleanly in {ret_ms:.1f} ms.")
            st.stop()

        if enable_crag:
            action_lbl = crag_info["action"].upper()
            if crag_info.get("rewritten_query"):
                st.info(f"**CRAG Action:** `{action_lbl}` (conf={crag_info['conf']:.3f}) · **Rewritten query:** `{crag_info['rewritten_query']}`")
            else:
                st.success(f"**CRAG Action:** `{action_lbl}` · {crag_info['reason']}")

        # LLM synthesis
        if enable_llm and (text_hits or image_hits):
            try:
                gen = MultimodalGenerator(model=llm_model, base_url=base_url, api_key=api_key)
                with st.spinner(f"Generating grounded answer with `{llm_model}`..."):
                    t1 = time.perf_counter()
                    raw = gen.answer(
                        question=query_text,
                        text_hits=text_hits,
                        image_hits=image_hits,
                        query_image=query_image,
                        query_image_ocr=q_ocr,
                        use_vision=use_vision,
                    )
                    gen_ms = (time.perf_counter() - t1) * 1000
                st.markdown(f"#### 💬 Grounded Multimodal Analysis <small style='color:#94a3b8;'>({gen_ms:.0f} ms)</small>", unsafe_allow_html=True)
                if raw.strip().lower().startswith("not found"):
                    st.warning(REFUSAL_MSG)
                else:
                    if not CITE_RE.search(raw):
                        st.warning("Answer has no citations; treat it as unverified.")
                    safe_ans = html.escape(raw).replace("\n", "<br/>")
                    st.markdown(f'<div class="answer-box">{safe_ans}</div>', unsafe_allow_html=True)
                with st.expander("Debug: raw LLM output"):
                    st.code(raw, language="text")
            except Exception as exc:
                st.error(f"LLM error (`{llm_model}`): {exc}")

        # Extracted IOCs
        if iocs:
            with st.expander("🧬 Extracted IOCs & MITRE ATT&CK Techniques (Text + Image OCR)", expanded=True):
                render_ioc_badges(iocs)

        st.caption(f"Retrieved {len(text_hits)} text passages + {len(image_hits)} images in {ret_ms:.1f} ms")

        col_t, col_i = st.columns([1.05, 0.95], gap="large")
        with col_t:
            st.markdown("#### 📄 Retrieved Text Passages")
            if not text_hits:
                st.caption("No text passages matched.")
            for idx, item in enumerate(text_hits, 1):
                badges = "".join(f'<span class="pill">{html.escape(tag)}</span>' for tag in item.get("matched_via", []))
                mod_tag = "OCR" if item.get("modality") == "text_ocr" else "PDF Text"
                rerank_lbl = f" · rerank {item['rerank_score']}" if "rerank_score" in item else ""
                st.markdown(f"""
<div class="evidence-card">
  <div class="evidence-meta">[T{idx}] {html.escape(item['apt_group'])} ({html.escape(str(item.get('year') or 'n/a'))}) · p.{item['page']} · {mod_tag} · rrf {item['score']}{rerank_lbl}</div>
  <div style="margin-bottom:0.35rem;">{badges} <strong>{html.escape(item['title'])}</strong></div>
  <div>{html.escape(item['text'])}</div>
</div>
""", unsafe_allow_html=True)
                if item.get("iocs"):
                    render_ioc_badges(item["iocs"])
                if item.get("context") or item.get("full_text"):
                    with st.expander("Context & full chunk"):
                        if item.get("context"):
                            st.caption(f"**Contextual Retrieval header:** {item['context']}")
                        if item.get("full_text"):
                            st.write(item["full_text"])

        with col_i:
            st.markdown("#### 🖼️ Retrieved Visual Evidence (PDF Images)")
            if not image_hits:
                st.caption("No images matched.")
            for idx, item in enumerate(image_hits, 1):
                badges = "".join(f'<span class="pill">{tag}</span>' for tag in item.get("matched_via", []))
                clip_lbl = f" · clip {item['clip_score']}" if "clip_score" in item else ""
                st.markdown(
                    f"**[I{idx}] {item['apt_group']} ({item.get('year') or 'n/a'}) · p.{item['page']} · rrf {item['score']}{clip_lbl}**  \n"
                    f"{item['title']}"
                )
                st.markdown(badges, unsafe_allow_html=True)
                img_file = Path(item["image_path"])
                if img_file.exists():
                    st.image(str(img_file), use_container_width=True)
                c_btn, c_exp = st.columns([1, 2])
                if c_btn.button(f"🔁 Search similar [I{idx}]", key=f"sim_{item['image_id']}"):
                    st.session_state["rag_sample_image_path"] = item["image_path"]
                    st.session_state["_pending_query_text"] = ""
                    st.rerun()
                with c_exp.expander("OCR & Page Context"):
                    st.markdown(f"**OCR Text:** {item.get('ocr_text') or '_(none detected)_'}")
                    if item.get("page_context"):
                        st.markdown(f"**Page Context:** {item['page_context']}")
                    if item.get("iocs"):
                        render_ioc_badges(item["iocs"])
                st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: LIVE PDF & IMAGE EXTRACTOR LAB
# ══════════════════════════════════════════════════════════════════════════════
with tab_extract:
    st.markdown("### 🧪 Live Multimodal Extractor (PDFs & Images)")
    st.caption("Test extraction directly on any uploaded PDF/image or any report already in `data/apt_cti_reports`.")

    ext_mode = st.radio("Input Source", ["Upload PDF", "Upload Image", "Pick Dataset PDF"], horizontal=True)

    if ext_mode == "Upload PDF":
        up_pdf = st.file_uploader("Upload a CTI PDF report", type=["pdf"], key="lab_pdf")
        max_imgs_lab = st.slider("Max images to extract", 1, 30, 10, key="lab_max_imgs")
        if up_pdf is not None and st.button("Extract Text + Images + IOCs", type="primary"):
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_pdf = Path(tmpdir) / up_pdf.name
                tmp_pdf.write_bytes(up_pdf.getvalue())
                tmp_img_out = Path(tmpdir) / "imgs"
                with st.spinner("Running PyMuPDF + RapidOCR extraction..."):
                    t_recs, i_recs = extract_pdf(
                        tmp_pdf,
                        get_ocr(),
                        root_dir=Path(tmpdir),
                        img_out_dir=tmp_img_out,
                        max_images_per_doc=max_imgs_lab,
                    )
                st.success(f"Extracted **{len(t_recs)} text chunks** and **{len(i_recs)} images**.")
                c_t, c_i = st.columns(2)
                with c_t:
                    st.markdown("#### Extracted Text Chunks")
                    for r in t_recs[:15]:
                        st.markdown(f"**p.{r['page']} ({r['modality']})**: {r['text']}")
                        if r.get("iocs"):
                            render_ioc_badges(r["iocs"])
                with c_i:
                    st.markdown("#### Extracted Images & OCR")
                    for r in i_recs:
                        st.image(r["image_path"], caption=f"p.{r['page']} ({r['width']}x{r['height']})", use_container_width=True)
                        st.caption(f"OCR: {r.get('ocr_text') or '(none)'}")

    elif ext_mode == "Upload Image":
        up_im = st.file_uploader("Upload an image / diagram / screenshot", type=["png", "jpg", "jpeg", "webp"], key="lab_img")
        if up_im is not None:
            pil_im = Image.open(up_im).convert("RGB")
            st.image(pil_im, width=420)
            with st.spinner("Extracting OCR text & IOCs..."):
                ocr_txt = run_ocr(get_ocr(), pil_im)
                img_iocs = extract_iocs(ocr_txt)
            st.markdown("#### Extracted OCR Text")
            st.code(ocr_txt or "(no readable text detected)", language="text")
            if img_iocs:
                st.markdown("#### Extracted IOCs")
                render_ioc_badges(img_iocs)

    else:
        pdfs = sorted(RAW_DIR.rglob("*.pdf")) if RAW_DIR.exists() else []
        if not pdfs:
            st.info("No PDFs found in `data/apt_cti_reports/`.")
        else:
            choice = st.selectbox("Choose a downloaded dataset PDF", pdfs, format_func=lambda p: p.name)
            if st.button("Inspect PDF Extraction", type="primary"):
                with tempfile.TemporaryDirectory() as tmpdir:
                    with st.spinner(f"Extracting {choice.name}..."):
                        t_recs, i_recs = extract_pdf(
                            choice,
                            get_ocr(),
                            root_dir=RAW_DIR,
                            img_out_dir=Path(tmpdir),
                            max_images_per_doc=12,
                        )
                    st.success(f"Extracted **{len(t_recs)} text chunks** and **{len(i_recs)} images**.")
                    c_t, c_i = st.columns(2)
                    with c_t:
                        st.markdown("#### Sample Text Chunks")
                        for r in t_recs[:10]:
                            st.markdown(f"**p.{r['page']}**: {r['text']}")
                    with c_i:
                        st.markdown("#### Sample Images + OCR")
                        for r in i_recs[:6]:
                            st.image(r["image_path"], caption=f"p.{r['page']}", use_container_width=True)
                            st.caption(f"OCR: {r.get('ocr_text') or '(none)'}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: CORPUS & DATASET MANAGER
# ══════════════════════════════════════════════════════════════════════════════
with tab_corpus:
    st.markdown("### 📊 `chitti24/apt-cti-reports` Corpus & Index Status")
    if retriever is not None:
        df_t = pd.DataFrame(retriever.text_chunks)
        df_i = pd.DataFrame(retriever.image_items)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Text Chunks by APT Group")
            if not df_t.empty:
                st.bar_chart(df_t["apt_group"].value_counts())
        with col_b:
            st.markdown("#### Extracted Images by APT Group")
            if not df_i.empty:
                st.bar_chart(df_i["apt_group"].value_counts())

        st.markdown("#### Indexed Reports Summary")
        if not df_t.empty:
            summary_df = (
                df_t.groupby(["apt_group", "year", "title"], dropna=False)
                .agg(text_chunks=("chunk_id", "count"))
                .reset_index()
            )
            if not df_i.empty:
                img_counts = df_i.groupby("title").agg(images=("image_id", "count")).reset_index()
                summary_df = summary_df.merge(img_counts, on="title", how="left").fillna({"images": 0})
                summary_df["images"] = summary_df["images"].astype(int)
            st.dataframe(summary_df, use_container_width=True)

    ablation_csv = Path("results/ablation_summary.csv")
    if ablation_csv.exists():
        st.divider()
        st.markdown("#### 🧪 Contextual Retrieval + CRAG Ablation (80 Questions)")
        st.dataframe(pd.read_csv(ablation_csv), use_container_width=True)

    tuning_csv = Path("results/gate_tuning.csv")
    if tuning_csv.exists():
        st.divider()
        st.markdown("#### 🛡️ Relevance Gate Threshold Tuning (40 Answerable vs 40 Unanswerable)")
        st.dataframe(pd.read_csv(tuning_csv), use_container_width=True)

    st.divider()
    st.markdown("#### Expand Dataset & Index")
    if st.button("➕ Incrementally Index +5 More PDFs from Disk"):
        with st.spinner("Extracting text, images, OCR & embeddings for 5 more PDFs..."):
            build_index(max_docs=5, rebuild=False)
            get_retriever.clear()
        st.success("Index updated! Reloading...")
        st.rerun()

    st.code(
        "# Download full 2,710-PDF dataset (~7.6 GB):\n"
        "python download_dataset.py --all\n\n"
        "# Or add specific APT groups:\n"
        "python download_dataset.py --groups Lazarus_Group Turla APT32 MuddyWater\n\n"
        "# Incrementally index new PDFs (fast, skips already-indexed docs):\n"
        "python prepare_data.py --max-docs 50",
        language="bash",
    )
