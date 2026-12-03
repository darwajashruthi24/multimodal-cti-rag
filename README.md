# Multimodal CTI-RAG

A local Streamlit application for searching Cyber Threat Intelligence (CTI) PDF reports using text, images, or both. It builds a multimodal index from the [APT CTI Reports dataset](https://huggingface.co/datasets/chitti24/apt-cti-reports), retrieves relevant passages and figures, and can generate answers grounded in that evidence.

## Features

- **Multimodal search:** search by text, uploaded image, or a combination of the two.
- **Hybrid retrieval:** combines BM25 keyword search, BGE text embeddings, and CLIP cross-modal image/text embeddings.
- **PDF processing:** extracts text and figures, renders scanned pages, and runs OCR (Windows OCR when available, RapidOCR otherwise).
- **Corrective RAG (CRAG):** evaluates retrieved evidence with a reranker, can rewrite ambiguous queries, and can decline to answer when evidence is insufficient.
- **Threat intelligence extraction:** surfaces CVEs, MITRE ATT&CK IDs, file hashes, IP addresses, URLs, and domains.
- **Interactive corpus tools:** filter by APT group and year, explore indexed reports, and process PDFs or images in the app.
- **Optional LLM/VLM answers:** uses an OpenAI-compatible endpoint. The app defaults to a local Ollama endpoint, and retrieval can also be used with answer generation disabled.

## Requirements

- Windows 10/11 or another supported Python platform
- Python 3.10 or newer
- Git (for cloning the project)
- Internet access for downloading the dataset and model weights
- Optional: [Ollama](https://ollama.com/) or another OpenAI-compatible chat-completion service for generated answers and contextualization

The embedding, reranker, and OCR models are downloaded on first use. Indexing and running the models can require substantial disk space and memory; a GPU may speed up processing but is not required.

## Quick start (Windows PowerShell)

Run these commands from the project directory:

```powershell
# Create and activate an isolated Python environment
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install Python dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Download the default curated set of reports
python download_dataset.py

# Build an initial index from up to 18 PDFs
python prepare_data.py --max-docs 18

# Start the web application
streamlit run app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>). For subsequent runs, activate `.venv` and run `streamlit run app.py` again.

If PowerShell prevents environment activation, either use `.\.venv\Scripts\python.exe` in place of `python` for the setup commands, or allow activation for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Dataset and indexing

`download_dataset.py` downloads a curated starter subset by default. Choose specific prefixes or download the complete dataset:

```powershell
# Download reports for selected groups
python download_dataset.py --groups APT28 APT29 APT41

# Download the full dataset (2,710 PDFs; approximately 7.6 GB)
python download_dataset.py --all
```

Build the index after downloading reports:

```powershell
# Process up to 60 new PDFs; useful for a gradual first run
python prepare_data.py --max-docs 60

# Process all downloaded PDFs (can take a long time)
python prepare_data.py

# Rebuild the index from scratch
python prepare_data.py --rebuild
```

The index is written to `data/index/`; extracted figures are written to `data/extracted_images/`. Processing is incremental by default. The `--max-docs` limit applies to the number of new PDFs processed on that run.

## Using the application

The sidebar lets you select a retrieval mode:

- **Hybrid:** BM25 + BGE + CLIP retrieval.
- **Visual:** CLIP-based visual and cross-modal retrieval.
- **Dense:** BGE semantic search, including OCR text.
- **BM25:** lexical keyword search, including OCR text.

Enter a CTI question, upload a PNG/JPG/WEBP image, or use both as a query. Retrieved passages and images include report metadata and citations. You can filter results by APT group or year, adjust result counts, and enable or disable CRAG and answer generation.

### Optional local answer generation with Ollama

The app defaults to `http://localhost:11434/v1` and checks that endpoint for available Ollama models. Install and start Ollama, then download a model, for example:

```powershell
ollama pull llama3:8b
```

Keep the Ollama service running while using generated answers. For a different OpenAI-compatible service, set its base URL and API key in the app sidebar. Do not commit API keys or other credentials. With answer generation disabled, retrieval and evidence display remain available.

## Optional scripts

Run these from the project directory after building an index:

```powershell
# Add report-level context to indexed text (requires an OpenAI-compatible endpoint)
python contextualize.py --mode per-report

# Run the multimodal retrieval / CRAG integration checks
python test_multimodal_rag.py

# Run the retrieval and CRAG ablation evaluation
python evaluate_ablation.py

# Tune CRAG gate thresholds against the evaluation set
python tune_gate.py
```

`contextualize.py` also supports `--mode per-chunk`, which makes an LLM request for each text chunk and may be considerably slower. Its endpoint, model, and API key can be configured with `--base-url`, `--model`, and `--api-key`.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit user interface |
| `download_dataset.py` | Downloads the report corpus from Hugging Face |
| `prepare_data.py` | Extracts PDF text/images, performs OCR, and builds embeddings |
| `rag.py` | Multimodal retrieval, CRAG evaluation, and grounded answer generation |
| `ioc_utils.py` | Extracts and normalizes CTI indicators |
| `contextualize.py` | Adds LLM-generated context to indexed passages |
| `evaluate_ablation.py` | Evaluates retrieval and CRAG configurations |
| `tune_gate.py` | Tunes CRAG confidence thresholds |
| `test_multimodal_rag.py` | End-to-end retrieval and CRAG checks |
| `multimodal_cti_rag.ipynb`, `prepare_data.ipynb` | Jupyter notebooks for exploration and data preparation |
| `data/` | Local dataset, extracted figures, and generated index; not included in Git |
| `results/` | Evaluation summaries and tuning outputs |

## Notes

- Dataset PDFs and generated index files are intentionally kept out of version control. Download the data and build the index locally using the commands above.
- The corpus is third-party threat-intelligence material. Review the [upstream dataset card](https://huggingface.co/datasets/chitti24/apt-cti-reports) and each report's terms before redistribution.
- Generated answers can be incomplete or incorrect. Treat them as an aid to investigation and verify claims against the cited report evidence.
