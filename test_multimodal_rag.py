"""End-to-end test for Contextual Retrieval + Corrective RAG (CRAG) + Multimodal App."""
import json
from PIL import Image

from rag import CITE_RE, MultimodalRetriever, MultimodalGenerator, list_ollama_models

EXAMPLES = [
    ("APT28 Phishing", "What phishing techniques and malware does APT28 Sofacy use?", True),
    ("APT29 Persistence", "How does APT29 establish persistence and exfiltrate data?", True),
    ("APT41 Supply Chain", "What tools, CVEs, and attack chains are attributed to APT41?", True),
    ("FIN7 Payment Malware", "What malware and lateral movement techniques does FIN7 use?", True),
    ("Out-of-Scope (APT99)", "What malware does APT99 use?", False),
    ("Gibberish", "kjh,mnj", False),
]


def main():
    ret = MultimodalRetriever()
    print("Index meta:", json.dumps(ret.meta, indent=2))

    models = list_ollama_models()
    preferred = next((m for m in models if "llama3" in m), models[0]) if models else None
    gen = MultimodalGenerator(model=preferred) if preferred else None
    print(f"\nUsing LLM: {preferred}")

    print("\n=== Testing CRAG + Contextual Retrieval ===")
    for label, q, expect_answer in EXAMPLES:
        res = ret.crag_retrieve(
            q, k_text=5, k_images=4,
            allow_rewrite=(gen is not None),
            rewrite_model=preferred or "llama3:8b",
        )
        action = res["action"]
        kept = res["evidence"]
        imgs = res["image_hits"]
        info = res["crag_info"]

        if expect_answer:
            assert action in ("correct", "ambiguous") and len(kept) > 0, f"{label} failed CRAG: {info}"
            if gen:
                raw = gen.answer(q, kept, imgs, max_tokens=160)
                is_refusal = raw.strip().lower().startswith("not found")
                has_cite = bool(CITE_RE.search(raw))
                print(f"\n[{label}] CRAG={action.upper()} (conf={info['conf']}, strips={len(kept)}, imgs={len(imgs)}) | refused={is_refusal} | cited={has_cite}")
                if info.get("rewritten_query"):
                    print(f"  Rewritten query: {info['rewritten_query']}")
                print(f"  Raw LLM: {raw.replace(chr(10), ' ')[:240]}")
                assert not is_refusal and has_cite, f"{label} answer problem: {raw}"
        else:
            assert action == "incorrect" and len(kept) == 0 and len(imgs) == 0, f"{label} should be INCORRECT: {info}"
            print(f"[{label}] CRAG=INCORRECT ({info['stage']} | conf={info['conf']}) -> LLM skipped")

    # Image-to-Multimodal test
    sample_img_rec = next((im for im in ret.image_items if len(im.get("ocr_text", "")) > 40), ret.image_items[0])
    sample_img = Image.open(sample_img_rec["image_path"]).convert("RGB")
    r_img = ret.crag_retrieve("", query_image=sample_img, k_text=5, k_images=4, allow_rewrite=False)
    print(f"\n[Image Query] source={sample_img_rec['image_id']} | CRAG={r_img['action'].upper()} | self_clip={r_img['image_hits'][0]['clip_score']}")
    assert r_img["action"] in ("correct", "ambiguous") and r_img["image_hits"][0]["image_id"] == sample_img_rec["image_id"]

    print("\nALL CONTEXTUAL + CRAG + MULTIMODAL TESTS PASSED!")


if __name__ == "__main__":
    main()
