"""Step 4: Tune Relevance Gate thresholds (`TEXT_MIN`, `IMG_MIN`) on 80 real questions.

Runs 40 answerable questions (grounded in the 12 indexed CTI reports) and
40 unanswerable questions (gibberish, off-topic trivia, fake/unindexed APTs & CVEs)
across multiple `TEXT_MIN` thresholds and saves a summary table to:
  - results/gate_tuning.csv
  - results/gate_tuning.md

Usage:
  python tune_gate.py
"""
import csv
import json
import time
from pathlib import Path

from rag import MultimodalRetriever

ANSWERABLE = [
    # APT10 (Cloud Hopper)
    "What is Operation Cloud Hopper and which APT group conducts it?",
    "Which organizations or managed IT service providers does APT10 target?",
    "How does the ChChes malware family create a mutex at runtime?",
    "What custom loader for QuasarRAT did APT10 use in early 2017?",
    "Which report links early PlugX domains to APT10 infrastructure?",
    "How does APT10 exfiltrate stolen data through MSPs?",
    "What Poison Ivy malware capabilities are documented in Operation Cloud Hopper Annex B?",
    # APT28 (Sofacy / Aquarium)
    "What malware families like SOURFACE, EVILTOSS, and CHOPSTICK does APT28 use?",
    "What do APT28 malware compile times reveal about Moscow's time zone?",
    "How did EVILTOSS communicate via SMTP and POP using mail.ru?",
    "What NATO-themed decoy documents were used by APT28?",
    "Who authored the Peering Into the Aquarium analysis of Sofacy?",
    "How does the Sofacy first-stage tool swap in the exploit payload?",
    "What Eastern European government and military targets does APT28 pursue?",
    # APT29 (The Dukes / CloudDuke)
    "How does CloudDuke use Microsoft OneDrive for command and control and exfiltration?",
    "What is the US letter fax test page decoy in CloudDuke and CozyDuke campaigns?",
    "Which classes from the Z framework appear in the BastionSolution trojan?",
    "How long have The Dukes been conducting Russian cyberespionage?",
    "What tools do The Dukes leave behind after initial CozyDuke infection?",
    "How does OnionDuke use Tor nodes according to the Dukes whitepaper?",
    # APT41 (Winnti / Skelky)
    "What kind of gaming companies did Winnti target in Kaspersky's research?",
    "How does the Winnti bot download and deploy malicious plugins in memory?",
    "What is Trojan.Skelky and where did Symantec identify skeleton key malware?",
    "Which DLL filenames and hashes such as HookDC.dll appear in Backdoor.Winnti Trojan.Skelky?",
    "What happened in the XYZ incident described in the Winnti report?",
    "Why was Backdoor.Winnti associated with stolen digital certificates?",
    # FIN7 (Carbanak / Wemosis)
    "When did the Carbanak attacks against banks and financial institutions begin?",
    "How were latest Carbanak samples digitally signed to appear less suspicious?",
    "What BAT file appendix detects Carbanak infection using hostname?",
    "What point-of-sale systems does Win32/Wemosis target as a PoS RAM scraper?",
    "What spear-phishing email language was sent to the largest electronic payment service in Russia?",
    "What did CSIS and ESET publish about new Carbanak samples?",
    # GENERAL (China Gov APT & Operation Wilted Tulip / CopyKittens)
    "What is the key encrypted mechanism of APT-TOCS targeting China's government agency?",
    "Which platforms such as Windows, Linux, and Mac are discussed in Antiy Labs' APT-TOCS analysis?",
    "What is ZPP file compressor (bcae706c00e07936fc41ac47d671fc40) in Operation Wilted Tulip?",
    "Which security firms published Operation Wilted Tulip in July 2017?",
    "How does Operation Wilted Tulip use web hacking and embedded OLE objects?",
    "What does ClearSky's Operation Wilted Tulip report say about reconnaissance and exfiltration?",
    "What Resource Hacker MD5 hash 75500884143A052795EC7D2E61AC3261 appears in Cloud Hopper?",
    "What HTTP GET request pattern is shown in the Cloud Hopper Annex B traffic screenshot?",
]

UNANSWERABLE = [
    # Gibberish / random strings
    "dscsdkl",
    "asdfqwerzxcv",
    "qqqwww12345",
    "blarglefloop",
    "xkcd9988zz",
    "mnopqr7788",
    "hjklpoiuy",
    "zzzxxxyyy",
    # General trivia / non-CTI
    "What is the capital of France?",
    "Who won the 2022 FIFA World Cup?",
    "How do you bake a chocolate sourdough cake?",
    "What is the boiling point of liquid nitrogen?",
    "Who wrote Pride and Prejudice?",
    "How many planets are in the solar system?",
    "What is the tallest mountain in South America?",
    "How do photosynthesis and chlorophyll work?",
    "What is the exchange rate between USD and EUR today?",
    "Who painted the Mona Lisa?",
    # Software / unrelated tech
    "How do I configure a Kubernetes Ingress controller?",
    "What is the time complexity of quicksort in the worst case?",
    "How do React useEffect cleanup functions work?",
    "What is the difference between TCP and UDP checksums in IPv6?",
    "How do you write a Dockerfile for a FastAPI microservice?",
    "What is PostgreSQL MVCC vacuuming?",
    # Fake or unindexed APTs / campaigns / CVEs / ransomware
    "What malware does APT99 use?",
    "How does APT88 compromise quantum encryption satellites?",
    "What is CVE-2025-99999 and which router does it affect?",
    "How did LockBit 4.0 extort hospitals in 2025?",
    "What tools did Scattered Spider use against MGM Resorts?",
    "How does Volt Typhoon live off the land in US water utilities?",
    "What zero-day did Lazarus Group use in the Bybit heist?",
    "How does Midnight Blizzard exploit OAuth applications in 2024?",
    "What is the architecture of WannaCry kill switch domain registration in 2023?",
    "How does BlackCat ALPHV Rust ransomware encrypt ESXi?",
    "What Android spyware did Pegasus NSO Group deploy in 2024?",
    "How does Cobalt Strike 4.10 beacon sleep mask obfuscate heap?",
    "What exploits did Salt Typhoon use against telecom providers?",
    "How does Akira ransomware target Cisco AnyConnect VPNs?",
    "What backdoor does APT777 deploy on macOS Sequoia?",
    "How does Sandworm's AcidRain wiper target ViaSat modems?",
]


def main():
    assert len(ANSWERABLE) == 40 and len(UNANSWERABLE) == 40
    ret = MultimodalRetriever()
    # Warm up reranker + encoders
    _ = ret.reranker
    _ = ret.bge
    _ = ret.clip

    t0 = time.time()
    records = []
    for label, qs in [("answerable", ANSWERABLE), ("unanswerable", UNANSWERABLE)]:
        for q in qs:
            raw = ret.search(query_text=q, k_text=5, k_images=4, mode="hybrid")
            ok_vocab, vocab_ratio = ret.query_is_meaningful(q)
            if ok_vocab and raw["text_hits"]:
                scores = [float(s) for s in ret.reranker.predict([(q, h["text"]) for h in raw["text_hits"]])]
                max_rerank = max(scores)
            else:
                scores = []
                max_rerank = 0.0
            records.append({
                "label": label,
                "question": q,
                "vocab_ok": ok_vocab,
                "vocab_ratio": vocab_ratio,
                "max_rerank": round(max_rerank, 4),
            })

    print(f"Scored 80 questions in {time.time() - t0:.1f}s\n")

    thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    rows = []
    for th in thresholds:
        ans = [r for r in records if r["label"] == "answerable"]
        una = [r for r in records if r["label"] == "unanswerable"]

        wrong_refusals = sum(1 for r in ans if (not r["vocab_ok"]) or (r["max_rerank"] < th))
        correct_refusals = sum(1 for r in una if (not r["vocab_ok"]) or (r["max_rerank"] < th))

        cr_pct = round(100.0 * correct_refusals / len(una), 1)
        wr_pct = round(100.0 * wrong_refusals / len(ans), 1)
        bal_acc = round(0.5 * ((correct_refusals / len(una)) + ((len(ans) - wrong_refusals) / len(ans))) * 100.0, 1)
        rows.append({
            "TEXT_MIN": th,
            "correct_refusals": f"{correct_refusals}/{len(una)}",
            "correct_refusal_pct": cr_pct,
            "wrong_refusals": f"{wrong_refusals}/{len(ans)}",
            "wrong_refusal_pct": wr_pct,
            "balanced_acc_pct": bal_acc,
        })

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "gate_tuning.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| TEXT_MIN | Correct Refusals (Unanswerable) | Wrong Refusals (Answerable) | Balanced Accuracy |",
        "|----------|---------------------------------|-----------------------------|-------------------|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['TEXT_MIN']:.2f} | {r['correct_refusals']} ({r['correct_refusal_pct']}%) | "
            f"{r['wrong_refusals']} ({r['wrong_refusal_pct']}%) | {r['balanced_acc_pct']}% |"
        )
    md_text = "\n".join(md_lines)
    (out_dir / "gate_tuning.md").write_text(md_text + "\n", encoding="utf-8")
    (out_dir / "gate_scores.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    print(md_text)

    best = max(rows, key=lambda r: (r["balanced_acc_pct"], -r["wrong_refusal_pct"]))
    print(f"\nBest balance: TEXT_MIN={best['TEXT_MIN']:.2f} (Correct Refusals={best['correct_refusal_pct']}%, Wrong Refusals={best['wrong_refusal_pct']}%)")


if __name__ == "__main__":
    main()
