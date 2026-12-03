"""Shared helpers for parsing CTI report metadata and extracting IOCs / MITRE IDs."""
import re
from pathlib import Path

_RE_CVE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
_RE_MITRE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
_RE_SHA256 = re.compile(r"\b[a-fA-F0-9]{64}\b")
_RE_SHA1 = re.compile(r"\b[a-fA-F0-9]{40}\b")
_RE_MD5 = re.compile(r"\b[a-fA-F0-9]{32}\b")
_RE_IPV4 = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\[\.\]|\.)){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)
_RE_URL = re.compile(
    r"\b(?:https?|hxxps?|ftp)://[^\s<>\"'\)\]]+",
    re.IGNORECASE,
)
_RE_DOMAIN = re.compile(
    r"\b(?:[a-z0-9-]{2,63}(?:\[\.\]|\.))+(?:com|net|org|info|biz|io|ru|cn|tk|top|xyz|pw|cc|su|de|uk|gov|edu|mil)\b",
    re.IGNORECASE,
)


def parse_report_filename(pdf_path: Path, root_dir: Path | None = None) -> dict:
    """Parse `<GROUP>__<YEAR>__<TITLE>.pdf` and category folder into structured metadata."""
    stem = pdf_path.stem
    parts = stem.split("__", 2)
    if len(parts) == 3:
        apt_group, year, raw_title = parts
    elif len(parts) == 2:
        apt_group, year, raw_title = parts[0], "", parts[1]
    else:
        apt_group, year, raw_title = "UNKNOWN", "", stem

    category = "other"
    if root_dir is not None:
        try:
            rel = pdf_path.relative_to(root_dir)
            if rel.parts:
                category = rel.parts[0]
        except ValueError:
            pass
    elif len(pdf_path.parts) >= 2:
        category = pdf_path.parts[-2]

    title = raw_title.replace("_", " ").replace("-", " ").strip()
    return {
        "doc_id": stem,
        "apt_group": apt_group,
        "year": year,
        "title": title or stem,
        "category": category,
        "source_pdf": str(pdf_path),
    }


def extract_iocs(text: str) -> dict[str, list[str]]:
    """Extract CVEs, MITRE ATT&CK technique IDs, hashes, IPs, URLs, and domains."""
    if not text:
        return {}

    def dedup(seq):
        seen, out = set(), []
        for item in seq:
            key = item.strip().rstrip(".,;:")
            if key and key.lower() not in seen:
                seen.add(key.lower())
                out.append(key)
        return out

    cves = dedup(m.upper() for m in _RE_CVE.findall(text))
    mitre = dedup(m.upper() for m in _RE_MITRE.findall(text))
    sha256 = dedup(_RE_SHA256.findall(text))
    sha1 = dedup(h for h in _RE_SHA1.findall(text) if not any(h in s for s in sha256))
    md5 = dedup(
        h
        for h in _RE_MD5.findall(text)
        if not any(h in s for s in sha256) and not any(h in s for s in sha1)
    )
    ips = dedup(
        ip for ip in _RE_IPV4.findall(text)
        if not ip.startswith(("0.", "127.", "255."))
    )
    urls = dedup(_RE_URL.findall(text))
    domains = dedup(
        d for d in _RE_DOMAIN.findall(text)
        if not any(d.lower() in u.lower() for u in urls)
    )

    result = {
        "cves": cves,
        "mitre_attack": mitre,
        "sha256": sha256,
        "sha1": sha1,
        "md5": md5,
        "ips": ips,
        "urls": urls,
        "domains": domains,
    }
    return {k: v for k, v in result.items() if v}


def merge_iocs(items: list[dict]) -> dict[str, list[str]]:
    """Merge `iocs` dicts across multiple retrieved text/image records."""
    merged: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    for item in items:
        for k, vals in (item.get("iocs") or {}).items():
            bucket = merged.setdefault(k, [])
            s = seen.setdefault(k, set())
            for v in vals:
                if v.lower() not in s:
                    s.add(v.lower())
                    bucket.append(v)
    return merged
