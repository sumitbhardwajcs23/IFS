"""Phase 9B: Automated collector for public Uttar Pradesh Government Gazette PDFs (target: 100 PDFs)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
from typing import Any

import httpx
import pymupdf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MANIFEST_PATH, RAW_PDF_DIR
from src.phase1_dataset import dataset_target_progress, sync_manifest

ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
ARCHIVE_META_URL = "https://archive.org/metadata/{identifier}/files"
ARCHIVE_DL_URL = "https://archive.org/download/{identifier}/{filename}"


def _fetch_archive_candidates(query: str, rows: int = 160) -> list[dict[str, Any]]:
    resp = httpx.get(
        ARCHIVE_SEARCH_URL,
        params={
            "q": query,
            "fl[]": ["identifier", "title", "date"],
            "sort[]": "date desc",
            "rows": rows,
            "output": "json",
        },
        timeout=25.0,
    )
    resp.raise_for_status()
    return resp.json().get("response", {}).get("docs", [])


def _resolve_and_download_item(
    item: dict[str, Any],
    raw_dir: Path,
    max_file_bytes: int = 4_500_000,
) -> tuple[str, str, str] | None:
    """Resolve PDF metadata for an Archive.org item, validate native text, and save to `raw_dir`."""
    ident = item["identifier"]
    try:
        meta_resp = httpx.get(ARCHIVE_META_URL.format(identifier=ident), timeout=15.0)
        meta_resp.raise_for_status()
        files = meta_resp.json().get("result", [])
        pdf_files = [f for f in files if f.get("name", "").lower().endswith(".pdf")]
        if not pdf_files:
            return None

        pdf_info = pdf_files[0]
        orig_name = pdf_info["name"]
        size_val = int(pdf_info.get("size") or 0)
        if size_val > max_file_bytes:
            return None

        # Normalize leading c_ to C_ to match existing corpus convention
        norm_name = ("C_" + orig_name[2:]) if orig_name.startswith("c_") else orig_name
        dest_path = raw_dir / norm_name
        if dest_path.exists():
            return None

        dl_url = ARCHIVE_DL_URL.format(identifier=ident, filename=orig_name)
        dl_resp = httpx.get(dl_url, follow_redirects=True, timeout=45.0)
        dl_resp.raise_for_status()
        content = dl_resp.content
        if len(content) < 5000 or not content.startswith(b"%PDF"):
            return None

        # Verify PDF opens cleanly and contains extractable native text
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if len(doc) == 0:
                return None
            sample_chars = sum(len(doc[i].get_text("text").strip()) for i in range(min(2, len(doc))))
            if sample_chars < 80:
                return None

        dest_path.write_bytes(content)
        return norm_name, dl_url, item.get("title", "")
    except Exception:
        return None


def collect_up_gazettes(
    target_total: int = 100,
    raw_dir: Path = RAW_PDF_DIR,
    manifest_path: Path = MANIFEST_PATH,
    max_workers: int = 6,
) -> int:
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing_stems = {p.name.lower() for p in raw_dir.glob("*.pdf")}
    current_count = len(existing_stems)
    needed = max(0, target_total - current_count)

    print(f"[Collector] Current PDFs in {raw_dir}: {current_count} | Target: {target_total} | Need: {needed}")
    if needed == 0:
        return 0

    # Mix Extraordinary (notifications/rules/orders/circulars) and Ordinary (recruitment/weekly issues)
    extra_docs = _fetch_archive_candidates(
        'collection:gazetteofindia AND title:"Uttar Pradesh Extraordinary Gazette" AND (year:2026 OR year:2025)',
        rows=150,
    )
    ordinary_docs = _fetch_archive_candidates(
        'collection:gazetteofindia AND title:"Uttar Pradesh Ordinary Gazette" AND (year:2026 OR year:2025)',
        rows=25,
    )
    candidates = ordinary_docs[:10] + extra_docs

    # Deduplicate against already downloaded C_*.pdf filenames encoded in Archive identifier
    filtered: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for doc in candidates:
        ident = doc["identifier"]
        tail = ident.split(".")[-1].lower() + ".pdf"
        if tail in existing_stems or ident in seen_ids:
            continue
        seen_ids.add(ident)
        filtered.append(doc)

    print(f"[Collector] Candidate items queued: {len(filtered)}")
    downloaded_records: dict[str, tuple[str, str]] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_resolve_and_download_item, item, raw_dir): item for item in filtered[: needed * 2]}
        pbar = tqdm(total=needed, desc="Downloading UP Gazettes", unit="pdf")
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                fname, url, title = res
                if fname.lower() not in existing_stems:
                    existing_stems.add(fname.lower())
                    downloaded_records[fname] = (url, title)
                    pbar.update(1)
                    if len(downloaded_records) >= needed:
                        break
        pbar.close()

    # Sync manifest and attach source URLs
    df = sync_manifest(raw_dir=raw_dir, manifest_path=manifest_path, project_root=PROJECT_ROOT)
    for idx, row in df.iterrows():
        fname = row["filename"]
        if fname in downloaded_records and not row["source_url"]:
            df.at[idx, "source_url"] = downloaded_records[fname][0]
            if not row["notes"] and downloaded_records[fname][1]:
                df.at[idx, "notes"] = downloaded_records[fname][1]
    df.to_csv(manifest_path, index=False, encoding="utf-8")

    progress = dataset_target_progress(df)
    print(f"[Collector] Download complete! Total PDFs now: {progress['total_current']} / {progress['total_target']}")
    return len(downloaded_records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download additional UP Government Gazette PDFs.")
    parser.add_argument("--target-total", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    collect_up_gazettes(target_total=args.target_total, max_workers=args.workers)


if __name__ == "__main__":
    main()
