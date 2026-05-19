"""
Scrape Snowflake and dbt documentation into chunked JSON files.
Uses section-boundary-aware splitting before falling back to token windows.
"""

import os
import re
import json
import hashlib
import time
import logging
from pathlib import Path
from typing import Optional
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CORPUS_DIR = Path(__file__).parent.parent / "data" / "corpus"
CORPUS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

CONFIG_KEYWORDS = {"config", "settings", "parameter", "option", "flag", "enable", "disable"}

DBT_URLS = [
    "https://docs.getdbt.com/docs/build/incremental-models",
    "https://docs.getdbt.com/docs/build/materializations",
    "https://docs.getdbt.com/docs/build/sources",
    "https://docs.getdbt.com/docs/build/seeds",
    "https://docs.getdbt.com/docs/build/snapshots",
    "https://docs.getdbt.com/docs/build/exposures",
    "https://docs.getdbt.com/docs/build/data-tests",
    "https://docs.getdbt.com/reference/resource-configs/snowflake-configs",
    "https://docs.getdbt.com/docs/build/project-variables",
    "https://docs.getdbt.com/reference/model-configs",
    "https://docs.getdbt.com/reference/source-configs",
    "https://docs.getdbt.com/reference/snapshot-configs",
    "https://docs.getdbt.com/reference/seed-configs",
    "https://docs.getdbt.com/reference/global-configs/about-global-configs",
    "https://docs.getdbt.com/reference/dbt-jinja-functions/config",
    "https://docs.getdbt.com/docs/deploy/job-scheduler",
    "https://docs.getdbt.com/docs/deploy/deploy-jobs",
    "https://docs.getdbt.com/reference/node-selection/syntax",
    "https://docs.getdbt.com/reference/dbt-commands",
    "https://docs.getdbt.com/faqs/Project/unique-resource-names",
    "https://docs.getdbt.com/reference/resource-configs/unique_key",
    "https://docs.getdbt.com/reference/resource-configs/merge_behavior",
    "https://docs.getdbt.com/reference/resource-configs/strategy",
    "https://docs.getdbt.com/reference/resource-configs/on_schema_change",
]

SNOWFLAKE_URLS = [
    "https://docs.snowflake.com/en/user-guide/warehouses-overview",
    "https://docs.snowflake.com/en/user-guide/warehouses-considerations",
    "https://docs.snowflake.com/en/user-guide/tables-clustering-keys",
    "https://docs.snowflake.com/en/user-guide/tables-clustering-micropartitions",
    "https://docs.snowflake.com/en/user-guide/query-tuning-concepts",
    "https://docs.snowflake.com/en/user-guide/querying-semistructured",
    "https://docs.snowflake.com/en/sql-reference/functions/flatten",
    "https://docs.snowflake.com/en/sql-reference/functions/parse_json",
    "https://docs.snowflake.com/en/user-guide/data-types-semistructured",
    "https://docs.snowflake.com/en/user-guide/tables-storage-considerations",
    "https://docs.snowflake.com/en/user-guide/cost-exploring-compute",
    "https://docs.snowflake.com/en/user-guide/credits",
    "https://docs.snowflake.com/en/sql-reference/data-types",
    "https://docs.snowflake.com/en/user-guide/querying-time-travel",
    "https://docs.snowflake.com/en/user-guide/failsafe",
    "https://docs.snowflake.com/en/user-guide/resource-monitors",
    "https://docs.snowflake.com/en/user-guide/query-caching",
    "https://docs.snowflake.com/en/user-guide/performance-query-warehouse",
    "https://docs.snowflake.com/en/sql-reference/functions/get_path",
    "https://docs.snowflake.com/en/sql-reference/functions/json_extract_path_text",
    "https://docs.snowflake.com/en/user-guide/data-load-overview",
    "https://docs.snowflake.com/en/user-guide/tasks-intro",
    "https://docs.snowflake.com/en/user-guide/dynamic-tables-intro",
]


def make_doc_id(url: str, chunk_index: int) -> str:
    base = hashlib.md5(f"{url}_{chunk_index}".encode()).hexdigest()[:12]
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", url.split("/")[-1])[:30]
    return f"{slug}_{base}"


def infer_section_type(url: str, content: str) -> str:
    if "reference" in url or "sql-reference" in url:
        return "reference"
    if "tutorial" in url or "quickstart" in url:
        return "tutorial"
    if "faqs" in url:
        return "faq"
    if any(w in content[:200].lower() for w in ["syntax:", "parameters:", "returns:"]):
        return "api"
    return "guide"


def url_depth(url: str) -> int:
    from urllib.parse import urlparse
    path = urlparse(url).path.strip("/")
    return len(path.split("/")) if path else 0


def count_tokens(text: str) -> int:
    return len(text.split())


def has_code_block(content: str) -> bool:
    return "```" in content or bool(re.search(r"<code>|<pre>", content))


def has_table(content: str) -> bool:
    return bool(re.search(r"\|[-|]+\|", content)) or "<table" in content


def contains_config_keyword(content: str) -> bool:
    tokens = set(content.lower().split())
    return bool(tokens & CONFIG_KEYWORDS)


def fetch_page(url: str, retries: int = 3, delay: float = 1.0) -> Optional[str]:
    headers = {"User-Agent": "Mozilla/5.0 (research crawler for ML portfolio project)"}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200:
                return resp.text
            logger.warning(f"HTTP {resp.status_code} for {url}")
        except Exception as e:
            logger.warning(f"Attempt {attempt+1} failed for {url}: {e}")
        time.sleep(delay * (attempt + 1))
    return None


def extract_sections(soup: BeautifulSoup) -> list[dict]:
    """Extract sections split at heading boundaries."""
    sections = []
    main = soup.find("main") or soup.find("article") or soup.find("body")
    if not main:
        return sections

    current_heading = "Introduction"
    current_depth = 1
    current_texts = []

    for elem in main.find_all(["h1", "h2", "h3", "h4", "p", "pre", "code", "table", "ul", "ol", "li"]):
        tag = elem.name
        if tag in ["h1", "h2", "h3", "h4"]:
            if current_texts:
                sections.append({
                    "heading": current_heading,
                    "heading_depth": current_depth,
                    "text": " ".join(current_texts).strip(),
                })
            current_heading = elem.get_text(separator=" ", strip=True)
            current_depth = int(tag[1])
            current_texts = []
        else:
            text = elem.get_text(separator=" ", strip=True)
            if text:
                if tag in ["pre", "code"]:
                    current_texts.append(f"```{text}```")
                else:
                    current_texts.append(text)

    if current_texts:
        sections.append({
            "heading": current_heading,
            "heading_depth": current_depth,
            "text": " ".join(current_texts).strip(),
        })
    return sections


def scrape_url(url: str, source_system: str) -> list[dict]:
    html = fetch_page(url)
    if not html:
        logger.error(f"Failed to fetch {url}")
        return []

    soup = BeautifulSoup(html, "html.parser")
    page_title = soup.find("title")
    page_title = page_title.get_text(strip=True) if page_title else url.split("/")[-1]

    sections = extract_sections(soup)
    if not sections:
        logger.warning(f"No sections extracted from {url}")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE * 5,  # chars ~= tokens * 5 for English
        chunk_overlap=CHUNK_OVERLAP * 5,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    total_sections = len(sections)
    chunk_index = 0

    for sec_idx, section in enumerate(sections):
        if len(section["text"]) < 50:
            continue

        sub_texts = splitter.split_text(section["text"])
        num_sub = len(sub_texts)

        for sub_idx, sub_text in enumerate(sub_texts):
            if len(sub_text.strip()) < 30:
                continue

            doc_id = make_doc_id(url, chunk_index)
            # Position: blend section position with sub-chunk position
            position = (sec_idx + sub_idx / max(num_sub, 1)) / max(total_sections, 1)

            chunk = {
                "doc_id": doc_id,
                "title": section["heading"] or page_title,
                "content": sub_text.strip(),
                "section_type": infer_section_type(url, sub_text),
                "source_system": source_system,
                "heading_depth": section["heading_depth"],
                "chunk_position": round(min(position, 1.0), 4),
                "url": url,
                "url_depth": url_depth(url),
                "has_code_block": has_code_block(sub_text),
                "has_table": has_table(sub_text),
                "doc_length_tokens": count_tokens(sub_text),
                "last_updated": None,
                "parent_doc_id": make_doc_id(url, 0),
            }
            chunks.append(chunk)
            chunk_index += 1

    logger.info(f"  {url} → {len(chunks)} chunks")
    return chunks


def save_chunk(chunk: dict):
    path = CORPUS_DIR / f"{chunk['doc_id']}.json"
    with open(path, "w") as f:
        json.dump(chunk, f, indent=2)


def main():
    all_chunks = []

    logger.info("Scraping dbt documentation...")
    for url in DBT_URLS:
        logger.info(f"Fetching: {url}")
        chunks = scrape_url(url, "dbt")
        for c in chunks:
            save_chunk(c)
        all_chunks.extend(chunks)
        time.sleep(0.5)

    logger.info("Scraping Snowflake documentation...")
    for url in SNOWFLAKE_URLS:
        logger.info(f"Fetching: {url}")
        chunks = scrape_url(url, "snowflake")
        for c in chunks:
            save_chunk(c)
        all_chunks.extend(chunks)
        time.sleep(0.5)

    logger.info(f"\nTotal chunks scraped: {len(all_chunks)}")
    dbt_count = sum(1 for c in all_chunks if c["source_system"] == "dbt")
    snow_count = sum(1 for c in all_chunks if c["source_system"] == "snowflake")
    logger.info(f"  dbt: {dbt_count}, Snowflake: {snow_count}")

    # Save index
    index = [{"doc_id": c["doc_id"], "title": c["title"], "url": c["url"],
              "source_system": c["source_system"]} for c in all_chunks]
    with open(CORPUS_DIR / "index.json", "w") as f:
        json.dump(index, f, indent=2)
    logger.info(f"Corpus written to {CORPUS_DIR}")


if __name__ == "__main__":
    main()
