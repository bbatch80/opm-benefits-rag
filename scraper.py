"""
OPM Benefits Scraper - Downloads and extracts content from FEHB plan brochures and OPM web pages.
"""

import os
import json
import time
from pathlib import Path

import requests
import pdfplumber
from bs4 import BeautifulSoup

# Directory paths
BASE_DIR = Path(__file__).parent
PDF_DIR = BASE_DIR / "pdfs"
DATA_DIR = BASE_DIR / "data"

# OPM URL patterns
OPM_BROCHURE_BASE = "https://www.opm.gov/healthcare-insurance/healthcare/plan-information/plans/pdf"
OPM_WEB_BASE = "https://www.opm.gov/healthcare-insurance/healthcare"

# Nationwide FEHB plans to scrape (2025 - will update to 2026 when available)
NATIONWIDE_PLANS = [
    {"code": "71-004", "name": "APWU Health Plan", "type": "Fee-for-Service"},
    {"code": "71-005", "name": "Blue Cross Blue Shield FEP", "type": "Fee-for-Service"},
    {"code": "71-006", "name": "GEHA Benefit Plan", "type": "Fee-for-Service"},
    {"code": "71-007", "name": "MHBP Standard Option", "type": "Fee-for-Service"},
    {"code": "71-015", "name": "SAMBA Health Benefit Plan", "type": "Fee-for-Service"},
    {"code": "71-016", "name": "MHBP Consumer Option", "type": "Consumer-Driven"},
    {"code": "71-017", "name": "Blue Cross Blue Shield FEP Blue Focus", "type": "Consumer-Driven"},
    {"code": "71-018", "name": "GEHA Elevate Plan", "type": "Consumer-Driven"},
    {"code": "71-028", "name": "Compass Rose Health Plan", "type": "Fee-for-Service"},
]

# OPM web pages to scrape
OPM_WEB_PAGES = [
    {"url": f"{OPM_WEB_BASE}/eligibility/", "topic": "eligibility"},
    {"url": f"{OPM_WEB_BASE}/enrollment/", "topic": "enrollment"},
    {"url": f"{OPM_WEB_BASE}/plan-information/plan-types/", "topic": "plan_types"},
    {"url": f"{OPM_WEB_BASE}/plan-information/compare-plans/", "topic": "compare_plans"},
]

# Request settings
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
}
REQUEST_DELAY = 1  # seconds between requests


def ensure_directories():
    """Create necessary directories if they don't exist."""
    PDF_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)


def download_pdf(plan_code: str, year: int = 2025) -> Path | None:
    """
    Download a plan brochure PDF from OPM.

    Args:
        plan_code: The plan code (e.g., "71-005")
        year: The plan year (default 2025)

    Returns:
        Path to downloaded PDF, or None if download failed
    """
    url = f"{OPM_BROCHURE_BASE}/{year}/brochures/{plan_code}.pdf"
    pdf_path = PDF_DIR / f"{plan_code}_{year}.pdf"

    # Skip if already downloaded
    if pdf_path.exists():
        print(f"  Already downloaded: {pdf_path.name}")
        return pdf_path

    try:
        print(f"  Downloading: {url}")
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=60)
        response.raise_for_status()

        pdf_path.write_bytes(response.content)
        print(f"  Saved: {pdf_path.name} ({len(response.content) / 1024:.1f} KB)")
        return pdf_path

    except requests.RequestException as e:
        print(f"  Failed to download {plan_code}: {e}")
        return None


def extract_pdf_text(pdf_path: Path) -> list[dict]:
    """
    Extract text from a PDF file, page by page.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of dicts with page number and text content
    """
    pages = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({
                        "page": i,
                        "text": text.strip(),
                    })
        print(f"  Extracted {len(pages)} pages from {pdf_path.name}")

    except Exception as e:
        print(f"  Failed to extract from {pdf_path.name}: {e}")

    return pages


def scrape_web_page(url: str) -> str | None:
    """
    Scrape text content from an OPM web page.

    Args:
        url: The URL to scrape

    Returns:
        Extracted text content, or None if scraping failed
    """
    try:
        print(f"  Scraping: {url}")
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove script and style elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        # Find main content area
        main_content = soup.find("main") or soup.find("article") or soup.find("div", class_="content")
        if main_content:
            text = main_content.get_text(separator="\n", strip=True)
        else:
            text = soup.get_text(separator="\n", strip=True)

        # Clean up whitespace
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        text = "\n".join(lines)

        print(f"  Extracted {len(text)} characters")
        return text

    except requests.RequestException as e:
        print(f"  Failed to scrape {url}: {e}")
        return None


def download_all_brochures(year: int = 2025) -> list[dict]:
    """
    Download all nationwide plan brochures.

    Returns:
        List of plan metadata with paths to downloaded PDFs
    """
    print(f"\n=== Downloading {year} Plan Brochures ===")
    ensure_directories()

    results = []
    for plan in NATIONWIDE_PLANS:
        print(f"\n{plan['name']} ({plan['code']}):")
        pdf_path = download_pdf(plan["code"], year)

        if pdf_path:
            results.append({
                **plan,
                "year": year,
                "pdf_path": str(pdf_path),
            })

        time.sleep(REQUEST_DELAY)

    print(f"\nDownloaded {len(results)}/{len(NATIONWIDE_PLANS)} brochures")
    return results


def extract_all_brochures(plans: list[dict]) -> list[dict]:
    """
    Extract text from all downloaded brochures.

    Args:
        plans: List of plan metadata with pdf_path

    Returns:
        List of documents with extracted text and metadata
    """
    print("\n=== Extracting PDF Content ===")

    documents = []
    for plan in plans:
        pdf_path = Path(plan["pdf_path"])
        if not pdf_path.exists():
            continue

        print(f"\n{plan['name']}:")
        pages = extract_pdf_text(pdf_path)

        for page_data in pages:
            documents.append({
                "plan_name": plan["name"],
                "plan_code": plan["code"],
                "plan_type": plan["type"],
                "year": plan["year"],
                "source_type": "brochure",
                "source_url": f"{OPM_BROCHURE_BASE}/{plan['year']}/brochures/{plan['code']}.pdf",
                "page": page_data["page"],
                "text": page_data["text"],
            })

    print(f"\nExtracted {len(documents)} pages total")
    return documents


def scrape_all_web_pages() -> list[dict]:
    """
    Scrape all OPM informational web pages.

    Returns:
        List of documents with scraped content
    """
    print("\n=== Scraping OPM Web Pages ===")

    documents = []
    for page in OPM_WEB_PAGES:
        print(f"\n{page['topic']}:")
        text = scrape_web_page(page["url"])

        if text:
            documents.append({
                "plan_name": None,
                "plan_code": None,
                "plan_type": None,
                "year": None,
                "source_type": "web",
                "source_url": page["url"],
                "topic": page["topic"],
                "text": text,
            })

        time.sleep(REQUEST_DELAY)

    print(f"\nScraped {len(documents)} web pages")
    return documents


def save_documents(documents: list[dict], filename: str = "raw_documents.json"):
    """Save extracted documents to JSON file."""
    ensure_directories()
    output_path = DATA_DIR / filename

    with open(output_path, "w") as f:
        json.dump(documents, f, indent=2)

    print(f"\nSaved {len(documents)} documents to {output_path}")


def load_documents(filename: str = "raw_documents.json") -> list[dict]:
    """Load documents from JSON file."""
    input_path = DATA_DIR / filename

    if not input_path.exists():
        return []

    with open(input_path) as f:
        return json.load(f)


def run_full_scrape(year: int = 2025):
    """Run the full scraping pipeline."""
    # Download and extract PDFs
    plans = download_all_brochures(year)
    brochure_docs = extract_all_brochures(plans)

    # Scrape web pages
    web_docs = scrape_all_web_pages()

    # Combine and save
    all_documents = brochure_docs + web_docs
    save_documents(all_documents)

    print(f"\n=== Scraping Complete ===")
    print(f"Total documents: {len(all_documents)}")
    print(f"  - Brochure pages: {len(brochure_docs)}")
    print(f"  - Web pages: {len(web_docs)}")


if __name__ == "__main__":
    run_full_scrape()
