"""
Web Scraper using Firecrawl API
================================
A powerful web scraper that extracts structured data from websites
using the Firecrawl API with support for crawling, scraping, and search.
"""

import os
import json
import time
import logging
from typing import Optional
from dataclasses import dataclass, asdict
import requests
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ScrapedPage:
    url: str
    title: str
    content: str
    markdown: str
    metadata: dict
    scraped_at: str


class FirecrawlScraper:
    """
    A production-ready web scraper built on top of the Firecrawl API.
    Supports single-page scraping, full website crawling, and web search.
    """

    BASE_URL = "https://api.firecrawl.dev/v1"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("FIRECRAWL_API_KEY")
        if not self.api_key:
            raise ValueError("Firecrawl API key is required. Set FIRECRAWL_API_KEY env variable.")
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def scrape_url(self, url: str, formats: list = None) -> ScrapedPage:
        """Scrape a single URL and return structured data."""
        logger.info(f"Scraping URL: {url}")
        payload = {
            "url": url,
            "formats": formats or ["markdown", "html"],
            "actions": [{"type": "wait", "milliseconds": 1000}],
        }
        response = requests.post(
            f"{self.BASE_URL}/scrape",
            headers=self.headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        if not data.get("success"):
            raise RuntimeError(f"Scraping failed: {data.get('error', 'Unknown error')}")

        page_data = data.get("data", {})
        metadata = page_data.get("metadata", {})

        return ScrapedPage(
            url=url,
            title=metadata.get("title", "N/A"),
            content=page_data.get("html", ""),
            markdown=page_data.get("markdown", ""),
            metadata=metadata,
            scraped_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    def crawl_website(self, url: str, max_pages: int = 10, exclude_paths: list = None) -> list[ScrapedPage]:
        """Crawl an entire website and return data from all pages."""
        logger.info(f"Starting crawl of: {url} (max {max_pages} pages)")
        payload = {
            "url": url,
            "limit": max_pages,
            "excludePaths": exclude_paths or ["/admin", "/login", "/logout"],
            "scrapeOptions": {"formats": ["markdown"]},
        }
        response = requests.post(
            f"{self.BASE_URL}/crawl",
            headers=self.headers,
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        crawl_data = response.json()
        crawl_id = crawl_data.get("id")

        if not crawl_id:
            raise RuntimeError("Failed to initiate crawl job.")

        logger.info(f"Crawl job started. ID: {crawl_id}. Polling for results...")
        return self._poll_crawl_results(crawl_id)

    def _poll_crawl_results(self, crawl_id: str, poll_interval: int = 5, max_wait: int = 300) -> list[ScrapedPage]:
        """Poll for crawl job completion and return results."""
        elapsed = 0
        while elapsed < max_wait:
            response = requests.get(
                f"{self.BASE_URL}/crawl/{crawl_id}",
                headers=self.headers,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            status = data.get("status")

            logger.info(f"Crawl status: {status} | Pages found: {data.get('total', 0)}")

            if status == "completed":
                pages = []
                for item in data.get("data", []):
                    metadata = item.get("metadata", {})
                    pages.append(ScrapedPage(
                        url=item.get("url", ""),
                        title=metadata.get("title", "N/A"),
                        content=item.get("html", ""),
                        markdown=item.get("markdown", ""),
                        metadata=metadata,
                        scraped_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    ))
                logger.info(f"Crawl completed! Scraped {len(pages)} pages.")
                return pages
            elif status == "failed":
                raise RuntimeError(f"Crawl job failed: {data.get('error')}")

            time.sleep(poll_interval)
            elapsed += poll_interval

        raise TimeoutError(f"Crawl job timed out after {max_wait} seconds.")

    def search_web(self, query: str, limit: int = 5) -> list[dict]:
        """Search the web using Firecrawl's search endpoint."""
        logger.info(f"Searching web for: '{query}'")
        payload = {"query": query, "limit": limit, "scrapeOptions": {"formats": ["markdown"]}}
        response = requests.post(
            f"{self.BASE_URL}/search",
            headers=self.headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        if not data.get("success"):
            raise RuntimeError(f"Search failed: {data.get('error')}")

        results = data.get("data", [])
        logger.info(f"Found {len(results)} search results.")
        return results

    def save_results(self, data, filename: str):
        """Save scraped data to a JSON file."""
        if isinstance(data, list):
            serializable = [asdict(d) if hasattr(d, '__dataclass_fields__') else d for d in data]
        else:
            serializable = asdict(data) if hasattr(data, '__dataclass_fields__') else data

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to: {filename}")


def main():
    scraper = FirecrawlScraper()

    print("\n" + "="*60)
    print("       FIRECRAWL WEB SCRAPER DEMO")
    print("="*60)

    # Example 1: Scrape a single page
    print("\n[1] Scraping a single URL...")
    try:
        page = scraper.scrape_url("https://example.com")
        print(f"  Title   : {page.title}")
        print(f"  URL     : {page.url}")
        print(f"  Content : {page.markdown[:200]}...")
        scraper.save_results(page, "scraped_page.json")
    except Exception as e:
        print(f"  Error: {e}")

    # Example 2: Web Search
    print("\n[2] Searching the web...")
    try:
        results = scraper.search_web("Python machine learning tutorials 2024", limit=3)
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result.get('title', 'N/A')} - {result.get('url', 'N/A')}")
        scraper.save_results(results, "search_results.json")
    except Exception as e:
        print(f"  Error: {e}")

    print("\n✅ Scraping complete! Check output JSON files.")


if __name__ == "__main__":
    main()
