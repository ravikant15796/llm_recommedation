"""
AI-Powered Event Market Research & Cvent Product Recommendation Engine
------------------------------------------------------------------------

This single-file, production-leaning prototype does the following:
1) Discovers events associated with a target company using a Search Agent (API-driven) and optional targeted scraping.
2) Normalizes and structures event data.
3) Recommends 1–3 relevant Cvent product categories per event using a rule+LLM hybrid with justifications.
4) Outputs results as CSV/JSON/Parquet and (optionally) upserts into Snowflake.

Highlights
- Hybrid discovery: search agent + (optional) site scraping
- Strong schema discipline with Pydantic
- Deterministic rule engine + LLM justification (prevents catalog hallucinations)
- Resilient error handling and retries (tenacity)
- Secrets via environment (.env supported)


Usage
------
# Create and fill .env (see Env Settings below)
python ai_event_research.py --company "Pfizer" --limit 10 --outdir ./out --formats csv json parquet --mock 0



Env Settings (.env example)
---------------------------
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
SEARCH_PROVIDER=tavily          
TAVILY_API_KEY=tvly-...
BING_API_KEY=...
SERPAPI_API_KEY=...
SNOWFLAKE_ACCOUNT=...
SNOWFLAKE_USER=...
SNOWFLAKE_PASSWORD=...
SNOWFLAKE_WAREHOUSE=...
SNOWFLAKE_DATABASE=...
SNOWFLAKE_SCHEMA=...
SNOWFLAKE_TABLE=EVENTS_CVENT_RECO

"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import requests


import argparse, json, logging, os, re, sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential
from pydantic import BaseModel, Field




# -----------------------------
# Data Schemas
# -----------------------------
class EventRecord(BaseModel):
    company: str = Field(...)
    event_name: str = Field(...)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    location: Optional[str] = None
    format: Optional[str] = None
    event_type: Optional[str] = None
    est_size: Optional[str] = None
    topics: List[str] = Field(default_factory=list)
    organizer: Optional[str] = None
    source_urls: List[str] = Field(default_factory=list)


class RecommendationRecord(BaseModel):
    event_name: str
    recommended_products: List[str]
    justifications: List[str]


class EventWithReco(BaseModel):
    event: EventRecord
    recommendation: RecommendationRecord


class SearchResult(BaseModel):
    url: str
    title: str
    snippet: str

# -----------------------------
# Constants – Cvent Catalog (fixed, prevents hallucination)
# -----------------------------
CV_CATALOG = [
    "Event Marketing & Management Platform",
    "Attendee Hub",
    "Onsite Solutions",
    "Lead Capture",
    "Appointments",
    "Surveys & Feedback",
]

# Simple rule mapping based on type/format/size keywords
RULES = [
    # (predicate, products)
    (lambda e: (e.event_type or "").lower() in {"trade show", "expo", "exhibition"},
     ["Onsite Solutions", "Lead Capture", "Event Marketing & Management Platform"]),
    (lambda e: (e.format or "").lower() in {"hybrid", "virtual"},
     ["Attendee Hub", "Event Marketing & Management Platform"]),
    (lambda e: (e.format or "").lower() == "in-person" and _size_ge(e.est_size, 500),
     ["Onsite Solutions", "Event Marketing & Management Platform"]),
    (lambda e: "network" in ",".join(e.topics).lower() or (e.event_type or "").lower() in {"partner summit", "forum"},
     ["Appointments", "Attendee Hub"]),
    (lambda e: True,  # default catch-all
     ["Event Marketing & Management Platform", "Surveys & Feedback"]),
]

def _size_ge(size_text: Optional[str], threshold: int) -> bool:
    if not size_text:
        return False
    # Extract an integer approx
    m = re.search(r"(\d{3,6})", size_text.replace(",", ""))
    if m:
        try:
            return int(m.group(1)) >= threshold
        except Exception:
            return False
    # heuristics
    if any(k in size_text.lower() for k in ["thousand", "k+"]):
        return True
    return False

# -----------------------------
# Settings / Secrets
# -----------------------------
class Settings:
    def __init__(self):
        from pathlib import Path
        # Basic .env loader (optional)
        env_path = Path(".env")
        if env_path.exists():
            try:
                for line in env_path.read_text().splitlines():
                    if not line.strip() or line.strip().startswith("#"):
                        continue
                    k, _, v = line.partition("=")
                    os.environ.setdefault(k.strip(), v.strip())
            except Exception:
                pass
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        self.OPENAI_MODEL = "gpt-4o-mini"
        self.SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "tavily")
        self.TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
        self.BING_API_KEY = os.getenv("BING_API_KEY")
        self.SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
        self.MOCK = "0"
        # Snowflake
        self.SNOWFLAKE_ACCOUNT = os.getenv("SNOWFLAKE_ACCOUNT")
        self.SNOWFLAKE_USER = os.getenv("SNOWFLAKE_USER")
        self.SNOWFLAKE_PASSWORD = os.getenv("SNOWFLAKE_PASSWORD")
        self.SNOWFLAKE_WAREHOUSE = os.getenv("SNOWFLAKE_WAREHOUSE")
        self.SNOWFLAKE_DATABASE = os.getenv("SNOWFLAKE_DATABASE")
        self.SNOWFLAKE_SCHEMA = os.getenv("SNOWFLAKE_SCHEMA")
        self.SNOWFLAKE_TABLE = os.getenv("SNOWFLAKE_TABLE", "EVENTS_CVENT_RECO")

SETTINGS = Settings()

# -----------------------------
# Search Agent (pluggable providers)
# -----------------------------
class SearchResult(BaseModel):
    url: str
    title: str
    snippet: str

class SearchAgent:
    def __init__(self, provider: str = "tavily"):
        self.provider = provider.lower()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def search(self, query: str, k: int = 10) -> List[SearchResult]:
    
        if self.provider == "tavily":
            return self._tavily(query, k)
        if self.provider == "bing":
            return self._bing(query, k)
        if self.provider == "serpapi":
            return self._serpapi(query, k)
        raise ValueError(f"Unsupported search provider: {self.provider}")


    def _tavily(self, query: str, k: int) -> List[SearchResult]:
        if not requests:
            raise RuntimeError("requests not installed; cannot call Tavily")
        api_key = SETTINGS.TAVILY_API_KEY
        if not api_key:
            raise RuntimeError("TAVILY_API_KEY missing")
        resp = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": api_key, "query": query, "max_results": k}
        )
        resp.raise_for_status()
        data = resp.json()
        print("#########",data)
        results = []
        for item in data.get("results", []):
            results.append(SearchResult(url=item.get("url", ""), title=item.get("title", ""), snippet=item.get("content", "")))
        return results

    def _bing(self, query: str, k: int) -> List[SearchResult]:
        if not requests:
            raise RuntimeError("requests not installed; cannot call Bing")
        api_key = SETTINGS.BING_API_KEY
        if not api_key:
            raise RuntimeError("BING_API_KEY missing")
        headers = {"Ocp-Apim-Subscription-Key": api_key}
        params = {"q": query, "count": k}
        resp = requests.get("https://api.bing.microsoft.com/v7.0/search", headers=headers, params=params)
        resp.raise_for_status()
        data = resp.json()
        web_pages = data.get("webPages", {}).get("value", [])
        return [SearchResult(url=i.get("url", ""), title=i.get("name", ""), snippet=i.get("snippet", "")) for i in web_pages]

    def _serpapi(self, query: str, k: int) -> List[SearchResult]:
        if not requests:
            raise RuntimeError("requests not installed; cannot call SerpAPI")
        api_key = SETTINGS.SERPAPI_API_KEY
        if not api_key:
            raise RuntimeError("SERPAPI_API_KEY missing")
        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "num": k,
        }
        resp = requests.get("https://serpapi.com/search", params=params)
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("organic_results", [])[:k]:
            results.append(SearchResult(url=item.get("link", ""), title=item.get("title", ""), snippet=item.get("snippet", "")))
        return results

# -----------------------------
# LLM Client (OpenAI)
# -----------------------------
class LLMClient:
    def __init__(self, model: str):
        self.model = model
        self._client = None
        if not SETTINGS.MOCK:
            try:
                from openai import OpenAI  # modern SDK
                if not SETTINGS.OPENAI_API_KEY:
                    raise RuntimeError("OPENAI_API_KEY not found. Please check your .env file")
                # ✅ Pass the key explicitly
                self._client = OpenAI(api_key=SETTINGS.OPENAI_API_KEY)
            except Exception as e:
                raise RuntimeError(f"Failed to initialize OpenAI client: {e}")


    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def extract_events(self, company: str, search_blurbs: List[SearchResult]) -> List[EventRecord]:
   
        if not self._client:
            raise RuntimeError("OpenAI client not initialized. Check OPENAI_API_KEY.")

        # Build prompt for structured JSON
        system = (
            "You are a precise research assistant. Extract only verifiable event facts from the snippets. "
            "Return strict JSON with an array 'events' where each item has: event_name, start_date, end_date, "
            "location, format, event_type, est_size, topics (array), organizer, source_urls (array). Use ISO dates if possible."
        )
        user = {
            "company": company,
            "snippets": [s.model_dump() for s in search_blurbs],
        }
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user)},
            ],
        )
        content = resp.choices[0].message.content
        data = json.loads(content or "{}")
        events = []
        for e in data.get("events", []):
            e["company"] = company
            events.append(EventRecord(**e))
        return events


    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def justify_recommendation(self, event: EventRecord, products: List[str]) -> List[str]:
        if SETTINGS.MOCK or not self._client:
            # Deterministic, readable justifications for demo
            notes = []
            if "Attendee Hub" in products and (event.format or "").lower() in {"hybrid", "virtual"}:
                notes.append("Attendee Hub aligns with hybrid format for virtual content and engagement.")
            if "Onsite Solutions" in products and (event.format or "").lower() == "in-person":
                notes.append("Onsite Solutions for check-in, badging, and session tracking at in-person scale.")
            if "Lead Capture" in products and (event.event_type or "").lower() in {"trade show", "expo", "exhibition"}:
                notes.append("Lead Capture suited to exhibitors collecting leads on a trade show floor.")
            if "Appointments" in products:
                notes.append("Appointments supports pre-scheduled 1:1 meetings for networking-heavy agendas.")
            if "Event Marketing & Management Platform" in products:
                notes.append("Core platform covers registration, website, and email for any organized event.")
            if "Surveys & Feedback" in products:
                notes.append("Surveys gather post-event feedback to improve recurring programs.")
            return notes[:max(1, len(products))]
        # LLM justification (kept concise)
        system = "Explain briefly, in bullet points, *why* the listed Cvent products fit the event."
        user = {
            "event": event.model_dump(),
            "products": products,
        }
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user)},
            ],
        )
        text = resp.choices[0].message.content or ""
        # Split bullets heuristically
        bullets = [b.strip(" -•\n") for b in re.split(r"[\n\r]+", text) if b.strip()]
        return bullets[: len(products)] or [text]

# -----------------------------
# Rule Engine + Orchestration
# -----------------------------
class Recommender:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def recommend(self, event: EventRecord) -> RecommendationRecord:
        products = self._apply_rules(event)
        # Ensure products belong to catalog & cap at 3
        products = [p for p in products if p in CV_CATALOG][:3]
        just = self.llm.justify_recommendation(event, products)
        return RecommendationRecord(event_name=event.event_name, recommended_products=products, justifications=just)

    def _apply_rules(self, e: EventRecord) -> List[str]:
        for predicate, prods in RULES:
            try:
                if predicate(e):
                    return prods
            except Exception:
                continue
        return ["Event Marketing & Management Platform", "Surveys & Feedback"]

# -----------------------------
# Optional: minimal scraping helper (title + meta description)
# -----------------------------
def basic_scrape(url: str) -> Dict[str, str]:
    if SETTINGS.MOCK or not requests:
        return {"url": url, "title": "", "description": ""}
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        html = r.text
        title = re.search(r"<title>(.*?)</title>", html, re.I | re.S)
        meta = re.search(r"<meta\s+name=\"description\"\s+content=\"(.*?)\"", html, re.I)
        return {"url": url, "title": title.group(1).strip() if title else "", "description": meta.group(1).strip() if meta else ""}
    except Exception:
        return {"url": url, "title": "", "description": ""}

# -----------------------------
# Pipeline
# -----------------------------
class Pipeline:
    def __init__(self, company: str, limit: int = 10, search_provider: str = "tavily", model: str = None):
        self.company = company
        self.limit = limit
        self.search = SearchAgent(search_provider)
        self.llm = LLMClient(model or SETTINGS.OPENAI_MODEL)
        self.reco = Recommender(self.llm)

    def run(self) -> List[EventWithReco]:
        # 1) Search
        queries = [
            f"upcoming {self.company} conferences 2025",
            f"{self.company} sponsoring trade show 2025",
            f"{self.company} attending major events 2025",
        ]
        results: List[SearchResult] = []
        for q in queries:
            try:
                results.extend(self.search.search(q, k=max(1, self.limit // len(queries))))
            except Exception as e:
                logging.warning(f"Search failed for '{q}': {e}")
        # Deduplicate by URL
        uniq: Dict[str, SearchResult] = {}
        for r in results:
            if r.url and r.url not in uniq:
                uniq[r.url] = r
        results = list(uniq.values())[: self.limit]

        # (Optional) scrape a bit more context for the top URLs
        scraped: List[Dict[str, str]] = [basic_scrape(r.url) for r in results]
        # Merge scraped descriptions back into snippets to help LLM
        merge_blurbs: List[SearchResult] = []
        for r, s in zip(results, scraped):
            snippet = r.snippet
            if s.get("title") or s.get("description"):
                snippet = f"{snippet}\nTITLE: {s.get('title','')}\nMETA: {s.get('description','')}"
            merge_blurbs.append(SearchResult(url=r.url, title=r.title, snippet=snippet))

        # 2) LLM extraction → structured events
        events = self.llm.extract_events(self.company, merge_blurbs)

        # 3) Recommend products per event
        out: List[EventWithReco] = []
        for e in events:
            rec = self.reco.recommend(e)
            out.append(EventWithReco(event=e, recommendation=rec))
        return out

# -----------------------------
# Output helpers
# -----------------------------
def to_dataframe(items: List[EventWithReco]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    events_rows = []
    rec_rows = []
    for it in items:
        e = it.event.model_dump()
        r = it.recommendation.model_dump()
        events_rows.append(e)
        rec_rows.append({
            "company": e["company"],
            "event_name": e["event_name"],
            "recommended_products": ", ".join(r["recommended_products"]),
            "justifications": " | ".join(r["justifications"]),
        })
    return pd.DataFrame(events_rows), pd.DataFrame(rec_rows)


def save_outputs(events_df: pd.DataFrame, rec_df: pd.DataFrame, outdir: str, formats: List[str]):
    os.makedirs(outdir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(outdir, f"events_{ts}")
    if "csv" in formats:
        events_df.to_csv(base + "_events.csv", index=False)
        rec_df.to_csv(base + "_reco.csv", index=False)
    if "json" in formats:
        events_df.to_json(base + "_events.json", orient="records")
        rec_df.to_json(base + "_reco.json", orient="records")
    if "parquet" in formats:
        try:
            events_df.to_parquet(base + "_events.parquet", index=False)
            rec_df.to_parquet(base + "_reco.parquet", index=False)
        except Exception as e:
            logging.warning(f"Parquet export failed (install pyarrow or fastparquet): {e}")

# -----------------------------
# Snowflake (optional)
# -----------------------------
def upsert_snowflake(events_df: pd.DataFrame, rec_df: pd.DataFrame):
    try:
        import snowflake.connector
    except Exception as e:
        logging.warning(f"Snowflake connector not installed: {e}")
        return
    if not (SETTINGS.SNOWFLAKE_ACCOUNT and SETTINGS.SNOWFLAKE_USER and SETTINGS.SNOWFLAKE_PASSWORD and SETTINGS.SNOWFLAKE_DATABASE and SETTINGS.SNOWFLAKE_SCHEMA):
        logging.warning("Snowflake env vars missing; skipping upload")
        return
    conn = snowflake.connector.connect(
        account=SETTINGS.SNOWFLAKE_ACCOUNT,
        user=SETTINGS.SNOWFLAKE_USER,
        password=SETTINGS.SNOWFLAKE_PASSWORD,
        warehouse=SETTINGS.SNOWFLAKE_WAREHOUSE,
        database=SETTINGS.SNOWFLAKE_DATABASE,
        schema=SETTINGS.SNOWFLAKE_SCHEMA,
    )
    cs = conn.cursor()
    try:
        # Create tables if not exist (simple schema)
        cs.execute(f"""
        CREATE TABLE IF NOT EXISTS {SETTINGS.SNOWFLAKE_TABLE}_EVENTS (
            COMPANY STRING,
            EVENT_NAME STRING,
            START_DATE STRING,
            END_DATE STRING,
            LOCATION STRING,
            FORMAT STRING,
            EVENT_TYPE STRING,
            EST_SIZE STRING,
            TOPICS ARRAY,
            ORGANIZER STRING,
            SOURCE_URLS ARRAY
        )""")
        cs.execute(f"""
        CREATE TABLE IF NOT EXISTS {SETTINGS.SNOWFLAKE_TABLE}_RECO (
            COMPANY STRING,
            EVENT_NAME STRING,
            RECOMMENDED_PRODUCTS ARRAY,
            JUSTIFICATIONS ARRAY
        )""")
        # Insert (naive append for demo; production: MERGE on (COMPANY, EVENT_NAME))
        for _, row in events_df.iterrows():
            cs.execute(
                f"INSERT INTO {SETTINGS.SNOWFLAKE_TABLE}_EVENTS VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    row.get("company"), row.get("event_name"), row.get("start_date"), row.get("end_date"),
                    row.get("location"), row.get("format"), row.get("event_type"), row.get("est_size"),
                    json.dumps(row.get("topics") or []), json.dumps(row.get("organizer")),
                ),
            )
        for _, row in rec_df.iterrows():
            cs.execute(
                f"INSERT INTO {SETTINGS.SNOWFLAKE_TABLE}_RECO VALUES (%s,%s,%s,%s)",
                (
                    row.get("company"), row.get("event_name"),
                    json.dumps((row.get("recommended_products") or "").split(", ")), 
                    json.dumps((row.get("justifications") or "").split(" | ")),
                ),
            )
        conn.commit()
        logging.info("Uploaded results to Snowflake.")
    finally:
        cs.close()
        conn.close()

# -----------------------------
# CLI
# -----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="AI Event Research & Cvent Recommender")
    p.add_argument("--company", required=True, help="Target company, e.g., 'Pfizer'")
    p.add_argument("--limit", type=int, default=9, help="Max search results to consider")
    p.add_argument("--search-provider", default=SETTINGS.SEARCH_PROVIDER, help="tavily|bing|serpapi")
    p.add_argument("--model", default=SETTINGS.OPENAI_MODEL, help="OpenAI model id")
    p.add_argument("--outdir", default="out", help="Output directory")
    p.add_argument("--formats", nargs="*", default=["csv", "json"], help="Any of: csv json parquet")
    p.add_argument("--mock", type=int, default=int(SETTINGS.MOCK), help="1=use mock data only")
    p.add_argument("--snowflake", action="store_true", help="Upload to Snowflake if env is set")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()

    # Override mock setting from CLI if provided
    if args.mock is not None:
        SETTINGS.MOCK = bool(args.mock)

    logging.info(f"Starting pipeline for company='{args.company}' (mock={SETTINGS.MOCK})")
    pipe = Pipeline(company=args.company, limit=args.limit, search_provider=args.search_provider, model=args.model)
    items = pipe.run()
    if not items:
        logging.warning("No events discovered.")
        return 0

    events_df, rec_df = to_dataframe(items)
    save_outputs(events_df, rec_df, args.outdir, args.formats)

    # Pretty print sample
    print("\n=== EVENTS ===")
    print(events_df.head(10).to_string(index=False))
    print("\n=== RECOMMENDATIONS ===")
    print(rec_df.head(10).to_string(index=False))

    if args.snowflake:
        upsert_snowflake(events_df, rec_df)

    return 0


if __name__ == "__main__":
    sys.exit(main())
