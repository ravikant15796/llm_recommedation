AI-Powered Event Market Research & Cvent Product Recommendation Engine
📌 Overview

This project automates event discovery and product recommendation for companies (e.g., Pfizer).
It combines search APIs, structured extraction, and AI-powered reasoning to:

Discover upcoming events (conferences, trade shows, innovation festivals, etc.) from web sources.

Normalize & structure event details (name, date, location, type, topics, organizer, etc.).

Recommend 1–3 relevant Cvent products using a hybrid rules + LLM justification approach.

Export results to CSV, JSON, or Parquet.

(Optional) Upsert results into Snowflake for enterprise analytics.

This solution demonstrates how AI can assist business development, marketing, and event strategy teams.

⚙️ Features

✅ Hybrid event discovery (Search API + scraping)

✅ Strong schema discipline with Pydantic models

✅ Rules + AI hybrid recommendation (prevents hallucinations)

✅ Mock mode (deterministic outputs for offline demos)

✅ Multiple output formats: CSV, JSON, Parquet

✅ Optional Snowflake integration



.
├── ai_event_research.py   # Main pipeline (single file prototype)
├── requirements.txt       # Python dependencies
├── .env                   # LLM Keys
├── README.md              # Documentation
└── out/                   # Generated outputs


▶️Usage
Normal Run (with live API calls)
python ai_event_research.py --company "Pfizer" --limit 10 --outdir ./out --formats csv


flowchart LR
    A[Search Agent<br/>(Tavily/Bing/SerpAPI)] -->|queries| B[Raw Search Results]
    B --> C[Optional Scraping<br/>(title + meta)]
    C --> D[LLM Extraction<br/>(Structured Events)]
    D --> E[Rule Engine + LLM]
    E --> F[Recommendations<br/>(Cvent Products)]
    F --> G[Outputs<br/>(CSV, JSON, Parquet)]
    G --> H[(Snowflake DB)]

Explanation:
Search Agent queries APIs for upcoming events related to the company.
Scraping enriches snippets with page titles/meta descriptions.
LLM Extraction (OpenAI / Ollama) parses structured event data.
Rule Engine + LLM recommend relevant Cvent products.
Outputs stored in out/ folder (CSV/JSON/Parquet).
Optionally, results are uploaded to Snowflake for enterprise use.



📊 Example Output (out/ folder)
Events CSV (out/events_20250824_082110_events.csv)
company,event_name,start_date,end_date,location,format,event_type,topics,organizer,source_urls
Pfizer,Pharmacy Show 2025,2025-10-12,2025-10-13,"NEC Birmingham, UK",Exhibition,Pharmacy Conference,[],,"https://www.thepharmacyshow.co.uk/exhibitors/pfizer-ltd"
Pfizer,Healthcare Conference,2025-06-06,2025-06-06,,Webcast,Investor Event,[],Pfizer Inc.,"https://repertoiremag.com/pfizer-to-present-at-upcoming-healthcare-conference.html"


📊 Recommendations CSV (out/events_20250824_082110_reco.csv)
company,event_name,recommended_products,justifications
Pfizer,Pharmacy Show 2025,"Onsite Solutions, Lead Capture, Event Marketing & Management Platform","Onsite Solutions for in-person check-in | Lead Capture for exhibitors | Core platform for registration & marketing"




📈 Business Value
Automates market research for events.
Provides actionable insights for sales & marketing.
Reduces manual effort in tracking competitor event participation.
Demonstrates applied GenAI in business intelligence.