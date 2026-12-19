# TDS Virtual Teaching Assistant

An AI teaching assistant for the **Tools in Data Science (TDS)** course at IIT Madras. It answers student questions, including questions about screenshots, by retrieving relevant course pages and forum discussions from a Pinecone vector index and generating a cited answer with Google Gemini.

**Live app:** https://virtual-teaching-assistant-iitm.streamlit.app/

**Live API:** https://tds-project-1-ujvv.onrender.com

> Both run on free tiers: the first question after a period of inactivity can take up to ~1.5 minutes while the backend wakes up.

## Overview

The project has three parts:

1. **Scrapers** collect the knowledge base: the TDS Jan 2025 course website (Playwright → Markdown in `data/tds_pages_md/`) and the TDS Knowledge Base forum category on Discourse (posts from 1 Jan – 14 Apr 2025).
2. **Indexing** (`scripts/create_vectors.py`) chunks that content and upserts it into a Pinecone index with integrated inference (`llama-text-embed-v2`), across two namespaces: `markdown-content` and `forum-posts`. Lookup metadata is saved to `data/vector_store/*.pkl`.
3. **Serving**: a FastAPI backend (`api.py`) runs hybrid retrieval and calls Gemini to write the answer; a Streamlit frontend (`app/streamlit_app.py`) gives it a UI.

## Features

- **Semantic search** over course materials and forum posts with Pinecone's `llama-text-embed-v2` embeddings
- **Hybrid ranking** that blends vector similarity with TF-IDF keyword importance and term overlap
- **Cited answers**: every response includes links back to the course page or forum post it drew on
- **Image questions**: upload a screenshot (multipart or base64); Gemini describes it and the description joins the search query
- **Forum thread context**: the posts immediately before and after a matched forum post are included so replies aren't read in isolation
- **Authority-aware answers**: the prompt tells Gemini to prefer official course material, then instructor replies, then TA replies, over student posts when sources conflict
- **Streamlit UI** with text and image tabs, clickable sources and an API health check
- **Configurable model**: Gemini model chosen via the `GEMINI_MODEL` env var (default `gemini-3.5-flash-lite`)

## Search Architecture

For each question, both namespaces are queried (`top_k × 3` hits each) and every hit is re-scored:

1. **Vector similarity — 60%**
   Pinecone similarity score from `llama-text-embed-v2`. Hits scoring below 0.1 are dropped immediately.

2. **Keyword importance — 25%**
   IDF scores are computed at startup over all ~3,700 documents (course pages + forum posts), so the system learns which terms are rare and informative (e.g. `GA4`, `docker`) without a hand-written stop-word list. A term's importance is its normalised IDF, boosted for digits (×1.4) and `-`/`_` separators (×1.3). Query terms that appear in the hit's title count 0.6 × importance, in its content 0.4 ×. Word-importance lookups are memoised with `lru_cache`.

3. **Term overlap — 15%**
   Share of the query's significant terms (longer than 3 characters) found in the title and content, weighted slightly higher for forum posts (title 0.5 / content 0.9) than course pages (0.4 / 0.8).

**Final score** = `0.6 × similarity + 0.25 × keyword + 0.15 × overlap`. Results under **0.15** are discarded.

**Post-processing**

- **Chunking**: at index time, course pages are split into chunks of up to 3,000 characters on paragraph boundaries, falling back to sentence boundaries for long paragraphs.
- **Deduplication**: chunks from the same page (or the same forum post) are merged, keeping the best score. The top 3 results go to Gemini.
- **Context selection**: each source is cleaned of front-matter. Sources over 3,000 characters are trimmed to their highest-importance paragraphs (scored with the same IDF weights), so Gemini sees the most relevant parts of long pages.
- **Forum context**: for forum hits, the previous and next posts in the thread are attached as extra context.
- **Answer generation**: Gemini runs at temperature 0.1 with a structured prompt. Its `Answer:` / `Sources:` output is parsed into the response; if it cites no URLs, the top search results are used as links.

## Setup

**Requirements:** Python 3.10+, a [Pinecone](https://www.pinecone.io/) account, a [Google AI Studio](https://aistudio.google.com/apikey) API key.

1. **Clone and install**

   ```bash
   git clone https://github.com/ayushptl1810/TDS-PROJECT-1.git
   cd TDS-PROJECT-1
   pip install -r requirements.txt
   ```

2. **Create `.env`** in the project root

   ```
   PINECONE_API_KEY=your_pinecone_key
   GOOGLE_API_KEY=your_gemini_key
   GEMINI_MODEL=gemini-3.5-flash-lite      # optional
   API_BASE_URL=http://localhost:8000      # used by the Streamlit frontend
   _t=your_discourse_session_cookie        # only needed to re-scrape the forum
   ```

3. **Run the API**

   The scraped content (`data/tds_pages_md/`) and index metadata (`data/vector_store/`) are committed, so if your Pinecone key has access to an index already built by this project, you can start straight away:

   ```bash
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```

4. **Run the frontend** (in a second terminal)

   ```bash
   streamlit run app/streamlit_app.py
   ```

### Rebuilding the knowledge base (optional)

Run these from the repository root (paths are relative to it).


1. In the Pinecone console, create an index named **`llama-text-embed-v2-index`** with **integrated inference** enabled, model **`llama-text-embed-v2`**, metric **cosine**. The script does not create it for you.
2. Scrape the sources:

   ```bash
   playwright install chromium
   python scripts/scraper_website.py   # course site → data/tds_pages_md/
   python scripts/scraper_forum.py     # forum → data/tds_forum_posts.json (needs _t cookie)
   ```

3. Build the vectors:

   ```bash
   python scripts/create_vectors.py    # upserts to Pinecone, writes data/vector_store/*.pkl
   ```

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Health check; lists available endpoints |
| `POST` | `/api` | Ask a question (text and/or image) |
| `GET` | `/disk-usage` | Server disk usage in GB |

### Text question (JSON)

```bash
curl -X POST https://tds-project-1-ujvv.onrender.com/api \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I use Docker in this course?"}'
```

### Image question (multipart)

```bash
curl -X POST https://tds-project-1-ujvv.onrender.com/api \
  -F "question=What's wrong with this code?" \
  -F "image=@screenshot.png"
```

### Image question (base64 JSON)

```bash
curl -X POST https://tds-project-1-ujvv.onrender.com/api \
  -H "Content-Type: application/json" \
  -d '{"question": "Which model should I use?", "image": "<base64 or data:image/... URL>"}'
```

### Response

```json
{
  "answer": "Based on the course materials...",
  "links": [
    {
      "url": "https://discourse.onlinedegree.iitm.ac.in/t/...",
      "text": "Quoted or summarised source text"
    }
  ]
}
```

At most 3 links are returned. A request with neither question nor image returns `400`.

## License

See [LICENSE](LICENSE).
