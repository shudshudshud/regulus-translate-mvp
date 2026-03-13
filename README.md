# ✈ Regulus Engine — Demo

A minimal proof-of-concept that takes an Airworthiness Directive (AD) PDF and generates a bilingual maintenance work card using Gemini Flash 2.0.

**Pipeline:** PDF → text extraction → English work card (Gemini) → translated work card (Gemini) → side-by-side display

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your API key

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "AIza..."
```

Get a free key at [aistudio.google.com](https://aistudio.google.com) → Get API Key.

### 3. Run

```bash
streamlit run streamlit_app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your repo
3. Add `GEMINI_API_KEY` under **App settings → Secrets**

---

## Notes

- Works with text-based PDFs. Scanned/image-only ADs will not extract correctly.
- AD text is truncated to 12,000 characters before sending to Gemini — sufficient for most ADs.
- The **Show raw JSON** checkbox is useful during demos to show stakeholders the structured output.
- This demo has no database, no RAG, and no auth — it is for validation purposes only.