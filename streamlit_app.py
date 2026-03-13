import streamlit as st
from google import genai
import anthropic
import pdfplumber
import json
import io
import requests

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Regulus Engine — Demo",
    page_icon="✈",
    layout="wide",
)

# ── Styling ───────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.main { background: #0b1120; }
h1, h2, h3 { font-family: 'Space Mono', monospace !important; }
.stApp { background: #0b1120; color: #e8edf5; }
.block-container { padding-top: 2rem; max-width: 1200px; }

div[data-testid="stFileUploader"] {
    border: 2px dashed #1e3050;
    border-radius: 10px;
    padding: 1rem;
    background: #0f1a2e;
}

.card {
    background: #0f1a2e;
    border: 1px solid #1e3050;
    border-radius: 10px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.card-en  { border-top: 3px solid #4d9fff; }
.card-bm  { border-top: 3px solid #00e4b8; }

.tag {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    padding: 2px 8px;
    border-radius: 20px;
    margin-bottom: 0.75rem;
}
.tag-en      { background: rgba(77,159,255,0.15);  color: #4d9fff; border: 1px solid rgba(77,159,255,0.3); }
.tag-bm      { background: rgba(0,228,184,0.15);   color: #00e4b8; border: 1px solid rgba(0,228,184,0.3); }
.tag-sealion { background: rgba(255,179,71,0.15);  color: #ffb347; border: 1px solid rgba(255,179,71,0.3); }

.field-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    color: #7a8ba8;
    text-transform: uppercase;
    margin-bottom: 2px;
}
.field-value {
    font-size: 0.9rem;
    color: #e8edf5;
    margin-bottom: 1rem;
    line-height: 1.6;
}

.task-row {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    padding: 10px 12px;
    border-left: 2px solid #ffb347;
    background: rgba(255,179,71,0.04);
    border-radius: 0 6px 6px 0;
    margin-bottom: 8px;
}
.task-num {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #ffb347;
    min-width: 22px;
    padding-top: 2px;
}
.task-text { font-size: 0.85rem; color: #e8edf5; line-height: 1.55; }

.warning-row {
    padding: 8px 12px;
    border-left: 2px solid #ff6b9d;
    background: rgba(255,107,157,0.04);
    border-radius: 0 4px 4px 0;
    margin-bottom: 6px;
    font-size: 0.85rem;
    color: #e8edf5;
}

.pipeline-step {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #7a8ba8;
    margin-bottom: 4px;
}
.step-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
</style>
""", unsafe_allow_html=True)

# ── Model config ──────────────────────────────────────────────────────────────

GEMINI_MODEL  = "gemini-2.5-flash"
SEALION_MODEL = "aisingapore/Gemma-SEA-LION-v4-27B-IT"
SEALION_BASE  = "https://api.sea-lion.ai/v1"

# ── API clients ───────────────────────────────────────────────────────────────

@st.cache_resource
def get_gemini():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def sealion_translate(english_card: dict, target_lang: str, api_key: str) -> dict:
    """Translate an English work card dict into BM or BI using SEA-LION."""
    lang_name = "Bahasa Melayu" if target_lang == "bm" else "Bahasa Indonesia"
    authority  = "CAAM" if target_lang == "bm" else "DGCA"

    prompt = f"""You are a certified aviation maintenance translator specialising in {lang_name}.

Translate the following English aviation work card into {lang_name} for {authority}.

Rules:
- Return ONLY a valid JSON object — no preamble, no markdown fences
- Preserve ALL JSON key names exactly as-is (they stay in English)
- Translate all string values into {lang_name}
- AD numbers, part numbers, AMM/CMM references stay in English
- Use correct {authority} regulatory terminology
- Tasks must be unambiguous for a licensed {authority} engineer

English work card:
{json.dumps(english_card, ensure_ascii=False, indent=2)}

Return ONLY the translated JSON object."""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {
        "model": SEALION_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 2048,
    }

    resp = requests.post(
        f"{SEALION_BASE}/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()

    raw = resp.json()["choices"][0]["message"]["content"].strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


# ── Core generation ───────────────────────────────────────────────────────────

def generate_english_work_card(ad_text: str) -> dict:
    """Gemini generates English work card only (used when SEA-LION handles translation)."""
    client = get_gemini()
    ad_snippet = ad_text[:4000]

    prompt = f"""You are an aviation maintenance compliance expert.

Read the Airworthiness Directive below and return a structured JSON work card in English.

AD TEXT:
{ad_snippet}

JSON schema:
{{
  "workCardNumber": "WC-[AD number]",
  "adNumber": "AD number as written",
  "adTitle": "Short title",
  "issuingAuthority": "FAA/EASA/CAAM/DGCA/CAAT/CAAV",
  "applicability": "Affected aircraft",
  "complianceDeadline": "e.g. Within 100 flight hours",
  "requiredParts": ["part numbers if stated"],
  "tasks": [{{"step": 1, "description": "task", "reference": "AMM ref if given"}}],
  "safetyWarnings": ["WARNING/CAUTION statements"],
  "certifyingStaffCategory": "e.g. B1.1"
}}

Return ONLY the JSON object. No preamble, no markdown fences."""

    result = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    raw = result.text.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


def generate_bilingual_work_cards(ad_text: str, target_lang: str) -> tuple[dict, dict]:
    """Single Gemini call returns both English and translated cards."""
    client = get_gemini()
    lang_name = "Bahasa Melayu" if target_lang == "bm" else "Bahasa Indonesia"
    authority  = "CAAM" if target_lang == "bm" else "DGCA"
    ad_snippet = ad_text[:4000]

    prompt = f"""You are an aviation maintenance compliance expert and certified translator for {lang_name}.

Read the Airworthiness Directive below and return a JSON object with TWO keys:
- "english": the structured work card in English
- "translated": the same work card translated into {lang_name} for {authority}

AD TEXT:
{ad_snippet}

JSON schema for each work card:
{{
  "workCardNumber": "WC-[AD number]",
  "adNumber": "AD number as written",
  "adTitle": "Short title",
  "issuingAuthority": "FAA/EASA/CAAM/DGCA/CAAT/CAAV",
  "applicability": "Affected aircraft",
  "complianceDeadline": "e.g. Within 100 flight hours",
  "requiredParts": ["part numbers if stated"],
  "tasks": [{{"step": 1, "description": "task", "reference": "AMM ref if given"}}],
  "safetyWarnings": ["WARNING/CAUTION statements"],
  "certifyingStaffCategory": "e.g. B1.1"
}}

Translation rules:
- Preserve ALL JSON key names exactly — translate values only
- AD numbers, part numbers, AMM refs stay in English
- Use correct {authority} regulatory terminology
- Tasks must be unambiguous for a licensed engineer

Return ONLY the JSON object with "english" and "translated" keys. No preamble, no markdown fences."""

    result = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    raw = result.text.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(raw)
    return data["english"], data["translated"]


def extract_text_from_pdf(uploaded_file) -> str:
    with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n\n".join(pages).strip()


# ── Rendering ─────────────────────────────────────────────────────────────────

def render_work_card(card: dict, lang: str, translation_engine: str = "gemini"):
    is_en      = lang == "en"
    card_class = "card-en" if is_en else "card-bm"
    tag_class  = "tag-en" if is_en else ("tag-sealion" if translation_engine == "sealion" else "tag-bm")

    if is_en:
        tag_label = "ENGLISH · GEMINI 2.5 FLASH"
    elif translation_engine == "sealion":
        lang_str  = "BAHASA MELAYU" if lang == "bm" else "BAHASA INDONESIA"
        tag_label = f"{lang_str} · SEA-LION v4 27B"
    else:
        lang_str  = "BAHASA MELAYU" if lang == "bm" else "BAHASA INDONESIA"
        tag_label = f"{lang_str} · GEMINI 2.5 FLASH"

    html = f'<div class="card {card_class}"><span class="tag {tag_class}">{tag_label}</span>'

    def field(label, value):
        if not value:
            return ""
        return f'<div class="field-label">{label}</div><div class="field-value">{value}</div>'

    html += field("Work Card Number",    card.get("workCardNumber"))
    html += field("AD Number",           card.get("adNumber"))
    html += field("Title",               card.get("adTitle"))
    html += field("Issuing Authority",   card.get("issuingAuthority"))
    html += field("Applicability",       card.get("applicability"))
    html += field("Compliance Deadline", card.get("complianceDeadline"))
    html += field("Certifying Staff",    card.get("certifyingStaffCategory"))

    tasks = card.get("tasks") or []
    if tasks:
        html += '<div class="field-label" style="margin-bottom:8px">TASKS</div>'
        for t in tasks:
            step = str(t.get("step", "")).zfill(2)
            desc = t.get("description", "")
            ref  = t.get("reference", "")
            ref_html = f'<div style="font-size:0.75rem;color:#7a8ba8;margin-top:3px">Ref: {ref}</div>' if ref else ""
            html += f'<div class="task-row"><span class="task-num">{step}</span><div class="task-text">{desc}{ref_html}</div></div>'

    warnings = card.get("safetyWarnings") or []
    if warnings:
        html += '<div class="field-label" style="margin-bottom:8px;margin-top:12px">SAFETY WARNINGS</div>'
        for w in warnings:
            html += f'<div class="warning-row">⚠ {w}</div>'

    parts = card.get("requiredParts") or []
    if parts:
        html += field("Required Parts", " · ".join(parts))

    html += "</div>"
    return html


# ── UI ────────────────────────────────────────────────────────────────────────

st.markdown("""
<div style="margin-bottom: 2rem">
  <div style="font-family: Space Mono, monospace; font-size: 0.65rem; letter-spacing: 0.25em; color: #00e4b8; font-weight: 700; margin-bottom: 6px">
    REGULUS ENGINE — DEMO
  </div>
  <h1 style="font-size: 1.75rem; font-weight: 400; color: #e8edf5; margin: 0">
    AD → Bilingual Work Card
  </h1>
  <p style="color: #7a8ba8; font-size: 0.85rem; margin-top: 8px">
    Upload an Airworthiness Directive PDF. Choose a translation pipeline below.
  </p>
</div>
""", unsafe_allow_html=True)

# Mode selector
mode = st.radio(
    "Translation pipeline",
    options=["gemini", "sealion"],
    format_func=lambda x: (
        "Gemini 2.5 Flash — generation + translation in one call"
        if x == "gemini"
        else "Gemini 2.5 Flash (generation) + SEA-LION v4 27B (translation)"
    ),
    horizontal=True,
    label_visibility="collapsed",
)

# Pipeline diagram
if mode == "gemini":
    pipeline_html = """
    <div class="card" style="margin:1rem 0 1.5rem; display:flex; gap:2rem; flex-wrap:wrap; align-items:center">
      <div class="pipeline-step"><div class="step-dot" style="background:#4d9fff"></div>PDF Upload</div>
      <div style="color:#1e3050; font-family:monospace">→</div>
      <div class="pipeline-step"><div class="step-dot" style="background:#4d9fff"></div>Text Extraction</div>
      <div style="color:#1e3050; font-family:monospace">→</div>
      <div class="pipeline-step"><div class="step-dot" style="background:#9d7aff"></div>Work Card Generation (Gemini 2.5 Flash)</div>
      <div style="color:#1e3050; font-family:monospace">→</div>
      <div class="pipeline-step"><div class="step-dot" style="background:#9d7aff"></div>Translation (Gemini 2.5 Flash)</div>
    </div>"""
else:
    pipeline_html = """
    <div class="card" style="margin:1rem 0 1.5rem; display:flex; gap:2rem; flex-wrap:wrap; align-items:center">
      <div class="pipeline-step"><div class="step-dot" style="background:#4d9fff"></div>PDF Upload</div>
      <div style="color:#1e3050; font-family:monospace">→</div>
      <div class="pipeline-step"><div class="step-dot" style="background:#4d9fff"></div>Text Extraction</div>
      <div style="color:#1e3050; font-family:monospace">→</div>
      <div class="pipeline-step"><div class="step-dot" style="background:#9d7aff"></div>Work Card Generation (Gemini 2.5 Flash)</div>
      <div style="color:#1e3050; font-family:monospace">→</div>
      <div class="pipeline-step"><div class="step-dot" style="background:#ffb347"></div>Translation (SEA-LION v4 27B)</div>
    </div>"""

st.markdown(pipeline_html, unsafe_allow_html=True)

# Upload + options
col_upload, col_options = st.columns([2, 1])

with col_upload:
    uploaded = st.file_uploader(
        "Upload Airworthiness Directive (PDF)",
        type=["pdf"],
        label_visibility="collapsed",
    )

with col_options:
    target_lang = st.selectbox(
        "Translation language",
        options=["bm", "bi"],
        format_func=lambda x: "🇲🇾 Bahasa Melayu" if x == "bm" else "🇮🇩 Bahasa Indonesia",
    )
    show_raw  = st.checkbox("Show extracted PDF text", value=False)
    show_json = st.checkbox("Show raw JSON", value=False)

# ── Process ───────────────────────────────────────────────────────────────────

if uploaded:
    with st.spinner("Extracting text from PDF…"):
        try:
            ad_text = extract_text_from_pdf(uploaded)
        except Exception as e:
            st.error(f"PDF extraction failed: {e}")
            st.stop()

    if not ad_text.strip():
        st.error("Could not extract text from this PDF. It may be scanned/image-only.")
        st.stop()

    if show_raw:
        with st.expander("Extracted PDF text"):
            st.text(ad_text[:5000] + ("…" if len(ad_text) > 5000 else ""))

    if mode == "gemini":
        with st.spinner("Generating bilingual work cards with Gemini 2.5 Flash…"):
            try:
                english_card, translated_card = generate_bilingual_work_cards(ad_text, target_lang)
            except json.JSONDecodeError as e:
                st.error(f"Gemini returned invalid JSON: {e}")
                st.stop()
            except Exception as e:
                st.error(f"Gemini API error: {e}")
                st.stop()
        translation_engine = "gemini"

    else:
        # Check for SEA-LION key before making any API calls
        sealion_key = st.secrets.get("SEALION_API_KEY", "")
        if not sealion_key:
            st.error("SEA-LION API key not found. Add `SEALION_API_KEY` to your Streamlit secrets.")
            st.stop()

        with st.spinner("Generating English work card with Gemini 2.5 Flash…"):
            try:
                english_card = generate_english_work_card(ad_text)
            except json.JSONDecodeError as e:
                st.error(f"Gemini returned invalid JSON: {e}")
                st.stop()
            except Exception as e:
                st.error(f"Gemini API error: {e}")
                st.stop()

        lang_label = "Bahasa Melayu" if target_lang == "bm" else "Bahasa Indonesia"
        with st.spinner(f"Translating into {lang_label} with SEA-LION v4 27B…"):
            try:
                translated_card = sealion_translate(english_card, target_lang, sealion_key)
            except json.JSONDecodeError as e:
                st.error(f"SEA-LION returned invalid JSON: {e}")
                st.stop()
            except requests.HTTPError as e:
                st.error(f"SEA-LION API error: {e}")
                st.stop()
            except Exception as e:
                st.error(f"SEA-LION error: {e}")
                st.stop()
        translation_engine = "sealion"

    # Side-by-side output
    st.markdown("---")
    col_en, col_tr = st.columns(2)

    with col_en:
        st.markdown(render_work_card(english_card, "en"), unsafe_allow_html=True)
        if show_json:
            with st.expander("English JSON"):
                st.json(english_card)

    with col_tr:
        st.markdown(render_work_card(translated_card, target_lang, translation_engine), unsafe_allow_html=True)
        if show_json:
            lang_label = "Bahasa Melayu" if target_lang == "bm" else "Bahasa Indonesia"
            with st.expander(f"{lang_label} JSON"):
                st.json(translated_card)

else:
    st.markdown("""
    <div class="card" style="text-align:center; padding: 3rem; border-style: dashed;">
      <div style="font-size: 2rem; margin-bottom: 12px">✈</div>
      <div style="color: #7a8ba8; font-size: 0.9rem">Upload an AD PDF above to generate a bilingual work card</div>
    </div>
    """, unsafe_allow_html=True)