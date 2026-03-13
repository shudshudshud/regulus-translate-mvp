import streamlit as st
import anthropic
import google.generativeai as genai
import pdfplumber
import json
import io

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

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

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

.card-en { border-top: 3px solid #4d9fff; }
.card-bm { border-top: 3px solid #00e4b8; }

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
.tag-en { background: rgba(77,159,255,0.15); color: #4d9fff; border: 1px solid rgba(77,159,255,0.3); }
.tag-bm { background: rgba(0,228,184,0.15); color: #00e4b8; border: 1px solid rgba(0,228,184,0.3); }
.tag-gemini { background: rgba(157,122,255,0.15); color: #9d7aff; border: 1px solid rgba(157,122,255,0.3); }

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

.step-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
</style>
""", unsafe_allow_html=True)

# ── API clients ───────────────────────────────────────────────────────────────

@st.cache_resource
def get_claude():
    return anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])

@st.cache_resource
def get_gemini():
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    return genai.GenerativeModel("gemini-2.0-flash")

# ── Core functions ────────────────────────────────────────────────────────────

def extract_text_from_pdf(uploaded_file) -> str:
    """Extract all text from uploaded PDF using pdfplumber."""
    with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n\n".join(pages).strip()


def generate_english_work_card(ad_text: str) -> dict:
    """
    Step 1 — Claude Sonnet 4.6 reads the AD text and produces a
    structured English work card as JSON.
    """
    client = get_claude()

    prompt = f"""You are an aviation maintenance compliance expert. Read the following Airworthiness Directive and generate a structured work card.

AIRWORTHINESS DIRECTIVE TEXT:
{ad_text[:12000]}

Generate a complete work card as a JSON object with EXACTLY these fields:
{{
  "workCardNumber": "WC-[AD number or auto-generated]",
  "adNumber": "AD number as written in the document",
  "adTitle": "Short descriptive title of the AD",
  "issuingAuthority": "FAA / EASA / CAAM / DGCA / CAAT / CAAV",
  "applicability": "Aircraft types and models affected",
  "effectiveDate": "Effective date if stated, else null",
  "complianceDeadline": "e.g. Within 100 flight hours / Before next flight / At next scheduled maintenance",
  "requiredParts": ["list of part numbers or descriptions if specified, else empty array"],
  "toolsRequired": ["list of tools if specified, else empty array"],
  "tasks": [
    {{"step": 1, "description": "Task description", "reference": "AMM/SRM reference if given"}}
  ],
  "safetyWarnings": ["Any WARNING or CAUTION statements from the AD"],
  "regulatoryReferences": ["Other documents referenced"],
  "estimatedManHours": null,
  "certifyingStaffCategory": "e.g. B1.1 / B1.3 / any licensed engineer"
}}

RULES:
- Use ONLY information present in the AD text. Do not invent part numbers, intervals, or references.
- If a field cannot be determined, use null or an empty array.
- Tasks must be ordered and specific enough for a licensed engineer to execute.
- Return ONLY the JSON object. No preamble, no markdown fences, no explanation."""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text.strip()
    # Defensive strip of markdown fences
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


def translate_work_card(english_card: dict, target_lang: str) -> dict:
    """
    Step 2 — Gemini Flash 2.0 translates the English work card into
    Bahasa Melayu or Bahasa Indonesia, preserving JSON structure.
    """
    model = get_gemini()

    lang_name = "Bahasa Melayu (Malaysian)" if target_lang == "bm" else "Bahasa Indonesia"
    authority = "CAAM" if target_lang == "bm" else "DGCA"

    prompt = f"""You are a certified aviation maintenance document translator specialising in {lang_name} for the {authority} regulatory framework.

Translate the following work card from English into {lang_name}.

CRITICAL RULES:
1. Preserve ALL JSON field names exactly (do not translate keys).
2. Translate ONLY the string values and string items in arrays.
3. AD numbers, part numbers, AMM references, and regulatory document codes must remain in English exactly as written.
4. Use correct {authority} aviation maintenance terminology.
5. Task descriptions must be precise and unambiguous — technical language, not casual prose.
6. Return ONLY valid JSON. No preamble, no markdown fences.

Input work card:
{json.dumps(english_card, indent=2, ensure_ascii=False)}

Translated work card ({lang_name}):"""

    result = model.generate_content(prompt)
    raw = result.text.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


# ── Rendering helpers ─────────────────────────────────────────────────────────

def render_work_card(card: dict, lang: str):
    """Render a work card dict as formatted HTML."""

    is_en = lang == "en"
    card_class = "card-en" if is_en else "card-bm"
    tag_class = "tag-en" if is_en else "tag-bm"
    tag_label = "ENGLISH · CLAUDE SONNET 4.6" if is_en else (
        "BAHASA MELAYU · GEMINI FLASH 2.0" if lang == "bm" else "BAHASA INDONESIA · GEMINI FLASH 2.0"
    )

    html = f"""<div class="card {card_class}">
    <span class="tag {tag_class}">{tag_label}</span>"""

    def field(label, value):
        if not value:
            return ""
        return f'<div class="field-label">{label}</div><div class="field-value">{value}</div>'

    html += field("Work Card Number", card.get("workCardNumber"))
    html += field("AD Number", card.get("adNumber"))
    html += field("Title", card.get("adTitle"))

    cols = {
        "Issuing Authority": card.get("issuingAuthority"),
        "Applicability": card.get("applicability"),
        "Compliance Deadline": card.get("complianceDeadline"),
        "Certifying Staff": card.get("certifyingStaffCategory"),
    }
    for label, value in cols.items():
        html += field(label, value)

    # Tasks
    tasks = card.get("tasks") or []
    if tasks:
        html += '<div class="field-label" style="margin-bottom:8px">TASKS</div>'
        for t in tasks:
            step = str(t.get("step", "")).zfill(2)
            desc = t.get("description", "")
            ref = t.get("reference", "")
            ref_html = f'<div style="font-size:0.75rem;color:#7a8ba8;margin-top:3px">Ref: {ref}</div>' if ref else ""
            html += f'<div class="task-row"><span class="task-num">{step}</span><div class="task-text">{desc}{ref_html}</div></div>'

    # Safety warnings
    warnings = card.get("safetyWarnings") or []
    if warnings:
        html += '<div class="field-label" style="margin-bottom:8px;margin-top:12px">SAFETY WARNINGS</div>'
        for w in warnings:
            html += f'<div class="warning-row">⚠ {w}</div>'

    # Parts / tools
    parts = card.get("requiredParts") or []
    if parts:
        html += field("Required Parts", " · ".join(parts))

    tools = card.get("toolsRequired") or []
    if tools:
        html += field("Tools Required", " · ".join(tools))

    refs = card.get("regulatoryReferences") or []
    if refs:
        html += field("Regulatory References", " · ".join(refs))

    html += "</div>"
    return html


# ── UI ────────────────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div style="margin-bottom: 2rem">
  <div style="font-family: Space Mono, monospace; font-size: 0.65rem; letter-spacing: 0.25em; color: #00e4b8; font-weight: 700; margin-bottom: 6px">
    REGULUS ENGINE — DEMO
  </div>
  <h1 style="font-size: 1.75rem; font-weight: 400; color: #e8edf5; margin: 0">
    AD → Bilingual Work Card
  </h1>
  <p style="color: #7a8ba8; font-size: 0.85rem; margin-top: 8px">
    Upload an Airworthiness Directive PDF. Claude Sonnet 4.6 generates a structured English work card.
    Gemini Flash 2.0 translates it into Bahasa Melayu / Indonesia.
  </p>
</div>
""", unsafe_allow_html=True)

# Pipeline diagram
st.markdown("""
<div class="card" style="margin-bottom:2rem; display:flex; gap:2rem; flex-wrap:wrap; align-items:center">
  <div class="pipeline-step"><div class="step-dot" style="background:#4d9fff"></div>PDF Upload</div>
  <div style="color:#1e3050; font-family:monospace">→</div>
  <div class="pipeline-step"><div class="step-dot" style="background:#4d9fff"></div>Text Extraction (pdfplumber)</div>
  <div style="color:#1e3050; font-family:monospace">→</div>
  <div class="pipeline-step"><div class="step-dot" style="background:#ffb347"></div>Work Card (Claude Sonnet 4.6)</div>
  <div style="color:#1e3050; font-family:monospace">→</div>
  <div class="pipeline-step"><div class="step-dot" style="background:#9d7aff"></div>Translation (Gemini Flash 2.0)</div>
</div>
""", unsafe_allow_html=True)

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
    show_raw = st.checkbox("Show extracted PDF text", value=False)
    show_json = st.checkbox("Show raw JSON", value=False)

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

    # Step 1 — Claude
    with st.spinner("Claude Sonnet 4.6 generating English work card…"):
        try:
            english_card = generate_english_work_card(ad_text)
        except json.JSONDecodeError as e:
            st.error(f"Claude returned invalid JSON: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Claude API error: {e}")
            st.stop()

    # Step 2 — Gemini
    lang_label = "Bahasa Melayu" if target_lang == "bm" else "Bahasa Indonesia"
    with st.spinner(f"Gemini Flash 2.0 translating into {lang_label}…"):
        try:
            translated_card = translate_work_card(english_card, target_lang)
        except json.JSONDecodeError as e:
            st.error(f"Gemini returned invalid JSON: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Gemini API error: {e}")
            st.stop()

    # Render side by side
    st.markdown("---")
    col_en, col_bm = st.columns(2)

    with col_en:
        st.markdown(render_work_card(english_card, "en"), unsafe_allow_html=True)
        if show_json:
            with st.expander("English JSON"):
                st.json(english_card)

    with col_bm:
        st.markdown(render_work_card(translated_card, target_lang), unsafe_allow_html=True)
        if show_json:
            with st.expander(f"{lang_label} JSON"):
                st.json(translated_card)

else:
    st.markdown("""
    <div class="card" style="text-align:center; padding: 3rem; border-style: dashed;">
      <div style="font-size: 2rem; margin-bottom: 12px">✈</div>
      <div style="color: #7a8ba8; font-size: 0.9rem">Upload an AD PDF above to generate a bilingual work card</div>
    </div>
    """, unsafe_allow_html=True)