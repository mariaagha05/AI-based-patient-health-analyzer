"""
AI-Powered Patient Health Analyzer and Clinical Decision Support System
Run: streamlit run app.py

Safety: Educational/clinical decision-support aid only. Not a diagnostic device.
Patient data is held in Streamlit session state for this browser session and is not
persisted by this app. Deploy only with appropriate organizational privacy controls.
"""

from __future__ import annotations

import io
import json
import os
import re
import textwrap
from datetime import datetime
from typing import Any

import streamlit as st
from dotenv import load_dotenv

try:
    from groq import Groq, RateLimitError, APIConnectionError, APITimeoutError, APIStatusError
except ImportError:  # handled visibly by dependency check
    Groq = None
    RateLimitError = APIConnectionError = APITimeoutError = APIStatusError = Exception

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

load_dotenv()

# ----------------------------- Configuration -----------------------------
st.set_page_config(
    page_title="CareLens | Patient Health Analyzer",
    page_icon="✚",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
REQUEST_TIMEOUT = float(os.getenv("GROQ_TIMEOUT_SECONDS", "45"))
MAX_NOTES_CHARS = 3000
DISCLAIMER = (
    "This report is AI-assisted educational decision support, not a diagnosis, "
    "medical order, or substitute for a qualified clinician. Verify every finding "
    "against the patient, examination, and current clinical guidance."
)

# ----------------------------- Styling ------------------------------------
st.markdown(
    """
    <style>
    :root { --navy:#102a43; --teal:#087e8b; --mint:#e8f5f3; --ink:#243b53;
            --muted:#627d98; --line:#d9e2ec; --bg:#f5f8fb; }
    .stApp { background:var(--bg); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(245,248,251,.92); }
    [data-testid="stSidebar"] { background:#102a43; }
    [data-testid="stSidebar"] * { color:#f0f6fc !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:5px 0; }
    .brand {font-size:1.45rem;font-weight:800;letter-spacing:-.03em;color:#fff;}
    .brand-sub {font-size:.78rem;color:#c7d9e8;margin-top:-5px;}
    .hero {background:linear-gradient(115deg,#102a43,#087e8b);padding:25px 28px;
           border-radius:18px;color:white;margin-bottom:18px;}
    .hero h1 {color:white;font-size:clamp(1.45rem,3vw,2.2rem);margin:0 0 8px 0;}
    .hero p {color:#e4f4f4;margin:0;line-height:1.55;}
    .panel {background:#fff;border:1px solid var(--line);border-radius:15px;
            padding:17px 18px;margin:8px 0 14px 0;box-shadow:0 2px 10px rgba(16,42,67,.035);}
    .metric-label {font-size:.82rem;color:var(--muted);font-weight:600;}
    .metric-value {font-size:1.8rem;font-weight:800;color:var(--navy);}
    .muted {color:var(--muted);font-size:.9rem;}
    .risk-low {background:#e8f6ef;border-left:5px solid #23945f;padding:13px;border-radius:9px;}
    .risk-moderate {background:#fff5df;border-left:5px solid #d69e2e;padding:13px;border-radius:9px;}
    .risk-high {background:#fdecec;border-left:5px solid #c53030;padding:13px;border-radius:9px;}
    div.stButton > button {border-radius:10px;min-height:2.7rem;font-weight:650;}
    div[data-testid="stForm"] {background:white;border:1px solid var(--line);
       border-radius:14px;padding:16px;}
    input, textarea {font-size:16px !important;}
    @media(max-width:640px) {
      .hero {padding:19px 17px;border-radius:13px;}
      .panel {padding:14px;}
      [data-testid="stMetricValue"] {font-size:1.45rem;}
      section.main > div {padding-left: .8rem;padding-right:.8rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Utilities ----------------------------------
def get_secret_or_env(name: str, default: str = "") -> str:
    """Read Streamlit secrets first, then environment; never display the value."""
    try:
        value = st.secrets.get(name, None)
        if value:
            return str(value).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


def safe_text(value: Any, max_len: int = 1000) -> str:
    return str(value or "").strip()[:max_len]


def calculate_bmi(height_cm: float, weight_kg: float) -> float | None:
    if height_cm <= 0 or weight_kg <= 0:
        return None
    return round(weight_kg / ((height_cm / 100) ** 2), 1)


def validate_patient(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not data.get("patient_id"):
        errors.append("Enter a patient ID or anonymous reference.")
    if not data.get("age") or not 0 <= int(data["age"]) <= 120:
        errors.append("Age must be between 0 and 120 years.")
    for key, low, high, label in [
        ("height_cm", 30, 250, "Height"),
        ("weight_kg", 1, 500, "Weight"),
        ("systolic", 40, 300, "Systolic blood pressure"),
        ("diastolic", 20, 200, "Diastolic blood pressure"),
        ("heart_rate", 20, 250, "Heart rate"),
        ("temperature", 30, 45, "Temperature"),
        ("spo2", 50, 100, "SpO₂"),
        ("glucose", 1, 2000, "Blood glucose"),
    ]:
        value = data.get(key)
        if value is not None and not (low <= float(value) <= high):
            errors.append(f"{label} must be between {low} and {high}.")
    if data.get("systolic") and data.get("diastolic") and data["systolic"] <= data["diastolic"]:
        errors.append("Systolic pressure must be greater than diastolic pressure.")
    if len(data.get("notes", "")) > MAX_NOTES_CHARS:
        errors.append(f"Additional notes must be {MAX_NOTES_CHARS} characters or fewer.")
    if not data.get("symptoms") and not data.get("conditions"):
        errors.append("Provide current symptoms or relevant medical conditions so the analysis has context.")
    return errors


def urgent_flags(data: dict[str, Any]) -> list[str]:
    """Conservative screening prompts, not a validated triage algorithm."""
    flags = []
    symptoms = data.get("symptoms", "").lower()
    if any(term in symptoms for term in [
        "chest pain", "pressure in chest", "severe difficulty breathing",
        "can't breathe", "cannot breathe", "face drooping", "one-sided weakness",
        "sudden weakness", "unconscious", "not responding", "seizure",
        "severe bleeding", "suicidal"
    ]):
        flags.append("Reported symptom text contains a possible emergency warning sign.")
    if data.get("spo2") is not None and data["spo2"] < 90:
        flags.append("Reported oxygen saturation is below 90%.")
    if data.get("systolic") is not None and data["systolic"] >= 180:
        flags.append("Reported systolic blood pressure is 180 mmHg or higher.")
    if data.get("diastolic") is not None and data["diastolic"] >= 120:
        flags.append("Reported diastolic blood pressure is 120 mmHg or higher.")
    if data.get("temperature") is not None and data["temperature"] >= 40:
        flags.append("Reported temperature is 40°C or higher.")
    if data.get("heart_rate") is not None and (data["heart_rate"] < 40 or data["heart_rate"] > 150):
        flags.append("Reported heart rate is below 40 or above 150 bpm.")
    return flags


def build_prompt(data: dict[str, Any], flags: list[str]) -> str:
    payload = {
        "patient_information": data,
        "screening_flags_from_fixed_rules_not_diagnosis": flags,
    }
    return f"""
You are an assistive clinical information summarizer. Analyze the supplied data
for a qualified healthcare professional. This is NOT a diagnosis and NOT validated
clinical risk prediction. Do not invent missing facts, test results, guideline
citations, or certainty. Explicitly separate:
- Observed/reported facts (only what is in the input)
- Possible interpretations (uncertain, differential possibilities only)
- Missing information / limitations

Safety rules:
1. Do not diagnose or claim a condition is confirmed.
2. Do not prescribe drugs, give doses, or tell anyone to start, stop, or change medicines.
3. Do not calculate individualized treatment or medication dosing.
4. Do not infer sex, pregnancy, identity, or history from absent data.
5. If a warning sign appears, state that urgent in-person assessment may be needed.
   For possible immediate danger, advise contacting local emergency services now.
6. Avoid false reassurance. State when the available data is insufficient.
7. Give investigations only as options for clinician consideration, with rationale.
8. Risk label must be Low Risk, Moderate Risk, or High Risk and described as a
   preliminary, non-validated information-priority label—not a probability.
9. Tailor lifestyle suggestions cautiously; avoid exercise advice if symptoms may
   indicate acute illness. Include medication reconciliation and allergy checks.
10. Use plain, professional language and concise bullets.

Return ONLY valid JSON with this exact schema:
{{
 "health_summary": "string",
 "observed_information": ["string"],
 "symptom_analysis": ["string"],
 "possible_health_concerns": ["string"],
 "risk_factors": ["string"],
 "abnormal_observations": ["string"],
 "risk_assessment": {{
   "category": "Low Risk | Moderate Risk | High Risk",
   "reasoning": "string",
   "limitations": "string"
 }},
 "urgent_warning_indicators": ["string"],
 "follow_up_questions": ["string"],
 "investigations_for_clinician_consideration": ["string"],
 "lifestyle_and_preventive_support": ["string"],
 "medication_safety": ["string"],
 "physician_discussion_points": ["string"]
}}

Patient information (JSON):
{json.dumps(payload, ensure_ascii=False, default=str)}
""".strip()


def parse_ai_response(content: str) -> dict[str, Any]:
    if not content or not content.strip():
        raise ValueError("The AI service returned an empty response.")
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("The AI response was not valid structured JSON.")
        try:
            result = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("The AI response could not be parsed. Please retry.") from exc

    required = ["health_summary", "observed_information", "symptom_analysis",
                "possible_health_concerns", "risk_factors", "abnormal_observations",
                "risk_assessment", "urgent_warning_indicators", "follow_up_questions",
                "investigations_for_clinician_consideration",
                "lifestyle_and_preventive_support", "medication_safety",
                "physician_discussion_points"]
    if not isinstance(result, dict) or any(k not in result for k in required):
        raise ValueError("The AI response is missing required report sections.")
    risk = result.get("risk_assessment")
    if not isinstance(risk, dict) or risk.get("category") not in {
        "Low Risk", "Moderate Risk", "High Risk"
    }:
        raise ValueError("The AI response contains an invalid risk category.")
    for key in required:
        if key != "risk_assessment" and not isinstance(result[key], (str, list)):
            raise ValueError(f"The AI response has an invalid '{key}' section.")
    return result


def call_groq(data: dict[str, Any], model: str) -> dict[str, Any]:
    api_key = get_secret_or_env("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Groq API key not found. Add GROQ_API_KEY to your .env file "
            "or Streamlit secrets, then restart the app."
        )
    if Groq is None:
        raise RuntimeError("Groq SDK is missing. Install dependencies with: pip install -r requirements.txt")
    client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT, max_retries=2)
    flags = urgent_flags(data)
    prompt = build_prompt(data, flags)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Return only valid JSON. Follow all clinical safety constraints."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=2200,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content if response.choices else ""
        parsed = parse_ai_response(content or "")
        # Fixed-rule flags remain visible even if the LLM omits them.
        parsed["fixed_rule_screening_flags"] = flags
        return parsed
    except RateLimitError as exc:
        raise RuntimeError("Groq rate limit reached. Wait briefly and retry, or check your API quota.") from exc
    except APITimeoutError as exc:
        raise RuntimeError("The Groq request timed out. Check your connection and retry.") from exc
    except APIConnectionError as exc:
        raise RuntimeError("Could not connect to Groq. Check your internet connection and try again.") from exc
    except APIStatusError as exc:
        status = getattr(exc, "status_code", "unknown")
        if status == 401:
            raise RuntimeError("Groq rejected the API key. Check that GROQ_API_KEY is correct.") from exc
        if status == 404:
            raise RuntimeError("The selected Groq model was not found or is unavailable to this account. Change GROQ_MODEL in .env.") from exc
        raise RuntimeError(f"Groq returned an API error (HTTP {status}). Check model access and try again.") from exc
    except (ValueError, IndexError, TypeError) as exc:
        raise RuntimeError(str(exc)) from exc
    except Exception as exc:
        # Avoid exposing raw exception content, which may contain request details.
        raise RuntimeError("Unexpected AI service error. Please retry; no report was created.") from exc


def as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [safe_text(x, 600) for x in value if safe_text(x, 600)]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def report_text(patient: dict[str, Any], analysis: dict[str, Any]) -> str:
    lines = [
        "CARE LENS — PATIENT HEALTH ANALYSIS",
        f"Generated: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
        "",
        "PATIENT INFORMATION",
        f"Patient reference: {patient['patient_id']}",
        f"Name / anonymous identifier: {patient.get('name') or 'Not provided'}",
        f"Age: {patient['age']} | Gender: {patient.get('gender') or 'Not provided'}",
        f"Height: {patient.get('height_cm')} cm | Weight: {patient.get('weight_kg')} kg | BMI: {patient.get('bmi') or 'Not calculated'}",
        f"Blood pressure: {patient.get('systolic')}/{patient.get('diastolic')} mmHg",
        f"Heart rate: {patient.get('heart_rate')} bpm | Temperature: {patient.get('temperature')} °C",
        f"SpO₂: {patient.get('spo2')}% | Glucose: {patient.get('glucose')} (unit as entered: mg/dL)",
        f"Conditions: {patient.get('conditions') or 'Not provided'}",
        f"Medications: {patient.get('medications') or 'Not provided'}",
        f"Allergies: {patient.get('allergies') or 'Not provided'}",
        f"Family history: {patient.get('family_history') or 'Not provided'}",
        f"Smoking: {patient.get('smoking')}; Alcohol: {patient.get('alcohol')}",
        f"Symptoms: {patient.get('symptoms') or 'Not provided'}",
        f"Duration: {patient.get('symptom_duration') or 'Not provided'}",
        f"Additional notes: {patient.get('notes') or 'None'}",
        "",
        "CLINICAL OBSERVATIONS",
        f"BMI (calculated from entered height/weight): {patient.get('bmi') or 'Not calculated'}",
        "",
    ]
    sections = [
        ("Health summary", analysis.get("health_summary", "")),
        ("Observed information", analysis.get("observed_information", [])),
        ("Symptom analysis — possible interpretations", analysis.get("symptom_analysis", [])),
        ("Potential health concerns (not diagnoses)", analysis.get("possible_health_concerns", [])),
        ("Risk factors", analysis.get("risk_factors", [])),
        ("Abnormal observations", analysis.get("abnormal_observations", [])),
        ("Risk assessment", [
            f"Category: {analysis['risk_assessment']['category']}",
            analysis["risk_assessment"].get("reasoning", ""),
            f"Limitations: {analysis['risk_assessment'].get('limitations', '')}",
            "This is a preliminary, non-validated information-priority label—not a prediction."
        ]),
        ("Urgent warning indicators", analysis.get("urgent_warning_indicators", [])),
        ("Fixed-rule screening flags", analysis.get("fixed_rule_screening_flags", [])),
        ("Follow-up questions", analysis.get("follow_up_questions", [])),
        ("Investigations for clinician consideration", analysis.get("investigations_for_clinician_consideration", [])),
        ("Lifestyle and preventive support", analysis.get("lifestyle_and_preventive_support", [])),
        ("Medication safety", analysis.get("medication_safety", [])),
        ("Physician discussion points", analysis.get("physician_discussion_points", [])),
    ]
    for heading, content in sections:
        lines.extend([heading.upper()])
        items = as_list(content)
        lines.extend([f"• {item}" for item in items] if items else ["Not provided."])
        lines.append("")
    lines.extend(["IMPORTANT DISCLAIMER", DISCLAIMER])
    return "\n".join(lines)


def make_pdf(patient: dict[str, Any], analysis: dict[str, Any]) -> bytes:
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("PDF library is unavailable. Install requirements.txt or download the TXT report.")
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm,
        topMargin=16*mm, bottomMargin=16*mm, title="CareLens Patient Health Report"
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BrandTitle", parent=styles["Title"],
                              textColor=colors.HexColor("#102a43"), fontSize=19, leading=23))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"],
                              textColor=colors.HexColor("#087e8b"), spaceBefore=12, spaceAfter=5))
    styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"],
                              fontSize=8.5, leading=12, spaceAfter=3))
    story = [
        Paragraph("CareLens — Patient Health Analysis", styles["BrandTitle"]),
        Paragraph("AI-assisted clinical decision support report", styles["Italic"]),
        Spacer(1, 8),
        Paragraph("Patient information", styles["Section"]),
    ]
    patient_rows = [
        ["Patient reference", patient["patient_id"], "Age", str(patient["age"])],
        ["Name / identifier", patient.get("name") or "Not provided", "Gender", patient.get("gender") or "Not provided"],
        ["Height / Weight", f"{patient.get('height_cm')} cm / {patient.get('weight_kg')} kg", "BMI", str(patient.get("bmi") or "N/A")],
        ["Blood pressure", f"{patient.get('systolic')}/{patient.get('diastolic')} mmHg", "Heart rate", f"{patient.get('heart_rate')} bpm"],
        ["Temperature", f"{patient.get('temperature')} °C", "SpO₂", f"{patient.get('spo2')}%"],
        ["Glucose", f"{patient.get('glucose')} mg/dL (entered unit)", "Symptoms", patient.get("symptoms") or "Not provided"],
    ]
    table = Table(patient_rows, colWidths=[29*mm, 58*mm, 25*mm, 55*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#e8f5f3")),
        ("BACKGROUND", (2,0), (2,-1), colors.HexColor("#e8f5f3")),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#d9e2ec")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("FONTSIZE", (0,0), (-1,-1), 7.5),
        ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    story.append(table)
    story.append(Paragraph("AI-assisted analysis", styles["Section"]))
    sections = [
        ("Health summary", analysis.get("health_summary", "")),
        ("Observed information", analysis.get("observed_information", [])),
        ("Symptom analysis", analysis.get("symptom_analysis", [])),
        ("Potential health concerns — not diagnoses", analysis.get("possible_health_concerns", [])),
        ("Risk factors", analysis.get("risk_factors", [])),
        ("Abnormal observations", analysis.get("abnormal_observations", [])),
        ("Risk assessment", [
            analysis["risk_assessment"].get("category", ""),
            analysis["risk_assessment"].get("reasoning", ""),
            "Limitations: " + analysis["risk_assessment"].get("limitations", "")
        ]),
        ("Urgent warning indicators", analysis.get("urgent_warning_indicators", [])),
        ("Follow-up questions", analysis.get("follow_up_questions", [])),
        ("Investigations for clinician consideration", analysis.get("investigations_for_clinician_consideration", [])),
        ("Lifestyle and preventive support", analysis.get("lifestyle_and_preventive_support", [])),
        ("Medication safety", analysis.get("medication_safety", [])),
        ("Physician discussion points", analysis.get("physician_discussion_points", [])),
    ]
    for heading, content in sections:
        story.append(Paragraph(heading, styles["Section"]))
        items = as_list(content)
        if not items:
            items = ["Not provided."]
        for item in items:
            story.append(Paragraph("• " + item.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["SmallBody"]))
    story.extend([
        Spacer(1, 10),
        Paragraph("Important disclaimer", styles["Section"]),
        Paragraph(DISCLAIMER, styles["SmallBody"]),
        Paragraph("Generated: " + datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"), styles["SmallBody"]),
    ])
    doc.build(story)
    return buffer.getvalue()


# ----------------------------- Session state ------------------------------
if "assessments" not in st.session_state:
    st.session_state.assessments = []
if "current_patient" not in st.session_state:
    st.session_state.current_patient = None
if "current_analysis" not in st.session_state:
    st.session_state.current_analysis = None
if "analysis_error" not in st.session_state:
    st.session_state.analysis_error = None

# ----------------------------- Sidebar ------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">✚ CareLens</div><div class="brand-sub">PATIENT HEALTH INTELLIGENCE</div>', unsafe_allow_html=True)
    st.divider()
    page = st.radio(
        "Navigation",
        ["Dashboard", "New Assessment", "Analysis Report", "AI & Safety"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("CLINICAL SUPPORT TOOL")
    st.caption("For trained healthcare professionals. Not for emergency triage or self-diagnosis.")
    model_name = st.text_input("Groq model", value=DEFAULT_MODEL, help="Set GROQ_MODEL in .env for a persistent model choice.")
    st.caption("API key: " + ("Configured" if get_secret_or_env("GROQ_API_KEY") else "Not configured"))

# ----------------------------- Header -------------------------------------
def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_list(title: str, value: Any) -> None:
    st.markdown(f"**{title}**")
    items = as_list(value)
    if items:
        for item in items:
            st.markdown(f"- {item}")
    else:
        st.caption("No information returned.")


# ----------------------------- Dashboard ----------------------------------
if page == "Dashboard":
    hero("Patient Health Overview", "A clear workspace for structured patient information and AI-assisted clinical review.")
    assessments = st.session_state.assessments
    total = len(assessments)
    counts = {
        "High Risk": sum(x["analysis"]["risk_assessment"]["category"] == "High Risk" for x in assessments),
        "Moderate Risk": sum(x["analysis"]["risk_assessment"]["category"] == "Moderate Risk" for x in assessments),
        "Low Risk": sum(x["analysis"]["risk_assessment"]["category"] == "Low Risk" for x in assessments),
    }
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Analyzed this session", "High risk", "Moderate risk", "Low risk"],
                                 [total, counts["High Risk"], counts["Moderate Risk"], counts["Low Risk"]]):
        with col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">{label}</div><div class="metric-value">{value}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
    st.subheader("Workspace")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Recent assessments**")
        if assessments:
            for item in reversed(assessments[-5:]):
                p = item["patient"]
                risk = item["analysis"]["risk_assessment"]["category"]
                st.write(f"**{p['patient_id']}** · {p.get('name') or 'Anonymous'}")
                st.caption(f"{item['created']} · {risk}")
                st.divider()
        else:
            st.info("No assessments in this session yet. Start with New Assessment.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Assessment distribution**")
        if total:
            try:
                import plotly.express as px
                import pandas as pd
                chart_df = pd.DataFrame({"Risk category": list(counts.keys()), "Assessments": list(counts.values())})
                fig = px.pie(chart_df, names="Risk category", values="Assessments", hole=.58)
                fig.update_layout(margin=dict(t=10,b=10,l=5,r=5), height=260, legend_title=None)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.write(counts)
        else:
            st.caption("Risk distribution will appear after the first completed assessment.")
        st.markdown("</div>", unsafe_allow_html=True)
    st.subheader("Clinical workflow")
    st.write("1. Enter patient information → 2. Validate observations → 3. Generate AI-assisted analysis → 4. Clinician reviews and downloads report.")
    st.warning("Emergency symptoms require immediate clinical assessment. Do not wait for an AI-generated report.")
    st.caption("Session metrics are temporary and reset when the Streamlit session ends.")

# ----------------------------- New Assessment -----------------------------
elif page == "New Assessment":
    hero("New Patient Assessment", "Enter only the information needed for this review. Use an anonymous patient reference whenever possible.")
    with st.form("patient_form", clear_on_submit=False):
        st.subheader("Patient identification")
        c1, c2, c3 = st.columns(3)
        with c1:
            patient_id = st.text_input("Patient ID / anonymous reference *", max_chars=50, placeholder="e.g. PT-001")
        with c2:
            patient_name = st.text_input("Name or anonymous label (optional)", max_chars=80)
        with c3:
            age = st.number_input("Age (years) *", min_value=0, max_value=120, value=30, step=1)
        gender = st.selectbox("Gender (optional)", ["Not specified", "Female", "Male", "Other / self-described", "Prefer not to say"])
        st.subheader("Vitals and measurements")
        a,b,c = st.columns(3)
        with a:
            height = st.number_input("Height (cm)", min_value=30.0, max_value=250.0, value=170.0, step=0.5)
            systolic = st.number_input("Systolic BP (mmHg)", min_value=40, max_value=300, value=120)
            heart_rate = st.number_input("Heart rate (bpm)", min_value=20, max_value=250, value=75)
        with b:
            weight = st.number_input("Weight (kg)", min_value=1.0, max_value=500.0, value=70.0, step=0.5)
            diastolic = st.number_input("Diastolic BP (mmHg)", min_value=20, max_value=200, value=80)
            temperature = st.number_input("Temperature (°C)", min_value=30.0, max_value=45.0, value=36.8, step=0.1)
        with c:
            spo2 = st.number_input("Oxygen saturation SpO₂ (%)", min_value=50, max_value=100, value=98)
            glucose = st.number_input("Blood glucose (mg/dL)", min_value=1.0, max_value=2000.0, value=100.0, step=1.0)
            st.caption("Record the actual glucose unit in Additional notes if not mg/dL.")
        st.subheader("Medical history")
        d,e = st.columns(2)
        with d:
            conditions = st.text_area("Existing medical conditions", max_chars=1200, height=90)
            medications = st.text_area("Current medications (names only)", max_chars=1200, height=90)
            allergies = st.text_area("Known allergies / reactions", max_chars=800, height=75)
        with e:
            family_history = st.text_area("Family medical history", max_chars=1000, height=90)
            smoking = st.selectbox("Smoking / tobacco", ["Not known", "Never", "Former", "Current", "Prefer not to say"])
            alcohol = st.selectbox("Alcohol use", ["Not known", "Never", "Occasional", "Regular", "Prefer not to say"])
        st.subheader("Current concern")
        symptoms = st.text_area("Current symptoms *", max_chars=1600, height=100, placeholder="Describe symptoms in the patient's own words where possible.")
        symptom_duration = st.text_input("Symptom duration", max_chars=120, placeholder="e.g. 3 days")
        notes = st.text_area("Additional medical notes", max_chars=MAX_NOTES_CHARS, height=100)
        consent = st.checkbox("I confirm I am authorized to enter this information and will review the AI output clinically.")
        submitted = st.form_submit_button("Validate and analyze patient", type="primary", use_container_width=True)

    if submitted:
        patient = {
            "patient_id": safe_text(patient_id, 50),
            "name": safe_text(patient_name, 80),
            "age": int(age),
            "gender": gender if gender != "Not specified" else "",
            "height_cm": float(height), "weight_kg": float(weight),
            "systolic": int(systolic), "diastolic": int(diastolic),
            "heart_rate": int(heart_rate), "temperature": float(temperature),
            "spo2": int(spo2), "glucose": float(glucose),
            "conditions": safe_text(conditions, 1200),
            "medications": safe_text(medications, 1200),
            "allergies": safe_text(allergies, 800),
            "family_history": safe_text(family_history, 1000),
            "smoking": smoking, "alcohol": alcohol,
            "symptoms": safe_text(symptoms, 1600),
            "symptom_duration": safe_text(symptom_duration, 120),
            "notes": safe_text(notes, MAX_NOTES_CHARS),
        }
        patient["bmi"] = calculate_bmi(patient["height_cm"], patient["weight_kg"])
        errors = validate_patient(patient)
        if not consent:
            errors.append("Confirm authorization and clinical review before submitting.")
        if errors:
            for error in errors:
                st.error(error)
        else:
            flags = urgent_flags(patient)
            if flags:
                st.error("Potential urgent warning indicators detected in entered information.")
                for flag in flags:
                    st.write(f"- {flag}")
                st.warning("If the patient may be in immediate danger, arrange emergency assessment now. Do not delay for AI analysis.")
            with st.spinner("Requesting structured analysis from Groq…"):
                try:
                    result = call_groq(patient, model_name.strip())
                    record = {
                        "patient": patient, "analysis": result,
                        "created": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
                    }
                    st.session_state.current_patient = patient
                    st.session_state.current_analysis = result
                    st.session_state.analysis_error = None
                    st.session_state.assessments.append(record)
                    st.success("Analysis received. Review all sections before clinical use.")
                    st.info("Open Analysis Report in the sidebar to review or download the report.")
                except RuntimeError as exc:
                    st.session_state.analysis_error = str(exc)
                    st.error(str(exc))
                    st.caption("No AI report was generated. Correct the configuration or retry; no results have been fabricated.")

# ----------------------------- Analysis Report ----------------------------
elif page == "Analysis Report":
    hero("Patient Analysis Report", "Review the submitted observations and AI-generated possibilities separately.")
    patient = st.session_state.current_patient
    analysis = st.session_state.current_analysis
    if not patient or not analysis:
        st.info("There is no completed assessment in this session. Submit a patient assessment first.")
    else:
        st.markdown(f"**Patient reference:** {patient['patient_id']}  ·  **Age:** {patient['age']}")
        category = analysis["risk_assessment"]["category"]
        css_class = {"Low Risk":"risk-low","Moderate Risk":"risk-moderate","High Risk":"risk-high"}[category]
        st.markdown(f'<div class="{css_class}"><b>Preliminary information-priority category: {category}</b><br>{analysis["risk_assessment"].get("reasoning","")}<br><small>Not a validated clinical prediction or diagnosis.</small></div>', unsafe_allow_html=True)
        flags = urgent_flags(patient)
        ai_flags = as_list(analysis.get("urgent_warning_indicators"))
        all_flags = list(dict.fromkeys(flags + ai_flags))
        if all_flags:
            st.error("Urgent warning indicators — clinician review required")
            for flag in all_flags:
                st.write(f"- {flag}")
            st.warning("For possible immediate danger, contact local emergency services or arrange urgent in-person care. Do not rely on this application to triage.")
        st.subheader("Patient and observed information")
        st.write(f"**Summary:** {analysis.get('health_summary','')}")
        st.write(f"**Vitals:** BP {patient['systolic']}/{patient['diastolic']} mmHg · HR {patient['heart_rate']} bpm · Temp {patient['temperature']} °C · SpO₂ {patient['spo2']}% · BMI {patient['bmi']}")
        render_list("Observed information", analysis.get("observed_information"))
        st.subheader("AI-generated possibilities — not confirmed diagnoses")
        render_list("Symptom analysis", analysis.get("symptom_analysis"))
        render_list("Potential health concerns", analysis.get("possible_health_concerns"))
        render_list("Risk factors", analysis.get("risk_factors"))
        render_list("Abnormal observations", analysis.get("abnormal_observations"))
        st.subheader("Risk assessment explanation")
        st.write(analysis["risk_assessment"].get("reasoning", ""))
        st.caption(analysis["risk_assessment"].get("limitations", ""))
        st.subheader("Clinician follow-up")
        render_list("Suggested follow-up questions", analysis.get("follow_up_questions"))
        render_list("Investigations for clinician consideration", analysis.get("investigations_for_clinician_consideration"))
        st.subheader("AI-assisted treatment support")
        render_list("Lifestyle and preventive support", analysis.get("lifestyle_and_preventive_support"))
        render_list("Medication safety considerations", analysis.get("medication_safety"))
        render_list("Questions / discussion points for treating physician", analysis.get("physician_discussion_points"))
        st.divider()
        st.warning(DISCLAIMER)
        full_text = report_text(patient, analysis)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("Download report (.txt)", data=full_text.encode("utf-8"),
                               file_name=f"carelens_report_{patient['patient_id']}.txt",
                               mime="text/plain", use_container_width=True)
        with c2:
            if REPORTLAB_AVAILABLE:
                try:
                    pdf_bytes = make_pdf(patient, analysis)
                    st.download_button("Download report (PDF)", data=pdf_bytes,
                                       file_name=f"carelens_report_{patient['patient_id']}.pdf",
                                       mime="application/pdf", use_container_width=True)
                except Exception:
                    st.error("PDF generation failed. Use the TXT download instead.")
            else:
                st.caption("PDF support unavailable; install reportlab to enable PDF export.")

# ----------------------------- AI & Safety -------------------------------
elif page == "AI & Safety":
    hero("AI in Healthcare: Benefits, Boundaries & Safety", "A transparent overview of what this assistant can—and cannot—do.")
    topics = [
        ("Benefits of AI in healthcare", "AI can help organize complex information, summarize reported symptoms, highlight data that may deserve attention, prepare follow-up questions, and support consistent documentation. It can save time when used with appropriate oversight."),
        ("Limitations of AI-assisted diagnosis", "Language models can misunderstand context, omit important possibilities, or generate plausible-sounding but incorrect statements. They do not perform examinations, verify measurements, or replace clinical reasoning. Output quality depends on input quality and model behavior."),
        ("Algorithmic bias", "Model outputs may vary with age, sex, language, disability, socioeconomic context, and how well groups are represented in training data. Review recommendations for fairness and relevance; do not assume equal performance across populations."),
        ("Patient privacy and data protection", "This app does not write records to a database; current assessment data is kept in Streamlit session state. However, data entered into the form is sent to Groq for model processing. Do not enter identifiable or sensitive information unless your organization has approved the vendor, contract, data handling, retention, and applicable legal basis. Use anonymous IDs and deploy behind appropriate access controls."),
        ("Human medical supervision", "A qualified clinician must verify every observation, interpret results in context, decide whether investigations are appropriate, and make all diagnosis and treatment decisions. The application must not be used as an emergency service or autonomous triage tool."),
        ("Incomplete or inaccurate information", "Incorrect units, transcription errors, missing medication/allergy history, uncalibrated devices, or omitted symptoms can change the output. Confirm source, timing, units, and measurement quality before relying on any summary."),
    ]
    for heading, body in topics:
        with st.expander(heading, expanded=heading == "Benefits of AI in healthcare"):
            st.write(body)
    st.subheader("Clinical safety rules built into this application")
    st.markdown("""
    - No confirmed diagnosis is generated.
    - No medication is prescribed and no individualized dosage is calculated.
    - The risk label is preliminary and non-validated—not a probability.
    - Simple fixed-rule warning indicators supplement, but do not replace, clinical triage.
    - API failures produce an error; the app does not fabricate a report.
    - A clinician must review all AI-generated content before use.
    """)
    st.subheader("Privacy deployment checklist")
    st.markdown("""
    1. Use anonymous patient references and minimum necessary data.
    2. Confirm organizational approval for Groq and review its current data-processing terms.
    3. Use HTTPS, authentication, role-based access, secure hosting, and appropriate audit controls.
    4. Define retention/deletion procedures and comply with applicable local healthcare/privacy laws.
    5. Do not use real patient data in development or testing without authorization.
    """)
    st.info("This sample is not certified as a medical device and has not been clinically validated.")
