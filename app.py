
import io
import json
import time

import pdfplumber
import streamlit as st

from google import genai
from google.genai import errors

from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)


# ---------------------------------------
# GEMINI CONFIGURATION
# ---------------------------------------

client = genai.Client()  # Reads GEMINI_API_KEY automatically

MODELS = [
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite"
]


# ---------------------------------------
# READ RESUME PDF
# ---------------------------------------

def read_pdf(file):

    with pdfplumber.open(file) as pdf:
        return "\n".join(
            page.extract_text() or ""
            for page in pdf.pages
        )


# ---------------------------------------
# GEMINI JSON RESPONSE
# ---------------------------------------

def ask_json(system, user):

    last_error = None

    for model in MODELS:

        for attempt in range(3):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=user,
                    config={
                        "system_instruction": system,
                        "response_mime_type": "application/json",
                    },
                )

                return json.loads(response.text)

            except errors.APIError as e:

                last_error = e

                if e.code in (429, 500, 503):

                    time.sleep(2 ** attempt * 2)
                    continue

                raise

            except json.JSONDecodeError as e:

                last_error = e
                break

    if last_error:
        raise last_error

    raise Exception("Unable to generate valid JSON response.")


# ---------------------------------------
# RESUME ANALYSIS
# ---------------------------------------

def analyze(resume, job):

    system = (
        "You are an ATS resume analyst. "
        "Return ONLY valid JSON."
    )

    prompt = f"""
RESUME:
{resume}

JOB DESCRIPTION:
{job}

Return JSON with keys:

"required_skills" (list),
"matched" (list),
"gaps" (list),
"score" (integer 0-100),
"summary" (string).
"""

    return ask_json(system, prompt)


# ---------------------------------------
# RESUME TAILORING
# ---------------------------------------

def tailor(resume, job, analysis):

    system = (
        "You rewrite resumes for a specific job. "
        "NEVER invent skills, employers, dates, or numbers. "
        "Only reword and reorder what already exists. "
        "Return ONLY valid JSON."
    )

    prompt = f"""
RESUME:
{resume}

JOB DESCRIPTION:
{job}

ANALYSIS:
{json.dumps(analysis)}

Return JSON with keys:

"name" (string),
"contact" (string or object),
"summary" (string),
"skills" (list),
"experience" (list of objects containing title and bullets),
"education" (list of strings),
"certifications" (list of strings),
"changes" (list of short strings describing what you changed),
"new_score" (integer 0-100).
"""

    return ask_json(system, prompt)


# ---------------------------------------
# PDF GENERATION
# ---------------------------------------

def make_pdf(r):

    buf = io.BytesIO()

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    # Convert dictionaries, lists and other values into strings
    def clean_text(value):

        if value is None:
            return ""

        if isinstance(value, dict):

            return " | ".join(
                f"{key}: {clean_text(val)}"
                for key, val in value.items()
            )

        if isinstance(value, list):

            return ", ".join(
                clean_text(item)
                for item in value
            )

        return str(value)

    # Convert a value into a list
    def as_list(value):

        if value is None:
            return []

        if isinstance(value, list):
            return value

        return [value]

    # Create safe ReportLab paragraphs
    def p(text, style="Normal"):

        safe_text = escape(clean_text(text))

        return Paragraph(
            safe_text,
            styles[style]
        )

    parts = []

    # HEADER
    parts.append(
        p(r.get("name", ""), "Title")
    )

    parts.append(
        p(r.get("contact", ""))
    )

    parts.append(
        Spacer(1, 8)
    )

    # SUMMARY
    parts.append(
        p("Summary", "Heading2")
    )

    parts.append(
        p(r.get("summary", ""))
    )

    parts.append(
        Spacer(1, 8)
    )

    # SKILLS
    parts.append(
        p("Skills", "Heading2")
    )

    skills = as_list(r.get("skills", []))

    parts.append(
        p(", ".join(clean_text(skill) for skill in skills))
    )

    parts.append(
        Spacer(1, 8)
    )

    # EXPERIENCE
    parts.append(
        p("Experience", "Heading2")
    )

    for experience in as_list(r.get("experience", [])):

        if isinstance(experience, dict):

            parts.append(
                p(experience.get("title", ""))
            )

            bullets = as_list(
                experience.get("bullets", [])
            )

            for bullet in bullets:

                parts.append(
                    p("• " + clean_text(bullet))
                )

        else:

            parts.append(
                p(experience)
            )

    parts.append(
        Spacer(1, 8)
    )

    # EDUCATION
    parts.append(
        p("Education", "Heading2")
    )

    for education in as_list(r.get("education", [])):

        parts.append(
            p(education)
        )

    parts.append(
        Spacer(1, 8)
    )

    # CERTIFICATIONS
    parts.append(
        p("Certifications", "Heading2")
    )

    for certification in as_list(
        r.get("certifications", [])
    ):

        parts.append(
            p(certification)
        )

    # BUILD PDF
    doc.build(parts)

    return buf.getvalue()


# ---------------------------------------
# STREAMLIT APPLICATION
# ---------------------------------------

st.set_page_config(
    page_title="Resume Tailoring Agent",
    page_icon="📄",
    layout="centered"
)

st.title("Resume Tailoring Agent")

st.write(
    "Upload your resume and paste a job description "
    "to analyze and tailor your resume using Gemini AI."
)


# ---------------------------------------
# INPUT SECTION
# ---------------------------------------

resume_file = st.file_uploader(
    "Upload your resume (PDF)",
    type="pdf"
)

job = st.text_area(
    "Paste the job description",
    height=250
)


# ---------------------------------------
# ANALYZE AND TAILOR BUTTON
# ---------------------------------------

if st.button("Analyze & Tailor"):

    if not resume_file or not job.strip():

        st.warning(
            "Please upload your resume and paste a job description."
        )

    else:

        try:

            resume = read_pdf(resume_file)

            if not resume.strip():

                st.error(
                    "Could not extract text from the uploaded PDF."
                )

            else:

                with st.spinner("Analyzing match..."):

                    a = analyze(resume, job)

                with st.spinner("Tailoring resume..."):

                    t = tailor(resume, job, a)

                st.session_state["result"] = (a, t)

                st.success(
                    "Resume analysis and tailoring completed!"
                )

        except Exception as e:

            st.error(
                "Something went wrong while processing your resume."
            )

            st.exception(e)


# ---------------------------------------
# DISPLAY RESULTS
# ---------------------------------------

if "result" in st.session_state:

    a, t = st.session_state["result"]

    st.divider()

    st.subheader("Resume Match Analysis")

    c1, c2 = st.columns(2)

    c1.metric(
        "Match score (before)",
        f"{a['score']}%"
    )

    c2.metric(
        "Match score (after)",
        f"{t['new_score']}%"
    )

    # MATCHED SKILLS
    st.write(
        "**Matched:**",
        ", ".join(
            str(x) for x in a.get("matched", [])
        )
    )

    # SKILL GAPS
    st.write(
        "**Gaps (not added to your resume):**",
        ", ".join(
            str(x) for x in a.get("gaps", [])
        )
    )

    # CHANGES
    st.subheader("What changed")

    for change in t.get("changes", []):

        st.write("•", change)

    # DOWNLOAD PDF
    st.divider()

    try:

        pdf_data = make_pdf(t)

        st.download_button(
            label="Download tailored PDF",
            data=pdf_data,
            file_name="tailored_resume.pdf",
            mime="application/pdf"
        )

    except Exception as e:

        st.error("PDF generation failed.")

        st.exception(e)

    # OPTIONAL DEBUGGING
    with st.expander("View AI-generated resume JSON"):

        st.json(t)
