
import os
import json
import re
from io import BytesIO
from xml.sax.saxutils import escape

import streamlit as st
import pdfplumber

from google import genai
from google.genai import types

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable,
    KeepTogether,
    PageBreak,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Resume Tailoring Agent",
    page_icon="📄",
    layout="wide",
)

# Executive Minimal + Teal colour palette
TEAL = colors.HexColor("#0F766E")
DARK = colors.HexColor("#202A2E")
MUTED = colors.HexColor("#647477")
LIGHT_TEAL = colors.HexColor("#DCEFEB")
WHITE = colors.white

MODELS = [
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
]


# ============================================================
# CUSTOM STREAMLIT STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F7F9F9;
    }

    .main-title {
        font-size: 2.15rem;
        font-weight: 750;
        color: #202A2E;
        letter-spacing: -1px;
        margin-bottom: 0;
    }

    .subtitle {
        color: #647477;
        font-size: 1rem;
        margin-top: 4px;
        margin-bottom: 22px;
    }

    .section-heading {
        color: #0F766E;
        font-size: 1.12rem;
        font-weight: 700;
        border-bottom: 2px solid #DCEFEB;
        padding-bottom: 7px;
        margin-top: 18px;
    }

    .info-card {
        background: white;
        border: 1px solid #E2E9E8;
        border-radius: 10px;
        padding: 16px;
    }

    div.stButton > button[kind="primary"] {
        background: #0F766E;
        border: 1px solid #0F766E;
        color: white;
        border-radius: 8px;
        font-weight: 650;
        min-height: 45px;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #115E59;
        border-color: #115E59;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E2E9E8;
        padding: 14px;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# GEMINI CLIENT
# ============================================================

@st.cache_resource
def get_client():
    api_key = None

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        st.error(
            "Gemini API key not found. Add GEMINI_API_KEY "
            "to Streamlit Secrets or your environment variables."
        )
        st.stop()

    return genai.Client(api_key=api_key)


# ============================================================
# GENERAL HELPERS
# ============================================================

def clean_text(value):
    """Convert Gemini output into safe, readable text."""

    if value is None:
        return ""

    if isinstance(value, dict):
        return "; ".join(
            f"{clean_text(k)}: {clean_text(v)}"
            for k, v in value.items()
        )

    if isinstance(value, list):
        return ", ".join(clean_text(item) for item in value)

    return str(value).strip()


def as_list(value):
    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, str):
        return [item.strip() for item in value.split("\n") if item.strip()]

    return [value]


def safe_score(value):
    try:
        score = float(value)
        return max(0, min(100, round(score)))
    except (ValueError, TypeError):
        return 0


def normalize(value):
    return re.sub(r"\s+", " ", clean_text(value)).strip().lower()


def extract_json(text):
    """Extract JSON even if the model wraps it in Markdown fences."""

    text = clean_text(text)
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError("Gemini did not return valid JSON.")


# ============================================================
# PDF RESUME EXTRACTION
# ============================================================

def read_pdf(uploaded_file):
    """Extract selectable text from an uploaded PDF."""

    text = []

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()

            if page_text:
                text.append(page_text)

    extracted = "\n\n".join(text).strip()

    if not extracted:
        raise ValueError(
            "No readable text found in this PDF. "
            "The PDF may be scanned and require OCR."
        )

    return extracted


# ============================================================
# GEMINI JSON REQUEST
# ============================================================

def ask_json(prompt):
    client = get_client()
    errors = []

    for model in MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )

            return extract_json(response.text)

        except Exception as exc:
            errors.append(f"{model}: {str(exc)}")

    raise RuntimeError(
        "Gemini request failed for all configured models.\n\n"
        + "\n".join(errors)
    )


# ============================================================
# JOB DESCRIPTION ANALYSIS
# ============================================================

def analyze_job(job_description):

    prompt = f"""
You are an expert technical recruiter and ATS analyst.

Analyze the following job description.

Return valid JSON with this exact structure:

{{
    "job_title": "",
    "mandatory_skills": [],
    "preferred_skills": [],
    "responsibilities": [],
    "qualifications": [],
    "keywords": []
}}

Instructions:
- Extract technical and non-technical skills.
- Separate mandatory skills from preferred skills.
- Identify important responsibilities.
- Extract qualifications and experience requirements.
- Include meaningful ATS keywords.
- Do not invent requirements.
- Return JSON only.

JOB DESCRIPTION:
{job_description}
"""

    return ask_json(prompt)


# ============================================================
# RESUME ANALYSIS
# ============================================================

def analyze_resume(resume_text, job_analysis):

    prompt = f"""
You are an expert ATS resume evaluator.

Compare the candidate's resume with the job requirements.

JOB ANALYSIS:
{json.dumps(job_analysis, ensure_ascii=False)}

RESUME:
{resume_text}

Return valid JSON with this exact structure:

{{
    "match_score": 0,
    "matched_skills": [],
    "missing_skills": [],
    "weak_areas": [],
    "recommendations": [],
    "summary": ""
}}

Instructions:
- Evaluate actual evidence in the resume.
- Do not assume a skill exists if it is not mentioned.
- Identify missing mandatory skills.
- Identify weak or unclear resume sections.
- Give practical recommendations.
- Match score must be an honest estimate from 0 to 100.
- Return JSON only.
"""

    return ask_json(prompt)


# ============================================================
# AI RESUME TAILORING
# ============================================================

def tailor_resume(resume_text, job_description, job_analysis, original_analysis):

    prompt = f"""
You are a senior professional resume writer and ATS optimization specialist.

Your task is to rewrite the candidate's resume to align with the target job.

ORIGINAL RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

JOB ANALYSIS:
{json.dumps(job_analysis, ensure_ascii=False)}

ORIGINAL RESUME ANALYSIS:
{json.dumps(original_analysis, ensure_ascii=False)}

Return valid JSON with this exact structure:

{{
    "name": "",
    "headline": "",
    "contact": [],
    "summary": "",
    "skills": [],
    "experience": [
        {{
            "job_title": "",
            "company": "",
            "location": "",
            "duration": "",
            "responsibilities": []
        }}
    ],
    "projects": [
        {{
            "project_name": "",
            "technologies": [],
            "description": []
        }}
    ],
    "education": [],
    "certifications": [],
    "additional": [],
    "changes": []
}}

IMPORTANT RULES:

1. Preserve the candidate's real identity and contact details.
2. Never invent employment history, qualifications, certifications,
   technologies, achievements, dates, or project experience.
3. Improve wording using relevant terminology from the job description
   only when supported by the original resume.
4. Rewrite responsibilities into clear, achievement-oriented bullets.
5. Highlight relevant technical skills.
6. Do not add missing skills as if the candidate possesses them.
7. Keep all factual information accurate.
8. Do not fabricate numerical achievements.
9. Keep the resume concise and professional.
10. If a field is unavailable, return an empty string or empty list.
11. Return JSON only.
"""

    return ask_json(prompt)


# ============================================================
# FINAL ATS MATCH ESTIMATION
# ============================================================

def calculate_final_score(tailored_resume, job_analysis):

    prompt = f"""
You are an independent ATS resume evaluator.

Evaluate the tailored resume against the job requirements.

JOB REQUIREMENTS:
{json.dumps(job_analysis, ensure_ascii=False)}

TAILORED RESUME:
{json.dumps(tailored_resume, ensure_ascii=False)}

Return JSON:

{{
    "final_score": 0,
    "matched_keywords": [],
    "remaining_gaps": [],
    "assessment": ""
}}

Rules:
- Score only what is genuinely supported by the resume.
- Do not award points for skills that are absent.
- Consider mandatory skills more important than preferred skills.
- Return an honest estimated score from 0 to 100.
- Return JSON only.
"""

    return ask_json(prompt)


# ============================================================
# PDF GENERATION - EXECUTIVE MINIMAL + TEAL
# ============================================================

def make_pdf(resume_data):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=19 * mm,
        leftMargin=19 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title=clean_text(resume_data.get("name")) + " - Resume",
        author=clean_text(resume_data.get("name")),
    )

    styles = getSampleStyleSheet()

    # Name
    styles.add(
        ParagraphStyle(
            name="ResumeName",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=27,
            textColor=DARK,
            alignment=TA_LEFT,
            spaceAfter=3,
        )
    )

    # Professional headline
    styles.add(
        ParagraphStyle(
            name="ResumeHeadline",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=TEAL,
            spaceAfter=8,
        )
    )

    # Contact
    styles.add(
        ParagraphStyle(
            name="ResumeContact",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=MUTED,
            spaceAfter=10,
        )
    )

    # Section headings
    styles.add(
        ParagraphStyle(
            name="ResumeSection",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=TEAL,
            uppercase=True,
            spaceBefore=11,
            spaceAfter=5,
        )
    )

    # Body text
    styles.add(
        ParagraphStyle(
            name="ResumeBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=DARK,
            spaceAfter=4,
        )
    )

    # Job/project title
    styles.add(
        ParagraphStyle(
            name="ResumeItemTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=DARK,
            spaceBefore=5,
            spaceAfter=2,
        )
    )

    # Smaller metadata
    styles.add(
        ParagraphStyle(
            name="ResumeMeta",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=11,
            textColor=MUTED,
            spaceAfter=3,
        )
    )

    # Bullet
    styles.add(
        ParagraphStyle(
            name="ResumeBullet",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=12.5,
            textColor=DARK,
            leftIndent=11,
            firstLineIndent=-8,
            bulletIndent=0,
            spaceAfter=3,
        )
    )

    story = []

    def safe(value):
        return escape(clean_text(value))

    def add_paragraph(value, style="ResumeBody"):
        value = clean_text(value)

        if value:
            story.append(Paragraph(safe(value), styles[style]))

    def add_section(title):
        story.append(Spacer(1, 3))
        story.append(
            Paragraph(
                safe(title.upper()),
                styles["ResumeSection"],
            )
        )
        story.append(
            HRFlowable(
                width="100%",
                thickness=0.8,
                color=LIGHT_TEAL,
                spaceBefore=0,
                spaceAfter=6,
            )
        )

    def add_bullets(items):
        for item in as_list(items):
            item = clean_text(item)

            if item:
                story.append(
                    Paragraph(
                        "• " + safe(item),
                        styles["ResumeBullet"],
                    )
                )

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    name = clean_text(resume_data.get("name")) or "Candidate Name"
    headline = clean_text(resume_data.get("headline"))

    story.append(
        Paragraph(safe(name), styles["ResumeName"])
    )

    if headline:
        story.append(
            Paragraph(safe(headline), styles["ResumeHeadline"])
        )

    contacts = [
        clean_text(item)
        for item in as_list(resume_data.get("contact"))
        if clean_text(item)
    ]

    if contacts:
        contact_text = "  |  ".join(safe(item) for item in contacts)

        story.append(
            Paragraph(contact_text, styles["ResumeContact"])
        )

    story.append(
        HRFlowable(
            width="100%",
            thickness=1.5,
            color=TEAL,
            spaceBefore=3,
            spaceAfter=7,
        )
    )

    # --------------------------------------------------------
    # PROFESSIONAL SUMMARY
    # --------------------------------------------------------

    summary = clean_text(resume_data.get("summary"))

    if summary:
        add_section("Professional Summary")
        add_paragraph(summary)

    # --------------------------------------------------------
    # TECHNICAL SKILLS
    # --------------------------------------------------------

    skills = as_list(resume_data.get("skills"))

    if skills:
        add_section("Technical Skills")

        for skill in skills:
            if isinstance(skill, dict):
                category = clean_text(skill.get("category"))
                values = clean_text(skill.get("skills"))

                if category and values:
                    add_paragraph(f"{category}: {values}")
                else:
                    add_paragraph(clean_text(skill))

            else:
                add_paragraph(clean_text(skill))

    # --------------------------------------------------------
    # PROFESSIONAL EXPERIENCE
    # --------------------------------------------------------

    experiences = as_list(resume_data.get("experience"))

    if experiences:
        add_section("Professional Experience")

        for experience in experiences:

            if not isinstance(experience, dict):
                add_paragraph(experience)
                continue

            job_title = clean_text(experience.get("job_title"))
            company = clean_text(experience.get("company"))
            location = clean_text(experience.get("location"))
            duration = clean_text(experience.get("duration"))

            title = " | ".join(
                item for item in [job_title, company] if item
            )

            if title:
                story.append(
                    Paragraph(
                        safe(title),
                        styles["ResumeItemTitle"],
                    )
                )

            metadata = " | ".join(
                item for item in [location, duration] if item
            )

            if metadata:
                story.append(
                    Paragraph(
                        safe(metadata),
                        styles["ResumeMeta"],
                    )
                )

            add_bullets(experience.get("responsibilities"))

    # --------------------------------------------------------
    # PROJECTS
    # --------------------------------------------------------

    projects = as_list(resume_data.get("projects"))

    if projects:
        add_section("Projects")

        for project in projects:

            if not isinstance(project, dict):
                add_paragraph(project)
                continue

            project_name = clean_text(project.get("project_name"))
            technologies = clean_text(project.get("technologies"))

            if project_name:
                story.append(
                    Paragraph(
                        safe(project_name),
                        styles["ResumeItemTitle"],
                    )
                )

            if technologies:
                story.append(
                    Paragraph(
                        "<font color='#0F766E'><b>Technologies:</b></font> "
                        + safe(technologies),
                        styles["ResumeBody"],
                    )
                )

            add_bullets(project.get("description"))

    # --------------------------------------------------------
    # EDUCATION
    # --------------------------------------------------------

    education = as_list(resume_data.get("education"))

    if education:
        add_section("Education")

        for item in education:

            if isinstance(item, dict):
                degree = clean_text(item.get("degree"))
                institution = clean_text(item.get("institution"))
                year = clean_text(item.get("year"))
                score = clean_text(item.get("score"))

                line = " | ".join(
                    value
                    for value in [degree, institution, year, score]
                    if value
                )

                add_paragraph(line)

            else:
                add_paragraph(item)

    # --------------------------------------------------------
    # CERTIFICATIONS
    # --------------------------------------------------------

    certifications = as_list(resume_data.get("certifications"))

    if certifications:
        add_section("Certifications")
        add_bullets(certifications)

    # --------------------------------------------------------
    # ADDITIONAL INFORMATION
    # --------------------------------------------------------

    additional = as_list(resume_data.get("additional"))

    if additional:
        add_section("Additional Information")
        add_bullets(additional)

    # --------------------------------------------------------
    # PAGE NUMBER FOOTER
    # --------------------------------------------------------

    def draw_footer(canvas, document):
        canvas.saveState()

        page_width, _ = A4

        canvas.setStrokeColor(LIGHT_TEAL)
        canvas.setLineWidth(0.6)

        canvas.line(
            19 * mm,
            13 * mm,
            page_width - 19 * mm,
            13 * mm,
        )

        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)

        canvas.drawString(
            19 * mm,
            8 * mm,
            "PROFESSIONAL RESUME",
        )

        canvas.drawRightString(
            page_width - 19 * mm,
            8 * mm,
            f"Page {document.page}",
        )

        canvas.restoreState()

    doc.build(
        story,
        onFirstPage=draw_footer,
        onLaterPages=draw_footer,
    )

    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# STREAMLIT APPLICATION
# ============================================================

st.markdown(
    '<div class="main-title">AI Resume Tailoring Agent</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Create a job-specific, professionally formatted resume '
    'using AI.'
    '</div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

with st.sidebar:

    st.markdown("### 📄 Resume Agent")

    st.markdown(
        """
        **Workflow**

        1. Upload your existing resume.
        2. Paste the target job description.
        3. Analyze your current resume.
        4. Generate a tailored resume.
        5. Download the redesigned PDF.
        """
    )

    st.divider()

    st.markdown("### Design")

    st.markdown("**Executive Minimal**")
    st.markdown("Teal accent · Clean typography · ATS-conscious layout")

    st.divider()

    st.caption(
        "AI-generated match scores are estimates, "
        "not guarantees of ATS selection."
    )


# ------------------------------------------------------------
# INPUTS
# ------------------------------------------------------------

left, right = st.columns([1, 1])

with left:

    st.markdown("### 1. Upload Resume")

    uploaded_file = st.file_uploader(
        "Upload your resume in PDF format",
        type=["pdf"],
        help="Upload a PDF containing selectable text.",
    )

with right:

    st.markdown("### 2. Target Job")

    job_description = st.text_area(
        "Paste the complete job description",
        height=180,
        placeholder=(
            "Paste the job responsibilities, required skills, "
            "qualifications and experience..."
        ),
    )


# ------------------------------------------------------------
# GENERATE BUTTON
# ------------------------------------------------------------

st.divider()

generate = st.button(
    "✨ Analyze & Generate Tailored Resume",
    type="primary",
    use_container_width=True,
)


# ------------------------------------------------------------
# PROCESSING
# ------------------------------------------------------------

if generate:

    if not uploaded_file:
        st.warning("Please upload your existing resume.")

    elif not job_description.strip():
        st.warning("Please enter the target job description.")

    else:

        try:

            with st.spinner("Extracting your resume..."):
                resume_text = read_pdf(uploaded_file)

            if len(resume_text.strip()) < 50:
                st.error(
                    "Not enough readable text was found in the PDF. "
                    "Please upload a text-based resume PDF."
                )
                st.stop()

            with st.spinner("Analyzing the job description..."):
                job_analysis = analyze_job(job_description)

            with st.spinner("Evaluating your existing resume..."):
                original_analysis = analyze_resume(
                    resume_text,
                    job_analysis,
                )

            with st.spinner("Tailoring your resume with Gemini AI..."):
                tailored_resume = tailor_resume(
                    resume_text,
                    job_description,
                    job_analysis,
                    original_analysis,
                )

            with st.spinner("Calculating the final match estimate..."):
                final_analysis = calculate_final_score(
                    tailored_resume,
                    job_analysis,
                )

            with st.spinner("Designing your professional PDF..."):
                pdf_bytes = make_pdf(tailored_resume)

            # Save results for display and download.
            st.session_state["job_analysis"] = job_analysis
            st.session_state["original_analysis"] = original_analysis
            st.session_state["tailored_resume"] = tailored_resume
            st.session_state["final_analysis"] = final_analysis
            st.session_state["pdf_bytes"] = pdf_bytes

            st.success("Your tailored resume has been generated!")

        except Exception as exc:
            st.error(f"Something went wrong: {str(exc)}")


# ============================================================
# RESULTS DISPLAY
# ============================================================

if "tailored_resume" in st.session_state:

    job_analysis = st.session_state["job_analysis"]
    original_analysis = st.session_state["original_analysis"]
    tailored_resume = st.session_state["tailored_resume"]
    final_analysis = st.session_state["final_analysis"]
    pdf_bytes = st.session_state["pdf_bytes"]

    st.divider()

    st.markdown("## Resume Analysis")

    before_score = safe_score(
        original_analysis.get("match_score", 0)
    )

    after_score = safe_score(
        final_analysis.get("final_score", 0)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Match Estimate",
        f"{before_score}%",
    )

    col2.metric(
        "Tailored Match Estimate",
        f"{after_score}%",
        delta=f"{after_score - before_score:+d}%",
    )

    col3.metric(
        "Target Job",
        clean_text(job_analysis.get("job_title")) or "Not specified",
    )

    # --------------------------------------------------------
    # MATCHED SKILLS
    # --------------------------------------------------------

    with st.expander("Matched Skills", expanded=True):

        matched = as_list(
            original_analysis.get("matched_skills")
        )

        if matched:
            for item in matched:
                st.markdown(f"- {clean_text(item)}")
        else:
            st.info("No matched skills were identified.")

    # --------------------------------------------------------
    # MISSING SKILLS
    # --------------------------------------------------------

    with st.expander("Missing Skills and Remaining Gaps"):

        missing = as_list(
            original_analysis.get("missing_skills")
        )

        remaining = as_list(
            final_analysis.get("remaining_gaps")
        )

        if missing:
            st.markdown("**Initially missing skills**")

            for item in missing:
                st.markdown(f"- {clean_text(item)}")

        if remaining:
            st.markdown("**Remaining gaps after tailoring**")

            for item in remaining:
                st.markdown(f"- {clean_text(item)}")

        if not missing and not remaining:
            st.info("No gaps were returned by the analysis.")

    # --------------------------------------------------------
    # KEYWORD ANALYSIS
    # --------------------------------------------------------

    with st.expander("ATS Keyword Analysis"):

        keywords = as_list(
            final_analysis.get("matched_keywords")
        )

        if keywords:
            st.markdown("**Matched keywords**")

            for item in keywords:
                st.markdown(f"- {clean_text(item)}")
        else:
            st.info("No matched keywords were returned.")

    # --------------------------------------------------------
    # AI CHANGES
    # --------------------------------------------------------

    with st.expander("AI Resume Improvements", expanded=True):

        changes = as_list(
            tailored_resume.get("changes")
        )

        if changes:
            for item in changes:
                st.markdown(f"- {clean_text(item)}")
        else:
            st.info("No change summary was returned.")

    # --------------------------------------------------------
    # RESUME PREVIEW
    # --------------------------------------------------------

    st.divider()

    st.markdown("## Generated Resume Preview")

    st.markdown(
        f"### {clean_text(tailored_resume.get('name'))}"
    )

    st.markdown(
        f"<span style='color:#0F766E;font-weight:600;'>"
        f"{clean_text(tailored_resume.get('headline'))}"
        f"</span>",
        unsafe_allow_html=True,
    )

    contacts = as_list(tailored_resume.get("contact"))

    if contacts:
        st.caption(" | ".join(clean_text(x) for x in contacts))

    st.markdown("#### Professional Summary")
    st.write(clean_text(tailored_resume.get("summary")))

    st.markdown("#### Technical Skills")

    for skill in as_list(tailored_resume.get("skills")):
        st.write(f"• {clean_text(skill)}")

    st.markdown("#### Professional Experience")

    for experience in as_list(tailored_resume.get("experience")):

        if isinstance(experience, dict):

            st.markdown(
                f"**{clean_text(experience.get('job_title'))}**"
            )

            st.caption(
                " | ".join(
                    item
                    for item in [
                        clean_text(experience.get("company")),
                        clean_text(experience.get("duration")),
                    ]
                    if item
                )
            )

            for bullet in as_list(
                experience.get("responsibilities")
            ):
                st.markdown(f"- {clean_text(bullet)}")

        else:
            st.write(clean_text(experience))

    st.markdown("#### Projects")

    for project in as_list(tailored_resume.get("projects")):

        if isinstance(project, dict):

            st.markdown(
                f"**{clean_text(project.get('project_name'))}**"
            )

            technologies = clean_text(
                project.get("technologies")
            )

            if technologies:
                st.caption(f"Technologies: {technologies}")

            for bullet in as_list(project.get("description")):
                st.markdown(f"- {clean_text(bullet)}")

        else:
            st.write(clean_text(project))

    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    st.divider()

    st.markdown("## Download Your Resume")

    candidate_name = clean_text(
        tailored_resume.get("name")
    ) or "Candidate"

    safe_filename = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        candidate_name,
    ).strip("_")

    st.download_button(
        label="⬇ Download Executive Minimal Resume (PDF)",
        data=pdf_bytes,
        file_name=f"{safe_filename}_Tailored_Resume.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )

    st.caption(
        "Review all generated details before submitting your resume. "
        "AI must not be used to claim skills or experience you do not have."
    )
