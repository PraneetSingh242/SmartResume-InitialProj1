import streamlit as st
import sqlite3
import os
import json
import re
import docx
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import matplotlib.pyplot as plt
from datetime import datetime

# ================= Database Setup =================
def init_db():
    conn = sqlite3.connect("resume_match.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    description TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    resume_name TEXT,
                    job_id INTEGER,
                    tfidf_score REAL,
                    semantic_score REAL,
                    matched_skills TEXT,
                    missing_skills TEXT,
                    feedback TEXT,
                    created_at TEXT)''')
    conn.commit()
    conn.close()

# ================= File Readers =================
def read_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = "".join([page.extract_text() or "" for page in reader.pages])
    return text.strip()

def read_docx(file):
    doc = docx.Document(file)
    return " ".join([p.text for p in doc.paragraphs]).strip()

def read_txt(file):
    return file.read().decode("utf-8").strip()

def extract_text(file):
    if file.name.endswith(".pdf"):
        return read_pdf(file)
    elif file.name.endswith(".docx"):
        return read_docx(file)
    else:
        return read_txt(file)

# ================= Skill Extraction =================
def extract_skills(text):
    skills = ["python", "java", "c++", "sql", "html", "css", "javascript",
              "react", "django", "flask", "git", "aws", "azure", "gcp", "docker", "kubernetes"]
    found = [s for s in skills if re.search(rf"\b{s}\b", text, re.IGNORECASE)]
    return list(set(found))

# ================= TF-IDF Score =================
def calculate_tfidf_score(resume_text, job_text):
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
        docs = [resume_text or "", job_text or ""]
        tfidf = vectorizer.fit_transform(docs)
        sim = (tfidf[0] @ tfidf[1].T).toarray()[0][0]
        return round(float(sim) * 100, 1)
    except Exception:
        return 0.0

# ================= LangChain Gemini =================
def get_gemini_feedback(resume_text, jd_text):
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3)
        prompt = PromptTemplate(
            input_variables=["resume", "jd"],
            template="Compare the following resume with the job description. "
                     "Provide missing skills, strengths, weaknesses, and a relevance score out of 100.\n\n"
                     "Resume:\n{resume}\n\nJob Description:\n{jd}\n\n"
        )
        chain = LLMChain(llm=llm, prompt=prompt)
        return chain.run({"resume": resume_text, "jd": jd_text})
    except Exception as e:
        return f"Gemini API error: {str(e)}"

# ================= Save to DB =================
def save_result(resume_name, job_id, tfidf_score, semantic_score,
                matched, missing, feedback):
    conn = sqlite3.connect("resume_match.db")
    c = conn.cursor()
    c.execute('''INSERT INTO results (resume_name, job_id, tfidf_score, semantic_score,
                 matched_skills, missing_skills, feedback, created_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
              (resume_name, job_id, tfidf_score, semantic_score,
               ", ".join(matched), ", ".join(missing), feedback,
               datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

# ================= Load History =================
def load_history(resume_name, job_id):
    conn = sqlite3.connect("resume_match.db")
    c = conn.cursor()
    c.execute("SELECT created_at, tfidf_score, semantic_score FROM results "
              "WHERE resume_name=? AND job_id=? ORDER BY created_at",
              (resume_name, job_id))
    rows = c.fetchall()
    conn.close()
    return rows

# ================= Resources for Missing Skills =================
skill_resources = {
    "python": "https://www.w3schools.com/python/",
    "java": "https://www.javatpoint.com/java-tutorial",
    "c++": "https://www.learncpp.com/",
    "sql": "https://www.w3schools.com/sql/",
    "html": "https://developer.mozilla.org/en-US/docs/Web/HTML",
    "css": "https://developer.mozilla.org/en-US/docs/Web/CSS",
    "javascript": "https://developer.mozilla.org/en-US/docs/Web/JavaScript",
    "react": "https://react.dev/",
    "django": "https://docs.djangoproject.com/en/stable/",
    "flask": "https://flask.palletsprojects.com/",
    "git": "https://git-scm.com/doc",
    "aws": "https://aws.amazon.com/getting-started/",
    "azure": "https://learn.microsoft.com/en-us/azure/",
    "gcp": "https://cloud.google.com/docs",
    "docker": "https://docs.docker.com/get-started/",
    "kubernetes": "https://kubernetes.io/docs/home/"
}

# ================= Streamlit App =================
st.set_page_config(page_title="Smart Resume & JD Matcher", layout="wide")
st.title("📄 Smart Resume & JD Matcher")

init_db()

# Job Description Input
st.sidebar.header("📌 Job Description")
job_title = st.sidebar.text_input("Job Title", "Software Engineer – Fresher")
job_desc = st.sidebar.text_area("Paste Job Description", height=200)

if st.sidebar.button("Save Job"):
    conn = sqlite3.connect("resume_match.db")
    c = conn.cursor()
    c.execute("INSERT INTO jobs (title, description) VALUES (?, ?)", (job_title, job_desc))
    conn.commit()
    conn.close()
    st.sidebar.success("✅ Job saved!")

# Upload Resume
st.header("📂 Upload Resume")
uploaded_file = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"])

if uploaded_file and st.button("🔍 Match Resume"):
    resume_text = extract_text(uploaded_file)
    job_text = job_desc

    if not resume_text or not job_text.strip():
        st.error("❌ Resume or Job Description is empty. Please check your inputs.")
    else:
        # Extract skills
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(job_text)
        matched = [s for s in resume_skills if s in jd_skills]
        missing = [s for s in jd_skills if s not in resume_skills]

        # TF-IDF Score
        tfidf_score = calculate_tfidf_score(resume_text, job_text)

        # Gemini Feedback
        feedback = get_gemini_feedback(resume_text, job_text)
        semantic_score = None
        try:
            scores = [int(s) for s in re.findall(r"\d+", feedback)]
            semantic_score = scores[0] if scores and scores[0] <= 100 else None
        except:
            semantic_score = None

        # --- Start of Corrected Block ---
        # Save to DB and get Job ID
        conn = sqlite3.connect("resume_match.db")
        c = conn.cursor()
        
        # Check if the job already exists
        c.execute("SELECT id FROM jobs WHERE title=? AND description=?", (job_title, job_desc))
        job_row = c.fetchone()

        if job_row:
            # Job exists, use its ID
            job_id = job_row[0]
        else:
            # Job doesn't exist, insert it and get the new ID
            c.execute("INSERT INTO jobs (title, description) VALUES (?, ?)", (job_title, job_desc))
            job_id = c.lastrowid  # Get the ID of the row just inserted
            conn.commit()
            
        conn.close()

        # Now save the matching results with the correct job_id
        
    # ================= Save to DB =================
# MODIFIED: The function now accepts a 'conn' object
def save_result(conn, resume_name, job_id, tfidf_score, semantic_score,
                matched, missing, feedback):
    c = conn.cursor()
    c.execute('''INSERT INTO results (resume_name, job_id, tfidf_score, semantic_score,
                   matched_skills, missing_skills, feedback, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
              (resume_name, job_id, tfidf_score, semantic_score,
               ", ".join(matched), ", ".join(missing), feedback,
               datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    # The function no longer opens or closes the connection

        # --- End of Corrected Block ---

        # ============ Results UI ============
    st.markdown("## 🔍 Match Results")
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Scores & Skills", "📈 Visualizations",
                                          "💡 Gemini Feedback", "📜 History"])

    with tab1:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.metric("TF-IDF Score", f"{tfidf_score}/100")
            if semantic_score is not None:
                st.metric("Gemini Score", f"{semantic_score}/100")
        with col2:
                st.write("**Matched Skills** ✅")
                st.success(", ".join(matched) if matched else "None")
                st.write("**Missing Skills** ⚠️")
                if missing:
                    for skill in missing:
                        link = skill_resources.get(skill, None)
                        if link:
                            st.markdown(f"- ❌ {skill} → [Learn here]({link})")
                        else:
                            st.markdown(f"- ❌ {skill}")
                else:
                    st.info("No missing skills detected.")

        with tab2:
            if matched or missing:
                fig1, ax1 = plt.subplots()
                ax1.pie([len(matched), len(missing)], labels=["Matched", "Missing"],
                        autopct='%1.1f%%', startangle=140, colors=["#4CAF50", "#FF5722"])
                st.pyplot(fig1)
            if missing:
                fig2, ax2 = plt.subplots()
                ax2.bar(missing, [1]*len(missing), color="#FF9800")
                ax2.set_ylabel("Missing (count)")
                plt.xticks(rotation=45)
                st.pyplot(fig2)

        with tab3:
            st.text_area("Gemini Feedback", value=feedback, height=300)

        with tab4:
            history = load_history(uploaded_file.name, job_id)
            if history:
                dates = [h[0] for h in history]
                tfidf_scores = [h[1] for h in history]
                semantic_scores = [h[2] if h[2] else 0 for h in history]

                fig3, ax3 = plt.subplots()
                ax3.plot(dates, tfidf_scores, marker="o", label="TF-IDF Score")
                ax3.plot(dates, semantic_scores, marker="s", label="Gemini Score")
                plt.xticks(rotation=30, ha="right")
                plt.tight_layout()
                ax3.set_ylabel("Score")
                ax3.set_title("Resume Matching Trend Over Time")
                ax3.legend()
                st.pyplot(fig3)
            else:
                st.write("No history yet for this resume/job.")

        # Download report
        report = {
            "resume_name": uploaded_file.name,
            "job_title": job_title,
            "tfidf_score": tfidf_score,
            "semantic_score": semantic_score,
            "matched_skills": matched,
            "missing_skills": missing,
            "feedback": feedback
        }
        st.download_button("📥 Download JSON Report",
                           data=json.dumps(report, indent=2),
                           file_name="match_report.json",
                           mime="application/json")
