
import os
import re
import json
import uuid
import hashlib
import sqlite3
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_cohere import CohereEmbeddings


# =========================================================
# CONFIGURATION
# =========================================================

from presentation_maker import render_presentation_page, PRESENTATION_PAGE_NAME

load_dotenv()

APP_NAME = "StudyMate AI"

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "faiss_indexes"
DB_PATH = DATA_DIR / "study_assistant.db"

for folder in [DATA_DIR, UPLOAD_DIR, INDEX_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="StudyMate AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# DARK UI
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1020;
    color: #e8ecf5;
}

[data-testid="stSidebar"] {
    background: #11182a;
    border-right: 1px solid #25304a;
}

[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, p, label {
    color: #e8ecf5;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 4px;
}

.sub-title {
    color: #8d9bb5;
    font-size: 13px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 17px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 12px;
}

.info-card {
    background: #141d32;
    border: 1px solid #27344e;
    padding: 18px;
    border-radius: 14px;
    margin-bottom: 12px;
}

.metric-number {
    font-size: 27px;
    font-weight: 800;
    color: #a99fff;
}

.metric-label {
    color: #93a0b7;
    font-size: 12px;
}

.stButton > button {
    background: #7866ed;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover {
    background: #6754dc;
    color: white;
    border: none;
}

.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    background: #141d32 !important;
    color: white !important;
    border-color: #303d58 !important;
}

.stChatMessage {
    background: #141d32;
    border: 1px solid #27344e;
    border-radius: 13px;
}

[data-testid="stMarkdownContainer"] {
    color: #e8ecf5;
}

hr {
    border-color: #28334a;
}

[data-testid="stFileUploader"] {
    background: #141d32;
    border: 1px dashed #495775;
    border-radius: 12px;
    padding: 12px;
}

.stAlert {
    border-radius: 10px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATABASE
# =========================================================

def get_db():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            index_path TEXT NOT NULL,
            file_hash TEXT UNIQUE,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT,
            sources TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            content TEXT,
            document_ids TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS quizzes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            score INTEGER,
            total INTEGER,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


init_db()


# =========================================================
# DATABASE HELPERS
# =========================================================

def get_documents():
    conn = get_db()
    rows = conn.execute("""
        SELECT id, name, file_path, index_path, created_at
        FROM documents
        ORDER BY created_at DESC
    """).fetchall()
    conn.close()
    return rows


def get_document(doc_id):
    conn = get_db()
    row = conn.execute(
        "SELECT id, name, file_path, index_path FROM documents WHERE id=?",
        (doc_id,)
    ).fetchone()
    conn.close()
    return row


def delete_document(doc_id):
    row = get_document(doc_id)

    if not row:
        return

    _, _, file_path, index_path = row

    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except OSError:
        pass

    import shutil
    shutil.rmtree(index_path, ignore_errors=True)

    conn = get_db()
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    conn.commit()
    conn.close()


def save_chat(question, answer, sources):
    conn = get_db()
    conn.execute("""
        INSERT INTO chats(question, answer, sources, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        question,
        answer,
        json.dumps(sources),
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()


def save_note(title, content, document_ids):
    conn = get_db()
    conn.execute("""
        INSERT INTO notes(title, content, document_ids, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        title,
        content,
        json.dumps(document_ids),
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()


# =========================================================
# AI MODELS
# =========================================================

@st.cache_resource
def get_llm():
    key = os.getenv("GROQ_API_KEY")

    if not key:
        raise ValueError("GROQ_API_KEY is missing in .env")

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        temperature=0.2,
        api_key=key
    )


@st.cache_resource
def get_embeddings():
    key = os.getenv("COHERE_API_KEY")

    if not key:
        raise ValueError("COHERE_API_KEY is missing in .env")

    return CohereEmbeddings(
        model=os.getenv(
            "COHERE_EMBED_MODEL",
            "embed-multilingual-v3.0"
        ),
        cohere_api_key=key
    )


def ask_ai(prompt):
    response = get_llm().invoke(prompt)
    return response.content


# =========================================================
# PDF PROCESSING
# =========================================================

def file_hash(uploaded_file):
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def already_uploaded(digest):
    conn = get_db()
    row = conn.execute(
        "SELECT id FROM documents WHERE file_hash=?",
        (digest,)
    ).fetchone()
    conn.close()
    return row is not None


def process_pdf(uploaded_file):
    digest = file_hash(uploaded_file)

    if already_uploaded(digest):
        return False, "This PDF is already in your library."

    doc_id = str(uuid.uuid4())

    safe_name = re.sub(
        r"[^a-zA-Z0-9._-]",
        "_",
        uploaded_file.name
    )

    pdf_path = UPLOAD_DIR / f"{doc_id}_{safe_name}"
    index_path = INDEX_DIR / doc_id

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    try:
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        if not documents:
            raise ValueError("No readable pages found in this PDF.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=850,
            chunk_overlap=140,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No text could be extracted from this PDF.")

        for chunk in chunks:
            chunk.metadata["document_id"] = doc_id
            chunk.metadata["source_name"] = uploaded_file.name

        vectorstore = FAISS.from_documents(
            chunks,
            get_embeddings()
        )

        vectorstore.save_local(str(index_path))

        conn = get_db()
        conn.execute("""
            INSERT INTO documents(
                id, name, file_path, index_path, file_hash, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            doc_id,
            uploaded_file.name,
            str(pdf_path),
            str(index_path),
            digest,
            datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

        return True, f"Successfully indexed {len(chunks)} text sections."

    except Exception as e:
        if pdf_path.exists():
            pdf_path.unlink()

        import shutil
        shutil.rmtree(index_path, ignore_errors=True)

        raise e


# =========================================================
# RETRIEVAL FROM MULTIPLE PDFs
# =========================================================

def retrieve_context(question, selected_ids, k_per_pdf=4):
    all_docs = []

    for doc_id in selected_ids:
        row = get_document(doc_id)

        if not row:
            continue

        _, name, _, index_path = row

        if not Path(index_path).exists():
            continue

        try:
            vectorstore = FAISS.load_local(
                index_path,
                get_embeddings(),
                allow_dangerous_deserialization=True
            )

            results = vectorstore.similarity_search(
                question,
                k=k_per_pdf
            )

            all_docs.extend(results)

        except Exception as e:
            st.warning(f"Could not search {name}: {e}")

    return all_docs


def format_context(docs):
    sections = []

    for doc in docs:
        source = doc.metadata.get(
            "source_name",
            "Unknown PDF"
        )

        page = doc.metadata.get("page", 0) + 1

        sections.append(
            f"[Source: {source}, Page: {page}]\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(sections)


def get_sources(docs):
    sources = []

    for doc in docs:
        source = doc.metadata.get("source_name", "Unknown")
        page = doc.metadata.get("page", 0) + 1

        item = f"{source} — Page {page}"

        if item not in sources:
            sources.append(item)

    return sources


# =========================================================
# AI CHAT
# =========================================================

def chat_with_documents(question, selected_ids, history):
    docs = retrieve_context(question, selected_ids, k_per_pdf=5)

    if not docs:
        return (
            "I could not find relevant information in the selected PDFs. "
            "Try a more specific question or select another document.",
            []
        )

    context = format_context(docs)

    conversation = ""

    for message in history[-6:]:
        conversation += (
            f"{message['role'].upper()}: {message['content']}\n"
        )

    prompt = f"""
You are StudyMate AI build for sadia, a friendly and intelligent personal study tutor.

IMPORTANT RULES:
1. Answer in clear, natural English only.
2. Use the supplied PDF content as your primary knowledge source.
3. Do not invent facts or pretend something is in the PDF.
4. If the answer is not available in the provided context, say so.
5. Explain difficult concepts in simple language.
6. Use examples when useful.
7. Use headings, bullet points and tables when helpful.
8. Do not include source citations, chapter references,
   page numbers, or PDF filenames in your answer.
9. Never write statements like:
   "All information taken from Chapter..."
   "Source: Chapter 8..."
   "Based on pages 3, 7, 11..."
10. Give only the actual answer to the student's question.
11. Do not repeat unnecessary information.

PREVIOUS CONVERSATION:
{conversation}

SELECTED PDF CONTENT:
{context}

STUDENT QUESTION:
{question}

Give a helpful answer in English.
"""

    answer = ask_ai(prompt)

    return answer, get_sources(docs)


# =========================================================
# SHORT NOTES
# =========================================================

SHORT_NOTE_PROMPT = """
You are an expert academic note-making assistant.

Create compact, exam-ready QUICK REVISION NOTES in ENGLISH ONLY.

The student wants notes similar to this structure:

# Topic – Quick Revision

## 1. Definition
One or two clear sentences.

## 2. Working Process
A short sequence using arrows where applicable.

## 3. Important Numbers
Only important values, limits, units and measurements found in the source.

## 4. Main Types / Categories
Short bullet points.

## 5. Must Remember Keywords
A compact two-column table:
Keyword | Simple Meaning

## 6. Important Formula
Write formulas in correct mathematical notation.
Only include formulas present in the source.

## 7. Memorization Tips

THIS IS A VERY IMPORTANT SECTION.

Generate smart memorization techniques similar to
professional medical and academic revision notes.

Use these techniques when appropriate:

KEYWORD MNEMONIC
- Group concepts using their first letters.
- Create short patterns such as X-MR-S-G.
- Explain every letter separately.

Example format:

### The "Energy Source" Mnemonic: X-MR-S-G

Remember the energy source used by each modality:

- X = X-rays
- MR = Magnets + Radio waves
- S = Sound waves
- G = Gamma rays

Quick Memory Trick:
Remember the energy source, not the full explanation.

IMPORTANT MEMORIZATION RULES:
- Use short keywords, abbreviations and patterns.
- Never create poems, songs or rhymes.
- Never generate long motivational stories.
- Do not force an acronym when it does not make sense.
- Every mnemonic must accurately represent the source.
- Never invent or modify scientific facts.
- Explain the mnemonic in a few short bullet points.
- Prefer meaningful patterns over decorative words.

RULES:
- English only.
- Be concise and easy to memorize.
- Avoid long paragraphs.
- Do not write a full chapter summary.
- Do not add unsupported facts.
- Do not invent numbers, formulas or definitions.
- Skip sections that are not relevant to the topic.
- Include only information useful for exams and revision.
- Preserve important technical terms.
- Explain technical terms using simple English.
- Use Markdown tables when appropriate.
- Make the notes genuinely short, not 500-word essays.

SOURCE CONTENT:
{context}

TOPIC / CHAPTER:
{topic}

Create the quick revision notes now.
"""


def generate_short_notes(topic, selected_ids):
    docs = retrieve_context(
        f"Important definitions, key concepts, working process, numbers, "
        f"formulas, technical keywords and important facts about {topic}",
        selected_ids,
        k_per_pdf=10
    )

    if not docs:
        return None

    context = format_context(docs)

    prompt = SHORT_NOTE_PROMPT.format(
        context=context,
        topic=topic
    )

    return ask_ai(prompt), get_sources(docs)


# =========================================================
# QUIZ GENERATION
# =========================================================

def extract_json(text):
    text = text.strip()

    text = re.sub(r"^```(?:json)?", "", text)
    text = re.sub(r"```$", "", text)
    text = text.strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("AI did not return valid JSON.")

    return json.loads(text[start:end + 1])


def generate_quiz(topic, selected_ids, number=10):
    docs = retrieve_context(
        f"Important exam questions, definitions, concepts and facts about {topic}",
        selected_ids,
        k_per_pdf=10
    )

    if not docs:
        return None, []

    context = format_context(docs)

    prompt = f"""
Create {number} multiple-choice questions based ONLY on the source content.

Return valid JSON only, without Markdown fences.

Required structure:
{{
  "title": "Quiz title",
  "questions": [
    {{
      "question": "Question text",
      "options": [
        "Option A",
        "Option B",
        "Option C",
        "Option D"
      ],
      "answer": 0,
      "explanation": "Short explanation"
    }}
  ]
}}

RULES:
- English only.
- Exactly four options per question.
- answer must be an integer from 0 to 3.
- Questions must be based on the provided source.
- Avoid duplicate questions.
- Include a mix of easy and medium questions.
- Explanations must be short and clear.
- Return exactly {number} questions.

TOPIC:
{topic}

SOURCE:
{context}
"""

    result = extract_json(ask_ai(prompt))

    questions = result.get("questions", [])

    valid_questions = []

    for q in questions:
        if (
            isinstance(q, dict)
            and isinstance(q.get("options"), list)
            and len(q["options"]) == 4
            and isinstance(q.get("answer"), int)
            and 0 <= q["answer"] <= 3
        ):
            valid_questions.append(q)

    result["questions"] = valid_questions

    return result, get_sources(docs)


# =========================================================
# SESSION STATE
# =========================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None

if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}

if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

if "selected_sources" not in st.session_state:
    st.session_state.selected_sources = []


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
<div style="padding:12px 0 22px 0;">
    <div style="color:#a99fff;font-size:12px;
                font-weight:800;letter-spacing:2px;">
        ✦ STUDYMATE AI
    </div>
    <div style="color:#ffffff;font-size:22px;
                font-weight:800;margin-top:5px;">
        Learning Workspace
    </div>
    <div style="color:#8190a8;font-size:11px;">
        Your personal AI study companion
    </div>
</div>
""", unsafe_allow_html=True)

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "AI Tutor",
            "Short Notes",
            "My Notes",
            "Quiz",
            PRESENTATION_PAGE_NAME
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("##### YOUR LEARNING")

    all_documents = get_documents()

    st.markdown(
        f"**Indexed materials**  \n"
        f"<span style='color:#a99fff;font-size:25px;font-weight:800'>"
        f"{len(all_documents)}</span>",
        unsafe_allow_html=True
    )

    st.caption("Your PDFs stay saved in your local library.")

    st.divider()

    st.caption("STUDYMATE AI · PERSONAL WORKSPACE")


# =========================================================
# DOCUMENT SCOPE SELECTOR
# =========================================================

def select_documents():
    docs = get_documents()

    if not docs:
        st.warning("Upload at least one PDF to get started.")
        return []

    options = {
        row[1]: row[0]
        for row in docs
    }

    mode = st.radio(
        "Choose study materials",
        ["All PDFs", "Selected PDFs"],
        horizontal=True,
        key="document_scope"
    )

    if mode == "All PDFs":
        return [row[0] for row in docs]

    selected_names = st.multiselect(
        "Select chapters or books",
        list(options.keys()),
        default=list(options.keys())[:1]
    )

    return [
        options[name]
        for name in selected_names
    ]


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Learning Workspace</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Upload your books and chapters. Learn from all your study materials.'
        '</div>',
        unsafe_allow_html=True
    )

    docs = get_documents()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="metric-number">{len(docs)}</div>
                <div class="metric-label">Indexed PDFs</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        conn = get_db()
        notes_count = conn.execute(
            "SELECT COUNT(*) FROM notes"
        ).fetchone()[0]
        conn.close()

        st.markdown(
            f"""
            <div class="info-card">
                <div class="metric-number">{notes_count}</div>
                <div class="metric-label">Saved Notes</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Upload Study Materials")

    st.caption(
        "Upload multiple chapter PDFs or complete books. "
        "Already uploaded PDFs will be skipped."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_upload"
    )

    if st.button(
        "Upload and Process PDFs",
        disabled=not uploaded_files,
        use_container_width=True
    ):
        progress = st.progress(0)
        status = st.empty()

        total = len(uploaded_files)

        for i, uploaded in enumerate(uploaded_files):
            status.write(f"Processing: {uploaded.name}")

            try:
                success, message = process_pdf(uploaded)

                if success:
                    st.success(f"{uploaded.name}: {message}")
                else:
                    st.info(f"{uploaded.name}: {message}")

            except Exception as e:
                st.error(f"{uploaded.name}: {str(e)}")

            progress.progress((i + 1) / total)

        status.success("Upload process completed.")
        st.rerun()

    st.divider()

    st.markdown("### My PDF Library")

    docs = get_documents()

    if not docs:
        st.info("Your library is empty. Upload your first PDF above.")
    else:
        for doc in docs:
            doc_id, name, _, _, created = doc

            with st.container(border=True):
                col1, col2 = st.columns([5, 1])

                with col1:
                    st.markdown(f"📄 **{name}**")
                    st.caption(f"Added: {created[:16]}")

                with col2:
                    if st.button(
                        "Delete",
                        key=f"delete_{doc_id}"
                    ):
                        delete_document(doc_id)
                        st.rerun()


# =========================================================
# AI TUTOR
# =========================================================

elif page == "AI Tutor":

    st.markdown(
        '<div class="main-title">AI Tutor</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Ask naturally. Learn from your own study materials.'
        '</div>',
        unsafe_allow_html=True
    )

    selected_ids = select_documents()

    if selected_ids:

        st.divider()

        col1, col2 = st.columns([5, 1])

        with col1:
            st.caption(
                f"Studying from {len(selected_ids)} selected PDF(s)"
            )

        with col2:
            if st.button("Clear chat"):
                st.session_state.chat_history = []
                st.rerun()

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask anything from your selected PDFs..."
        )

        if question:
            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Studying your materials..."):
                    try:
                        answer, sources = chat_with_documents(
                            question,
                            selected_ids,
                            st.session_state.chat_history[:-1]
                        )

                        st.markdown(answer)

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })

                        save_chat(question, answer, sources)

                    except Exception as e:
                        st.error(str(e))


# =========================================================
# SHORT NOTES
# =========================================================

elif page == "Short Notes":

    st.markdown(
        '<div class="main-title">Short Notes</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Generate compact, exam-ready revision notes from your books.'
        '</div>',
        unsafe_allow_html=True
    )

    selected_ids = select_documents()

    if selected_ids:

        topic = st.text_input(
            "Topic or Chapter Name",
            placeholder="Example: Ultrasound Working Principle"
        )

        if st.button(
            "Generate Quick Revision Notes",
            use_container_width=True,
            disabled=not topic.strip()
        ):

            with st.spinner("Preparing your revision notes..."):
                try:
                    result = generate_short_notes(
                        topic,
                        selected_ids
                    )

                    if result:
                        notes, sources = result

                        st.session_state.generated_notes = notes
                        st.session_state.notes_sources = sources
                        st.session_state.notes_topic = topic

                    else:
                        st.warning(
                            "No relevant content found in selected PDFs."
                        )

                except Exception as e:
                    st.error(str(e))

        if st.session_state.get("generated_notes"):

            st.divider()

            st.markdown(
                st.session_state.generated_notes
            )

            if st.button("Save Notes", use_container_width=True):
                save_note(
                    st.session_state.get("notes_topic", topic),
                    st.session_state.generated_notes,
                    selected_ids
                )

                st.success("Notes saved successfully!")


# =========================================================
# QUIZ
# =========================================================

elif page == "Quiz":

    st.markdown(
        '<div class="main-title">Quiz Center</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Test your knowledge using questions from your study materials.'
        '</div>',
        unsafe_allow_html=True
    )

    selected_ids = select_documents()

    if selected_ids:

        topic = st.text_input(
            "Quiz Topic",
            placeholder="Example: Ultrasound"
        )

        number = st.select_slider(
            "Number of questions",
            options=[5, 10, 15, 20],
            value=10
        )

        if st.button(
            "Generate Quiz",
            use_container_width=True,
            disabled=not topic.strip()
        ):

            with st.spinner("Creating your quiz..."):
                try:
                    quiz, sources = generate_quiz(
                        topic,
                        selected_ids,
                        number
                    )

                    if quiz and quiz.get("questions"):
                        st.session_state.quiz_data = quiz
                        st.session_state.quiz_sources = sources
                        st.session_state.quiz_answers = {}
                        st.session_state.quiz_submitted = False

                    else:
                        st.warning(
                            "No suitable questions could be generated."
                        )

                except Exception as e:
                    st.error(f"Quiz error: {e}")

        quiz = st.session_state.quiz_data

        if quiz:

            st.divider()
            st.markdown(f"### {quiz.get('title', 'Study Quiz')}")

            questions = quiz.get("questions", [])

            with st.form("quiz_form"):

                answers = {}

                for i, q in enumerate(questions):

                    st.markdown(f"**{i + 1}. {q['question']}**")

                    answers[i] = st.radio(
                        "Choose your answer",
                        q["options"],
                        index=None,
                        key=f"quiz_answer_{i}",
                        label_visibility="collapsed"
                    )

                    st.divider()

                submitted = st.form_submit_button(
                    "Submit Answers",
                    use_container_width=True
                )

                if submitted:

                    score = 0

                    for i, q in enumerate(questions):
                        selected = answers.get(i)

                        if selected is not None:
                            correct_index = q["answer"]

                            if selected == q["options"][correct_index]:
                                score += 1

                    st.session_state.quiz_answers = answers
                    st.session_state.quiz_score = score
                    st.session_state.quiz_submitted = True

            if st.session_state.quiz_submitted:

                score = st.session_state.quiz_score
                total = len(questions)

                st.success(
                    f"Your Score: {score} / {total}"
                )

                st.progress(score / total if total else 0)

                for i, q in enumerate(questions):

                    correct = q["answer"]
                    user_answer = st.session_state.quiz_answers.get(i)

                    st.markdown(
                        f"**{i + 1}. {q['question']}**"
                    )

                    if user_answer == q["options"][correct]:
                        st.success("Correct answer!")
                    else:
                        st.error(
                            f"Correct answer: {q['options'][correct]}"
                        )

                    st.caption(q.get("explanation", ""))

                conn = get_db()
                conn.execute("""
                    INSERT INTO quizzes(title, score, total, created_at)
                    VALUES (?, ?, ?, ?)
                """, (
                    quiz.get("title", topic),
                    score,
                    total,
                    datetime.now().isoformat()
                ))
                conn.commit()
                conn.close()

                if st.button("Create Another Quiz"):
                    st.session_state.quiz_data = None
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False
                    st.rerun()



# =========================================================
# MY SAVED NOTES
# =========================================================

elif page == "My Notes":

    st.markdown(
        '<div class="main-title">My Saved Notes</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'All your saved revision notes in one place.'
        '</div>',
        unsafe_allow_html=True
    )

    conn = get_db()

    saved_notes = conn.execute("""
        SELECT id, title, content, created_at
        FROM notes
        ORDER BY created_at DESC
    """).fetchall()

    conn.close()

    if not saved_notes:
        st.info("You haven't saved any notes yet.")

    else:
        st.caption(f"{len(saved_notes)} saved note(s)")

        for note_id, title, content, created_at in saved_notes:

            with st.container(border=True):

                col1, col2 = st.columns([5, 1])

                with col1:
                    st.markdown(f"### {title}")
                    st.caption(created_at[:16])

                with col2:
                    if st.button(
                        "Delete",
                        key=f"delete_note_{note_id}"
                    ):
                        conn = get_db()
                        conn.execute(
                            "DELETE FROM notes WHERE id=?",
                            (note_id,)
                        )
                        conn.commit()
                        conn.close()
                        st.rerun()

                with st.expander("Read Notes"):
                    st.markdown(content)


# =========================================================
# PRESENTATION MAKER (new feature)
# =========================================================

elif page == PRESENTATION_PAGE_NAME:
    render_presentation_page(
        select_documents=select_documents,
        retrieve_context=retrieve_context,
        get_db=get_db,
        data_dir=DATA_DIR,
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div style="
    text-align:center;
    padding:35px 0 15px 0;
    color:#65738d;
    font-size:11px">
    STUDYMATE AI · YOUR PERSONAL LEARNING WORKSPACE - DESIGN FOR SADIA
</div>
""", unsafe_allow_html=True)
