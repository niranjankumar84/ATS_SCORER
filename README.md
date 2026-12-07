# ATS Resume Scorer 🚀
### AI-Powered Resume Analysis & Job Description Matching System

An AI-powered Applicant Tracking System (ATS) Resume Scorer that analyzes resumes against job descriptions using Natural Language Processing (NLP), semantic similarity, skill validation, and Large Language Models (LLMs).

The application helps candidates understand how well their resumes match job requirements, identify missing skills, evaluate resume quality, and receive actionable recommendations for improvement.

---

## 🎯 Project Overview

Traditional ATS platforms filter resumes using keywords and predefined criteria. This project aims to go beyond simple keyword matching by combining traditional resume analysis with NLP and semantic similarity techniques.

Users can upload their resumes, provide a job description, and receive a detailed analysis containing:

- Overall ATS compatibility score.
- Keyword matching and missing keywords.
- Semantic similarity between resume and job description.
- Technical skill validation.
- Resume strengths and weaknesses.
- Actionable improvement recommendations.
- Downloadable PDF analysis reports.

---

## ✨ Key Features

### 1. Resume Parsing
- Supports PDF, DOC, and DOCX resume formats.
- Extracts relevant resume information.
- Processes resume content for further analysis.

### 2. AI-Powered Resume Analysis
- Uses Groq-powered LLM integration for resume information extraction.
- Identifies relevant skills, qualifications, and experience.
- Evaluates resume content against job requirements.

### 3. Intelligent Job Description Matching
- Compares resume content with job descriptions.
- Identifies matched and missing keywords.
- Evaluates semantic similarity using a fine-tuned SentenceTransformer model.
- Identifies required and preferred skills.

### 4. ATS Scoring Engine

The application uses a weighted scoring mechanism:

| Evaluation Component | Weight |
|---|---:|
| Formatting | 20% |
| Keyword Matching | 25% |
| Content Quality | 25% |
| Skill Validation | 15% |
| ATS Compatibility | 15% |
| **Total** | **100%** |

### 5. Skill Validation
- Validates technical skills against resume content.
- Uses NLP and semantic similarity.
- Reduces false-positive skill matches.

### 6. Detailed Feedback
- Highlights resume strengths.
- Identifies critical and moderate issues.
- Provides improvement suggestions.
- Recommends skills and areas to improve.

### 7. User Authentication
- Supabase Authentication.
- Google OAuth login.
- Email and password authentication.
- User-specific analysis history.

### 8. Analysis History
- Saves completed analyses in Supabase PostgreSQL.
- Displays previously saved resume analyses.
- Supports deletion of saved analysis records.
- Uses Row Level Security (RLS) for user-level data isolation.

### 9. PDF Report Generation
- Generates downloadable resume analysis reports.
- Presents ATS scores, matching results, and recommendations.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Frontend | Streamlit, Python, CSS |
| Backend | FastAPI |
| Programming Language | Python |
| Database | Supabase PostgreSQL |
| Authentication | Supabase Auth, Google OAuth |
| LLM Integration | Groq API |
| NLP | spaCy |
| Machine Learning | SentenceTransformers, PyTorch |
| Semantic Similarity | Fine-tuned MPNet |
| Document Processing | PDF, DOC, DOCX |
| Testing | pytest, Streamlit AppTest |
| Version Control | Git, GitHub |

---

## 🧠 Machine Learning Implementation

This project incorporates a fine-tuned SentenceTransformer model based on `all-mpnet-base-v2`.

The model is used for semantic representation and similarity-based evaluation of resume content and job requirements.

### Model Capabilities

- Generates semantic embeddings.
- Evaluates contextual similarity.
- Supports skill validation.
- Helps identify relevant experience and technical requirements.
- Supports semantic job description matching.

The model generates 768-dimensional embeddings.

**Model location:**

```text
ml_model/
└── finetuned-bert/
```

The trained model weights are approximately 418 MB and are excluded from the Git repository because GitHub has a 100 MB individual file limit.

The model weights must be downloaded or hosted separately and placed in the expected directory before running the complete application.

---

## 🏗️ System Architecture

```text
                    USER
                      |
                      v
             STREAMLIT FRONTEND
                      |
                      v
                FASTAPI BACKEND
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
     RESUME       GROQ LLM     NLP ENGINE
     PARSER                    (spaCy)
          |           |           |
          +-----------+-----------+
                      |
                      v
              ATS SCORING ENGINE
                      |
          +-----------+-----------+
          |                       |
          v                       v
    KEYWORD MATCHING       FINE-TUNED MPNet
          |                SEMANTIC ANALYSIS
          +-----------+-----------+
                      |
                      v
              ANALYSIS RESULTS
                      |
          +-----------+-----------+
          |                       |
          v                       v
     SUPABASE DB              PDF REPORT
     PostgreSQL
```

---

## 📂 Project Structure

```text
ATS_SCORER/
│
├── backend/
│   ├── api/
│   │   ├── auth.py
│   │   └── routes.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── database/
│   │   ├── migrations/
│   │   └── supabase_db.py
│   │
│   ├── models/
│   │   └── schemas.py
│   │
│   ├── services/
│   │   ├── ats_scorer.py
│   │   ├── feedback_engine.py
│   │   ├── groq_parser.py
│   │   ├── jd_matcher.py
│   │   ├── pdf_export.py
│   │   ├── recommendation_engine.py
│   │   ├── report_generator.py
│   │   ├── resume_analyzer.py
│   │   └── resume_parser.py
│   │
│   ├── templates/
│   ├── utils/
│   └── main.py
│
├── frontend/
│   ├── assets/
│   ├── components/
│   ├── services/
│   ├── views/
│   └── streamlit_app.py
│
├── ml_model/
│   └── finetuned-bert/
│
├── notebooks/
│   ├── BERTMODEL.ipynb
│   ├── BERT_FINETUNE.ipynb
│   └── EDA&DATA_PREP.ipynb
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── pytest.ini
```

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11 or a compatible Python version.
- Git.
- Supabase account.
- Groq API key.
- Fine-tuned SentenceTransformer model weights.

### 1. Clone the Repository

```bash
git clone https://github.com/niranjankumar84/ATS_SCORER.git

cd ATS_SCORER
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Some document-processing dependencies require system libraries. On macOS, install the required libraries using Homebrew where applicable:

```bash
brew install libmagic pango
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

Configure the required variables:

```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_ANON_KEY=your_supabase_publishable_or_anon_key

GROQ_API_KEY=your_groq_api_key

BACKEND_URL=http://127.0.0.1:8000

AUTH_REDIRECT_URL=http://localhost:8501

ALLOWED_ORIGINS=http://localhost:8501
```

Use the exact variable names expected by the application configuration.

Never commit `.env`, Supabase secret keys, Groq API keys, or Google OAuth client secrets.

### 5. Configure Streamlit Secrets

Create the file:

```text
.streamlit/secrets.toml
```

Use the example configuration:

```toml
[supabase]
SUPABASE_URL = "your_supabase_project_url"
SUPABASE_ANON_KEY = "your_supabase_publishable_or_anon_key"
```

Configure Google OAuth credentials in the appropriate Supabase Authentication settings.

### 6. Configure the Fine-Tuned Model

Download or retrieve the fine-tuned model weights from your chosen model hosting location.

Place the model files in:

```text
ml_model/finetuned-bert/
```

Ensure `model.safetensors` and the associated SentenceTransformer configuration and tokenizer files are present.

The model weights are not included in this GitHub repository.

### 7. Configure Supabase Database

Create or verify the `public.analyses` table and apply the database migration:

```text
backend/database/migrations/001_analyses_table_and_rls.sql
```

Ensure authenticated users have the appropriate user-scoped SELECT, INSERT, and DELETE policies.

Do not disable Row Level Security.

---

## 🚀 Running the Application

Run the backend and frontend in separate terminals.

### Terminal 1 — Start FastAPI Backend

```bash
uvicorn backend.main:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 2 — Start Streamlit Frontend

```bash
streamlit run frontend/streamlit_app.py
```

Frontend:

```text
http://localhost:8501
```

---

## 🔌 API Overview

The backend exposes FastAPI endpoints for application functionality.

| Endpoint | Purpose |
|---|---|
| `/` | Backend root |
| `/docs` | Interactive API documentation |
| `/api/v1/health` | Health check |
| `/api/v1/analyze-resume` | Resume analysis |

Additional history and authentication-related operations are implemented in the backend routes.

Refer to the live FastAPI Swagger documentation for the current endpoint contracts.

---

## 🗄️ Database and Security

The project uses Supabase PostgreSQL for persistent analysis storage.

### Database Table: `public.analyses`

| Column | Purpose |
|---|---|
| `id` | Analysis record identifier |
| `user_id` | Authenticated user UUID |
| `filename` | Uploaded resume filename |
| `ats_score` | Overall ATS score |
| `keyword_match` | Keyword matching result |
| `missing_keywords` | Missing keyword collection |
| `analysis_result` | Detailed analysis JSON |
| `created_at` | Record creation timestamp |

### Security Implementation

- Supabase JWT verification.
- User-specific database access.
- Row Level Security policies.
- Secure authentication and authorization.
- Environment-based secrets management.
- File upload validation.
- CORS configuration.

Users should only be able to access their own saved analysis records.

---

## 🧪 Testing

The project includes automated tests using pytest and Streamlit AppTest.

Run the test suite:

```bash
pytest
```

For more detailed output:

```bash
pytest -v
```

The test suite covers backend endpoints, authentication, database operations, resume parsing, scoring, semantic matching, frontend services, and application behavior.

External integrations may require valid credentials and network access for live testing.

---

## 🔮 Future Improvements

Potential areas for future development:

- Support additional resume formats.
- Improve semantic matching and contextual evaluation.
- Add more advanced resume recommendations.
- Expand job-role-specific skill validation.
- Add recruiter-side candidate comparison.
- Introduce batch resume processing.
- Add analytics and historical score tracking.
- Improve cloud model hosting and inference performance.

---

## 🔐 Environment and Model Security

This repository intentionally excludes sensitive configuration and large trained model weights.

Before running or deploying:

- Configure your own Supabase project.
- Configure your own Groq API key.
- Configure Google OAuth credentials.
- Supply the fine-tuned model weights separately.
- Never expose service-role keys or other private credentials.

---

## 👨‍💻 Author

**Niranjan Kumar**

BCA Student | AI/ML & Full Stack Development

- GitHub: [@niranjankumar84](https://github.com/niranjankumar84)
- Project Repository: [ATS_SCORER](https://github.com/niranjankumar84/ATS_SCORER)

---

## ⭐ Support

If you find this project interesting, consider giving the repository a star on GitHub.

Contributions, suggestions, and feedback are welcome.

**Built with Python, AI/ML, NLP, FastAPI, Streamlit, and Supabase.**