import logging
import os
from pathlib import Path
from typing import List

logger = logging.getLogger('ats_resume_scorer')

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ROOT_ENV_PATH = _PROJECT_ROOT / '.env'
_LEGACY_ENV_PATH = Path(__file__).resolve().parents[1] / 'utils' / '.env'

# Load .env explicitly (process environment variables always take precedence).
try:
    from dotenv import load_dotenv
    if _ROOT_ENV_PATH.is_file():
        load_dotenv(_ROOT_ENV_PATH, override=False)
    elif _LEGACY_ENV_PATH.is_file():
        load_dotenv(_LEGACY_ENV_PATH, override=False)
except ImportError:
    pass


def _env_str(name: str, default: str = '') -> str:
    return (os.getenv(name) or default).strip()


# API metadata
APP_TITLE = 'ATS RESUME ANALYZER API'
APP_VERSION = '1.0.0'
APP_DESCRIPTION = 'Analyze resumes against job descriptions using NLP + fine-tuned BERT'

_DEFAULT_ORIGINS = [
    'http://localhost:8501',
    'http://127.0.0.1:8501',
    'https://appapppy-ktwxupi73vqhjzweksze9d.streamlit.app',
]
_raw_origins = _env_str('ALLOWED_ORIGINS')
if _raw_origins:
    ALLOWED_ORIGINS = [o.strip().rstrip('/') for o in _raw_origins.split(',') if o.strip()]
else:
    ALLOWED_ORIGINS = list(_DEFAULT_ORIGINS)

# File upload constraints
MAX_FILE_SIZE_MB = 5
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Supported MIME types and their short names
SUPPORTED_MIME_TYPES = {
    'application/pdf': 'pdf',
    'application/msword': 'doc',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
}

SUPPORTED_EXTENSIONS = {'.pdf', '.doc', '.docx'}

# NLP / ML models
SPACY_MODEL_PRIMARY = 'en_core_web_md'
SPACY_MODEL_SECONDARY = 'en_core_web_sm'
DEFAULT_BERT_MODEL_PATH = str(_PROJECT_ROOT / 'ml_model' / 'finetuned-bert')
SENTENCE_TRANSFORMER_MODEL = _env_str('SENTENCE_TRANSFORMER_MODEL', DEFAULT_BERT_MODEL_PATH)

# Score component weights (must sum to 100)
SCORE_WEIGHTS = {
    'formatting': 20,
    'keywords': 25,
    'content': 25,
    'skill_validation': 15,
    'ats_compatibility': 15,
}

# Supabase & external service credentials
SUPABASE_URL = _env_str('SUPABASE_URL').rstrip('/')
SUPABASE_ANON_KEY = (
    _env_str('SUPABASE_ANON_KEY')
    or _env_str('SUPABASE_PUBLISHABLE_KEY')
    or _env_str('SUPABASE_KEY')
)
# Aliases for backward compatibility across backend modules
SUPABASE_PUBLISHABLE_KEY = SUPABASE_ANON_KEY
SUPABASE_KEY = SUPABASE_ANON_KEY
SUPABASE_JWT_SECRET = _env_str('SUPABASE_JWT_SECRET') or None
GROQ_API_KEY = _env_str('GROQ_API_KEY')
AUTH_REDIRECT_URL = _env_str('AUTH_REDIRECT_URL', 'http://localhost:8501')

_PLACEHOLDER_MARKERS = ('your_', 'changeme', 'replace_me', '<your', 'example.com')


def _looks_like_placeholder(val: str) -> bool:
    low = val.lower()
    return any(marker in low for marker in _PLACEHOLDER_MARKERS)


def validate_config(strict: bool = False) -> List[str]:
    """Validate startup configuration without ever logging secret values."""
    issues: List[str] = []

    if not SUPABASE_URL:
        issues.append('SUPABASE_URL is not set')
    elif not SUPABASE_URL.startswith('https://') or _looks_like_placeholder(SUPABASE_URL):
        issues.append('SUPABASE_URL appears invalid or uses a placeholder value')

    if not SUPABASE_ANON_KEY:
        issues.append('SUPABASE_ANON_KEY is not set')
    elif _looks_like_placeholder(SUPABASE_ANON_KEY):
        issues.append('SUPABASE_ANON_KEY appears to be a placeholder value')

    if not GROQ_API_KEY:
        issues.append('GROQ_API_KEY is not set (resume/JD LLM parsing will fail)')
    elif _looks_like_placeholder(GROQ_API_KEY):
        issues.append('GROQ_API_KEY appears to be a placeholder value')

    if not Path(SENTENCE_TRANSFORMER_MODEL).exists():
        issues.append(f'SENTENCE_TRANSFORMER_MODEL path not found: {SENTENCE_TRANSFORMER_MODEL}')

    if sum(SCORE_WEIGHTS.values()) != 100:
        issues.append(f'SCORE_WEIGHTS must sum to 100, got {sum(SCORE_WEIGHTS.values())}')

    for issue in issues:
        logger.warning(f'Configuration issue: {issue}')

    if strict and issues:
        raise RuntimeError('Configuration validation failed: ' + '; '.join(issues))

    return issues
