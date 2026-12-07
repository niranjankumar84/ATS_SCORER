import json
import logging
import os
import re
from typing import Dict, List, Optional

from groq import Groq, NotFoundError

import backend.core.config as config

logger = logging.getLogger('ats_resume_scorer')

GROQ_MODEL = (os.getenv('GROQ_MODEL') or 'openai/gpt-oss-120b').strip()
GROQ_FALLBACK_MODELS = [
    GROQ_MODEL,
    'openai/gpt-oss-120b',
    'openai/gpt-oss-20b',
    'qwen/qwen3.8-27b',
    'llama-3.3-70b-versatile',
]
MAX_PROMPT_CHARS = 20000

_client: Optional[Groq] = None
_client_key: Optional[str] = None


def _get_client() -> Groq:
    global _client, _client_key
    api_key = (os.getenv('GROQ_API_KEY') or config.GROQ_API_KEY or '').strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set")
    if _client is None or _client_key != api_key:
        _client = Groq(api_key=api_key, timeout=30.0, max_retries=2)
        _client_key = api_key
    return _client


RESUME_SYSTEM_PROMPT = (
    "You are a resume parser. Extract information from the resume "
    "and return ONLY a valid JSON object. No explanation, no markdown."
)

RESUME_USER_PROMPT_TEMPLATE = """Extract the following from this resume and return as JSON:
{
  "name": "full name",
  "email": "email address",
  "phone": "phone number",
  "linkedin": "LinkedIn URL if present, otherwise null",
  "github": "GitHub URL if present, otherwise null",
  "professional_summary": "the full text of the Summary, Profile, About Me, Objective, or Professional Summary section at the top of the resume. Copy the ENTIRE paragraph exactly as written. If no such section exists, return an empty string.",
  "skills": ["list", "of", "skills"],
  "experience": [
    {
      "job_title": "",
      "company": "",
      "start_date": "",
      "end_date": "",
      "duration_months": 0,
      "description": ""
    }
  ],
  "education": [
    {
      "degree": "",
      "institution": "",
      "year": ""
    }
  ],
  "certifications": ["list of certifications"],
  "projects": [
    {
      "title": "project name",
      "description": "what the project does and how it was built",
      "technologies": ["tech", "used"]
    }
  ],
  "action_verbs": ["strong action verbs used in bullet points, e.g. developed, implemented, designed"],
  "keywords": ["important keywords and phrases from the resume for ATS matching"]
}

Important instructions:
- For duration_months, calculate the number of months between start_date and end_date. If end_date is "Present" or "Current", calculate from start_date to now.
- For skills, extract ALL technical and soft skills mentioned anywhere in the resume.
- For action_verbs, find verbs that start bullet points or describe achievements.
- For keywords, extract noun phrases and technical terms relevant to ATS matching.
- Return ONLY valid JSON. No markdown code fences, no explanation.

Resume Text:
__RAW_TEXT__"""


def _call_groq(client: Groq, system_prompt: str, user_prompt: str) -> str:
    tried = []
    last_exc: Optional[Exception] = None
    for model_id in dict.fromkeys(GROQ_FALLBACK_MODELS):
        tried.append(model_id)
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt},
                ],
                temperature=0.0,
                max_tokens=4096,
            )
            content = response.choices[0].message.content or ''
            return content.strip()
        except NotFoundError as exc:
            logger.warning(f"Groq model '{model_id}' unavailable (404), trying next fallback...")
            last_exc = exc
            continue
    raise ValueError(f"No available Groq chat model succeeded (tried: {tried}): {last_exc}")


def _try_parse_json(text: str) -> Optional[dict]:
    if not text:
        return None
    # Strip any <think>...</think> reasoning block if emitted by a reasoning model
    cleaned = re.sub(r'<think>[\s\S]*?</think>', '', text).strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        cleaned = cleaned[first_newline + 1:] if first_newline != -1 else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # Fallback: extract outermost JSON object if LLM added surrounding text
    match = re.search(r'\{[\s\S]*\}', cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _coerce_str_list(items: object) -> List[str]:
    if not isinstance(items, list):
        return []
    out: List[str] = []
    for item in items:
        if isinstance(item, str):
            val = item.strip()
            if val and val not in out:
                out.append(val)
    return out


def parse_resume(raw_text: str) -> Dict:
    if not raw_text or not raw_text.strip():
        raise ValueError("Resume text is empty")

    client = _get_client()
    safe_text = raw_text.strip()[:MAX_PROMPT_CHARS]
    prompt = RESUME_USER_PROMPT_TEMPLATE.replace("__RAW_TEXT__", safe_text)

    raw_response = _call_groq(client, RESUME_SYSTEM_PROMPT, prompt)
    result = _try_parse_json(raw_response)

    if result is not None:
        return _validate_resume_result(result)

    logger.warning("Groq resume parse: first attempt returned invalid JSON, retrying...")
    strict_prompt = (
        "Your previous response was not valid JSON. "
        "Return ONLY the raw JSON object, no markdown, no explanation, no code fences.\n\n"
        + prompt
    )
    raw_response = _call_groq(client, RESUME_SYSTEM_PROMPT, strict_prompt)
    result = _try_parse_json(raw_response)
    if result is not None:
        return _validate_resume_result(result)

    raise ValueError(
        f"Groq returned unparseable response after retry. Raw response:\n{raw_response[:500]}"
    )


JD_SYSTEM_PROMPT = (
    "You are a job description parser. Extract information and "
    "return ONLY a valid JSON object. No explanation, no markdown."
)

JD_USER_PROMPT_TEMPLATE = """Extract the following from this job description and return as JSON:
{
  "job_title": "",
  "required_skills": ["list of must-have skills"],
  "preferred_skills": ["list of nice-to-have skills"],
  "experience_required": "",
  "education_required": "",
  "key_responsibilities": ["list of responsibilities"],
  "keywords": ["important keywords and phrases for ATS matching"]
}

Important instructions:
- required_skills: skills explicitly stated as required or must-have.
- preferred_skills: skills stated as preferred, nice-to-have, or bonus.
- keywords: extract ALL important terms an ATS system would match against,
  including skills, technologies, certifications, and domain terms.
- Return ONLY valid JSON. No markdown code fences, no explanation.

Job Description Text:
__RAW_TEXT__"""


def parse_job_description(raw_text: str) -> Dict:
    if not raw_text or not raw_text.strip():
        return _validate_jd_result({})

    client = _get_client()
    safe_text = raw_text.strip()[:MAX_PROMPT_CHARS]
    prompt = JD_USER_PROMPT_TEMPLATE.replace("__RAW_TEXT__", safe_text)

    raw_response = _call_groq(client, JD_SYSTEM_PROMPT, prompt)
    result = _try_parse_json(raw_response)
    if result is not None:
        return _validate_jd_result(result)

    logger.warning("Groq JD parse: first attempt returned invalid JSON, retrying...")
    strict_prompt = (
        "Your previous response was not valid JSON. "
        "Return ONLY the raw JSON object, no markdown, no explanation, no code fences.\n\n"
        + prompt
    )
    raw_response = _call_groq(client, JD_SYSTEM_PROMPT, strict_prompt)
    result = _try_parse_json(raw_response)
    if result is not None:
        return _validate_jd_result(result)

    raise ValueError(
        f"Groq returned unparseable response after retry. Raw response:\n{raw_response[:500]}"
    )


def _validate_jd_result(result: dict) -> dict:
    if not isinstance(result, dict):
        result = {}
    defaults = {
        "job_title": "",
        "required_skills": [],
        "preferred_skills": [],
        "experience_required": "",
        "education_required": "",
        "key_responsibilities": [],
        "keywords": [],
    }
    cleaned = {}
    for key, default in defaults.items():
        val = result.get(key)
        if isinstance(default, list):
            cleaned[key] = _coerce_str_list(val)
        else:
            cleaned[key] = str(val).strip() if val is not None else default
    return cleaned


def _validate_resume_result(result: dict) -> dict:
    if not isinstance(result, dict):
        result = {}
    defaults = {
        "name": "",
        "email": None,
        "phone": None,
        "linkedin": None,
        "github": None,
        "professional_summary": "",
        "skills": [],
        "experience": [],
        "education": [],
        "certifications": [],
        "projects": [],
        "action_verbs": [],
        "keywords": [],
    }
    for key, default in defaults.items():
        if key not in result or result[key] is None:
            result[key] = default
        elif isinstance(default, list):
            if key in ("skills", "certifications", "action_verbs", "keywords"):
                result[key] = _coerce_str_list(result[key])
            elif not isinstance(result[key], list):
                result[key] = default
        elif isinstance(default, str) and not isinstance(result[key], str):
            result[key] = str(result[key])

    clean_exp = []
    for exp in result.get("experience", []):
        if not isinstance(exp, dict):
            continue
        exp["job_title"] = str(exp.get("job_title") or "")
        exp["company"] = str(exp.get("company") or "")
        exp["start_date"] = str(exp.get("start_date") or "")
        exp["end_date"] = str(exp.get("end_date") or "")
        exp["description"] = str(exp.get("description") or "")
        try:
            exp["duration_months"] = max(0, int(exp.get("duration_months") or 0))
        except (ValueError, TypeError):
            exp["duration_months"] = 0
        clean_exp.append(exp)
    result["experience"] = clean_exp

    clean_edu = []
    for edu in result.get("education", []):
        if not isinstance(edu, dict):
            continue
        edu["degree"] = str(edu.get("degree") or "")
        edu["institution"] = str(edu.get("institution") or "")
        edu["year"] = str(edu.get("year") or "")
        clean_edu.append(edu)
    result["education"] = clean_edu

    clean_proj = []
    for proj in result.get("projects", []):
        if not isinstance(proj, dict):
            continue
        proj["title"] = str(proj.get("title") or "")
        proj["description"] = str(proj.get("description") or "")
        proj["technologies"] = _coerce_str_list(proj.get("technologies"))
        clean_proj.append(proj)
    result["projects"] = clean_proj

    return result
