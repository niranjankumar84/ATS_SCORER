import os
from pathlib import Path
from typing import Any, Dict, List

import requests
import streamlit as st

try:
    from dotenv import load_dotenv
    _ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
    if _ROOT_ENV.is_file():
        load_dotenv(_ROOT_ENV, override=False)
except ImportError:
    pass

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"


def _backend_url() -> str:
    env_url = (os.getenv("BACKEND_URL") or "").strip()
    if env_url:
        return env_url.rstrip("/")
    try:
        return str(st.secrets["backend"]["url"]).strip().rstrip("/")
    except (KeyError, FileNotFoundError, AttributeError, Exception):
        return DEFAULT_BACKEND_URL


def _auth_headers(access_token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {access_token}"}


def extract_error_detail(exc: Exception) -> str:
    """Turn a `requests` exception into a safe, user-friendly message."""
    if isinstance(exc, requests.ConnectionError):
        return "Could not reach the backend. Is `uvicorn backend.main:app` running on port 8000?"
    if isinstance(exc, requests.Timeout):
        return "The backend took too long to respond. Try again or check server logs."
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        if isinstance(detail, dict):
            category = detail.get("category")
            code = detail.get("error_code")
            endpoint = detail.get("endpoint")
            msg = detail.get("message") or str(detail)
            meta = ", ".join(
                part for part in [
                    f"type={category}" if category else "",
                    f"code={code}" if code else "",
                    f"endpoint={endpoint}" if endpoint else "",
                ] if part
            )
            suffix = f" ({meta})" if meta else ""
            return f"Backend returned {exc.response.status_code}: {msg}{suffix}"
        return f"Backend returned {exc.response.status_code}: {detail}"
    return f"Unexpected error: {exc}"


def health_check() -> Dict[str, Any]:
    response = requests.get(f"{_backend_url()}/api/v1/health", timeout=10)
    response.raise_for_status()
    return response.json()


def analyze_resume(
    resume_file,
    access_token: str,
    job_description: str = "",
) -> Dict[str, Any]:
    mime = getattr(resume_file, "type", None) or "application/octet-stream"
    files = {
        "resume": (resume_file.name, resume_file.getvalue(), mime),
    }
    data = {"job_description": job_description}
    response = requests.post(
        f"{_backend_url()}/api/v1/analyze-resume",
        files=files,
        data=data,
        headers=_auth_headers(access_token),
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


def get_history(access_token: str) -> List[Dict[str, Any]]:
    response = requests.get(
        f"{_backend_url()}/api/v1/history",
        headers=_auth_headers(access_token),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def delete_history_entry(analysis_id: str, access_token: str) -> None:
    response = requests.delete(
        f"{_backend_url()}/api/v1/history/{analysis_id}",
        headers=_auth_headers(access_token),
        timeout=30,
    )
    response.raise_for_status()


def generate_pdf(analysis_data: Dict[str, Any], access_token: str) -> bytes:
    response = requests.post(
        f"{_backend_url()}/api/v1/generate-pdf",
        json=analysis_data,
        headers=_auth_headers(access_token),
        timeout=60,
    )
    response.raise_for_status()
    return response.content


def get_history_pdf(analysis_id: str, access_token: str) -> bytes:
    response = requests.get(
        f"{_backend_url()}/api/v1/history/{analysis_id}/pdf",
        headers=_auth_headers(access_token),
        timeout=60,
    )
    response.raise_for_status()
    return response.content
