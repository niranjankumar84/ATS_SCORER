from datetime import datetime, timezone
import json
import logging
import math
import re
from typing import Any, Dict, List, Optional

import httpx

import backend.core.config as config

logger = logging.getLogger('ats_resume_scorer')

_SECRET_PATTERN = re.compile(
    r'(Bearer\s+[A-Za-z0-9\-_.]+|eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]*|sb_[A-Za-z0-9\-_]+|gsk_[A-Za-z0-9\-_]+)'
)
_SCHEMA_PG_CODES = {
    'PGRST204', 'PGRST102', '42P01', '42703', '42804', '22P02', '23502', '23503', '23514',
}


def _sanitize_error_text(text: str, limit: int = 220) -> str:
    cleaned = _SECRET_PATTERN.sub('[REDACTED]', (text or '').strip())
    cleaned = ' '.join(cleaned.split())
    if len(cleaned) > limit:
        return cleaned[:limit] + '...'
    return cleaned


class DatabaseError(Exception):
    """Raised when a Supabase database operation fails, with sanitized diagnostic context."""

    def __init__(
        self,
        message: str,
        *,
        category: str = 'database',
        status_code: Optional[int] = None,
        endpoint: Optional[str] = None,
        pg_code: Optional[str] = None,
        pg_message: Optional[str] = None,
    ):
        super().__init__(message)
        self.message = message
        self.category = category
        self.status_code = status_code
        self.endpoint = endpoint
        self.pg_code = pg_code
        self.pg_message = pg_message

    def to_dict(self, endpoint_override: Optional[str] = None) -> Dict[str, Any]:
        return {
            'category': self.category,
            'endpoint': endpoint_override or self.endpoint or '/rest/v1/analyses',
            'http_status': self.status_code,
            'error_code': self.pg_code,
            'message': self.message,
        }


def _parse_supabase_http_error(exc: httpx.HTTPStatusError, endpoint: str, action: str) -> DatabaseError:
    status = exc.response.status_code
    raw_text = exc.response.text or ''
    pg_code: Optional[str] = None
    pg_message: Optional[str] = None

    try:
        body = exc.response.json()
        if isinstance(body, dict):
            raw_code = body.get('code')
            pg_code = str(raw_code).strip() if raw_code is not None else None
            raw_msg = body.get('message') or body.get('error_description') or body.get('error')
            if raw_msg:
                pg_message = _sanitize_error_text(str(raw_msg))
    except ValueError:
        pg_message = _sanitize_error_text(raw_text) if raw_text else None

    if status == 401 or (pg_code and pg_code.startswith('PGRST3')):
        category = 'authentication'
        summary = f"Supabase authentication rejected {action} (HTTP {status})"
    elif status == 403 or pg_code == '42501':
        category = 'authorization'
        summary = f"Supabase authorization/RLS policy rejected {action} (HTTP {status})"
    elif (pg_code in _SCHEMA_PG_CODES) or status in (400, 404, 409, 422):
        category = 'schema'
        summary = f"Supabase schema/validation rejected {action} (HTTP {status})"
    elif status >= 500:
        category = 'database'
        summary = f"Supabase database server error during {action} (HTTP {status})"
    else:
        category = 'database'
        summary = f"Supabase rejected {action} (HTTP {status})"

    if pg_code or pg_message:
        detail_parts = [p for p in [f"code={pg_code}" if pg_code else "", pg_message or ""] if p]
        summary = f"{summary}: {' — '.join(detail_parts)}"

    return DatabaseError(
        summary,
        category=category,
        status_code=status,
        endpoint=endpoint,
        pg_code=pg_code,
        pg_message=pg_message,
    )


def _finite_score(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
        if not math.isfinite(num):
            return default
        return round(min(100.0, max(0.0, num)), 2)
    except (TypeError, ValueError):
        return default


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else 0.0
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


def _get_headers(access_token: Optional[str] = None) -> Optional[Dict[str, str]]:
    if not config.SUPABASE_URL or not config.SUPABASE_KEY:
        return None
    if not access_token or not str(access_token).strip():
        return None
    return {
        "apikey": config.SUPABASE_KEY,
        "Authorization": f"Bearer {access_token.strip()}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }


def _analyses_url() -> str:
    return f"{config.SUPABASE_URL.rstrip('/')}/rest/v1/analyses"


def _format_history_row(doc: Dict) -> Dict:
    analysis_result = doc.get("analysis_result") or {}
    jd_comp = analysis_result.get("jd_comparison") or analysis_result.get("jd_match_analysis")
    default_title = "JD Match Analysis" if jd_comp else "General ATS Scan"
    job_title = analysis_result.get("job_title") or doc.get("job_title") or default_title
    return {
        "id": str(doc.get("id")),
        "filename": doc.get("filename", "resume"),
        "resume_name": doc.get("filename", "resume"),
        "job_title": job_title,
        "ats_score": doc.get("ats_score", 0),
        "keyword_match": doc.get("keyword_match", 0),
        "missing_keywords": doc.get("missing_keywords", []),
        "date": doc.get("created_at", ""),
        "created_at": doc.get("created_at", ""),
        "analysis_result": analysis_result,
    }


async def save_analysis(
    user_id: str,
    filename: str,
    analysis_result: Dict,
    access_token: Optional[str] = None,
) -> Optional[str]:
    endpoint = "POST /rest/v1/analyses"
    if not config.SUPABASE_URL or not config.SUPABASE_KEY:
        raise DatabaseError(
            "Supabase database is not configured",
            category="configuration",
            status_code=503,
            endpoint=endpoint,
        )
    if not user_id or not str(user_id).strip():
        raise DatabaseError(
            "Missing authenticated user_id for database save",
            category="authentication",
            status_code=401,
            endpoint=endpoint,
        )
    headers = _get_headers(access_token)
    if not headers:
        raise DatabaseError(
            "Missing user access token for database save",
            category="authentication",
            status_code=401,
            endpoint=endpoint,
        )

    def _json_default(o):
        if hasattr(o, 'model_dump'):
            return o.model_dump()
        return str(o)

    cleaned_input = _sanitize_json_value(analysis_result)
    serializable_result = json.loads(
        json.dumps(cleaned_input, default=_json_default, allow_nan=False)
    )

    jd_comp = (
        serializable_result.get("jd_comparison")
        or serializable_result.get("jd_match_analysis")
        or {}
    )
    raw_keyword_match = serializable_result.get("keyword_match")
    if raw_keyword_match is None:
        raw_keyword_match = jd_comp.get("match_percentage", 0)

    raw_missing = serializable_result.get("missing_keywords") or []
    missing_keywords = [
        str(k).strip() for k in raw_missing if k is not None and str(k).strip()
    ]

    doc = {
        "user_id": str(user_id).strip(),
        "filename": str(filename or "resume"),
        "ats_score": _finite_score(
            serializable_result.get("ats_score", serializable_result.get("ATS_score", 0))
        ),
        "keyword_match": _finite_score(raw_keyword_match),
        "missing_keywords": missing_keywords,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis_result": serializable_result,
    }

    url = _analyses_url()

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(url, headers=headers, json=doc)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list) and len(data) > 0 and data[0].get("id"):
                inserted_id = str(data[0].get("id"))
                logger.info(f"Saved analysis for user {user_id}: {inserted_id}")
                return inserted_id
            logger.error(f"Supabase {endpoint} returned 2xx without inserted row id")
            raise DatabaseError(
                "Database insert did not return a saved record ID",
                category="database",
                status_code=response.status_code,
                endpoint=endpoint,
            )
    except DatabaseError:
        raise
    except httpx.HTTPStatusError as exc:
        err = _parse_supabase_http_error(exc, endpoint=endpoint, action="save")
        logger.error(
            f"Supabase save_analysis failed [{err.category}] HTTP {err.status_code} "
            f"(code={err.pg_code}): {err.pg_message or _sanitize_error_text(exc.response.text)}"
        )
        raise err from exc
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as exc:
        logger.error(f"Network error saving analysis to Supabase ({endpoint}): {type(exc).__name__}: {exc}")
        raise DatabaseError(
            "Could not connect to database to save analysis",
            category="network",
            status_code=503,
            endpoint=endpoint,
        ) from exc
    except Exception as exc:
        logger.error(f"Unexpected error saving analysis to Supabase ({endpoint}): {type(exc).__name__}: {exc}", exc_info=True)
        raise DatabaseError(
            "Unexpected database error while saving analysis",
            category="database",
            status_code=500,
            endpoint=endpoint,
        ) from exc


async def get_user_history(
    user_id: str,
    access_token: Optional[str] = None,
) -> List[Dict]:
    endpoint = "GET /rest/v1/analyses"
    if not config.SUPABASE_URL or not config.SUPABASE_KEY:
        raise DatabaseError(
            "Supabase database is not configured",
            category="configuration",
            status_code=503,
            endpoint=endpoint,
        )
    headers = _get_headers(access_token)
    if not headers:
        raise DatabaseError(
            "Missing user access token for history fetch",
            category="authentication",
            status_code=401,
            endpoint=endpoint,
        )

    url = _analyses_url()

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                url,
                headers=headers,
                params={
                    "user_id": f"eq.{user_id}",
                    "order": "created_at.desc",
                },
            )
            response.raise_for_status()
            docs = response.json()
            return [_format_history_row(doc) for doc in docs]
    except httpx.HTTPStatusError as exc:
        err = _parse_supabase_http_error(exc, endpoint=endpoint, action="history fetch")
        logger.error(
            f"Supabase get_user_history failed [{err.category}] HTTP {err.status_code} "
            f"(code={err.pg_code}): {err.pg_message or _sanitize_error_text(exc.response.text)}"
        )
        raise err from exc
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as exc:
        logger.error(f"Network error fetching history from Supabase ({endpoint}): {type(exc).__name__}: {exc}")
        raise DatabaseError(
            "Could not connect to database to fetch history",
            category="network",
            status_code=503,
            endpoint=endpoint,
        ) from exc
    except Exception as exc:
        logger.error(f"Failed to fetch history from Supabase ({endpoint}): {exc}", exc_info=True)
        raise DatabaseError(
            "Unexpected database error while fetching history",
            category="database",
            status_code=500,
            endpoint=endpoint,
        ) from exc


async def get_analysis_by_id(
    analysis_id: str,
    user_id: str,
    access_token: Optional[str] = None,
) -> Optional[Dict]:
    endpoint = "GET /rest/v1/analyses"
    if not config.SUPABASE_URL or not config.SUPABASE_KEY:
        raise DatabaseError(
            "Supabase database is not configured",
            category="configuration",
            status_code=503,
            endpoint=endpoint,
        )
    headers = _get_headers(access_token)
    if not headers:
        raise DatabaseError(
            "Missing user access token for analysis lookup",
            category="authentication",
            status_code=401,
            endpoint=endpoint,
        )

    url = _analyses_url()

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                url,
                headers=headers,
                params={
                    "id": f"eq.{analysis_id}",
                    "user_id": f"eq.{user_id}",
                    "limit": "1",
                },
            )
            response.raise_for_status()
            docs = response.json()
            if not docs:
                return None
            return _format_history_row(docs[0])
    except httpx.HTTPStatusError as exc:
        err = _parse_supabase_http_error(exc, endpoint=endpoint, action="analysis lookup")
        logger.error(
            f"Supabase get_analysis_by_id failed [{err.category}] HTTP {err.status_code} "
            f"(code={err.pg_code}): {err.pg_message or _sanitize_error_text(exc.response.text)}"
        )
        raise err from exc
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as exc:
        logger.error(f"Network error fetching analysis {analysis_id}: {type(exc).__name__}: {exc}")
        raise DatabaseError(
            "Could not connect to database",
            category="network",
            status_code=503,
            endpoint=endpoint,
        ) from exc
    except Exception as exc:
        logger.error(f"Failed to fetch analysis {analysis_id}: {exc}", exc_info=True)
        raise DatabaseError(
            "Unexpected database error",
            category="database",
            status_code=500,
            endpoint=endpoint,
        ) from exc


async def delete_analysis(
    analysis_id: str,
    user_id: str,
    access_token: Optional[str] = None,
) -> bool:
    endpoint = "DELETE /rest/v1/analyses"
    if not config.SUPABASE_URL or not config.SUPABASE_KEY:
        raise DatabaseError(
            "Supabase database is not configured",
            category="configuration",
            status_code=503,
            endpoint=endpoint,
        )
    headers = _get_headers(access_token)
    if not headers:
        raise DatabaseError(
            "Missing user access token for analysis delete",
            category="authentication",
            status_code=401,
            endpoint=endpoint,
        )

    url = _analyses_url()

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.delete(
                url,
                headers=headers,
                params={
                    "id": f"eq.{analysis_id}",
                    "user_id": f"eq.{user_id}",
                },
            )
            response.raise_for_status()
            deleted_rows = response.json() if response.content else []
            if not deleted_rows:
                return False
            logger.info(f"Deleted analysis {analysis_id} for user {user_id}")
            return True
    except httpx.HTTPStatusError as exc:
        err = _parse_supabase_http_error(exc, endpoint=endpoint, action="delete")
        logger.error(
            f"Supabase delete_analysis failed [{err.category}] HTTP {err.status_code} "
            f"(code={err.pg_code}): {err.pg_message or _sanitize_error_text(exc.response.text)}"
        )
        raise err from exc
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as exc:
        logger.error(f"Network error deleting analysis {analysis_id}: {type(exc).__name__}: {exc}")
        raise DatabaseError(
            "Could not connect to database to delete analysis",
            category="network",
            status_code=503,
            endpoint=endpoint,
        ) from exc
    except Exception as exc:
        logger.error(f"Failed to delete analysis {analysis_id}: {exc}", exc_info=True)
        raise DatabaseError(
            "Unexpected database error while deleting analysis",
            category="database",
            status_code=500,
            endpoint=endpoint,
        ) from exc
