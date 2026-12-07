from collections import deque
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

import httpx
import jwt
import streamlit as st
from supabase import Client, ClientOptions, create_client

logger = logging.getLogger('ats_resume_scorer')

try:
    from dotenv import load_dotenv
    _ROOT_ENV = Path(__file__).resolve().parents[2] / '.env'
    if _ROOT_ENV.is_file():
        load_dotenv(_ROOT_ENV, override=False)
except ImportError:
    pass

_EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')
_PLACEHOLDER_MARKERS = ('your_', 'changeme', 'replace_me')


def _secret(key: str, section: str = 'supabase') -> str:
    """Read from env first, then fall back to st.secrets[section][key]."""
    val = (os.getenv(key) or '').strip()
    if val:
        return val
    try:
        return str(st.secrets[section][key]).strip()
    except (KeyError, FileNotFoundError, AttributeError, Exception):
        return ''


SUPABASE_URL = _secret('SUPABASE_URL').rstrip('/')
SUPABASE_ANON_KEY = _secret('SUPABASE_ANON_KEY') or _secret('SUPABASE_PUBLISHABLE_KEY')

OAUTH_REDIRECT_URL = (
    (os.getenv('AUTH_REDIRECT_URL') or '').strip()
    or _secret('redirect_uri', 'google_oauth')
    or 'http://localhost:8501'
)


def _missing_config() -> Optional[str]:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        return 'Supabase is not configured — set SUPABASE_URL and SUPABASE_ANON_KEY in .env or .streamlit/secrets.toml'
    low_url = SUPABASE_URL.lower()
    low_key = SUPABASE_ANON_KEY.lower()
    if any(m in low_url or m in low_key for m in _PLACEHOLDER_MARKERS):
        return 'Supabase credentials appear to contain placeholder values'
    return None


def _new_client() -> Optional[Client]:
    """Create a fresh isolated Supabase client (no shared session state across users)."""
    if _missing_config():
        return None
    opts = ClientOptions(
        persist_session=False,
        auto_refresh_token=False,
        flow_type='pkce',
    )
    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY, options=opts)


class _PkceVerifierStore:
    """Thread-safe bounded store preserving PKCE verifiers across OAuth new-tab redirects."""

    def __init__(self, ttl_seconds: int = 900, max_entries: int = 50):
        self._ttl = ttl_seconds
        self._entries: Deque[Tuple[float, str]] = deque(maxlen=max_entries)
        self._lock = threading.Lock()

    def push(self, verifier: str) -> None:
        if not verifier:
            return
        now = time.time()
        with self._lock:
            self._prune(now)
            self._entries.append((now, verifier))

    def pop_latest(self) -> str:
        now = time.time()
        with self._lock:
            self._prune(now)
            if not self._entries:
                return ''
            _, verifier = self._entries.pop()
            return verifier

    def _prune(self, now: float) -> None:
        while self._entries and (now - self._entries[0][0]) > self._ttl:
            self._entries.popleft()


@st.cache_resource
def _get_pkce_store() -> _PkceVerifierStore:
    return _PkceVerifierStore()


def _session_dict(session, user) -> Dict[str, Any]:
    return {
        'access_token':  session.access_token,
        'refresh_token': session.refresh_token,
        'user_id':       user.id,
        'email':         user.email,
    }


def _validate_email(email: str) -> Optional[str]:
    cleaned = (email or '').strip()
    if not cleaned:
        return 'Please enter your email address.'
    if not _EMAIL_RE.match(cleaned):
        return 'Please enter a valid email address.'
    return None


def _validate_password(password: str, is_signup: bool = False) -> Optional[str]:
    if not password:
        return 'Please enter your password.'
    if is_signup and len(password) < 6:
        return 'Password must be at least 6 characters.'
    return None


def is_token_expired(access_token: Optional[str], leeway_seconds: int = 60) -> bool:
    """Check token expiration locally using its exp claim (no signature verification)."""
    if not access_token:
        return True
    try:
        payload = jwt.decode(
            access_token,
            options={'verify_signature': False, 'verify_exp': False},
        )
        exp = payload.get('exp')
        if exp is None:
            return False
        return float(exp) <= (time.time() + leeway_seconds)
    except Exception:
        return True


def sign_in_with_password(email: str, password: str) -> Dict[str, Any]:
    err = _missing_config()
    if err:
        return {'error': err}
    email_err = _validate_email(email)
    if email_err:
        return {'error': email_err}
    pw_err = _validate_password(password, is_signup=False)
    if pw_err:
        return {'error': pw_err}

    try:
        client = _new_client()
        resp = client.auth.sign_in_with_password(
            {'email': email.strip(), 'password': password}
        )
        if not resp.session or not resp.user:
            return {'error': 'Wrong email or password'}
        return _session_dict(resp.session, resp.user)
    except Exception as exc:
        logger.warning(f'sign_in_with_password failed: {type(exc).__name__}')
        return {'error': _humanize(exc)}


def sign_up_with_password(email: str, password: str) -> Dict[str, Any]:
    err = _missing_config()
    if err:
        return {'error': err}
    email_err = _validate_email(email)
    if email_err:
        return {'error': email_err}
    pw_err = _validate_password(password, is_signup=True)
    if pw_err:
        return {'error': pw_err}

    cleaned_email = email.strip()
    try:
        client = _new_client()
        resp = client.auth.sign_up({'email': cleaned_email, 'password': password})
        if resp.session and resp.user:
            return _session_dict(resp.session, resp.user)
        if resp.user:
            # Supabase returns user with empty identities[] when email already exists and confirmation is enabled.
            identities = getattr(resp.user, 'identities', None)
            if identities is not None and len(identities) == 0:
                return {'error': 'An account with this email already exists — try signing in.'}
            return {'pending_confirmation': True, 'email': cleaned_email}
        return {'error': 'Sign-up failed'}
    except Exception as exc:
        logger.warning(f'sign_up failed: {type(exc).__name__}')
        return {'error': _humanize(exc)}


def google_oauth_url() -> Dict[str, Any]:
    err = _missing_config()
    if err:
        return {'error': err}
    try:
        client = _new_client()
        resp = client.auth.sign_in_with_oauth({
            'provider': 'google',
            'options': {'redirect_to': OAUTH_REDIRECT_URL},
        })
        storage_key = f'{client.auth._storage_key}-code-verifier'
        code_verifier = client.auth._storage.get_item(storage_key) or ''
        _get_pkce_store().push(code_verifier)
        return {'url': resp.url, 'code_verifier': code_verifier}
    except Exception as exc:
        logger.warning(f'oauth url generation failed: {type(exc).__name__}')
        return {'error': _humanize(exc)}


def exchange_code_for_session(
    auth_code: str,
    code_verifier: Optional[str] = None,
) -> Dict[str, Any]:
    """Called once after the OAuth provider redirects back with `?code=...`."""
    err = _missing_config()
    if err:
        return {'error': err}
    if not auth_code or not str(auth_code).strip():
        return {'error': 'Missing OAuth authorization code.'}

    verifier = (code_verifier or '').strip() or _get_pkce_store().pop_latest()
    if not verifier:
        return {
            'error': 'Google sign-in session expired — please click Continue with Google again.'
        }

    try:
        client = _new_client()
        resp = client.auth.exchange_code_for_session({
            'auth_code': str(auth_code).strip(),
            'code_verifier': verifier,
            'redirect_to': OAUTH_REDIRECT_URL,
        })
        if not resp.session or not resp.user:
            return {'error': 'OAuth exchange returned no session'}
        return _session_dict(resp.session, resp.user)
    except Exception as exc:
        logger.warning(f'exchange_code_for_session failed: {type(exc).__name__}')
        return {'error': _humanize(exc)}


def refresh_session(refresh_token: str) -> Dict[str, Any]:
    """Exchange a Supabase refresh token for a fresh access/refresh token pair."""
    err = _missing_config()
    if err:
        return {'error': err}
    if not refresh_token:
        return {'error': 'No refresh token available'}
    try:
        client = _new_client()
        resp = client.auth.refresh_session(refresh_token)
        if not resp.session or not resp.user:
            return {'error': 'Session refresh returned no session'}
        return _session_dict(resp.session, resp.user)
    except Exception as exc:
        logger.warning(f'refresh_session failed: {type(exc).__name__}')
        return {'error': _humanize(exc)}


def sign_out(access_token: Optional[str] = None) -> None:
    if _missing_config() or not access_token:
        return
    try:
        httpx.post(
            f'{SUPABASE_URL}/auth/v1/logout',
            headers={
                'apikey': SUPABASE_ANON_KEY,
                'Authorization': f'Bearer {access_token}',
            },
            timeout=5.0,
        )
    except Exception as exc:
        logger.warning(f'sign_out failed: {type(exc).__name__}')


def _humanize(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if 'email not confirmed' in low:
        return 'Email not confirmed — please click the confirmation link sent to your inbox first.'
    if 'invalid_grant' in low or 'invalid login' in low or 'invalid credentials' in low:
        return 'Wrong email or password'
    if 'user already registered' in low or 'already been registered' in low:
        return 'An account with this email already exists — try signing in'
    if 'password should be at least' in low:
        return 'Password too short (minimum 6 characters)'
    if 'rate limit' in low or 'too many requests' in low:
        return 'Too many attempts — please wait a minute and try again.'
    if 'invalid email' in low or 'unable to validate email' in low:
        return 'Please enter a valid email address.'
    return msg
