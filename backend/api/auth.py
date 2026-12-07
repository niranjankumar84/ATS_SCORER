from dataclasses import dataclass
import logging
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import backend.core.config as config

logger = logging.getLogger('ats_resume_scorer')

_bearer_scheme = HTTPBearer(auto_error=False)

_ASYMMETRIC_ALGS = ['ES256', 'RS256']

_jwks_client: jwt.PyJWKClient | None = None
_jwks_client_url: str | None = None


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    access_token: str


def reset_jwks_cache() -> None:
    """Reset the cached JWKS client (useful for tests or configuration changes)."""
    global _jwks_client, _jwks_client_url
    _jwks_client = None
    _jwks_client_url = None


def _get_jwks_client() -> jwt.PyJWKClient | None:
    global _jwks_client, _jwks_client_url
    supabase_url = config.SUPABASE_URL
    if not supabase_url:
        return None
    jwks_url = f"{supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"
    if _jwks_client is not None and _jwks_client_url == jwks_url:
        return _jwks_client
    _jwks_client = jwt.PyJWKClient(
        jwks_url,
        cache_keys=True,
        cache_jwk_set=True,
        lifespan=3600,
        timeout=10,
    )
    _jwks_client_url = jwks_url
    return _jwks_client


def _expected_issuer() -> str | None:
    if not config.SUPABASE_URL:
        return None
    return f"{config.SUPABASE_URL.rstrip('/')}/auth/v1"


def _verify_token(token: str) -> dict:
    header = jwt.get_unverified_header(token)
    alg = header.get('alg')
    issuer = _expected_issuer()

    decode_kwargs: dict = {
        'audience': 'authenticated',
        'options': {'require': ['exp', 'sub']},
    }
    if issuer:
        decode_kwargs['issuer'] = issuer

    if alg in _ASYMMETRIC_ALGS:
        jwks_client = _get_jwks_client()
        if jwks_client is None:
            raise jwt.InvalidTokenError(
                'SUPABASE_URL not configured — cannot fetch JWKS to verify token'
            )
        signing_key = jwks_client.get_signing_key_from_jwt(token).key
        return jwt.decode(
            token,
            signing_key,
            algorithms=_ASYMMETRIC_ALGS,
            **decode_kwargs,
        )

    if alg == 'HS256':
        jwt_secret = config.SUPABASE_JWT_SECRET
        if not jwt_secret:
            raise jwt.InvalidTokenError(
                'HS256 token received but SUPABASE_JWT_SECRET is not configured'
            )
        return jwt.decode(
            token,
            jwt_secret,
            algorithms=['HS256'],
            **decode_kwargs,
        )

    raise jwt.InvalidTokenError(f'Unsupported JWT algorithm: {alg}')


def get_current_auth(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthContext:
    if creds is None or not creds.credentials or not creds.credentials.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Missing Authorization: Bearer <token> header',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    token = creds.credentials.strip()

    if not config.SUPABASE_URL and not config.SUPABASE_JWT_SECRET:
        logger.error('Neither SUPABASE_URL (for JWKS) nor SUPABASE_JWT_SECRET configured — cannot verify tokens')
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='Auth not configured on the server',
        )

    try:
        payload = _verify_token(token)
    except jwt.PyJWKClientConnectionError as exc:
        logger.error(f'JWKS network/DNS failure while verifying token: {exc}')
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail='Authentication service temporarily unavailable',
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Token expired — sign in again',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    except (jwt.InvalidTokenError, jwt.PyJWKClientError, jwt.PyJWKError) as exc:
        logger.warning(f'Rejected invalid JWT: {type(exc).__name__}')
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Invalid authentication token',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    except Exception as exc:
        logger.error(f'Unexpected JWT verification error: {type(exc).__name__}: {exc}')
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Token verification failed',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    user_id = payload.get('sub')
    if not isinstance(user_id, str) or not user_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Token missing valid subject claim',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    return AuthContext(user_id=user_id.strip(), access_token=token)


def get_current_user(
    auth: AuthContext = Depends(get_current_auth),
) -> str:
    return auth.user_id
