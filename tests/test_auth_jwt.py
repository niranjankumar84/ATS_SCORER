from types import SimpleNamespace
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
import jwt
import pytest

from backend.api import auth
import backend.core.config as config
from tests.conftest import make_jwt


class _FakeJWKClient:
    def __init__(self, key_map):
        self.key_map = key_map

    def get_signing_key_from_jwt(self, token):
        hdr = jwt.get_unverified_header(token)
        kid = hdr.get('kid')
        if kid not in self.key_map:
            raise jwt.PyJWKClientError(f'Unable to find key for kid={kid}')
        return SimpleNamespace(key=self.key_map[kid])


def test_missing_or_empty_bearer_rejected():
    with pytest.raises(HTTPException) as exc:
        auth.get_current_auth(None)
    assert exc.value.status_code == 401

    with pytest.raises(HTTPException) as exc2:
        auth.get_current_auth(HTTPAuthorizationCredentials(scheme='Bearer', credentials='   '))
    assert exc2.value.status_code == 401


def test_valid_es256_token_verified(monkeypatch, ec_keypair):
    priv, pub = ec_keypair
    fake_url = 'https://unit-test.supabase.co'
    monkeypatch.setattr(config, 'SUPABASE_URL', fake_url)
    monkeypatch.setattr(auth, '_get_jwks_client', lambda: _FakeJWKClient({'test-kid-1': pub}))

    token = make_jwt(priv, 'ES256', sub='user-123', iss=f'{fake_url}/auth/v1')
    ctx = auth.get_current_auth(HTTPAuthorizationCredentials(scheme='Bearer', credentials=token))
    assert ctx.user_id == 'user-123'
    assert ctx.access_token == token
    assert auth.get_current_user(ctx) == 'user-123'


def test_valid_rs256_token_verified(monkeypatch, rsa_keypair):
    priv, pub = rsa_keypair
    fake_url = 'https://unit-test.supabase.co'
    monkeypatch.setattr(config, 'SUPABASE_URL', fake_url)
    monkeypatch.setattr(auth, '_get_jwks_client', lambda: _FakeJWKClient({'test-kid-1': pub}))

    token = make_jwt(priv, 'RS256', sub='user-rsa', iss=f'{fake_url}/auth/v1')
    ctx = auth.get_current_auth(HTTPAuthorizationCredentials(scheme='Bearer', credentials=token))
    assert ctx.user_id == 'user-rsa'


def test_hs256_verified_when_configured_and_rejected_otherwise(monkeypatch):
    fake_url = 'https://unit-test.supabase.co'
    secret = 'unit-test-super-secret-key-at-least-32-bytes'
    monkeypatch.setattr(config, 'SUPABASE_URL', fake_url)
    monkeypatch.setattr(config, 'SUPABASE_JWT_SECRET', secret)

    token = make_jwt(secret, 'HS256', sub='user-hs', iss=f'{fake_url}/auth/v1')
    ctx = auth.get_current_auth(HTTPAuthorizationCredentials(scheme='Bearer', credentials=token))
    assert ctx.user_id == 'user-hs'

    monkeypatch.setattr(config, 'SUPABASE_JWT_SECRET', None)
    with pytest.raises(HTTPException) as exc:
        auth.get_current_auth(HTTPAuthorizationCredentials(scheme='Bearer', credentials=token))
    assert exc.value.status_code == 401


@pytest.mark.parametrize('case', [
    'expired', 'wrong_aud', 'wrong_iss', 'wrong_key', 'missing_sub', 'empty_sub', 'missing_exp', 'unknown_kid', 'alg_none', 'garbage'
])
def test_invalid_tokens_rejected(monkeypatch, ec_keypair, case):
    priv, pub = ec_keypair
    fake_url = 'https://unit-test.supabase.co'
    monkeypatch.setattr(config, 'SUPABASE_URL', fake_url)
    monkeypatch.setattr(auth, '_get_jwks_client', lambda: _FakeJWKClient({'test-kid-1': pub}))

    iss = f'{fake_url}/auth/v1'
    if case == 'expired':
        token = make_jwt(priv, 'ES256', iss=iss, exp_delta_seconds=-60)
    elif case == 'wrong_aud':
        token = make_jwt(priv, 'ES256', iss=iss, aud='anon')
    elif case == 'wrong_iss':
        token = make_jwt(priv, 'ES256', iss='https://evil.supabase.co/auth/v1')
    elif case == 'wrong_key':
        other_priv = ec.generate_private_key(ec.SECP256R1())
        token = make_jwt(other_priv, 'ES256', iss=iss)
    elif case == 'missing_sub':
        token = make_jwt(priv, 'ES256', iss=iss, omit_sub=True)
    elif case == 'empty_sub':
        token = make_jwt(priv, 'ES256', iss=iss, sub='   ')
    elif case == 'missing_exp':
        token = make_jwt(priv, 'ES256', iss=iss, omit_exp=True)
    elif case == 'unknown_kid':
        token = make_jwt(priv, 'ES256', iss=iss, kid='unknown-kid')
    elif case == 'alg_none':
        token = jwt.encode({'sub': 'u1', 'aud': 'authenticated', 'exp': 9999999999, 'iss': iss}, '', algorithm='none')
    else:
        token = 'not.a.valid.jwt'

    with pytest.raises(HTTPException) as exc:
        auth.get_current_auth(HTTPAuthorizationCredentials(scheme='Bearer', credentials=token))
    assert exc.value.status_code == 401


def test_jwks_network_error_returns_503_without_leaking_url(monkeypatch, ec_keypair):
    priv, _ = ec_keypair
    fake_url = 'https://secret-internal.supabase.co'
    monkeypatch.setattr(config, 'SUPABASE_URL', fake_url)

    class _DownJWKClient:
        def get_signing_key_from_jwt(self, token):
            raise jwt.PyJWKClientConnectionError('Failed to resolve secret-internal.supabase.co')

    monkeypatch.setattr(auth, '_get_jwks_client', lambda: _DownJWKClient())
    token = make_jwt(priv, 'ES256', iss=f'{fake_url}/auth/v1')

    with pytest.raises(HTTPException) as exc:
        auth.get_current_auth(HTTPAuthorizationCredentials(scheme='Bearer', credentials=token))
    assert exc.value.status_code == 503
    assert 'secret-internal' not in exc.value.detail
