from types import SimpleNamespace
import pytest

from frontend.services import supabase_client
from tests.conftest import make_jwt


def test_email_and_password_validation():
    assert 'error' in supabase_client.sign_up_with_password('', '123456')
    assert 'error' in supabase_client.sign_up_with_password('bad-email', '123456')
    assert 'error' in supabase_client.sign_up_with_password('user@example.com', '123')
    assert 'error' in supabase_client.sign_in_with_password('bad', '123456')
    assert 'error' in supabase_client.sign_in_with_password('user@example.com', '')


def test_is_token_expired(ec_keypair):
    priv, _ = ec_keypair
    fresh = make_jwt(priv, 'ES256', exp_delta_seconds=3600)
    almost_expired = make_jwt(priv, 'ES256', exp_delta_seconds=30)
    expired = make_jwt(priv, 'ES256', exp_delta_seconds=-10)

    assert supabase_client.is_token_expired(fresh) is False
    assert supabase_client.is_token_expired(almost_expired, leeway_seconds=60) is True
    assert supabase_client.is_token_expired(expired) is True
    assert supabase_client.is_token_expired(None) is True


def test_signup_existing_user_detection(monkeypatch):
    class _FakeAuth:
        def sign_up(self, creds):
            return SimpleNamespace(
                session=None,
                user=SimpleNamespace(id='u1', email=creds['email'], identities=[]),
            )

    monkeypatch.setattr(supabase_client, '_new_client', lambda: SimpleNamespace(auth=_FakeAuth()))
    res = supabase_client.sign_up_with_password('existing@example.com', 'password123')
    assert 'error' in res
    assert 'already exists' in res['error'].lower()


def test_signup_pending_confirmation(monkeypatch):
    class _FakeAuth:
        def sign_up(self, creds):
            return SimpleNamespace(
                session=None,
                user=SimpleNamespace(id='u1', email=creds['email'], identities=[{'id': '1'}]),
            )

    monkeypatch.setattr(supabase_client, '_new_client', lambda: SimpleNamespace(auth=_FakeAuth()))
    res = supabase_client.sign_up_with_password('newuser@example.com', 'password123')
    assert res == {'pending_confirmation': True, 'email': 'newuser@example.com'}


def test_pkce_oauth_url_and_exchange(monkeypatch):
    captured = {}

    class _FakeStorage:
        def get_item(self, k):
            return 'verifier-abc-123'

    class _FakeAuth:
        _storage_key = 'sb-test'
        _storage = _FakeStorage()

        def sign_in_with_oauth(self, opts):
            return SimpleNamespace(url='https://test.supabase.co/auth/v1/authorize?provider=google')

        def exchange_code_for_session(self, params):
            captured.update(params)
            return SimpleNamespace(
                session=SimpleNamespace(access_token='acc-1', refresh_token='ref-1'),
                user=SimpleNamespace(id='uid-1', email='u@example.com'),
            )

    monkeypatch.setattr(supabase_client, '_new_client', lambda: SimpleNamespace(auth=_FakeAuth()))

    oauth = supabase_client.google_oauth_url()
    assert oauth['code_verifier'] == 'verifier-abc-123'

    sess = supabase_client.exchange_code_for_session('auth-code-999')
    assert sess['access_token'] == 'acc-1'
    assert sess['user_id'] == 'uid-1'
    assert captured['auth_code'] == 'auth-code-999'
    assert captured['code_verifier'] == 'verifier-abc-123'


def test_refresh_session_and_humanize(monkeypatch):
    class _FakeAuth:
        def refresh_session(self, token):
            assert token == 'ref-old'
            return SimpleNamespace(
                session=SimpleNamespace(access_token='acc-new', refresh_token='ref-new'),
                user=SimpleNamespace(id='uid-1', email='u@example.com'),
            )

    monkeypatch.setattr(supabase_client, '_new_client', lambda: SimpleNamespace(auth=_FakeAuth()))
    res = supabase_client.refresh_session('ref-old')
    assert res['access_token'] == 'acc-new'
    assert res['refresh_token'] == 'ref-new'
    assert 'Email not confirmed' in supabase_client._humanize(Exception('Email not confirmed'))
