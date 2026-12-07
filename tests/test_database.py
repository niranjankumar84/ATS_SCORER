import httpx
import pytest

from backend.database import supabase_db


class _MockResponse:
    def __init__(self, status_code: int, json_data=None, text: str = ''):
        self.status_code = status_code
        self._json = json_data
        self.text = text
        self.content = b'1' if json_data is not None else b''

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request('GET', 'https://mock.supabase.co/rest/v1/analyses')
            resp = httpx.Response(self.status_code, text=self.text, request=req)
            raise httpx.HTTPStatusError('http error', request=req, response=resp)


@pytest.mark.asyncio
async def test_save_analysis_forwards_user_jwt_and_persists(monkeypatch):
    recorded = {}

    class _MockClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            recorded['url'] = url
            recorded['headers'] = headers
            recorded['json'] = json
            return _MockResponse(201, [{'id': 'row-uuid-1'}])

    monkeypatch.setattr(httpx, 'AsyncClient', _MockClient)
    inserted = await supabase_db.save_analysis(
        user_id='user-a',
        filename='resume.pdf',
        analysis_result={
            'ats_score': 82.5,
            'jd_comparison': {'match_percentage': 74.0},
            'missing_keywords': ['Docker'],
            'job_title': 'Backend Engineer',
        },
        access_token='user-a-jwt',
    )

    assert inserted == 'row-uuid-1'
    assert recorded['headers']['Authorization'] == 'Bearer user-a-jwt'
    assert recorded['json']['user_id'] == 'user-a'
    assert recorded['json']['ats_score'] == 82.5
    assert recorded['json']['keyword_match'] == 74.0


@pytest.mark.asyncio
async def test_get_user_history_empty_and_populated(monkeypatch):
    class _EmptyClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None, params=None):
            assert params['user_id'] == 'eq.user-a'
            assert headers['Authorization'] == 'Bearer jwt-a'
            return _MockResponse(200, [])

    monkeypatch.setattr(httpx, 'AsyncClient', _EmptyClient)
    assert await supabase_db.get_user_history('user-a', access_token='jwt-a') == []

    class _PopulatedClient(_EmptyClient):
        async def get(self, url, headers=None, params=None):
            return _MockResponse(200, [{
                'id': 'a1',
                'filename': 'cv.pdf',
                'ats_score': 88,
                'keyword_match': 72,
                'missing_keywords': ['K8s'],
                'created_at': '2026-12-07T10:00:00Z',
                'analysis_result': {'job_title': 'ML Engineer'},
            }])

    monkeypatch.setattr(httpx, 'AsyncClient', _PopulatedClient)
    rows = await supabase_db.get_user_history('user-a', access_token='jwt-a')
    assert len(rows) == 1
    assert rows[0]['job_title'] == 'ML Engineer'
    assert rows[0]['id'] == 'a1'


@pytest.mark.asyncio
async def test_delete_analysis_checks_deleted_rows(monkeypatch):
    class _DeleteNoneClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def delete(self, url, headers=None, params=None):
            return _MockResponse(200, [])

    monkeypatch.setattr(httpx, 'AsyncClient', _DeleteNoneClient)
    assert await supabase_db.delete_analysis('missing-id', 'user-a', access_token='jwt-a') is False

    class _DeleteOneClient(_DeleteNoneClient):
        async def delete(self, url, headers=None, params=None):
            return _MockResponse(200, [{'id': 'a1'}])

    monkeypatch.setattr(httpx, 'AsyncClient', _DeleteOneClient)
    assert await supabase_db.delete_analysis('a1', 'user-a', access_token='jwt-a') is True


@pytest.mark.asyncio
async def test_database_connection_failure_raises_database_error(monkeypatch):
    class _FailingClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            raise httpx.ConnectError('network down')

    monkeypatch.setattr(httpx, 'AsyncClient', _FailingClient)
    with pytest.raises(supabase_db.DatabaseError) as exc_info:
        await supabase_db.get_user_history('user-a', access_token='jwt-a')
    assert exc_info.value.category == 'network'
    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_save_analysis_sanitizes_nan_and_classifies_rls_403(monkeypatch):
    recorded = {}

    class _SanitizeClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            recorded['json'] = json
            return _MockResponse(201, [{'id': 'row-uuid-2'}])

    monkeypatch.setattr(httpx, 'AsyncClient', _SanitizeClient)
    inserted = await supabase_db.save_analysis(
        user_id='user-a',
        filename='cv.pdf',
        analysis_result={
            'ats_score': float('nan'),
            'keyword_match': 120.0,
            'missing_keywords': ['Docker', None, '  '],
            'nested': {'bad': float('inf')},
        },
        access_token='jwt-a',
    )
    assert inserted == 'row-uuid-2'
    assert recorded['json']['ats_score'] == 0.0
    assert recorded['json']['keyword_match'] == 100.0
    assert recorded['json']['missing_keywords'] == ['Docker']
    assert recorded['json']['analysis_result']['nested']['bad'] == 0.0

    class _RlsClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            return _MockResponse(
                403,
                text='{"code":"42501","details":null,"hint":null,"message":"new row violates row-level security policy for table \\"analyses\\""}',
            )

    monkeypatch.setattr(httpx, 'AsyncClient', _RlsClient)
    with pytest.raises(supabase_db.DatabaseError) as exc_info:
        await supabase_db.save_analysis(
            user_id='user-a',
            filename='cv.pdf',
            analysis_result={'ats_score': 80},
            access_token='jwt-a',
        )
    assert exc_info.value.category == 'authorization'
    assert exc_info.value.status_code == 403
    assert exc_info.value.pg_code == '42501'
    assert exc_info.value.endpoint == 'POST /rest/v1/analyses'
