from fastapi.testclient import TestClient
import pytest

from backend.api import auth
import backend.core.config as config
from backend.database import supabase_db
from backend.main import app
from backend.services import groq_parser
from tests.conftest import build_doc_bytes, build_docx_bytes, build_minimal_pdf_bytes, make_jwt


@pytest.fixture
def api_client(monkeypatch, ec_keypair, loaded_nlp, loaded_embedder):
    priv, pub = ec_keypair
    fake_url = 'https://unit-test.supabase.co'
    monkeypatch.setattr(config, 'SUPABASE_URL', fake_url)
    monkeypatch.setattr(config, 'GROQ_API_KEY', 'gsk_unit_test_dummy_key')

    class _FakeJWKS:
        def get_signing_key_from_jwt(self, token):
            import jwt
            from types import SimpleNamespace
            hdr = jwt.get_unverified_header(token)
            if hdr.get('kid') != 'test-kid-1':
                raise jwt.PyJWKClientError('unknown kid')
            return SimpleNamespace(key=pub)

    monkeypatch.setattr(auth, '_get_jwks_client', lambda: _FakeJWKS())

    # Pre-populate app.state to avoid reloading heavy models on every TestClient context
    app.state.nlp = loaded_nlp
    app.state.embedder = loaded_embedder

    return TestClient(app, raise_server_exceptions=False), priv, fake_url


def test_root_and_health_endpoints(api_client):
    client, _, _ = api_client
    r_root = client.get('/')
    assert r_root.status_code == 200
    assert r_root.json()['version'] == config.APP_VERSION

    r_health = client.get('/api/v1/health')
    assert r_health.status_code == 200
    body = r_health.json()
    assert body['status'] == 'healthy'
    assert body['nlp_loaded'] is True
    assert body['embedder_loaded'] is True


def test_protected_routes_require_valid_auth(api_client):
    client, priv, fake_url = api_client
    assert client.get('/api/v1/history').status_code == 401
    assert client.delete('/api/v1/history/abc').status_code == 401

    expired = make_jwt(priv, 'ES256', iss=f'{fake_url}/auth/v1', exp_delta_seconds=-60)
    r_exp = client.get('/api/v1/history', headers={'Authorization': f'Bearer {expired}'})
    assert r_exp.status_code == 401


def test_analyze_resume_full_pipeline_pdf_docx_doc_and_pdf_export(api_client, monkeypatch):
    client, priv, fake_url = api_client
    token = make_jwt(priv, 'ES256', sub='user-1', iss=f'{fake_url}/auth/v1')
    headers = {'Authorization': f'Bearer {token}'}

    monkeypatch.setattr(groq_parser, 'parse_resume', lambda raw: {
        'name': 'Jane Doe',
        'email': 'jane@example.com',
        'phone': '555-0100',
        'linkedin': 'linkedin.com/in/janedoe',
        'github': None,
        'professional_summary': '',
        'skills': ['Python', 'FastAPI', 'Docker', 'Kubernetes'],
        'experience': [
            {
                'job_title': 'Backend Engineer',
                'company': 'Acme',
                'start_date': '2022',
                'end_date': 'Present',
                'duration_months': 24,
                'description': '• Built Python FastAPI APIs serving 10k users\n• Improved latency by 40%',
            }
        ],
        'education': [{'degree': 'B.S. CS', 'institution': 'State Univ', 'year': '2022'}],
        'certifications': [],
        'projects': [{'title': 'Cloud API', 'description': 'Deployed Python service with Docker', 'technologies': ['Python', 'Docker']}],
        'action_verbs': ['Built', 'Improved', 'Deployed'],
        'keywords': ['Python', 'FastAPI', 'Docker', 'REST APIs', 'Microservices'],
    })
    monkeypatch.setattr(groq_parser, 'parse_job_description', lambda raw: {
        'job_title': 'Senior Backend Engineer',
        'required_skills': ['Python', 'FastAPI', 'Docker'],
        'preferred_skills': ['Kubernetes'],
        'experience_required': '2+ years',
        'education_required': 'BS CS',
        'key_responsibilities': ['Build APIs'],
        'keywords': ['Python', 'FastAPI', 'Docker', 'Kubernetes'],
    })

    saved_calls = []

    async def _fake_save(user_id, filename, analysis_result, access_token=None):
        saved_calls.append((user_id, filename, access_token, analysis_result['keyword_match']))
        return 'saved-row-123'

    monkeypatch.setattr('backend.api.routes.save_analysis', _fake_save)

    pdf_bytes = build_minimal_pdf_bytes(
        "Jane Doe\njane@example.com\nBackend Engineer at Acme\nBuilt Python FastAPI APIs with Docker serving 10k users."
    )
    r = client.post(
        '/api/v1/analyze-resume',
        headers=headers,
        files={'resume': ('../../etc/passwd.pdf', pdf_bytes, 'application/pdf')},
        data={'job_description': 'Looking for Senior Backend Engineer with Python, FastAPI, Docker, Kubernetes.'},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert 0.0 <= data['ATS_score'] <= 100.0
    assert data['analysis_id'] == 'saved-row-123'
    assert data['job_title'] == 'Senior Backend Engineer'
    assert len(data['strengths']) > 0
    assert len(data['suggestions']) > 0
    assert len(data['recommendations']) > 0
    assert data['jd_comparison']['match_percentage'] > 0
    assert 'Kubernetes' in data['skill_validation_details']['unvalidated']
    assert len(saved_calls) == 1
    assert saved_calls[0][0] == 'user-1'
    assert saved_calls[0][2] == token

    # Also test DOCX upload
    docx_bytes = build_docx_bytes([
        "Jane Doe | jane@example.com",
        "Backend Engineer at Acme — Built Python FastAPI APIs with Docker.",
    ])
    r_docx = client.post(
        '/api/v1/analyze-resume',
        headers=headers,
        files={'resume': ('resume.docx', docx_bytes, 'application/vnd.openxmlformats-officedocument.wordprocessingml.document')},
        data={'job_description': ''},
    )
    assert r_docx.status_code == 200
    assert r_docx.json()['jd_comparison'] is None

    # Also test DOC upload if converter exists
    doc_bytes = build_doc_bytes([
        "Jane Doe | jane@example.com",
        "Backend Engineer at Acme — Built Python FastAPI APIs with Docker.",
    ])
    if doc_bytes is not None:
        r_doc = client.post(
            '/api/v1/analyze-resume',
            headers=headers,
            files={'resume': ('resume.doc', doc_bytes, 'application/msword')},
            data={'job_description': ''},
        )
        assert r_doc.status_code == 200

    # Test PDF export endpoint
    r_pdf = client.post('/api/v1/generate-pdf', headers=headers, json=data)
    assert r_pdf.status_code == 200
    assert r_pdf.headers['content-type'] == 'application/pdf'
    assert r_pdf.content.startswith(b'%PDF-')


def test_analyze_resume_rejects_oversized_and_corrupted_files(api_client):
    client, priv, fake_url = api_client
    token = make_jwt(priv, 'ES256', sub='user-1', iss=f'{fake_url}/auth/v1')
    headers = {'Authorization': f'Bearer {token}'}

    huge = b'%PDF-1.4\n' + (b'X' * (config.MAX_FILE_SIZE_BYTES + 4096))
    r_huge = client.post(
        '/api/v1/analyze-resume',
        headers=headers,
        files={'resume': ('huge.pdf', huge, 'application/pdf')},
    )
    assert r_huge.status_code == 413

    r_corrupt = client.post(
        '/api/v1/analyze-resume',
        headers=headers,
        files={'resume': ('broken.pdf', b'%PDF-1.4\nnot valid', 'application/pdf')},
    )
    assert r_corrupt.status_code == 422


def test_history_and_delete_endpoints_and_cors(api_client, monkeypatch):
    client, priv, fake_url = api_client
    token = make_jwt(priv, 'ES256', sub='user-1', iss=f'{fake_url}/auth/v1')
    headers = {'Authorization': f'Bearer {token}'}

    async def _fake_hist(user_id, access_token=None):
        return [{'id': 'h1', 'filename': 'cv.pdf', 'ats_score': 85, 'analysis_result': {
            'ATS_score': 85, 'ats_score': 85,
            'component_scores': {'formatting': 16, 'keywords': 20, 'content': 20, 'skill_validation': 14, 'ats_compatibility': 15},
            'issues_summary': [], 'detailed_feedback': [],
        }}]

    monkeypatch.setattr('backend.api.routes.get_user_history', _fake_hist)
    r_hist = client.get('/api/v1/history', headers=headers)
    assert r_hist.status_code == 200
    assert len(r_hist.json()) == 1

    async def _fake_del(analysis_id, user_id, access_token=None):
        return analysis_id == 'h1' and user_id == 'user-1'

    monkeypatch.setattr('backend.api.routes.delete_analysis', _fake_del)
    assert client.delete('/api/v1/history/h1', headers=headers).status_code == 200
    assert client.delete('/api/v1/history/other-users-id', headers=headers).status_code == 404

    async def _fake_get_by_id(analysis_id, user_id, access_token=None):
        if analysis_id == 'h1' and user_id == 'user-1':
            return (await _fake_hist(user_id))[0]
        return None

    monkeypatch.setattr('backend.api.routes.get_analysis_by_id', _fake_get_by_id)
    r_hpdf = client.get('/api/v1/history/h1/pdf', headers=headers)
    assert r_hpdf.status_code == 200
    assert r_hpdf.content.startswith(b'%PDF-')
    assert client.get('/api/v1/history/missing/pdf', headers=headers).status_code == 404

    # DB failure surfaces cleanly as 503
    async def _fail_hist(*a, **k):
        raise supabase_db.DatabaseError('DB unreachable')

    monkeypatch.setattr('backend.api.routes.get_user_history', _fail_hist)
    assert client.get('/api/v1/history', headers=headers).status_code == 503

    # CORS preflight
    r_cors_ok = client.options(
        '/api/v1/health',
        headers={'Origin': 'http://localhost:8501', 'Access-Control-Request-Method': 'GET'},
    )
    assert r_cors_ok.headers.get('access-control-allow-origin') == 'http://localhost:8501'

    r_cors_bad = client.options(
        '/api/v1/health',
        headers={'Origin': 'https://evil-site.example', 'Access-Control-Request-Method': 'GET'},
    )
    assert 'access-control-allow-origin' not in r_cors_bad.headers


def test_analyze_resume_reports_structured_persistence_error_on_rls_403(api_client, monkeypatch):
    client, priv, fake_url = api_client
    token = make_jwt(priv, 'ES256', sub='user-1', iss=f'{fake_url}/auth/v1')
    headers = {'Authorization': f'Bearer {token}'}

    monkeypatch.setattr(groq_parser, 'parse_resume', lambda raw: {
        'name': 'Jane Doe',
        'email': 'jane@example.com',
        'phone': '555-0100',
        'linkedin': None,
        'github': None,
        'professional_summary': '',
        'skills': ['Python'],
        'experience': [],
        'education': [],
        'certifications': [],
        'projects': [],
        'action_verbs': ['Built'],
        'keywords': ['Python'],
    })

    async def _fail_save(*a, **k):
        raise supabase_db.DatabaseError(
            'Supabase authorization/RLS policy rejected save (HTTP 403): code=42501',
            category='authorization',
            status_code=403,
            endpoint='POST /rest/v1/analyses',
            pg_code='42501',
            pg_message='new row violates row-level security policy for table "analyses"',
        )

    monkeypatch.setattr('backend.api.routes.save_analysis', _fail_save)

    pdf_bytes = build_minimal_pdf_bytes("Jane Doe\njane@example.com\nPython developer.")
    r = client.post(
        '/api/v1/analyze-resume',
        headers=headers,
        files={'resume': ('cv.pdf', pdf_bytes, 'application/pdf')},
        data={'job_description': ''},
    )
    assert r.status_code == 200
    body = r.json()
    assert body['analysis_id'] is None
    assert body['persistence_status'] == 'failed'
    assert body['persistence_error']['category'] == 'authorization'
    assert body['persistence_error']['http_status'] == 403
    assert body['persistence_error']['error_code'] == '42501'
    assert 'POST /api/v1/analyze-resume' in body['persistence_error']['endpoint']
