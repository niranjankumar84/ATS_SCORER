from types import SimpleNamespace
import requests

from frontend.components._helpers import get_severity_style, normalize_severity
from frontend.components.action_items import _collect_action_items
from frontend.components.detailed_feedback import _group_by_severity
from frontend.services import api_client
from frontend.views import scorer


def test_moderate_severity_normalized_and_not_dropped():
    assert normalize_severity('Moderate') == 'medium'
    icon, _, _ = get_severity_style('Moderate')
    assert icon == '🟡'

    grouped = _group_by_severity([
        {'issue_title': 'Missing Projects', 'severity_level': 'High'},
        {'issue_title': 'No Metrics', 'severity_level': 'Moderate'},
        {'issue_title': 'Missing Summary', 'severity_level': 'Low'},
    ])
    assert len(grouped['high']) == 1
    assert len(grouped['medium']) == 1
    assert grouped['medium'][0]['issue_title'] == 'No Metrics'
    assert len(grouped['low']) == 1


def test_action_items_sorting_with_moderate():
    items = _collect_action_items({
        'detailed_feedback': [
            {'issue_title': 'Low', 'severity_level': 'Low', 'action_items': ['do low']},
            {'issue_title': 'Mod', 'severity_level': 'Moderate', 'action_items': ['do mod']},
            {'issue_title': 'High', 'severity_level': 'High', 'action_items': ['do high']},
        ]
    })
    assert [row[1] for row in items] == ['High', 'Mod', 'Low']


def test_api_client_error_detail_and_summary():
    resp = requests.Response()
    resp.status_code = 422
    resp._content = b'{"detail": "Unsupported file type"}'
    err = requests.HTTPError(response=resp)
    msg = api_client.extract_error_detail(err)
    assert '422' in msg and 'Unsupported file type' in msg

    txt = scorer._summary_text({
        'ATS_score': 84,
        'strengths': ['Strong Python'],
        'critical_issues': ['Missing summary'],
        'suggestions': ['Add metrics'],
    })
    assert 'ATS Score: 84/100' in txt
    assert 'Strong Python' in txt

    fake_txt = SimpleNamespace(name='jd.txt', getvalue=lambda: b'Python FastAPI Engineer')
    assert scorer._read_jd(fake_txt, '') == 'Python FastAPI Engineer'


def test_api_client_structured_error_detail():
    resp = requests.Response()
    resp.status_code = 403
    resp._content = b'{"detail": {"category": "authorization", "error_code": "42501", "endpoint": "GET /api/v1/history", "message": "RLS blocked"}}'
    err = requests.HTTPError(response=resp)
    msg = api_client.extract_error_detail(err)
    assert '403' in msg
    assert 'RLS blocked' in msg
    assert '42501' in msg
