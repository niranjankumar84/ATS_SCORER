import json
from types import SimpleNamespace
import pytest

from backend.services import groq_parser


def test_parse_resume_succeeds_first_attempt_without_retry(monkeypatch):
    calls = []
    valid_payload = json.dumps({
        "name": "Jane Doe",
        "email": "jane@example.com",
        "phone": "555-0100",
        "linkedin": None,
        "github": None,
        "professional_summary": "Backend engineer",
        "skills": ["Python", "FastAPI", None, 123],
        "experience": [{"job_title": "SWE", "company": "Acme", "duration_months": "12", "description": "Built APIs"}],
        "education": [{"degree": "B.S.", "institution": "MIT", "year": "2020"}],
        "certifications": [],
        "projects": [{"title": "ATS", "description": "Scored resumes", "technologies": ["Python"]}],
        "action_verbs": ["Built"],
        "keywords": ["Python", "FastAPI"],
    })

    def _fake_call(client, sys_p, user_p):
        calls.append(user_p)
        return valid_payload

    monkeypatch.setattr(groq_parser, '_get_client', lambda: SimpleNamespace())
    monkeypatch.setattr(groq_parser, '_call_groq', _fake_call)

    # Raw text contains curly braces { } which previously crashed .format()
    res = groq_parser.parse_resume("Resume text with curly braces {key: value} and JSON snippets.")
    assert len(calls) == 1  # Previously inverted `if result is None:` caused 2 calls!
    assert res['skills'] == ['Python', 'FastAPI']
    assert res['experience'][0]['duration_months'] == 12


def test_parse_resume_retries_on_invalid_json_then_recovers(monkeypatch):
    responses = iter([
        "Sorry, here is the JSON:\n```json\nnot valid json\n```",
        'Sure! {"name": "Jane", "skills": ["Python"]}',
    ])

    monkeypatch.setattr(groq_parser, '_get_client', lambda: SimpleNamespace())
    monkeypatch.setattr(groq_parser, '_call_groq', lambda *a: next(responses))

    res = groq_parser.parse_resume("Jane Doe resume text")
    assert res['name'] == 'Jane'
    assert res['skills'] == ['Python']


def test_parse_resume_raises_value_error_if_both_attempts_fail(monkeypatch):
    monkeypatch.setattr(groq_parser, '_get_client', lambda: SimpleNamespace())
    monkeypatch.setattr(groq_parser, '_call_groq', lambda *a: "completely invalid text")

    with pytest.raises(ValueError):
        groq_parser.parse_resume("Jane Doe resume text")
