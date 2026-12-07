from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests.conftest import make_jwt

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py")


def test_apptest_navigation_and_oauth_error_handling():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.query_params["error"] = "access_denied"
    at.query_params["error_description"] = "User cancelled sign-in"
    at.run()
    assert not at.exception
    assert len(at.sidebar.error) >= 1
    assert "cancelled" in at.sidebar.error[0].value.lower()

    for idx, expected_view in [(1, "scorer"), (2, "history"), (3, "resources"), (0, "landing")]:
        at.sidebar.button[idx].click().run()
        assert not at.exception
        assert at.session_state["current_view"] == expected_view


def test_apptest_authenticated_history_and_signout_clears_state(ec_keypair):
    priv, _ = ec_keypair
    fresh_token = make_jwt(priv, "ES256", sub="user-ui-1", exp_delta_seconds=3600)

    sample_entry = {
        "id": "hist-1",
        "filename": "sample_resume.pdf",
        "job_title": "Backend Engineer",
        "ats_score": 86,
        "created_at": "2026-12-07T12:00:00Z",
        "analysis_result": {
            "ATS_score": 86,
            "ats_score": 86,
            "component_scores": {
                "formatting": 17,
                "keywords": 22,
                "content": 21,
                "skill_validation": 13,
                "ats_compatibility": 13,
            },
            "strengths": ["Strong Python experience"],
            "critical_issues": [],
            "issues_summary": ["Missing Professional Summary"],
            "detailed_feedback": [
                {
                    "issue_title": "Missing Professional Summary",
                    "severity_level": "Low",
                    "ats_impact": "Low",
                    "explanation": "No summary found.",
                    "where_it_appears": "Top of resume",
                    "how_to_fix": "Add 2-3 lines.",
                    "action_items": ["Add a summary"],
                    "example_improvement": "Summary text",
                }
            ],
            "skill_validation_details": {
                "validated": [{"skill": "Python", "projects": ["API"], "similarity": 1.0}],
                "unvalidated": ["Redis"],
                "total": 2,
                "validated_count": 1,
                "validation_pct": 50.0,
            },
            "suggestions": ["Add Redis experience to projects."],
            "interpretation": "Great! Your resume should perform well.",
        },
    }

    with patch("frontend.services.api_client.get_history", return_value=[sample_entry]), \
         patch("frontend.services.supabase_client.sign_out", return_value=None):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["access_token"] = fresh_token
        at.session_state["refresh_token"] = "ref-1"
        at.session_state["user_id"] = "user-ui-1"
        at.session_state["user_email"] = "tester@example.com"
        at.session_state["scorer_analysis"] = {"ATS_score": 99}
        at.session_state["scorer_filename"] = "secret_prev.pdf"
        at.session_state["current_view"] = "history"
        at.run()

        assert not at.exception
        assert any("Total analyses" in m.value for m in at.markdown)

        # Sign out button is the 5th sidebar button (Home, Scorer, History, Resources, Sign out)
        at.sidebar.button[4].click().run()
        assert not at.exception
        assert at.session_state["access_token"] is None
        assert "scorer_analysis" not in at.session_state
        assert "scorer_filename" not in at.session_state
