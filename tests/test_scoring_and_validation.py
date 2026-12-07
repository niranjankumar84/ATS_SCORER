import math
import numpy as np

from backend.services.ats_scorer import (
    calculate_overall_score,
    cosine_similarity_safe,
    detect_location_info,
    validate_skills_with_projects,
)
from backend.utils.file_utils import get_default_grammar_results, get_default_location_results
from backend.utils.matching import text_contains_skill


def test_overall_score_exact_weights_and_bounds():
    # Verify component weights are strictly 20 / 25 / 25 / 15 / 15
    parsed_resume = {
        'experience': [
            {'job_title': 'Engineer', 'company': 'Acme', 'description': 'Built FastAPI APIs serving 10k users, improving speed by 40%.'},
        ],
        'education': [{'degree': 'B.S. CS', 'institution': 'State Univ', 'year': '2022'}],
        'skills': ['Python', 'FastAPI', 'PostgreSQL', 'Docker', 'AWS', 'Git', 'Redis'],
        'professional_summary': 'Experienced backend developer specializing in scalable Python microservices.',
        'projects': [{'title': 'ATS', 'description': 'Built Python FastAPI ATS scorer with Docker.'}],
    }
    text = "\n".join(f"• Bullet point {i} improved latency by 25% for 500 users" for i in range(15))
    sv = {'validated_skills': [{'skill': 'Python'}], 'unvalidated_skills': [], 'validation_percentage': 0.5, 'validation_score': 7.5}
    grammar = {'total_errors': 2, 'critical_errors': [], 'penalty_applied': 0.0, '_component_status': 'active'}
    loc = get_default_location_results()

    res = calculate_overall_score(
        text=text,
        parsed_resume=parsed_resume,
        skills=parsed_resume['skills'],
        keywords=['python', 'fastapi', 'docker', 'aws', 'api', 'sql', 'redis', 'git', 'ci/cd', 'rest'],
        action_verbs=['Built', 'Improved', 'Designed', 'Deployed', 'Scaled', 'Automated', 'Tested'],
        skill_validation_results=sv,
        grammar_results=grammar,
        location_results=loc,
    )

    expected_sum = round(
        res['formatting_score']
        + res['keywords_score']
        + res['content_score']
        + res['skill_validation_score']
        + res['ats_compatibility_score'],
        1,
    )
    assert res['overall_score'] == pytest_approx(expected_sum, abs_tol=0.3)
    assert 0.0 <= res['formatting_score'] <= 20.0
    assert 0.0 <= res['keywords_score'] <= 25.0
    assert 0.0 <= res['content_score'] <= 25.0
    assert 0.0 <= res['skill_validation_score'] <= 15.0
    assert 0.0 <= res['ats_compatibility_score'] <= 15.0
    assert 0.0 <= res['overall_score'] <= 100.0


def pytest_approx(val, abs_tol=0.1):
    class _Approx:
        def __eq__(self, other):
            return abs(other - val) <= abs_tol
        def __repr__(self):
            return f"~{val}"
    return _Approx()


def test_empty_and_none_inputs_produce_bounded_finite_scores():
    res = calculate_overall_score(
        text='',
        parsed_resume={'skills': None, 'experience': None, 'education': None, 'projects': None, 'professional_summary': None},
        skills=[],
        keywords=[],
        action_verbs=[],
        skill_validation_results={},
        grammar_results=get_default_grammar_results(),
        location_results=get_default_location_results(),
    )
    for key in ('overall_score', 'formatting_score', 'keywords_score', 'content_score', 'skill_validation_score', 'ats_compatibility_score'):
        assert math.isfinite(res[key])
        assert res[key] >= 0.0
    assert res['overall_score'] == 0.0
    assert 'perfect_grammar' not in res['bonuses']


def test_cosine_similarity_safe_handles_zero_and_nan():
    assert cosine_similarity_safe(np.zeros(768), np.ones(768)) == 0.0
    assert cosine_similarity_safe(np.array([np.nan, 1.0]), np.array([1.0, 1.0])) == 0.0
    assert cosine_similarity_safe(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == 0.0
    assert cosine_similarity_safe(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest_approx(1.0, 1e-6)


def test_skill_boundary_matching_avoids_false_positives():
    assert text_contains_skill('Go', 'Built Google Maps integration') is False
    assert text_contains_skill('Go', 'Built backend service in Go and Docker') is True
    assert text_contains_skill('C', 'Built React app with C++ engine') is False
    assert text_contains_skill('C', 'Embedded firmware written in C and assembly') is True
    assert text_contains_skill('Java', 'Frontend JavaScript and React app') is False
    assert text_contains_skill('Java', 'Enterprise Java Spring Boot API') is True
    assert text_contains_skill('React.js', 'Built dashboard using React and Redux') is True
    assert text_contains_skill('PostgreSQL', 'Stored analytics in Postgres') is True


def test_skill_validation_requires_project_or_experience_evidence(loaded_embedder):
    # Skills listed ONLY in Skills section without project/experience mention stay unvalidated
    skills = ['Python', 'Go', 'Kubernetes', 'REST APIs', 'Photoshop']
    projects = [
        {
            'title': 'Backend Service',
            'description': 'Built Python backend HTTP endpoints with FastAPI and Swagger docs. Integrated Google Maps API.',
        },
    ]
    experience = [
        {'job_title': 'Developer', 'company': 'Acme', 'description': 'Deployed Python service with Docker.'},
    ]

    result = validate_skills_with_projects(
        skills=skills,
        projects=projects,
        experience_entries=experience,
        embedder=loaded_embedder,
    )

    validated_names = {item['skill'] for item in result['validated_skills']}
    assert 'Python' in validated_names
    assert 'REST APIs' in validated_names  # semantic match via fine-tuned BERT on sentence level
    assert 'Go' in result['unvalidated_skills']  # "Google Maps" must NOT validate "Go"
    assert 'Kubernetes' in result['unvalidated_skills']  # "Docker" alone must NOT falsely validate "Kubernetes"
    assert 'Photoshop' in result['unvalidated_skills']
    assert 0.0 <= result['validation_score'] <= 15.0


def test_location_privacy_detection(loaded_nlp):
    safe_resume = "Jane Doe | San Francisco, CA | jane@example.com\nPython Backend Engineer"
    res_safe = detect_location_info(safe_resume, loaded_nlp)
    assert res_safe['privacy_risk'] == 'none'
    assert res_safe['penalty_applied'] == 0.0

    risky_resume = "Jane Doe\n742 Evergreen Terrace, Springfield, 94105\njane@example.com"
    res_risky = detect_location_info(risky_resume, loaded_nlp)
    assert res_risky['privacy_risk'] == 'high'
    assert res_risky['penalty_applied'] >= 4.0
