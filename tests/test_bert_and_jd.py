import math
import numpy as np

from backend.services.jd_matcher import (
    calculate_semantic_similarity,
    compare_resume_with_jd,
)


def test_finetuned_bert_loads_mpnet_768d(loaded_embedder):
    vec = loaded_embedder.encode("Senior Python FastAPI Developer")
    assert vec.shape == (768,)
    norm = float(np.linalg.norm(vec))
    assert abs(norm - 1.0) < 1e-4


def test_semantic_similarity_bounds_and_empty_inputs(loaded_embedder):
    assert calculate_semantic_similarity("", "Python developer JD", loaded_embedder) == 0.0
    assert calculate_semantic_similarity("Python developer resume", "   ", loaded_embedder) == 0.0

    sim_match = calculate_semantic_similarity(
        "Senior Backend Engineer with 5 years in Python, FastAPI, PostgreSQL, Docker, AWS microservices.",
        "Hiring Backend Engineer proficient in Python, FastAPI, REST APIs, PostgreSQL, Docker, and AWS.",
        loaded_embedder,
    )
    sim_partial = calculate_semantic_similarity(
        "Frontend UI developer experienced in React, CSS, HTML, Figma, TypeScript.",
        "Hiring Backend Engineer proficient in Python, FastAPI, REST APIs, PostgreSQL, Docker, and AWS.",
        loaded_embedder,
    )
    sim_unrelated = calculate_semantic_similarity(
        "Pastry chef specializing in sourdough bread, French croissants, and wedding cakes.",
        "Hiring Backend Engineer proficient in Python, FastAPI, REST APIs, PostgreSQL, Docker, and AWS.",
        loaded_embedder,
    )

    for s in (sim_match, sim_partial, sim_unrelated):
        assert math.isfinite(s)
        assert 0.0 <= s <= 1.0

    assert sim_match > sim_partial > sim_unrelated


def test_long_input_chunking_preserves_end_signal(loaded_embedder):
    filler = "Experienced general coordinator handling daily office logistics and scheduling tasks. " * 120
    resume_with_tail = filler + " Core expertise in PyTorch, Hugging Face Transformers, FastAPI, and Kubernetes."
    jd = "Looking for ML Engineer skilled in PyTorch, Transformers, FastAPI, and Kubernetes."

    sim = calculate_semantic_similarity(resume_with_tail, jd, loaded_embedder)
    sim_without_tail = calculate_semantic_similarity(filler, jd, loaded_embedder)
    assert math.isfinite(sim)
    assert sim > sim_without_tail


def test_jd_comparison_strong_partial_unrelated_and_empty(loaded_embedder, loaded_nlp):
    jd_text = (
        "Senior Backend Engineer (Python/FastAPI). Required: Python, FastAPI, PostgreSQL, Docker. "
        "Preferred: Kubernetes, Redis. 3+ years experience."
    )
    parsed_jd = {
        'job_title': 'Senior Backend Engineer',
        'required_skills': ['Python', 'FastAPI', 'PostgreSQL', 'Docker'],
        'preferred_skills': ['Kubernetes', 'Redis'],
        'experience_required': '3+ years',
        'keywords': ['Python', 'FastAPI', 'PostgreSQL', 'Docker', 'Kubernetes', 'Redis', 'REST API'],
    }

    strong = compare_resume_with_jd(
        resume_text="Senior Python Engineer building FastAPI microservices with PostgreSQL, Docker, Redis, REST APIs.",
        resume_keywords=['Python', 'FastAPI', 'PostgreSQL', 'Docker', 'Redis', 'REST API'],
        resume_skills=['Python', 'FastAPI', 'PostgreSQL', 'Docker', 'Redis'],
        jd_text=jd_text,
        jd_keywords=parsed_jd['keywords'],
        embedder=loaded_embedder,
        nlp=loaded_nlp,
        parsed_jd=parsed_jd,
    )
    unrelated = compare_resume_with_jd(
        resume_text="Executive Sous Chef managing kitchen brigade, pastry menu, and food safety.",
        resume_keywords=['Culinary', 'Menu Planning', 'Pastry'],
        resume_skills=['Culinary', 'Food Safety'],
        jd_text=jd_text,
        jd_keywords=parsed_jd['keywords'],
        embedder=loaded_embedder,
        nlp=loaded_nlp,
        parsed_jd=parsed_jd,
    )
    empty = compare_resume_with_jd(
        resume_text="Senior Python Engineer",
        resume_keywords=['Python'],
        resume_skills=['Python'],
        jd_text="",
        jd_keywords=[],
        embedder=loaded_embedder,
        nlp=loaded_nlp,
    )

    assert strong['match_percentage'] > unrelated['match_percentage']
    assert 'Kubernetes' in strong['skills_gap']
    assert 'Python' in strong['required_skills_matched']
    assert 'Kubernetes' in strong['preferred_skills_missing']
    assert empty['match_percentage'] == 0.0
    assert empty['semantic_similarity'] == 0.0
