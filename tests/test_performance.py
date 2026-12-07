from concurrent.futures import ThreadPoolExecutor
import time

from backend.services.ats_scorer import validate_skills_with_projects
from backend.services.jd_matcher import calculate_semantic_similarity


def test_bert_inference_latency_and_concurrent_safety(loaded_embedder):
    t0 = time.perf_counter()
    sim = calculate_semantic_similarity(
        "Senior Software Engineer Python FastAPI PostgreSQL Docker AWS Kubernetes",
        "Backend Engineer Python FastAPI PostgreSQL Docker",
        loaded_embedder,
    )
    elapsed = time.perf_counter() - t0
    assert 0.0 <= sim <= 1.0
    assert elapsed < 5.0

    # Batch skill validation speed across 20 skills x 3 projects
    skills = [f"Skill_{i}" for i in range(18)] + ["Python", "Docker"]
    projects = [
        {"title": "Proj 1", "description": "Built APIs with Python and Docker"},
        {"title": "Proj 2", "description": "Data pipeline ETL scripts"},
        {"title": "Proj 3", "description": "CI/CD workflow automation"},
    ]
    t1 = time.perf_counter()
    res = validate_skills_with_projects(skills, projects, [], loaded_embedder)
    batch_elapsed = time.perf_counter() - t1
    assert batch_elapsed < 5.0
    assert any(v["skill"] == "Python" for v in res["validated_skills"])

    # Concurrent inference safety
    def _run(_i):
        return calculate_semantic_similarity(
            "Python FastAPI developer",
            "Python backend engineer",
            loaded_embedder,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run, range(8)))
    assert all(abs(r - results[0]) < 1e-5 for r in results)
