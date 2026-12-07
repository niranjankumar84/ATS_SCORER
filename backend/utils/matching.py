import re
from typing import Dict, List, Set

from rapidfuzz import fuzz

SKILL_ALIASES: Dict[str, str] = {
    'reactjs': 'react',
    'react.js': 'react',
    'angularjs': 'angular',
    'vuejs': 'vue',
    'vue.js': 'vue',
    'nextjs': 'next.js',
    'next': 'next.js',
    'nodejs': 'node.js',
    'node': 'node.js',
    'expressjs': 'express',
    'express.js': 'express',
    'springboot': 'spring boot',
    'golang': 'go',
    'ml': 'machine learning',
    'ai': 'artificial intelligence',
    'nlp': 'natural language processing',
    'cv': 'computer vision',
    'k8s': 'kubernetes',
    'sklearn': 'scikit-learn',
    'postgres': 'postgresql',
    'dotnet': '.net',
    'tailwindcss': 'tailwind',
    'tailwind css': 'tailwind',
    'amazon web services': 'aws',
    'google cloud': 'gcp',
    'google cloud platform': 'gcp',
    'pyspark': 'spark',
    'huggingface': 'hugging face',
    'fastapi': 'fastapi',
    'js': 'javascript',
    'ts': 'typescript',
    'py': 'python',
    'ci/cd': 'ci/cd',
    'rest api': 'rest apis',
    'restful apis': 'rest apis',
    'restful api': 'rest apis',
}

# Build reverse map from canonical form -> all equivalent surface variants
_REVERSE_ALIASES: Dict[str, Set[str]] = {}
for alias, canon in SKILL_ALIASES.items():
    _REVERSE_ALIASES.setdefault(canon, {canon}).add(alias)


def normalize_skill(skill: str) -> str:
    cleaned = (skill or '').strip().lower()
    return SKILL_ALIASES.get(cleaned, cleaned)


def skill_variants(skill: str) -> Set[str]:
    """Return surface variants (canonical + aliases) for a skill name."""
    cleaned = (skill or '').strip().lower()
    if not cleaned:
        return set()
    canon = normalize_skill(cleaned)
    variants = {cleaned, canon}
    variants.update(_REVERSE_ALIASES.get(canon, set()))
    return {v for v in variants if v}


def text_contains_skill(skill: str, text: str) -> bool:
    """
    Boundary-aware check for whether a skill (or its known alias) appears in text.
    Prevents substring false positives like 'Go' in 'Google', 'C' in 'React'/'C++',
    or 'Java' in 'JavaScript'.
    """
    if not skill or not text:
        return False

    low_text = text.lower()
    for variant in skill_variants(skill):
        # Allow punctuation inside skills like C++, C#, .NET, Node.js, CI/CD
        # while forbidding adjacent alphanumeric characters or + / # after 'c'.
        escaped = re.escape(variant)
        if variant == 'c':
            pattern = r'(?<![a-z0-9_])c(?![a-z0-9_+#])'
        elif variant.startswith('.'):
            pattern = r'(?<![a-z0-9_])' + escaped + r'(?![a-z0-9_])'
        else:
            pattern = r'(?<![a-z0-9_])' + escaped + r'(?![a-z0-9_+#])'
        if re.search(pattern, low_text):
            return True
    return False


def fuzzy_match_keywords(
    resume_keywords: List[str],
    jd_keywords: List[str],
    threshold: int = 80,
) -> Dict[str, List[str]]:
    resume_normalized = {
        normalize_skill(kw): kw
        for kw in (resume_keywords or [])
        if isinstance(kw, str) and kw.strip()
    }
    jd_normalized = {
        normalize_skill(kw): kw
        for kw in (jd_keywords or [])
        if isinstance(kw, str) and kw.strip()
    }

    matched_jd_originals = []
    missing_jd_originals = []

    for jd_canon, jd_original in jd_normalized.items():
        if jd_canon in resume_normalized:
            matched_jd_originals.append(jd_original)
            continue

        # Short tokens (<= 2 chars like 'go', 'c', 'r') should NOT fuzzy-match longer strings
        if len(jd_canon) <= 2:
            missing_jd_originals.append(jd_original)
            continue

        best_score = 0
        for resume_canon in resume_normalized:
            if len(resume_canon) <= 2:
                continue
            score = fuzz.token_sort_ratio(jd_canon, resume_canon)
            best_score = max(best_score, score)

        if best_score >= threshold:
            matched_jd_originals.append(jd_original)
        else:
            missing_jd_originals.append(jd_original)

    return {
        'matched': sorted(matched_jd_originals),
        'missing': missing_jd_originals,
    }
