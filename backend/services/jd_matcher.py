import math
from typing import Dict, List, Optional

import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
import spacy

from backend.services.ats_scorer import cosine_similarity_safe
from backend.utils.matching import fuzzy_match_keywords, normalize_skill, text_contains_skill

_GENERIC_CHUNK_STOPWORDS = {
    'this role', 'the role', 'our team', 'our engineering team', 'team player',
    'collaborative team player', 'fast-paced environment', 'fast-paced environments',
    'strong skills', 'measurable impact', 'years of experience', 'experience',
    'responsibilities', 'qualifications', 'requirements', 'skills', 'company',
    'candidates', 'candidate', 'ability', 'work', 'projects', 'solutions',
    'production', 'impact', 'ownership',
}


def _chunk_text_words(text: str, chunk_words: int = 260, overlap: int = 40, max_chunks: int = 6) -> List[str]:
    words = text.split()
    if len(words) <= chunk_words:
        return [text]
    chunks: List[str] = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(words), step):
        chunk = ' '.join(words[start:start + chunk_words])
        if chunk:
            chunks.append(chunk)
        if len(chunks) >= max_chunks:
            break
    return chunks


def _encode_document(text: str, embedder: SentenceTransformer) -> Optional[np.ndarray]:
    """Encode short texts directly and long texts via normalized mean-pooled chunks."""
    cleaned = (text or '').strip()
    if not cleaned:
        return None
    if len(cleaned) <= 1800:
        vec = np.asarray(embedder.encode(cleaned, convert_to_tensor=False), dtype=np.float64)
        return vec

    chunks = _chunk_text_words(cleaned)
    vecs = np.asarray(embedder.encode(chunks, convert_to_tensor=False), dtype=np.float64)
    if vecs.ndim == 1:
        return vecs
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    mean_vec = np.mean(vecs / norms, axis=0)
    return mean_vec


def calculate_semantic_similarity(
    resume_text: str, jd_text: str, embedder: SentenceTransformer
) -> float:
    if not resume_text or not resume_text.strip() or not jd_text or not jd_text.strip():
        return 0.0
    if embedder is None:
        return 0.0

    resume_emb = _encode_document(resume_text, embedder)
    jd_emb = _encode_document(jd_text, embedder)
    if resume_emb is None or jd_emb is None:
        return 0.0

    return cosine_similarity_safe(resume_emb, jd_emb)


def identify_matched_keywords(
    resume_keywords: List[str], jd_keywords: List[str]
) -> List[str]:
    result = fuzzy_match_keywords(resume_keywords, jd_keywords, threshold=80)
    return result['matched']


def identify_missing_keywords(
    resume_keywords: List[str], jd_keywords: List[str], top_n: int = 15
) -> List[str]:
    result = fuzzy_match_keywords(resume_keywords, jd_keywords, threshold=80)
    return result['missing'][:top_n]


def analyze_skills_gap(
    resume_skills: List[str],
    jd_text: str,
    nlp: Optional[spacy.Language],
    jd_required_skills: Optional[List[str]] = None,
    jd_preferred_skills: Optional[List[str]] = None,
) -> List[str]:
    resume_normalized = {normalize_skill(s) for s in (resume_skills or []) if isinstance(s, str) and s.strip()}

    # Prefer structured JD skills extracted by the JD parser when available
    structured_jd_skills = list(dict.fromkeys((jd_required_skills or []) + (jd_preferred_skills or [])))
    if structured_jd_skills:
        gap = []
        for jd_skill in structured_jd_skills:
            jd_norm = normalize_skill(jd_skill)
            if not jd_norm or jd_norm in resume_normalized:
                continue
            best_score = max(
                (fuzz.token_sort_ratio(jd_norm, rs) for rs in resume_normalized if len(rs) > 2),
                default=0,
            )
            if len(jd_norm) <= 2 or best_score < 78:
                gap.append(jd_skill)
        return gap[:20]

    # Fallback: clean NLP extraction from raw JD text
    if nlp is None or not jd_text or not jd_text.strip():
        return []

    doc = nlp(jd_text[:5000])
    jd_skills = set()

    for ent in doc.ents:
        if ent.label_ in ['PRODUCT', 'ORG', 'LANGUAGE']:
            cand = ent.text.strip().lower()
            if cand and cand not in _GENERIC_CHUNK_STOPWORDS:
                jd_skills.add(cand)

    for chunk in doc.noun_chunks:
        ct = chunk.text.lower().strip()
        if (
            1 <= len(ct.split()) <= 3
            and ct not in _GENERIC_CHUNK_STOPWORDS
            and not any(tok.is_stop for tok in chunk)
            and len(ct) >= 2
        ):
            jd_skills.add(ct)

    gap = []
    for jd_skill in jd_skills:
        jd_norm = normalize_skill(jd_skill)
        if jd_norm in resume_normalized:
            continue
        best_score = max(
            (fuzz.token_sort_ratio(jd_norm, rs) for rs in resume_normalized if len(rs) > 2),
            default=0,
        )
        if len(jd_norm) <= 2 or best_score < 78:
            gap.append(jd_skill)

    return sorted(gap)[:20]


def calculate_match_percentage(
    resume_keywords: List[str],
    jd_keywords: List[str],
    semantic_similarity: float,
) -> float:
    sim = float(semantic_similarity) if math.isfinite(semantic_similarity) else 0.0
    sim = min(1.0, max(0.0, sim))
    if not jd_keywords:
        return round(sim * 40.0, 1) if sim > 0 else 0.0
    matched = identify_matched_keywords(resume_keywords, jd_keywords)
    keyword_overlap = len(matched) / len(jd_keywords)
    match_pct = (keyword_overlap * 0.6 + sim * 0.4) * 100.0
    return float(np.clip(match_pct, 0.0, 100.0))


def _match_against_resume(
    resume_terms: List[str],
    target_terms: List[str],
    resume_text: str = '',
) -> Dict[str, List[str]]:
    res = fuzzy_match_keywords(resume_terms, target_terms, threshold=80)
    if not resume_text or not res['missing']:
        return res
    still_missing = []
    matched = list(res['matched'])
    for term in res['missing']:
        if text_contains_skill(term, resume_text):
            matched.append(term)
        else:
            still_missing.append(term)
    return {'matched': sorted(set(matched)), 'missing': still_missing}


def compare_resume_with_jd(
    resume_text: str,
    resume_keywords: List[str],
    resume_skills: List[str],
    jd_text: str,
    jd_keywords: List[str],
    embedder: SentenceTransformer,
    nlp: Optional[spacy.Language],
    parsed_jd: Optional[Dict] = None,
) -> Dict:
    if not jd_text or not jd_text.strip():
        return {
            'match_percentage': 0.0,
            'semantic_similarity': 0.0,
            'matched_keywords': [],
            'missing_keywords': [],
            'skills_gap': [],
            'required_skills_matched': [],
            'required_skills_missing': [],
            'preferred_skills_matched': [],
            'preferred_skills_missing': [],
            'experience_required': '',
            'job_title': '',
        }

    all_resume_terms = list(dict.fromkeys((resume_keywords or []) + (resume_skills or [])))
    required_skills = (parsed_jd or {}).get('required_skills', [])
    preferred_skills = (parsed_jd or {}).get('preferred_skills', [])
    experience_required = (parsed_jd or {}).get('experience_required', '')
    job_title = (parsed_jd or {}).get('job_title', '')

    semantic_similarity = calculate_semantic_similarity(resume_text, jd_text, embedder)
    kw_match = _match_against_resume(all_resume_terms, jd_keywords, resume_text)
    matched_keywords = kw_match['matched']
    missing_keywords = kw_match['missing'][:15]

    req_match = _match_against_resume(all_resume_terms, required_skills, resume_text) if required_skills else {'matched': [], 'missing': []}
    pref_match = _match_against_resume(all_resume_terms, preferred_skills, resume_text) if preferred_skills else {'matched': [], 'missing': []}

    # Exclude skills verified in resume_text from skills_gap too
    combined_resume_skills = list(dict.fromkeys(
        (resume_skills or []) + req_match['matched'] + pref_match['matched']
    ))
    skills_gap = analyze_skills_gap(
        resume_skills=combined_resume_skills,
        jd_text=jd_text,
        nlp=nlp,
        jd_required_skills=required_skills,
        jd_preferred_skills=preferred_skills,
    )
    keyword_overlap = (len(matched_keywords) / len(jd_keywords)) if jd_keywords else 0.0
    if jd_keywords:
        match_percentage = float(np.clip((keyword_overlap * 0.6 + semantic_similarity * 0.4) * 100.0, 0.0, 100.0))
    else:
        match_percentage = calculate_match_percentage(all_resume_terms, jd_keywords, semantic_similarity)

    return {
        'match_percentage': match_percentage,
        'semantic_similarity': semantic_similarity,
        'matched_keywords': matched_keywords,
        'missing_keywords': missing_keywords,
        'skills_gap': skills_gap,
        'required_skills_matched': req_match['matched'],
        'required_skills_missing': req_match['missing'],
        'preferred_skills_matched': pref_match['matched'],
        'preferred_skills_missing': pref_match['missing'],
        'experience_required': experience_required,
        'job_title': job_title,
    }
