import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
import spacy

from backend.core.config import SCORE_WEIGHTS
from backend.utils.file_utils import log_warning
from backend.utils.matching import fuzzy_match_keywords, text_contains_skill

ZIP_CODE_PATTERN = r'\b\d{5}(?:-\d{4})?\b'

STREET_ADDRESS_PATTERN = (
    r'\b\d+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+'
    r'(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Circle|Cir|Way|Place|Pl)\b'
)


def _finite(val: float, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _clamp(val: float, low: float, high: float) -> float:
    return min(high, max(low, _finite(val, low)))


def _tier_score(n: float, tiers: list) -> float:
    n_val = _finite(n, 0.0)
    for threshold, pts in tiers:
        if n_val >= threshold:
            return float(pts)
    return 0.0


def cosine_similarity_safe(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0], safe against zero norms and NaN."""
    try:
        a = np.asarray(vec_a, dtype=np.float64)
        b = np.asarray(vec_b, dtype=np.float64)
        if a.size == 0 or b.size == 0 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return 0.0
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        if norm_a <= 0.0 or norm_b <= 0.0:
            return 0.0
        sim = float(np.dot(a, b) / (norm_a * norm_b))
        if not math.isfinite(sim):
            return 0.0
        return _clamp(sim, 0.0, 1.0)
    except Exception:
        return 0.0


# Location / privacy detection
def detect_location_info(text: str, nlp: Optional[spacy.Language]) -> Dict:
    locations = []
    safe_text = text or ''

    if nlp is not None and safe_text.strip():
        doc = nlp(safe_text[:15000])
        for ent in doc.ents:
            if ent.label_ in ['GPE', 'LOC']:
                locations.append({
                    'text': ent.text,
                    'type': ent.label_.lower(),
                    'start': ent.start_char,
                })

    for match in re.finditer(STREET_ADDRESS_PATTERN, safe_text, re.IGNORECASE):
        locations.append({'text': match.group(), 'type': 'address', 'start': match.start()})

    for match in re.finditer(ZIP_CODE_PATTERN, safe_text):
        locations.append({'text': match.group(), 'type': 'zip', 'start': match.start()})

    has_address = any(loc['type'] == 'address' for loc in locations)
    has_zip = any(loc['type'] == 'zip' for loc in locations)

    if has_address and has_zip:
        privacy_risk, penalty = 'high', 5.0
    elif has_address or has_zip:
        privacy_risk, penalty = 'high', 4.0
    elif len(locations) > 4:
        privacy_risk, penalty = 'medium', 2.0
    elif len(locations) > 2:
        privacy_risk, penalty = 'low', 1.0
    else:
        privacy_risk, penalty = 'none', 0.0

    recommendations = []
    if privacy_risk == 'none':
        recommendations.append("No privacy concerns detected.")
    if has_address:
        recommendations.append("Remove full street addresses — ATS systems don't need this and it's a privacy risk.")
    if has_zip:
        recommendations.append("Remove zip codes — this level of location detail is unnecessary.")
    if privacy_risk in ('low', 'medium') and not has_address and not has_zip:
        recommendations.append("Consider reducing location mentions. 'City, State' in the contact header is sufficient.")

    return {
        'location_found': len(locations) > 0,
        'detected_locations': locations,
        'privacy_risk': privacy_risk,
        'recommendations': recommendations,
        'penalty_applied': penalty,
        '_component_status': 'active',
    }


def _calculate_semantic_similarity(skill: str, text: str, embedder: SentenceTransformer) -> float:
    if not skill or not skill.strip() or not text or not text.strip():
        return 0.0
    try:
        vecs = embedder.encode([skill.strip(), text.strip()], convert_to_tensor=False)
        return cosine_similarity_safe(vecs[0], vecs[1])
    except Exception as e:
        log_warning(f"Similarity error for '{skill}': {e}", context='ats_scorer')
        return 0.0


def _skill_matches(
    skill: str,
    text: str,
    embedder: Optional[SentenceTransformer],
    threshold: float,
) -> Tuple[bool, float]:
    if text_contains_skill(skill, text):
        return True, 1.0
    if embedder is None:
        return False, 0.0
    sim = _calculate_semantic_similarity(skill, text, embedder)
    return sim >= threshold, sim


def _split_evidence_units(text: str) -> List[str]:
    """Split a project/experience description into non-empty sentence/bullet clauses."""
    raw_parts = re.split(r'[\n•;]+|(?<=[.!?])\s+', text or '')
    parts = [p.strip() for p in raw_parts if p and p.strip()]
    if text and text.strip() and text.strip() not in parts:
        parts.insert(0, text.strip())
    return parts


def _collect_evidence_entries(
    projects: List[Dict],
    experience_entries: List[Dict],
) -> List[Tuple[str, str, List[str]]]:
    """
    Build (label, full_text, sentence_units) tuples strictly from projects and experience.
    Raw Skills section text is intentionally excluded so listing a skill alone
    never counts as supporting evidence.
    """
    evidence: List[Tuple[str, str, List[str]]] = []

    for proj in (projects or []):
        if not isinstance(proj, dict):
            continue
        title = (proj.get('title') or '').strip()
        desc = (proj.get('description') or '').strip()
        techs = [str(t).strip() for t in (proj.get('technologies') or []) if str(t).strip()]
        combined = ' '.join(part for part in [title, desc, ' '.join(techs)] if part).strip()
        if combined:
            units = _split_evidence_units(desc) if desc else [combined]
            if title and title not in units:
                units.append(title)
            evidence.append((title or 'Untitled Project', combined, units))

    for exp in (experience_entries or []):
        if not isinstance(exp, dict):
            continue
        job_title = (exp.get('job_title') or '').strip()
        company = (exp.get('company') or '').strip()
        desc = (exp.get('description') or '').strip()
        combined = ' '.join(part for part in [job_title, company, desc] if part).strip()
        if combined:
            if job_title and company:
                label = f"Experience ({job_title} @ {company})"
            elif job_title or company:
                label = f"Experience ({job_title or company})"
            else:
                label = 'Experience Section'
            units = _split_evidence_units(desc) if desc else [combined]
            if job_title and job_title not in units:
                units.append(job_title)
            evidence.append((label, combined, units))

    return evidence


# Skill validation
def validate_skills_with_projects(
    skills: List[str],
    projects: List[Dict],
    experience_entries: List[Dict],
    embedder: Optional[SentenceTransformer],
    threshold: float = 0.55,
) -> Dict:
    clean_skills: List[str] = []
    seen_lower = set()
    for s in (skills or []):
        if isinstance(s, str):
            val = s.strip()
            if val and val.lower() not in seen_lower:
                seen_lower.add(val.lower())
                clean_skills.append(val)

    if not clean_skills:
        return {
            'validated_skills': [],
            'unvalidated_skills': [],
            'validation_percentage': 0.0,
            'skill_project_mapping': {},
            'validation_score': 0.0,
        }

    evidence = _collect_evidence_entries(projects, experience_entries)
    if not evidence:
        return {
            'validated_skills': [],
            'unvalidated_skills': clean_skills,
            'validation_percentage': 0.0,
            'skill_project_mapping': {s: [] for s in clean_skills},
            'validation_score': 0.0,
        }

    # Flatten sentence units across all evidence items and map back to parent evidence index
    flat_units: List[str] = []
    unit_to_ev_idx: List[int] = []
    for e_idx, (_, _, units) in enumerate(evidence):
        for unit in units:
            flat_units.append(unit)
            unit_to_ev_idx.append(e_idx)

    # Pre-encode all skills and evidence sentence units in two batched calls
    skill_vecs = None
    unit_vecs = None
    if embedder is not None and flat_units:
        try:
            skill_vecs = embedder.encode(clean_skills, convert_to_tensor=False)
            unit_vecs = embedder.encode(flat_units, convert_to_tensor=False)
        except Exception as e:
            log_warning(f"Batch embedding failed in skill validation: {e}", context='ats_scorer')
            skill_vecs = None
            unit_vecs = None

    validated_skills = []
    unvalidated_skills = []
    skill_project_mapping = {}

    for s_idx, skill in enumerate(clean_skills):
        matching_sources: List[str] = []
        max_similarity = 0.0

        # Precompute best semantic similarity per evidence entry
        ev_best_sim: Dict[int, float] = {}
        if skill_vecs is not None and unit_vecs is not None:
            for u_idx, e_idx in enumerate(unit_to_ev_idx):
                sim = cosine_similarity_safe(skill_vecs[s_idx], unit_vecs[u_idx])
                if sim > ev_best_sim.get(e_idx, 0.0):
                    ev_best_sim[e_idx] = sim

        for e_idx, (label, evidence_text, _) in enumerate(evidence):
            if text_contains_skill(skill, evidence_text):
                matched = True
                sim = 1.0
            else:
                sim = ev_best_sim.get(e_idx, 0.0)
                matched = sim >= threshold

            max_similarity = max(max_similarity, sim)
            if matched and label not in matching_sources:
                matching_sources.append(label)

        if matching_sources:
            validated_skills.append({
                'skill': skill,
                'projects': matching_sources,
                'similarity': round(_clamp(max_similarity, 0.0, 1.0), 3),
            })
            skill_project_mapping[skill] = matching_sources
        else:
            unvalidated_skills.append(skill)
            skill_project_mapping[skill] = []

    validation_percentage = len(validated_skills) / len(clean_skills)
    validation_score = _clamp(validation_percentage * SCORE_WEIGHTS['skill_validation'], 0.0, float(SCORE_WEIGHTS['skill_validation']))

    return {
        'validated_skills': validated_skills,
        'unvalidated_skills': unvalidated_skills,
        'validation_percentage': validation_percentage,
        'skill_project_mapping': skill_project_mapping,
        'validation_score': validation_score,
    }


# 01: Formatting score (max 20)
def _calc_formatting_score(parsed_resume: Dict, text: str) -> float:
    safe_text = (text or '').strip()
    if not safe_text and not parsed_resume:
        return 0.0

    score = 0.0
    exp_entries = [e for e in (parsed_resume.get('experience') or []) if isinstance(e, dict)]
    edu_entries = [e for e in (parsed_resume.get('education') or []) if isinstance(e, dict)]
    skills = parsed_resume.get('skills') or []
    summary = (parsed_resume.get('professional_summary') or '').strip()
    proj_entries = [p for p in (parsed_resume.get('projects') or []) if isinstance(p, dict)]

    if exp_entries and any(e.get('job_title') or e.get('description') for e in exp_entries):
        score += 3.0
    if edu_entries:
        score += 2.0
    if len(skills) >= 3:
        score += 2.0
    if len(summary) > 30:
        score += 1.5
    if proj_entries:
        score += 1.5

    bullet_count = sum(
        1 for line in safe_text.split('\n')
        if re.match(r'^\s*[•\-\*\◦]', line) or re.match(r'^\s*\d+\.', line)
    )
    score += _tier_score(bullet_count, [(15, 5.0), (10, 4.0), (5, 3.0), (3, 2.0), (1, 1.0)])

    filled = sum(1 for has_it in [
        bool(exp_entries), bool(edu_entries), bool(skills),
        bool(summary), bool(proj_entries),
    ] if has_it)
    score += _tier_score(filled, [(4, 5.0), (3, 4.0), (2, 3.0), (1, 2.0)])

    return _clamp(score, 0.0, float(SCORE_WEIGHTS['formatting']))


# 02: Keyword score (max 25)
def _calc_keywords_score(
    resume_keywords: List[str],
    skills: List[str],
    jd_keywords: Optional[List[str]] = None,
) -> float:
    safe_keywords = resume_keywords or []
    safe_skills = skills or []
    if not safe_keywords and not safe_skills:
        return 0.0

    score = 0.0
    score += _tier_score(len(safe_keywords), [(20, 10.0), (15, 8.0), (10, 6.0), (5, 4.0), (3, 2.0)])
    score += _tier_score(len(safe_skills), [(15, 10.0), (10, 8.0), (7, 6.0), (5, 4.0), (3, 2.0)])

    if jd_keywords:
        all_resume_terms = list(set(safe_keywords + safe_skills))
        fuzzy_result = fuzzy_match_keywords(all_resume_terms, jd_keywords, threshold=80)
        match_pct = len(fuzzy_result['matched']) / len(jd_keywords)
        score += _tier_score(match_pct, [(0.7, 5.0), (0.5, 4.0), (0.3, 3.0), (0.2, 2.0), (0.1, 1.0)])
    elif len(safe_keywords) >= 10:
        score += 3.0

    return _clamp(score, 0.0, float(SCORE_WEIGHTS['keywords']))


# 03: Content quality score (max 25)
def _calc_content_score(
    text: str,
    action_verbs: List[str],
    grammar_results: Dict,
) -> float:
    safe_text = (text or '').strip()
    if not safe_text:
        return 0.0

    safe_verbs = action_verbs or []
    score = 0.0
    score += _tier_score(len(safe_verbs), [(15, 10.0), (10, 8.0), (7, 6.0), (5, 4.0), (3, 2.0)])

    number_patterns = [
        r'\d+%',
        r'\$\d+',
        r'\d+[kKmMbB]',
        r'\d+\s*(?:users|customers|clients|projects|hours|days|months|years)',
        r'(?:increased|decreased|improved|reduced|grew|saved)\s+(?:by\s+)?\d+',
    ]
    achievement_count = sum(len(re.findall(p, safe_text, re.IGNORECASE)) for p in number_patterns)
    score += _tier_score(achievement_count, [(10, 5.0), (7, 4.0), (5, 3.0), (3, 2.0), (1, 1.0)])

    grammar_penalty = _finite((grammar_results or {}).get('penalty_applied', 0.0), 0.0)
    score += max(0.0, 10.0 - grammar_penalty / 2.0)

    return _clamp(score, 0.0, float(SCORE_WEIGHTS['content']))


# 04: Skill validation score (max 15)
def _calc_skill_validation_score(validation_results: Dict) -> float:
    raw = (validation_results or {}).get('validation_score', 0.0)
    return _clamp(raw, 0.0, float(SCORE_WEIGHTS['skill_validation']))


# 05: ATS compatibility score (max 15)
def _calc_ats_compatibility_score(
    text: str,
    location_results: Dict,
    parsed_resume: Dict,
) -> float:
    safe_text = (text or '').strip()
    if not safe_text:
        return 0.0

    max_pts = float(SCORE_WEIGHTS['ats_compatibility'])
    score = max_pts

    score -= _finite((location_results or {}).get('penalty_applied', 0.0), 0.0)

    special_chars = len(re.findall(r'[│┤├┼┴┬╔╗╚╝═║╠╣╦╩╬]', safe_text))
    if special_chars > 20:
        score -= 2.0
    elif special_chars > 10:
        score -= 1.0

    exp_entries = [e for e in (parsed_resume.get('experience') or []) if isinstance(e, dict)]
    edu_entries = [e for e in (parsed_resume.get('education') or []) if isinstance(e, dict)]
    skills_count = len(parsed_resume.get('skills') or [])

    if not exp_entries and not edu_entries and skills_count == 0:
        score -= 6.0

    exp_desc_len = sum(len(e.get('description') or '') for e in exp_entries)
    edu_desc_len = sum(len((e.get('degree') or '') + (e.get('institution') or '')) for e in edu_entries)

    short_sections = sum([
        bool(exp_entries) and exp_desc_len < 20,
        bool(edu_entries) and edu_desc_len < 20,
        bool(parsed_resume.get('skills')) and skills_count < 2,
    ])
    if short_sections >= 2:
        score -= 2.0
    elif short_sections >= 1:
        score -= 1.0

    if exp_entries and skills_count > 5:
        score += 1.0

    return _clamp(score, 0.0, max_pts)


# Score aggregation and final interpretation
def calculate_overall_score(
    text: str,
    parsed_resume: Dict,
    skills: List[str],
    keywords: List[str],
    action_verbs: List[str],
    skill_validation_results: Dict,
    grammar_results: Dict,
    location_results: Dict,
    jd_keywords: Optional[List[str]] = None,
    experience_months: int = 0,
) -> Dict:
    safe_parsed = parsed_resume or {}
    safe_grammar = grammar_results or {}
    safe_location = location_results or {}
    safe_sv = skill_validation_results or {}

    formatting_score = _calc_formatting_score(safe_parsed, text)
    keywords_score = _calc_keywords_score(keywords, skills, jd_keywords)
    content_score = _calc_content_score(text, action_verbs, safe_grammar)
    skill_validation_score = _calc_skill_validation_score(safe_sv)
    ats_compatibility_score = _calc_ats_compatibility_score(text, safe_location, safe_parsed)

    # Exact configured component weights (20 / 25 / 25 / 15 / 15)
    total_weight = float(sum(SCORE_WEIGHTS.values())) or 100.0
    formatting_pct = (formatting_score / SCORE_WEIGHTS['formatting']) * 100.0
    keywords_pct = (keywords_score / SCORE_WEIGHTS['keywords']) * 100.0
    content_pct = (content_score / SCORE_WEIGHTS['content']) * 100.0
    skill_validation_pct = (skill_validation_score / SCORE_WEIGHTS['skill_validation']) * 100.0
    ats_compatibility_pct = (ats_compatibility_score / SCORE_WEIGHTS['ats_compatibility']) * 100.0

    base_score = (
        formatting_pct * (SCORE_WEIGHTS['formatting'] / total_weight)
        + keywords_pct * (SCORE_WEIGHTS['keywords'] / total_weight)
        + content_pct * (SCORE_WEIGHTS['content'] / total_weight)
        + skill_validation_pct * (SCORE_WEIGHTS['skill_validation'] / total_weight)
        + ats_compatibility_pct * (SCORE_WEIGHTS['ats_compatibility'] / total_weight)
    )

    penalties = {}
    bonuses = {}
    score = base_score

    grammar_pen = _finite(safe_grammar.get('penalty_applied', 0.0), 0.0)
    if grammar_pen > 0:
        penalties['grammar'] = grammar_pen

    loc_pen = _finite(safe_location.get('penalty_applied', 0.0), 0.0)
    if loc_pen > 0:
        penalties['location_privacy'] = loc_pen

    validation_pct = _finite(safe_sv.get('validation_percentage', 0.0), 0.0)
    if validation_pct >= 0.9:
        bonuses['excellent_skill_validation'] = 2.0
        score += 2.0
    elif validation_pct >= 0.8:
        bonuses['good_skill_validation'] = 1.0
        score += 1.0

    # Only award grammar bonus when grammar checking was actually performed
    if safe_grammar.get('_component_status') != 'unavailable' and safe_grammar.get('total_errors', 0) == 0:
        bonuses['perfect_grammar'] = 1.0
        score += 1.0

    if jd_keywords and len(jd_keywords) > 0:
        all_resume_terms = list(set((keywords or []) + (skills or [])))
        fuzzy_result = fuzzy_match_keywords(all_resume_terms, jd_keywords, threshold=80)
        missing_pct = len(fuzzy_result['missing']) / len(jd_keywords)

        if missing_pct > 0.7:
            penalties['missing_jd_keywords'] = 15.0
            score -= 15.0
        elif missing_pct > 0.5:
            penalties['missing_jd_keywords'] = 10.0
            score -= 10.0
        elif missing_pct > 0.3:
            penalties['missing_jd_keywords'] = 5.0
            score -= 5.0

    overall_score = _clamp(score, 0.0, 100.0)
    interpretation = _generate_score_interpretation(overall_score)

    return {
        'overall_score': round(overall_score, 1),
        'formatting_score': round(formatting_score, 1),
        'keywords_score': round(keywords_score, 1),
        'content_score': round(content_score, 1),
        'skill_validation_score': round(skill_validation_score, 1),
        'ats_compatibility_score': round(ats_compatibility_score, 1),
        'overall_interpretation': interpretation,
        'penalties': penalties,
        'bonuses': bonuses,
    }


def generate_strengths(
    score_results: Dict,
    skill_validation_results: Dict,
    grammar_results: Dict,
) -> List[str]:
    strengths = []

    if score_results['formatting_score'] >= 16:
        strengths.append('Well-structured with clear sections and bullet points')
    if score_results['keywords_score'] >= 20:
        strengths.append('Strong keyword optimization and skills presence')
    if score_results['content_score'] >= 20:
        strengths.append('Excellent use of action verbs and quantifiable achievements')
    if score_results['skill_validation_score'] >= 12:
        pct = skill_validation_results.get('validation_percentage', 0) * 100
        strengths.append(f'{pct:.0f}% of skills are validated by projects or experience')
    if score_results['ats_compatibility_score'] >= 13:
        strengths.append('Excellent ATS compatibility with clean formatting')
    if grammar_results.get('_component_status') != 'unavailable' and grammar_results.get('total_errors', 0) == 0:
        strengths.append('Error-free grammar and spelling')

    if not strengths:
        strengths.append('Your resume has potential - focus on the recommendations below')
    return strengths


def generate_critical_issues(
    score_results: Dict,
    grammar_results: Dict,
    location_results: Dict,
) -> List[str]:
    issues = []

    critical_errors = len(grammar_results.get('critical_errors', []))
    if critical_errors > 0:
        issues.append(f'{critical_errors} critical grammar/spelling error(s) detected')
    if location_results.get('privacy_risk') == 'high':
        issues.append('High privacy risk: Remove street address or zip code')
    if score_results['formatting_score'] < 10:
        issues.append('Poor formatting: Add clear sections and bullet points')
    if score_results['keywords_score'] < 12:
        issues.append('Insufficient keywords and skills')
    if score_results['skill_validation_score'] < 7:
        issues.append('Most skills lack supporting evidence in projects or experience')

    return issues


def generate_improvements(
    score_results: Dict,
    skill_validation_results: Dict,
) -> List[str]:
    improvements = []

    if 12 <= score_results['formatting_score'] < 16:
        improvements.append('Add more bullet points and improve section organization')
    if 14 <= score_results['keywords_score'] < 20:
        improvements.append('Include more relevant keywords and technical skills')
    if 14 <= score_results['content_score'] < 20:
        improvements.append('Add more quantifiable achievements and action verbs')
    if 7 <= score_results['skill_validation_score'] < 12:
        unvalidated_count = len(skill_validation_results.get('unvalidated_skills', []))
        improvements.append(f'Validate {unvalidated_count} skill(s) by adding relevant project details')
    if 9 <= score_results['ats_compatibility_score'] < 13:
        improvements.append('Simplify formatting for better ATS compatibility')

    return improvements


def _generate_score_interpretation(overall_score: float) -> str:
    if overall_score >= 90:
        return 'Excellent! Your resume is highly optimized for ATS systems.'
    if overall_score >= 80:
        return 'Great! Your resume should perform well with most ATS systems.'
    if overall_score >= 70:
        return 'Good! Your resume is ATS-friendly with room for minor improvements.'
    if overall_score >= 60:
        return 'Fair. Your resume needs some improvements to be fully ATS-compatible.'
    if overall_score >= 50:
        return 'Below Average. Significant improvements needed for ATS compatibility.'
    return 'Poor. Your resume requires major revisions to pass ATS screening.'
