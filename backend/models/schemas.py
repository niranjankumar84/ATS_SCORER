from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ComponentScores(BaseModel):
    formatting: float
    keywords: float
    content: float
    skill_validation: float
    ats_compatibility: float


class JDComparison(BaseModel):
    match_percentage: float
    semantic_similarity: float
    matched_keywords: List[str]
    missing_keywords: List[str]
    skills_gap: List[str]
    required_skills_matched: List[str] = []
    required_skills_missing: List[str] = []
    preferred_skills_matched: List[str] = []
    preferred_skills_missing: List[str] = []
    experience_required: str = ""
    job_title: str = ""


class SkillValidationDetails(BaseModel):
    validated: List[Dict[str, Any]] = []       # [{'skill': str, 'projects': [str], 'similarity': float}]
    unvalidated: List[str] = []                # ['Flask', 'A/B Testing', ...]
    total: int = 0
    validated_count: int = 0
    validation_pct: float = 0.0


class IssueDetail(BaseModel):
    issue_title: str
    severity_level: str
    ats_impact: str
    explanation: str
    where_it_appears: str
    how_to_fix: str
    action_items: List[str] = []
    example_improvement: str


class PersistenceErrorDetail(BaseModel):
    category: str
    endpoint: str
    http_status: Optional[int] = None
    error_code: Optional[str] = None
    message: str


class AnalysisResponse(BaseModel):
    ATS_score: float
    component_scores: ComponentScores
    issues_summary: List[str]
    detailed_feedback: List[IssueDetail]
    jd_match_analysis: Optional[JDComparison] = None
    skill_validation_details: Optional[SkillValidationDetails] = None

    ats_score: float
    keyword_match: float = 0.0
    missing_keywords: List[str] = []
    matched_keywords: List[str] = []
    suggestions: List[str] = []
    recommendations: List[Dict[str, Any]] = []
    strengths: List[str] = []
    critical_issues: List[str] = []
    skills: List[str] = []
    jd_comparison: Optional[JDComparison] = None
    warnings: List[str] = []
    interpretation: str = ""
    job_title: Optional[str] = None
    analysis_id: Optional[str] = None
    persistence_status: str = "saved"
    persistence_error: Optional[PersistenceErrorDetail] = None
