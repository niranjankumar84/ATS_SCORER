import logging
from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from backend.api.auth import AuthContext, get_current_auth
from backend.core.config import MAX_FILE_SIZE_BYTES, MAX_FILE_SIZE_MB, validate_config
from backend.database.supabase_db import (
    DatabaseError,
    delete_analysis,
    get_analysis_by_id,
    get_user_history,
    save_analysis,
)
from backend.models.schemas import (
    AnalysisResponse,
    ComponentScores,
    JDComparison,
    PersistenceErrorDetail,
    SkillValidationDetails,
)
from backend.services.resume_parser import (
    FileParsingError,
    FileValidationError,
    parse_resume_file,
)

logger = logging.getLogger('ats_resume_scorer')

router = APIRouter(prefix='/api/v1', tags=['Analysis'])


_DB_CATEGORY_TO_HTTP_STATUS = {
    'authentication': 401,
    'authorization': 403,
    'schema': 502,
    'network': 503,
    'configuration': 503,
    'database': 503,
}


def _database_http_exception(exc: DatabaseError, api_endpoint: str) -> HTTPException:
    status_code = _DB_CATEGORY_TO_HTTP_STATUS.get(exc.category, 503)
    return HTTPException(
        status_code=status_code,
        detail=exc.to_dict(endpoint_override=f"{api_endpoint} -> {exc.endpoint or '/rest/v1/analyses'}"),
    )


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded file in chunks and reject payloads exceeding max_bytes before OOM."""
    chunks: List[bytes] = []
    total = 0
    chunk_size = 256 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f'Uploaded file exceeds the maximum allowed size of {MAX_FILE_SIZE_MB} MB.',
            )
        chunks.append(chunk)
    return b''.join(chunks)


@router.post('/analyze-resume', response_model=AnalysisResponse)
async def analyze_resume(
    request: Request,
    resume: UploadFile = File(..., description='Resume file — PDF, DOC, or DOCX, max 5 MB'),
    job_description: str = Form('', description='Job description text (optional)'),
    auth: AuthContext = Depends(get_current_auth),
):
    warnings: List[str] = []

    nlp = getattr(request.app.state, 'nlp', None)
    embedder = getattr(request.app.state, 'embedder', None)
    if embedder is None:
        raise HTTPException(status_code=503, detail='ML model not loaded yet — retry shortly.')

    file_bytes = await _read_upload_bounded(resume, MAX_FILE_SIZE_BYTES)
    filename = resume.filename or 'resume'

    try:
        resume_text, _metadata = parse_resume_file(file_bytes, filename)
        logger.info(f"Parsed '{filename}': {len(resume_text)} chars extracted")
    except (FileValidationError, FileParsingError) as exc:
        logger.warning(f"Resume validation/parsing failed for '{filename}': {exc}")
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Unexpected file parsing error: {exc}")
        raise HTTPException(status_code=422, detail='Could not read or parse the resume file.')

    try:
        from backend.services.resume_analyzer import analyze_full_resume
        result = analyze_full_resume(
            resume_text=resume_text,
            nlp=nlp,
            embedder=embedder,
            job_description=job_description,
        )
    except ValueError as exc:
        logger.error(f'Analysis configuration/input error: {exc}')
        raise HTTPException(status_code=502, detail=f'Analysis service error: {exc}')
    except Exception as exc:
        logger.error(f'Full analysis pipeline failed: {exc}')
        raise HTTPException(status_code=500, detail='Analysis pipeline failed due to an internal error.')

    jd_comparison_result = None
    if result.get('jd_comparison'):
        jd_raw = result['jd_comparison']
        jd_comparison_result = JDComparison(
            match_percentage=round(float(jd_raw.get('match_percentage', 0.0)), 1),
            semantic_similarity=round(float(jd_raw.get('semantic_similarity', 0.0)), 3),
            matched_keywords=jd_raw.get('matched_keywords', [])[:20],
            missing_keywords=jd_raw.get('missing_keywords', [])[:15],
            skills_gap=jd_raw.get('skills_gap', [])[:15],
            required_skills_matched=jd_raw.get('required_skills_matched', []),
            required_skills_missing=jd_raw.get('required_skills_missing', []),
            preferred_skills_matched=jd_raw.get('preferred_skills_matched', []),
            preferred_skills_missing=jd_raw.get('preferred_skills_missing', []),
            experience_required=jd_raw.get('experience_required', ''),
            job_title=jd_raw.get('job_title', ''),
        )

    svd_raw = result.get('skill_validation_details') or {}
    skill_val_details = SkillValidationDetails(
        validated=svd_raw.get('validated', []),
        unvalidated=svd_raw.get('unvalidated', []),
        total=svd_raw.get('total', 0),
        validated_count=svd_raw.get('validated_count', 0),
        validation_pct=svd_raw.get('validation_pct', 0.0),
    )

    response = AnalysisResponse(
        ATS_score=result['ats_score'],
        component_scores=ComponentScores(**result['component_scores']),
        issues_summary=result.get('issues_summary', []),
        detailed_feedback=result.get('detailed_feedback', []),
        jd_match_analysis=jd_comparison_result,
        skill_validation_details=skill_val_details,
        ats_score=result['ats_score'],
        keyword_match=jd_comparison_result.match_percentage if jd_comparison_result else 0.0,
        missing_keywords=result.get('missing_keywords', []),
        matched_keywords=result.get('matched_keywords', []),
        suggestions=result.get('suggestions', []),
        recommendations=result.get('recommendations', []),
        strengths=result.get('strengths', []),
        critical_issues=result.get('critical_issues', []),
        skills=list(result.get('skills', [])[:20]),
        jd_comparison=jd_comparison_result,
        warnings=warnings,
        interpretation=result.get('interpretation', ''),
        job_title=result.get('job_title'),
    )

    try:
        saved_id = await save_analysis(
            user_id=auth.user_id,
            filename=filename,
            analysis_result=response.model_dump(),
            access_token=auth.access_token,
        )
        response.analysis_id = saved_id
        response.persistence_status = 'saved'
    except DatabaseError as exc:
        logger.error(
            f'History save failed at POST /api/v1/analyze-resume '
            f'[{exc.category}] HTTP {exc.status_code} code={exc.pg_code}: {exc.message}',
            exc_info=True,
        )
        response.persistence_status = 'failed'
        response.persistence_error = PersistenceErrorDetail(
            **exc.to_dict(endpoint_override=f"POST /api/v1/analyze-resume -> {exc.endpoint or 'POST /rest/v1/analyses'}")
        )
        response.warnings.append(exc.message)
    except Exception as exc:
        logger.error(f'Unexpected history save error at POST /api/v1/analyze-resume: {exc}', exc_info=True)
        response.persistence_status = 'failed'
        response.persistence_error = PersistenceErrorDetail(
            category='database',
            endpoint='POST /api/v1/analyze-resume -> POST /rest/v1/analyses',
            http_status=500,
            error_code=None,
            message='Unexpected server error while saving analysis to history.',
        )
        response.warnings.append('Unexpected server error while saving analysis to history.')

    return response


@router.get('/health')
async def health_check(request: Request):
    """Health check — confirms models are loaded and configuration is valid."""
    nlp_loaded = getattr(request.app.state, 'nlp', None) is not None
    embedder_loaded = getattr(request.app.state, 'embedder', None) is not None
    config_issues = validate_config(strict=False)
    return {
        'status': 'healthy' if (nlp_loaded and embedder_loaded) else 'degraded',
        'nlp_loaded': nlp_loaded,
        'embedder_loaded': embedder_loaded,
        'config_ok': len(config_issues) == 0,
    }


@router.get('/history')
async def get_history(auth: AuthContext = Depends(get_current_auth)):
    """Return the signed-in user's past analyses (identity comes from the JWT)."""
    try:
        return await get_user_history(auth.user_id, access_token=auth.access_token)
    except DatabaseError as exc:
        logger.error(
            f'History fetch failed at GET /api/v1/history [{exc.category}] '
            f'HTTP {exc.status_code} code={exc.pg_code}: {exc.message}',
            exc_info=True,
        )
        raise _database_http_exception(exc, 'GET /api/v1/history')
    except Exception as exc:
        logger.error(f'History fetch unexpected failure: {exc}', exc_info=True)
        raise HTTPException(status_code=500, detail='Could not load analysis history.')


@router.delete('/history/{analysis_id}')
async def delete_history_entry(
    analysis_id: str,
    auth: AuthContext = Depends(get_current_auth),
):
    """Delete one analysis from the signed-in user's history."""
    try:
        success = await delete_analysis(
            analysis_id=analysis_id,
            user_id=auth.user_id,
            access_token=auth.access_token,
        )
        if not success:
            raise HTTPException(status_code=404, detail='Analysis not found or not owned by this user.')
        return {'status': 'deleted', 'id': analysis_id}
    except HTTPException:
        raise
    except DatabaseError as exc:
        logger.error(
            f'History delete failed at DELETE /api/v1/history/{analysis_id} [{exc.category}] '
            f'HTTP {exc.status_code} code={exc.pg_code}: {exc.message}',
            exc_info=True,
        )
        raise _database_http_exception(exc, f'DELETE /api/v1/history/{analysis_id}')
    except Exception as exc:
        logger.error(f'History delete unexpected failure: {exc}', exc_info=True)
        raise HTTPException(status_code=500, detail='Could not delete analysis entry.')


@router.post('/generate-pdf')
async def generate_pdf(
    data: AnalysisResponse,
    auth: AuthContext = Depends(get_current_auth),
):
    from backend.services.pdf_export import generate_combined_pdf
    from backend.services.report_generator import generate_html_reports

    try:
        html_docs = generate_html_reports(data.model_dump())
        pdf_bytes = generate_combined_pdf(html_docs)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=ats_report.pdf"},
        )
    except ImportError as exc:
        logger.error(f'PDF dependency unavailable: {exc}')
        raise HTTPException(status_code=503, detail='PDF export is unavailable on this server.')
    except Exception as exc:
        logger.error(f'Failed to generate PDF: {exc}')
        raise HTTPException(status_code=500, detail='Failed to generate PDF report.')


@router.get('/history/{analysis_id}/pdf')
async def generate_history_pdf(
    analysis_id: str,
    auth: AuthContext = Depends(get_current_auth),
):
    from backend.services.pdf_export import generate_combined_pdf
    from backend.services.report_generator import generate_html_reports

    try:
        entry = await get_analysis_by_id(
            analysis_id=analysis_id,
            user_id=auth.user_id,
            access_token=auth.access_token,
        )
    except DatabaseError as exc:
        logger.error(
            f'History PDF lookup failed at GET /api/v1/history/{analysis_id}/pdf [{exc.category}] '
            f'HTTP {exc.status_code} code={exc.pg_code}: {exc.message}',
            exc_info=True,
        )
        raise _database_http_exception(exc, f'GET /api/v1/history/{analysis_id}/pdf')

    if not entry or not entry.get("analysis_result"):
        raise HTTPException(status_code=404, detail="Analysis not found")

    try:
        html_docs = generate_html_reports(entry["analysis_result"])
        pdf_bytes = generate_combined_pdf(html_docs)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename=ats_report_{analysis_id}.pdf"},
        )
    except ImportError as exc:
        logger.error(f'PDF dependency unavailable: {exc}')
        raise HTTPException(status_code=503, detail='PDF export is unavailable on this server.')
    except Exception as exc:
        logger.error(f'Failed to generate PDF for history: {exc}')
        raise HTTPException(status_code=500, detail='Failed to generate PDF report.')
