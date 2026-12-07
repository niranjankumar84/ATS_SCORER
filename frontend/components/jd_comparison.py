from typing import Any, Dict, Optional

import streamlit as st


def display_jd_comparison(jd_comparison: Optional[Dict[str, Any]]) -> None:
    if not jd_comparison:
        return

    st.markdown("### 🎯 Job Description Match")

    job_title = (jd_comparison.get("job_title") or "").strip()
    exp_req = (jd_comparison.get("experience_required") or "").strip()
    if job_title or exp_req:
        meta_parts = []
        if job_title:
            meta_parts.append(f"**Target Role:** {job_title}")
        if exp_req:
            meta_parts.append(f"**Experience Required:** {exp_req}")
        st.caption(" | ".join(meta_parts))

    match_pct = float(jd_comparison.get("match_percentage") or 0)
    semantic = float(jd_comparison.get("semantic_similarity") or 0)
    matched = jd_comparison.get("matched_keywords", []) or []
    missing = jd_comparison.get("missing_keywords", []) or []
    gap = jd_comparison.get("skills_gap", []) or []
    req_matched = jd_comparison.get("required_skills_matched", []) or []
    req_missing = jd_comparison.get("required_skills_missing", []) or []
    pref_matched = jd_comparison.get("preferred_skills_matched", []) or []
    pref_missing = jd_comparison.get("preferred_skills_missing", []) or []

    top_l, top_r = st.columns(2)
    with top_l:
        st.metric("Match Percentage", f"{match_pct:.0f}%")
        st.progress(min(max(match_pct / 100.0, 0.0), 1.0))
        st.metric("Semantic Similarity", f"{semantic * 100:.0f}%")
        st.progress(min(max(semantic, 0.0), 1.0))
    with top_r:
        st.markdown("**✅ Matched keywords**")
        st.markdown(", ".join(matched[:15]) if matched else "_None matched yet_")
        if req_matched or req_missing:
            st.markdown(f"**Required skills matched:** {len(req_matched)} / {len(req_matched) + len(req_missing)}")
        if pref_matched or pref_missing:
            st.markdown(f"**Preferred skills matched:** {len(pref_matched)} / {len(pref_matched) + len(pref_missing)}")

    st.markdown("---")
    bot_l, bot_r = st.columns(2)
    with bot_l:
        st.markdown("**❌ Missing keywords**")
        if missing:
            for kw in missing[:10]:
                st.markdown(f"- {kw}")
        else:
            st.markdown("_All key terms are present!_")
    with bot_r:
        st.markdown("**📊 Skills gap**")
        if gap:
            for skill in gap[:10]:
                st.markdown(f"- {skill}")
        else:
            st.markdown("_No significant skills gap detected_")
