import requests
import streamlit as st

from frontend.components.dashboard import display_results_dashboard
from frontend.services import api_client, supabase_client


def _show_backend_error(exc: Exception) -> None:
    st.error(api_client.extract_error_detail(exc))


def _ensure_fresh_token():
    token = st.session_state.get("access_token")
    if not token:
        return None
    if supabase_client.is_token_expired(token):
        refresh_token = st.session_state.get("refresh_token")
        if not refresh_token:
            return None
        refreshed = supabase_client.refresh_session(refresh_token)
        if "error" not in refreshed:
            st.session_state["access_token"] = refreshed["access_token"]
            st.session_state["refresh_token"] = refreshed["refresh_token"]
            st.session_state["user_id"] = refreshed.get("user_id", st.session_state.get("user_id"))
            st.session_state["user_email"] = refreshed.get("email", st.session_state.get("user_email"))
            return refreshed["access_token"]
        return None
    return token


def render() -> None:
    st.title("📊 Analysis History")
    st.markdown("Past analyses saved against your account.")

    access_token = _ensure_fresh_token()
    if not access_token:
        st.warning("⚠️ Sign in from the sidebar to view your history.")
        return

    try:
        history = api_client.get_history(access_token)
    except requests.RequestException as exc:
        _show_backend_error(exc)
        return

    if not history:
        st.info("No analyses yet for this account. Run a scoring on the ATS Scorer page first.")
        if st.button("🎯 Go to ATS Scorer"):
            st.session_state.current_view = "scorer"
            st.rerun()
        return

    st.markdown(f"**Total analyses:** {len(history)}")
    st.markdown("---")

    pdf_cache = st.session_state.setdefault("history_pdf_cache", {})

    for idx, entry in enumerate(history):
        entry_id = str(entry.get("id") or idx)
        filename = entry.get("filename", "resume")
        job_title = entry.get("job_title", "")
        ats_score = float(entry.get("ats_score") or 0)
        created_at = entry.get("created_at", "")
        analysis = entry.get("analysis_result", {}) or {}

        component_scores = analysis.get("component_scores", {}) or {}
        jd_comparison = analysis.get("jd_comparison") or analysis.get("jd_match_analysis")

        title_suffix = f" ({job_title})" if job_title else ""
        with st.expander(f"📄 {filename}{title_suffix} — Score: {ats_score:.0f}/100 — {created_at}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Overall", f"{ats_score:.0f}/100")
                st.metric("Formatting", f"{float(component_scores.get('formatting') or 0):.0f}/20")
            with c2:
                st.metric("Keywords", f"{float(component_scores.get('keywords') or 0):.0f}/25")
                st.metric("Content", f"{float(component_scores.get('content') or 0):.0f}/25")
            with c3:
                st.metric("Skill Validation", f"{float(component_scores.get('skill_validation') or 0):.0f}/15")
                st.metric("ATS Compatibility", f"{float(component_scores.get('ats_compatibility') or 0):.0f}/15")

            if jd_comparison:
                st.markdown(f"**JD Match:** {float(jd_comparison.get('match_percentage') or 0):.0f}%")

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("👁️ View Full Report", key=f"view_{entry_id}_{idx}"):
                    if st.session_state.get("history_selected_id") == entry_id:
                        st.session_state.pop("history_selected_id", None)
                    else:
                        st.session_state["history_selected_id"] = entry_id
                    st.rerun()

            with b2:
                if entry.get("id"):
                    if st.button("📑 Generate PDF", key=f"pdf_btn_{entry_id}_{idx}"):
                        try:
                            with st.spinner("Generating PDF..."):
                                pdf_cache[entry_id] = api_client.get_history_pdf(entry_id, access_token)
                        except requests.RequestException as exc:
                            _show_backend_error(exc)
                    if entry_id in pdf_cache:
                        st.download_button(
                            "⬇️ Download PDF",
                            data=pdf_cache[entry_id],
                            file_name=f"ats_report_{entry_id}.pdf",
                            mime="application/pdf",
                            key=f"dl_{entry_id}_{idx}",
                        )

            with b3:
                if entry.get("id"):
                    if st.button("🗑️ Delete", key=f"delete_{entry_id}_{idx}"):
                        try:
                            api_client.delete_history_entry(entry_id, access_token)
                            pdf_cache.pop(entry_id, None)
                            if st.session_state.get("history_selected_id") == entry_id:
                                st.session_state.pop("history_selected_id", None)
                            st.success("Deleted.")
                            st.rerun()
                        except requests.RequestException as exc:
                            _show_backend_error(exc)

            if st.session_state.get("history_selected_id") == entry_id and analysis:
                st.markdown("---")
                display_results_dashboard(analysis)
