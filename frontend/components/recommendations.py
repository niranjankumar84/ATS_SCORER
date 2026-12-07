from typing import Any, Dict

import streamlit as st


def display_recommendations(analysis: Dict[str, Any]) -> None:
    recs = analysis.get("recommendations") or []
    suggestions = analysis.get("suggestions") or []
    if not recs and not suggestions:
        return

    st.markdown("### 💡 Recommendations")
    if recs:
        for rec in recs:
            icon = rec.get("priority_icon", "•")
            label = rec.get("priority_label", "")
            title = rec.get("title", "")
            desc = rec.get("description", "")
            with st.expander(f"{icon} [{label}] {title}", expanded=False):
                if desc:
                    st.markdown(desc)
                for item in rec.get("action_items") or []:
                    st.markdown(f"- {item}")
    else:
        for suggestion in suggestions:
            st.markdown(f"- {suggestion}")
