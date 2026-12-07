from pathlib import Path
import sys

import streamlit as st

# Put the repo root on sys.path so `from frontend.views import ...` resolves
# regardless of the directory streamlit was launched from.
sys.path.insert(0, str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="ATS Resume Scorer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

_AUTH_KEYS = ("access_token", "refresh_token", "user_id", "user_email")
_USER_DATA_KEYS = (
    "scorer_analysis",
    "scorer_pdf_bytes",
    "scorer_filename",
    "history_selected_id",
    "history_pdf_cache",
    "oauth_flow",
)


def _clear_user_session(keep_error: bool = False) -> None:
    for k in _AUTH_KEYS:
        st.session_state[k] = None
    for k in _USER_DATA_KEYS:
        st.session_state.pop(k, None)
    if not keep_error:
        st.session_state.auth_error = None


def _set_authenticated_session(result: dict) -> None:
    _clear_user_session(keep_error=False)
    st.session_state.access_token = result["access_token"]
    st.session_state.refresh_token = result["refresh_token"]
    st.session_state.user_id = result["user_id"]
    st.session_state.user_email = result["email"]


for key, default in [
    ("access_token", None),
    ("refresh_token", None),
    ("user_id", None),
    ("user_email", None),
    ("auth_error", None),
    ("auth_info", None),
    ("current_view", "landing"),
]:
    if key not in st.session_state:
        st.session_state[key] = default

from frontend.services import supabase_client  # noqa: E402

# Handle Google OAuth redirect callbacks (both ?error=... and ?code=...)
if not st.session_state.access_token and ("error" in st.query_params or "code" in st.query_params):
    if "error" in st.query_params:
        err_desc = st.query_params.get("error_description") or st.query_params.get("error")
        st.query_params.clear()
        st.session_state.pop("oauth_flow", None)
        st.session_state.auth_error = f"Google sign-in cancelled or failed: {err_desc}"
    elif "code" in st.query_params:
        auth_code = st.query_params["code"]
        st.query_params.clear()
        cached_verifier = (st.session_state.get("oauth_flow") or {}).get("code_verifier")
        result = supabase_client.exchange_code_for_session(
            auth_code,
            code_verifier=cached_verifier,
        )
        st.session_state.pop("oauth_flow", None)
        if "error" in result:
            st.session_state.auth_error = f"Google sign-in failed: {result['error']}"
        else:
            _set_authenticated_session(result)
            st.rerun()

# Proactively refresh expired/expiring access tokens using refresh_token
if st.session_state.access_token and supabase_client.is_token_expired(st.session_state.access_token):
    if st.session_state.refresh_token:
        refreshed = supabase_client.refresh_session(st.session_state.refresh_token)
        if "error" in refreshed:
            _clear_user_session(keep_error=True)
            st.session_state.auth_error = "Your session has expired. Please sign in again."
            st.rerun()
        else:
            st.session_state.access_token = refreshed["access_token"]
            st.session_state.refresh_token = refreshed["refresh_token"]
            st.session_state.user_id = refreshed["user_id"]
            st.session_state.user_email = refreshed["email"]
    else:
        _clear_user_session(keep_error=True)
        st.session_state.auth_error = "Your session has expired. Please sign in again."
        st.rerun()


def load_css() -> str:
    try:
        css_path = Path(__file__).parent / 'assets' / 'styles.css'
        with open(css_path, 'r') as f:
            return f'<style>{f.read()}</style>'
    except FileNotFoundError:
        return ''


st.markdown(load_css(), unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Navigation")

    if st.button("🏠 Home", use_container_width=True):
        st.session_state.current_view = 'landing'
        st.rerun()

    if st.button("🎯 ATS Scorer", use_container_width=True):
        st.session_state.current_view = 'scorer'
        st.rerun()

    if st.button("📊 History", use_container_width=True):
        st.session_state.current_view = 'history'
        st.rerun()

    if st.button("📚 Resources", use_container_width=True):
        st.session_state.current_view = 'resources'
        st.rerun()

    st.markdown("---")
    st.markdown("### 👤 Account")

    if st.session_state.access_token:
        st.caption(f"Signed in as **{st.session_state.user_email}**")
        if st.button("Sign out", use_container_width=True):
            supabase_client.sign_out(st.session_state.access_token)
            _clear_user_session()
            st.rerun()
    else:
        if st.session_state.auth_error:
            st.error(st.session_state.auth_error)
            st.session_state.auth_error = None
        if st.session_state.auth_info:
            st.info(st.session_state.auth_info)
            st.session_state.auth_info = None

        tab_in, tab_up = st.tabs(["Sign in", "Sign up"])

        with tab_in:
            with st.form("signin_form", clear_on_submit=False):
                email = st.text_input("Email", key="signin_email")
                password = st.text_input("Password", type="password", key="signin_pw")
                submitted = st.form_submit_button("Sign in", use_container_width=True)
            if submitted:
                result = supabase_client.sign_in_with_password(email, password)
                if "error" in result:
                    st.session_state.auth_error = result["error"]
                else:
                    _set_authenticated_session(result)
                st.rerun()

        with tab_up:
            with st.form("signup_form", clear_on_submit=False):
                email_up = st.text_input("Email", key="signup_email")
                password_up = st.text_input("Password (min 6 chars)", type="password", key="signup_pw")
                submitted_up = st.form_submit_button("Create account", use_container_width=True)
            if submitted_up:
                result = supabase_client.sign_up_with_password(email_up, password_up)
                if "error" in result:
                    st.session_state.auth_error = result["error"]
                elif result.get("pending_confirmation"):
                    st.session_state.auth_info = (
                        f"Check your inbox — confirmation email sent to {result['email']}."
                    )
                else:
                    _set_authenticated_session(result)
                st.rerun()

        st.markdown(
            "<div style='text-align:center; margin: 8px 0; color:#94a3b8;'>or</div>",
            unsafe_allow_html=True,
        )

        if "oauth_flow" not in st.session_state or not st.session_state.oauth_flow:
            st.session_state.oauth_flow = supabase_client.google_oauth_url()

        oauth = st.session_state.oauth_flow
        if "error" in oauth:
            st.caption(f"Google sign-in unavailable: {oauth['error']}")
        else:
            st.link_button(
                "Continue with Google",
                url=oauth["url"],
                use_container_width=True,
            )

if st.session_state.current_view == 'landing':
    from frontend.views import landing
    landing.render()
elif st.session_state.current_view == 'scorer':
    from frontend.views import scorer
    scorer.render()
elif st.session_state.current_view == 'history':
    from frontend.views import history
    history.render()
elif st.session_state.current_view == 'resources':
    from frontend.views import resources
    resources.render()
