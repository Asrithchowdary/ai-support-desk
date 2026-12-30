import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("AI Support Desk")

with st.sidebar:
    if st.button("Check backend"):
        try:
            r = httpx.get(f"{API_URL}/health", timeout=5)
            r.raise_for_status()
            st.success("Backend is up")
        except httpx.HTTPError as e:
            st.error(f"Backend unreachable: {e}")

st.subheader("Process an email")
with st.form("email_form"):
    subject = st.text_input("Subject")
    body = st.text_area("Body", height=160)
    submitted = st.form_submit_button("Process")

if submitted:
    if not body.strip():
        st.warning("Please enter the email body.")
    else:
        try:
            with st.spinner("Processing. The first call loads the models and can take a minute."):
                r = httpx.post(
                    f"{API_URL}/emails/process",
                    json={"subject": subject, "body": body},
                    timeout=300,
                )
            if r.status_code == 503:
                st.error(r.json()["detail"])
            else:
                r.raise_for_status()
                result = r.json()
                if result["keep"]:
                    st.success("Kept: goes to the support queue")
                else:
                    st.warning("Filtered out: spam or unrelated")
                if result.get("summary"):
                    st.info(f"**In short:** {result['summary']}")
                original, english = st.columns(2)
                original.markdown("**Original**")
                original.write(f"{subject}. {body}" if subject else body)
                english.markdown("**English (full text)**")
                english.write(result["english_text"])
                st.caption(
                    f"Language {result['language']} ({result['language_score']:.2f}) · "
                    f"translated by {result.get('translator') or 'n/a'} · "
                    f"label: {result['label']} ({result['label_score']:.2f})"
                )
        except httpx.HTTPError as e:
            st.error(f"Request failed: {e}")