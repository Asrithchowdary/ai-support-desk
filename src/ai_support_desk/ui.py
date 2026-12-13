import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("AI Support Desk")

if st.button("Check backend"):
    try:
        r = httpx.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        st.success(f"Backend says: {r.json()}")
    except httpx.HTTPError as e:
        st.error(f"Backend unreachable: {e}")