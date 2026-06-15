"""
EUIPO FAQ Chatbot — Streamlit frontend.

Arranca primero el servicio (interface/service.py) y luego:
  streamlit run interface/streamlit_app.py
"""
from __future__ import annotations

import requests
import streamlit as st

# --- Config ---
st.set_page_config(
    page_title="EUIPO FAQ Chatbot v2",
    page_icon="⚖️",
    layout="wide",
)

DEFAULT_API = "http://127.0.0.1:8020"

# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API
if "faqs" not in st.session_state:
    st.session_state.faqs = []
if "prefill" not in st.session_state:
    st.session_state.prefill = ""


# --- Helpers ---
def score_color(v: float, threshold: float = 0.75) -> str:
    if v >= threshold:
        return "green"
    if v >= threshold * 0.85:
        return "orange"
    return "red"


@st.cache_data(show_spinner=False, ttl=300)
def fetch_faqs(api_url: str) -> list[dict]:
    r = requests.get(f"{api_url}/faqs", timeout=10)
    r.raise_for_status()
    return r.json().get("faqs", [])


def ask(api_url: str, query: str) -> dict:
    r = requests.post(
        f"{api_url}/ask",
        json={"query": query, "top_k": 3, "max_new_tokens": 512},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def render_suggestions(suggestions: list[dict]) -> None:
    if not suggestions:
        return
    st.caption("Most related FAQs:")
    for s in suggestions:
        st.markdown(f"- {s['faq_question']} *(score: {s['retriever_score']})*")


def render_offtopic(payload: dict) -> None:
    """Mensaxe (azul) para consultas fóra de ámbito, co score do recuperador debaixo."""
    message = payload.get("message", "Your question seems to be outside the scope of this assistant.")
    ret = payload.get("retriever") or {}
    if ret.get("score") is not None:
        message = f"{message}\n\n**Retriever similarity:** {ret['score']:.3f} / threshold {ret.get('threshold')}"
    st.info(message)


# --- Sidebar ---
with st.sidebar:
    st.title("⚖️ EUIPO FAQ Chatbot")
    st.caption("Prototype v2 · Generative + ST Verifier")

    st.divider()

    try:
        faqs = fetch_faqs(st.session_state.api_url)
        st.session_state.faqs = faqs
    except Exception as exc:
        st.error(f"Could not load FAQs: {exc}")
        faqs = []

    st.divider()
    st.markdown(f"**FAQ Catalog** — {len(faqs)} entries")

    faq_filter = st.text_input("Filter FAQs", placeholder="Type to search…", label_visibility="collapsed")
    filtered = [f for f in faqs if faq_filter.lower() in f["question"].lower()] if faq_filter else faqs

    if filtered:
        for faq in filtered[:80]:
            cat_label = f"  ·  *{faq['category']}*" if faq.get("category") else ""
            with st.expander(faq["question"][:90] + ("…" if len(faq["question"]) > 90 else ""), expanded=False):
                st.caption(f"ID: {faq['faq_id']}{cat_label}")
                st.write(faq["answer"][:300] + ("…" if len(faq["answer"]) > 300 else ""))
                if st.button("Ask this FAQ", key=f"faq_{faq['faq_id']}"):
                    st.session_state.prefill = faq["question"]
                    st.rerun()
        if len(filtered) > 80:
            st.caption(f"Showing 80 of {len(filtered)}. Narrow your filter.")
    else:
        st.caption("No FAQs match your filter.")

    st.divider()
    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()


# --- Main chat area ---
st.header("Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        meta = msg.get("meta")
        status = meta.get("status", "") if meta else ""

        if status == "no_faq_match":
            render_offtopic(meta)
            continue

        st.write(msg["content"])

        if status == "low_confidence":
            st.warning("Low confidence — verifier score below threshold.")
            render_suggestions(meta.get("suggestions", []))
            verif = meta.get("verifier") or {}
            if verif.get("score") is not None:
                vs = verif["score"]
                thr = verif.get("threshold") or 0.80
                vc = score_color(vs, thr)
                st.markdown(f"**Verifier similarity:** :{vc}[{vs:.3f}] / threshold {thr}")
                st.progress(min(max(vs, 0.0), 1.0))

        elif meta:
            faq = meta.get("matched_faq", {})
            verif = meta.get("verifier") or {}
            with st.expander("Details", expanded=False):
                cols = st.columns([3, 1])
                with cols[0]:
                    st.markdown(f"**Matched FAQ:** {faq.get('faq_question', '—')}")
                with cols[1]:
                    ret_score = faq.get("retriever_score", 0)
                    color = score_color(ret_score, 0.50)
                    st.markdown(f"**Retriever:** :{color}[{ret_score:.3f}]")
                if verif.get("score") is not None:
                    vs = verif["score"]
                    thr = verif.get("threshold") or 0.80
                    vc = score_color(vs, thr)
                    st.markdown(f"**Verifier similarity:** :{vc}[{vs:.3f}] / threshold {thr}")
                    st.progress(min(max(vs, 0.0), 1.0))


# --- Chat input ---
prefill_val = st.session_state.prefill
st.session_state.prefill = ""

user_input = st.chat_input("Ask about trademarks, designs, fees…")
query = user_input or (prefill_val if prefill_val else None)

if query:
    st.session_state.messages.append({"role": "user", "content": query, "meta": None})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Generating answer…"):
            try:
                data = ask(st.session_state.api_url, query)
            except Exception as exc:
                st.error(f"Could not reach the service: {exc}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ Service error: {exc}",
                    "meta": None,
                })
                st.stop()

        status = data.get("status", "")

        if status == "no_faq_match":
            msg_content = data.get("message", "Your question seems to be outside the scope of this assistant.")
            render_offtopic(data)

        elif status == "low_confidence":
            msg_content = data.get("message", "Low confidence.")
            st.warning(msg_content)
            render_suggestions(data.get("suggestions", []))
            verif = data.get("verifier") or {}
            if verif.get("score") is not None:
                vs = verif["score"]
                thr = verif.get("threshold") or 0.80
                vc = score_color(vs, thr)
                st.markdown(f"**Verifier similarity:** :{vc}[{vs:.3f}] / threshold {thr}")
                st.progress(min(max(vs, 0.0), 1.0))

        else:
            msg_content = data.get("final_answer", "")
            st.write(msg_content)

            faq = data.get("matched_faq", {})
            verif = data.get("verifier") or {}
            with st.expander("Details", expanded=True):
                cols = st.columns([3, 1])
                with cols[0]:
                    st.markdown(f"**Matched FAQ:** {faq.get('faq_question', '—')}")
                with cols[1]:
                    ret_score = faq.get("retriever_score", 0)
                    color = score_color(ret_score, 0.50)
                    st.markdown(f"**Retriever:** :{color}[{ret_score:.3f}]")
                if verif.get("score") is not None:
                    vs = verif["score"]
                    thr = verif.get("threshold") or 0.80
                    vc = score_color(vs, thr)
                    st.markdown(f"**Verifier similarity:** :{vc}[{vs:.3f}] / threshold {thr}")
                    st.progress(min(max(vs, 0.0), 1.0))

        st.session_state.messages.append({
            "role": "assistant",
            "content": msg_content,
            "meta": data,
        })

    if prefill_val:
        st.rerun()
