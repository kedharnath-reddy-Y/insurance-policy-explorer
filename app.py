import hashlib
import os
from pathlib import Path

import streamlit as st

from agent import ai_answer, source_answer
from policies import MAX_MB, MAX_PAGES, PolicyIndex, read_pdf, render_policy_page

st.set_page_config(page_title="Insurance Policy Explorer", page_icon="📄", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer {max-width: 1150px; padding-top: 2.7rem;}
[data-testid="stFileUploaderDropzone"] {
  background: light-dark(#F3F5EA, #202D26); border: 1px dashed light-dark(#7A907B, #688973);
  border-radius: 12px; min-height: 112px;
}
[data-testid="stChatMessage"] {
  background: light-dark(#FFFDF7, #19241E); border: 1px solid light-dark(#DCE1D2, #344A3E); border-radius: 14px;
}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
.policy-hero {
  padding: clamp(1.35rem, 4vw, 2.6rem); margin-bottom: 1rem;
  border: 1px solid light-dark(#D9DFCB, #385145); border-left: 5px solid light-dark(#28604A, #91C9A5);
  border-radius: 16px; background: light-dark(#E9EDDD, #202F27); color: light-dark(#1D2C22, #E6EFE8);
}
.policy-hero h1 {
  color: light-dark(#173C2B, #E1F1E5); margin: 0; padding: 0; font-family: Georgia, serif;
  font-size: clamp(1.85rem, 5vw, 3.1rem); font-weight: 500; letter-spacing: -.025em;
}
.policy-hero p {color: light-dark(#405446, #B6CDC0); margin: .55rem 0 0;}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<header class="policy-hero">
  <h1>Insurance Policy Explorer</h1>
  <p>Upload a policy. Get plain-language answers with the PDF page behind each one.</p>
</header>
""", unsafe_allow_html=True)


def configured(name):
    try:
        return os.getenv(name) or st.secrets.get(name)
    except FileNotFoundError:
        return os.getenv(name)


def show_answer(turn):
    st.markdown(turn["answer"].replace("$", r"\$"))
    if turn.get("note"):
        st.caption(turn["note"])
    if turn["sources"]:
        with st.expander("Source excerpts"):
            seen = set()
            for source in turn["sources"]:
                key = (source["page"], source["text"])
                if key not in seen:
                    st.markdown(f'**PDF page {source["page"]}**')
                    st.text(source["text"])
                    seen.add(key)


@st.dialog("Policy pages", width="large")
def view_policy_pages(pdf, index, count):
    page = st.selectbox("PDF page", range(1, count + 1))
    with st.container(height=480, border=False):
        try:
            image = render_policy_page(pdf, page)
        except (RuntimeError, OSError, ValueError):
            st.text(index.pages.get(page, "This page could not be displayed."))
        else:
            st.image(image, width="stretch")
    with st.expander("Copy extracted text"):
        with st.container(height=230, border=False):
            st.text(index.pages.get(page, "No text was extracted from this page."))


def load_document(pdf):
    fingerprint = hashlib.sha256(pdf).hexdigest()
    if st.session_state.get("fingerprint") != fingerprint:
        st.session_state.pop("document", None)
        st.session_state.pop("fingerprint", None)
        st.session_state.turns = []
        with st.spinner("Reading and indexing the policy pages…"):
            pages, count, scans, unreadable = read_pdf(pdf)
            index = PolicyIndex(pages)
        st.session_state.document = (index, count, scans, unreadable)
        st.session_state.fingerprint = fingerprint
    return st.session_state.document


def activate_ai_for_session_key():
    st.session_state.policy_ai_enabled = bool(
        st.session_state.policy_openai_key.strip() or configured("OPENAI_API_KEY")
    )


with st.sidebar:
    st.subheader("Answer settings")
    with st.expander("Enable AI explanations"):
        session_key = st.text_input("OpenAI API key (optional)", type="password",
                                    key="policy_openai_key", on_change=activate_ai_for_session_key)
        st.caption("A session key is cleared when you remove it or end this browser session.")
    key = session_key.strip() or configured("OPENAI_API_KEY")
    if "policy_ai_enabled" not in st.session_state:
        st.session_state.policy_ai_enabled = bool(key)
    use_ai = st.toggle("Use AI explanations", disabled=not key, key="policy_ai_enabled") and bool(key)
    if use_ai:
        st.caption("Your questions and selected passages are sent to OpenAI. Use a redacted PDF.")
    else:
        st.caption("Ask for a policy overview or a specific clause. Enable AI explanations for plain-language summaries.")
    if st.button("Clear conversation"):
        st.session_state.turns = []

left, right = st.columns([1.0, 1.75], gap="large")

with left:
    with st.container(border=True):
        st.subheader("Your policy")
        upload = st.file_uploader("Drag and drop a policy PDF", type=["pdf"],
                                  max_upload_size=MAX_MB)
        st.caption(f"One PDF · up to {MAX_MB} MB and {MAX_PAGES} pages. English OCR is available for scans.")
        if upload:
            st.session_state.sample = False
        elif st.button("Try a sample policy", type="secondary"):
            st.session_state.sample = True

    if upload:
        name, pdf = upload.name, upload.getvalue()
    elif st.session_state.get("sample"):
        name = "Example travel insurance.pdf"
        pdf = (Path(__file__).parent / "data" / "example-policy.pdf").read_bytes()
    else:
        st.session_state.pop("document", None)
        st.session_state.pop("fingerprint", None)
        st.session_state.turns = []
        with right:
            with st.container(border=True):
                st.subheader("Ask about your policy")
                st.write("Upload a PDF to check what it covers, what it excludes, and how to make a claim.")
        st.stop()

    try:
        index, count, scans, unreadable = load_document(pdf)
    except (ValueError, RuntimeError, OSError) as error:
        st.error(str(error))
        st.stop()
    with st.container(border=True):
        st.subheader("Document overview")
        st.text(name)
        st.write(index.policy_type)
        st.caption(f"{len(index.pages)} of {count} pages indexed · {len(scans)} read with OCR")
        if unreadable:
            pages = ", ".join(str(page) for page in unreadable[:12])
            st.warning(f"Text may be incomplete on PDF pages {pages}" +
                       (" and others." if len(unreadable) > 12 else "."))
        if st.button("View policy pages", width="stretch"):
            view_policy_pages(pdf, index, count)

with right:
    st.subheader("Ask about your policy")
    if not use_ai:
        st.caption("Answers from your PDF · page citations included")
    a, b, c = st.columns(3)
    brief = a.button("Policy brief", width="stretch")
    exclusions = b.button("What’s excluded?", width="stretch")
    claims = c.button("How do I claim?", width="stretch")
    question = st.chat_input("Ask a question about this PDF", max_chars=800)
    if brief:
        question = "Summarize the coverage, exclusions, costs and limits, and claims process."
    elif exclusions:
        question = "What does the policy exclude? Include limitations and waiting periods."
    elif claims:
        question = "How do I file a claim? Include the notice deadline and required documents."

    turns = st.session_state.turns
    for turn in turns:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            show_answer(turn)

    if question and question.strip():
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Checking the policy…"):
                answer, sources, note = None, [], ""
                if use_ai:
                    try:
                        model = configured("OPENAI_MODEL") or "gpt-4o-mini"
                        answer, sources = ai_answer(index, question, turns, key, model)
                    except Exception:
                        note = "AI explanations are unavailable. Showing the policy excerpts instead."
                    if not answer and not note:
                        note = "The AI reply did not have verifiable page citations. Here are the policy excerpts."
                if not answer:
                    answer, sources = source_answer(index, question, overview=brief, history=turns)
            turn = {"question": question, "answer": answer, "sources": sources, "note": note}
            turns.append(turn)
            show_answer(turn)
