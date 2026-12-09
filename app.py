import json
import os

import streamlit as st
from langchain_core.messages import HumanMessage, ToolMessage

from agent import ai_graph, demo_graph
from policies import DOCUMENTS

SAMPLE = {
    "allowed_amount": 1200.0,
    "cedar_deductible_left": 500.0,
    "harbor_deductible_left": 200.0,
    "cedar_max_left": 3000.0,
    "harbor_max_left": 4000.0,
    "authorized": True,
}

st.set_page_config(page_title="Insurance Policy Explorer", page_icon="📄")
st.title("Insurance Policy Explorer")
st.caption("Compare two fictional health plans. Use sample values and leave out personal information.")


def setting(name):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except FileNotFoundError:
        return None


def show_answer(text):
    st.markdown(text.replace("$", r"\$"))


def show_trace(messages):
    results = [message for message in messages if isinstance(message, ToolMessage)]
    if not results:
        return
    with st.expander("Tool calls and sources"):
        for message in results:
            st.code(message.name, language="text")
            try:
                output = json.loads(message.content)
            except (TypeError, ValueError):
                st.write(message.content)
                continue
            if "sources" in output:
                for item in output["sources"]:
                    st.markdown(f'**{item["source"]}**')
                    show_answer(item["text"])
            else:
                st.json(output, expanded=False)


demo_tab, chat_tab, policies_tab = st.tabs(["Policy demo", "AI chat", "Sample policies"])

with demo_tab:
    task = st.radio("What do you want to do?", ["Find policy clauses", "Compare MRI costs"], horizontal=True)
    if task == "Find policy clauses":
        scope = st.selectbox("Plan", ["Both plans", "Cedar PPO", "Harbor HMO"])
        plan = {"Both plans": "both", "Cedar PPO": "cedar", "Harbor HMO": "harbor"}[scope]
        with st.form("search"):
            question = st.text_input("Question", "What are the specialist visit copays?", max_chars=400)
            submit = st.form_submit_button("Find clauses", type="primary")
        if submit and question.strip():
            graph = demo_graph("search", plan)
            messages = graph.invoke({"messages": [HumanMessage(content=question)]})["messages"]
            show_answer(messages[-1].content)
            show_trace(messages)
    else:
        st.write("Example scenario for one covered, in-network outpatient MRI. All amounts are in USD.")
        use_sample = st.checkbox("Use sample amounts", value=True)
        initial = SAMPLE if use_sample else {}
        suffix = "sample" if use_sample else "blank"
        with st.form(f"mri-{suffix}"):
            fields = [
                ("allowed_amount", "Allowed amount"),
                ("cedar_deductible_left", "Cedar remaining deductible"),
                ("harbor_deductible_left", "Harbor remaining deductible"),
                ("cedar_max_left", "Cedar remaining out-of-pocket maximum"),
                ("harbor_max_left", "Harbor remaining out-of-pocket maximum"),
            ]
            inputs = {}
            for name, label in fields:
                inputs[name] = st.number_input(label, min_value=0.0, step=25.0,
                                               value=initial.get(name), key=f"{suffix}-{name}")
            authorization = st.selectbox("Prior authorization", ["Unknown", "Yes", "No"],
                                         index=1 if use_sample else 0)
            inputs["in_network"] = True
            inputs["authorized"] = {"Unknown": None, "Yes": True, "No": False}[authorization]
            submit = st.form_submit_button("Compare costs", type="primary")
        if submit:
            graph = demo_graph("mri", inputs=inputs)
            messages = graph.invoke({"messages": [HumanMessage(content="Compare MRI costs.")]})["messages"]
            show_answer(messages[-1].content)
            show_trace(messages)

with chat_tab:
    api_key = setting("OPENAI_API_KEY")
    if not api_key:
        st.info("Use the Policy demo without a key. To enable free-form AI chat, set OPENAI_API_KEY in your local environment or in this app's Streamlit secrets.")
    else:
        if "insurance_turns" not in st.session_state:
            st.session_state.insurance_turns = []
        if st.button("Clear chat"):
            st.session_state.insurance_turns = []
        for turn in st.session_state.insurance_turns:
            with st.chat_message("user"):
                st.write(turn[0].content)
            with st.chat_message("assistant"):
                show_answer(turn[-1].content)
                show_trace(turn)

        prompt = st.chat_input("Ask about either plan", max_chars=700)
        if prompt:
            current = HumanMessage(content=prompt)
            history = []
            for turn in st.session_state.insurance_turns[-3:]:
                history.extend(turn)
            with st.chat_message("user"):
                st.write(prompt)
            with st.chat_message("assistant"):
                try:
                    model = setting("OPENAI_MODEL") or "gpt-4o-mini"
                    graph = ai_graph(api_key, model)
                    with st.spinner("Checking the policy tools…"):
                        messages = graph.invoke(
                            {"messages": history + [current]}, config={"recursion_limit": 10}
                        )["messages"]
                except Exception as error:
                    st.error(f"AI chat could not finish ({type(error).__name__}). Check the model configuration or use the Policy demo.")
                else:
                    turn = messages[len(history):]
                    st.session_state.insurance_turns.append(turn)
                    show_answer(turn[-1].content)
                    show_trace(turn)

with policies_tab:
    for doc in DOCUMENTS:
        with st.expander(doc.metadata["source"]):
            show_answer(doc.page_content)
    st.caption("The fictional examples use the format of the [CMS Summary of Benefits and Coverage](https://www.cms.gov/marketplace/health-plans-issuers/summary-benefits-coverage).")
