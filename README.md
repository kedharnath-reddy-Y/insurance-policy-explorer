# Insurance Policy Explorer

Compare two fictional health plans with cited policy search and an in-network outpatient MRI calculator. The sample plans use the format of the [CMS Summary of Benefits and Coverage](https://www.cms.gov/marketplace/health-plans-issuers/summary-benefits-coverage).

## Run in VS Code

Open this folder in VS Code and select a Python 3.13 interpreter. In the terminal:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Policy demo** works without an API key. Search for specialist copays, compare MRI costs with the sample numbers, or switch off sample amounts to see the missing-input response. Expand **Tool calls and sources** to inspect what the graph received.

## Enable AI chat

Set `OPENAI_API_KEY` in your environment or create `.streamlit/secrets.toml` locally with:

```toml
OPENAI_API_KEY = "your-key"
OPENAI_MODEL = "gpt-4o-mini"
```

The secrets file is ignored by Git. For a deployment you own, add the setting in Streamlit's app secrets. Each enabled AI request may use your provider quota. Without a configured key the hosted app runs the policy demo.

## Follow the code

1. **`data/plans.json`** has the fictional plan facts. The same facts drive the readable policy sections and the calculator.
2. **`policies.py`** makes one LangChain document per section and ranks matching sections with an in-memory TF-IDF index. It returns the source label and text together.
3. **`tools.py`** has the selected-plan policy search and the cost calculator. The calculator requires the same negotiated allowed amount for both plans, both remaining deductibles and out-of-pocket limits, in-network status, and prior authorization. It returns an estimate for one covered outpatient MRI.
4. **`agent.py`** connects a LangGraph assistant node and a ToolNode using MessagesState. In the key-free demo, the workflow selects the tools. In AI chat, the language model selects tools from the conversation, receives ToolMessages, and can ask a follow-up.
5. **`app.py`** is the Streamlit interface. **`checks.py`** verifies retrieval, calculator boundaries, and the message loop without calling an LLM service.

Run local checks with `python checks.py`. The Streamlit deployment uses `main`, `app.py`, and Python 3.13.
