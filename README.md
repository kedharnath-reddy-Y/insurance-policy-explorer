# Insurance Policy Explorer

Upload an insurance policy and ask the AI to explain it, point out restrictive terms, or walk through a hypothetical claim. It checks retrieved wording across the document and cites the physical PDF pages so you can verify the answer.

[Open the hosted Streamlit app](https://insurance-policy-explorer.streamlit.app/)

## Try it

Upload a redacted PDF or click **Try a sample policy**. Add a Groq or OpenAI API key under **AI connection** if the host has not configured one. The visiting user can enter a key for their session. An app owner can configure `GROQ_API_KEY` or `OPENAI_API_KEY` in [Streamlit Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) to enable AI for visitors, whose requests then use that key's quota. AI analysis sends the question and selected policy passages to the selected provider.

- **Summarize policy** explains the main coverage and conditions.
- **Review fine print** looks for exclusions, sublimits, optional benefits, and conditions worth checking.
- **What could block a claim?** reviews the claims process and concrete failure scenarios.
- Ask follow-up questions. The newest exchange appears first. Open **Source excerpts** or **View policy pages** to review the wording.

PDFs can be up to 25 MB and 150 pages. English OCR requires Tesseract. The app warns when some pages were unreadable. It looks for easy-to-miss conditions in the text. The viewer shows the original formatting.

## Run in VS Code

Use Python 3.13 and run:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python checks.py
python -m streamlit run app.py
```

For local scans on macOS, install Tesseract with `brew install tesseract`. Streamlit Cloud loads it from `packages.txt`. Locally, the app also reads `GROQ_API_KEY` or `OPENAI_API_KEY` from the environment or `.streamlit/secrets.toml`. `GROQ_MODEL` and `OPENAI_MODEL` are optional. The secrets file is ignored by Git.

## Read the code

1. **`policies.py`** reads the PDF, extracts or OCRs the text by page, and indexes overlapping LangChain document chunks.
2. **`tools.py`** defines LangChain tools for a broad review, a targeted search, and reading a specific page. Short policies fit in the review context. For long policies, retrieval selects excerpts across six topics.
3. **`agent.py`** runs the LangGraph tool loop. The model chooses the tools, reads their results, and explains what they mean for the question. The app checks that cited pages came from the tools.
4. **`app.py`** handles uploads, the page viewer, tool progress, and the newest-first conversation. **`checks.py`** tests retrieval and agent behavior with a simulated model.

The included sample is fictional. The assistant explains document wording and points out uncertainty. It cannot determine how an insurer will decide a real claim.
