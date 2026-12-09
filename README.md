# Insurance Policy Explorer

Upload an insurance policy PDF and ask about coverage, exclusions, waiting periods, limits, or claims. Answers refer to the physical PDF page numbers, starting at page 1. The app recognizes common policy types when there is enough evidence and can still search documents it cannot classify.

[Open the live Streamlit app](https://insurance-policy-explorer.streamlit.app/)

## Run in VS Code

Open this folder and select a Python 3.13 interpreter. In the integrated terminal:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use **Try a sample policy** or drag one PDF into the uploader. Try **Policy brief**, **What’s excluded?**, or your own question. The included travel policy is fictional. Source Search works without a key and returns relevant excerpts. The app supports text PDFs up to 25 MB and 150 pages. Scanned pages use English OCR when Tesseract is installed. Install Tesseract locally on macOS with `brew install tesseract`; Streamlit Cloud installs it from `packages.txt`. A warning lists pages whose text may be incomplete.

## Read the code

1. **`policies.py`** reads PDF pages, uses OCR when needed, identifies likely policy type, and makes overlapping LangChain document chunks. TF-IDF ranks the chunks and keeps their page metadata.
2. **`tools.py`** defines the LangChain tools for finding passages and reading a specific page.
3. **`agent.py`** uses LangGraph messages and a ToolNode to run retrieval, return ToolMessages, and check that cited pages came from the tools. In AI mode the model chooses the search and page-reading calls.
4. **`app.py`** handles uploading, per-session document and chat state, and source display. **`checks.py`** tests retrieval, invalid PDFs, and the agent loop with a simulated model.

Run checks with `python checks.py`.

## Enable AI explanations

Enter an OpenAI key in **Answer settings → Enable AI explanations**, then turn on **Use AI explanations**. The app also accepts `OPENAI_API_KEY` from the local environment or Streamlit secrets. `OPENAI_MODEL` is optional. A key entered in the sidebar is held in that browser session on the app server and stays out of the repository. AI mode sends your question and selected policy passages to OpenAI, so use a redacted PDF. Source Search reads the PDF on the app server without calling OpenAI.

Coverage answers are useful for reading the document and identifying what to confirm with an insurer. PDF scan quality, tables, and policy wording can affect extraction and retrieval.
