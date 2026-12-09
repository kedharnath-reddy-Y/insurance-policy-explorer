import io
import re
import shutil
from contextlib import closing
from threading import Lock
from time import monotonic

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_MB = 25
MAX_PAGES = 150
OCR_LOCK = Lock()

POLICY_TYPES = {
    "Health insurance": ["health insurance", "health plan", "coinsurance", "copayment", "out-of-pocket", "mediclaim", "cashless hospitalization"],
    "Motor insurance": ["motor insurance", "auto insurance", "private car", "insured vehicle", "motor vehicle", "own damage"],
    "Home or property insurance": ["homeowners", "home insurance", "dwelling coverage", "personal property", "building insurance"],
    "Travel insurance": ["travel insurance", "trip cancellation", "trip interruption", "baggage delay", "insured trip"],
    "Life insurance": ["life insurance", "death benefit", "policyholder's death", "sum assured", "term life"],
    "Business or liability insurance": ["commercial general liability", "professional indemnity", "public liability", "business insurance"],
}

TOPICS = {
    "Coverage": "scope of coverage benefits what is covered insured events emergency medical benefits",
    "Exclusions and waiting periods": "general exclusions not covered exclusions applicable to all sections waiting period",
    "Costs and limits": "deductible excess copay premium sum insured maximum benefit limits",
    "Making a claim": "how to file claim written notice of claim proof of loss notify documents deadline claims procedure",
}


def search_text(text):
    words = {"claims": "claim", "claiming": "claim", "notification": "notify",
             "notified": "notify", "copayment": "copay", "copayments": "copay",
             "exclusions": "exclusion", "excluded": "exclusion", "limits": "limit",
             "deductibles": "deductible"}
    return re.sub(r"\b\w+\b", lambda match: words.get(match[0], match[0]), text.lower())


def render_policy_page(pdf, number, scale=1.5):
    import pypdfium2

    with OCR_LOCK:
        with pypdfium2.PdfDocument(pdf) as document:
            with closing(document[number - 1]) as page:
                with closing(page.render(scale=scale)) as bitmap:
                    return bitmap.to_pil().copy()


def scanned_text(pdf, page_index):
    import pytesseract

    image = render_policy_page(pdf, page_index + 1, scale=2.3)
    return pytesseract.image_to_string(image, lang="eng", timeout=8)


def read_pdf(pdf):
    if len(pdf) > MAX_MB * 1024 * 1024:
        raise ValueError(f"Use a PDF smaller than {MAX_MB} MB.")
    try:
        reader = PdfReader(io.BytesIO(pdf))
        if reader.is_encrypted:
            raise ValueError("This PDF is password protected. Upload an unlocked copy.")
        count = len(reader.pages)
    except (PdfReadError, OSError) as error:
        raise ValueError("This file could not be opened as a PDF.") from error
    if count > MAX_PAGES:
        raise ValueError(f"Use a PDF with {MAX_PAGES} pages or fewer.")
    pages, scanned, unreadable = {}, [], []
    can_ocr = bool(shutil.which("tesseract"))
    deadline = monotonic() + 55
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text().strip()
        except (PdfReadError, ValueError, TypeError):
            text = ""
        if len(re.findall(r"\w", text)) < 35:
            if can_ocr and monotonic() < deadline:
                try:
                    candidate = scanned_text(pdf, number - 1).strip()
                    if len(candidate) > len(text):
                        text = candidate
                        scanned.append(number)
                except (RuntimeError, OSError, ValueError):
                    pass
            if number not in scanned:
                unreadable.append(number)
        if text:
            pages[number] = text
    if not pages:
        raise ValueError("No readable text was found. Try a clearer scan or a searchable PDF.")
    return pages, count, scanned, unreadable


def identify_policy(pages):
    opening = " ".join(list(pages.values())[:2]).lower()
    entire = " ".join(pages.values()).lower()
    scores = {}
    for label, phrases in POLICY_TYPES.items():
        scores[label] = sum((phrase in opening) * 2 + (phrase in entire) for phrase in phrases)
    ranked = sorted(scores, key=scores.get, reverse=True)
    if scores[ranked[0]] < 3 or scores[ranked[0]] == scores[ranked[1]]:
        return "Policy type unclear"
    return ranked[0]


class PolicyIndex:
    def __init__(self, pages):
        self.pages = pages
        self.policy_type = identify_policy(pages)
        self.chunks = []
        for number, text in pages.items():
            words = text.split()
            for start in range(0, len(words), 115):
                chunk = " ".join(words[start:start + 150])
                self.chunks.append(Document(page_content=chunk, metadata={"page": number}))
                if start + 150 >= len(words):
                    break
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english",
                                          token_pattern=r"(?u)\b\w+\b", max_features=30000)
        try:
            self.vectors = self.vectorizer.fit_transform([search_text(item.page_content) for item in self.chunks])
        except ValueError as error:
            raise ValueError("There is not enough readable text to search this PDF.") from error

    def search(self, query, limit=5):
        query_vector = self.vectorizer.transform([search_text(query[:800])])
        # Normalized TF-IDF vectors use the dot product for cosine similarity.
        scores = (self.vectors @ query_vector.T).toarray().ravel()
        results = []
        seen = set()
        for index in scores.argsort()[::-1]:
            if scores[index] < 0.055:
                break
            chunk = self.chunks[index]
            text = chunk.page_content
            if text in seen:
                continue
            results.append({"page": chunk.metadata["page"], "text": text})
            seen.add(text)
            if len(results) == limit:
                break
        return results
