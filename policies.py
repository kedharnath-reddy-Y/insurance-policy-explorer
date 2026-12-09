import json
from pathlib import Path

from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer

PLANS = json.loads((Path(__file__).parent / "data" / "plans.json").read_text())


def policy_documents():
    """Make one searchable document per policy section, with a source label."""
    documents = []
    for plan_id, plan in PLANS.items():
        sections = dict(plan["sections"])
        deductible = plan["deductible"]
        maximum = plan["out_of_pocket_max"]
        rate = plan["mri_coinsurance"]
        sections["Annual limits"] = (
            f"The individual in-network deductible is ${deductible:,}. "
            f"The individual in-network out-of-pocket maximum is ${maximum:,}."
        )
        sections["MRI and imaging"] = (
            "Covered in-network outpatient MRI scans require prior authorization. "
            f"After the deductible, the member pays {rate:.0%} coinsurance on the "
            "remaining allowed amount, up to the remaining in-network out-of-pocket maximum."
        )
        for heading, text in sections.items():
            source = f'{plan["name"]} / {heading}'
            documents.append(Document(page_content=text, metadata={"plan": plan_id, "source": source}))
    return documents


DOCUMENTS = policy_documents()
VECTORIZER = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
INDEX = VECTORIZER.fit_transform(
    [doc.metadata["source"] + " " + doc.page_content for doc in DOCUMENTS]
)


def retrieve(query, plan="both"):
    """Return the two strongest matching sections per requested plan."""
    vector = VECTORIZER.transform([query])
    # TF-IDF vectors are normalized, so their dot product gives cosine similarity.
    scores = (INDEX @ vector.T).toarray().ravel()
    ranked = scores.argsort()[::-1]
    results = []
    for plan_id in PLANS:
        if plan not in ("both", plan_id):
            continue
        count = 0
        for i in ranked:
            doc = DOCUMENTS[i]
            if doc.metadata["plan"] == plan_id and scores[i] > 0:
                results.append({"source": doc.metadata["source"], "text": doc.page_content})
                count += 1
                if count == 2:
                    break
    return results
