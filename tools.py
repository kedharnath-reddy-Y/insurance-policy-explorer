import json

from langchain.tools import tool

REVIEW_TOPICS = {
    "Coverage and optional benefits": "scope of coverage section benefits covered insured events optional add-on endorsement",
    "Exclusions and exceptions": "general exclusions applicable to all sections not covered exclusion exception pre-existing",
    "Limits and what you pay": "benefit limit sum insured sublimit annual maximum deductible excess copay premium policy schedule",
    "Conditions and fine print": "waiting period only if unless provided that eligibility prerequisites preauthorization endorsement",
    "Claims and deadlines": "written notice of claim proof of loss submit supporting documents claims deadline",
    "Cancellation and renewal": "cancellation termination refund free look renewal lapse grace period",
}


def review_evidence(index):
    total = sum(len(text) for text in index.pages.values())
    if total <= 12_000:
        return [{"page": page, "text": text} for page, text in index.pages.items()]

    sources = []
    seen = set()
    for topic, query in REVIEW_TOPICS.items():
        pages = set()
        for item in index.search(query, limit=12):
            page = item["page"]
            key = (page, item["text"])
            if page in pages or key in seen:
                continue
            sources.append({"topic": topic, **item})
            seen.add(key)
            pages.add(page)
            if len(pages) == 2:
                break
    return sources


def policy_tools(index):
    """The tools can access only the uploaded PDF in this session."""

    @tool
    def review_policy() -> str:
        """Collect evidence across coverage, exclusions, limits, fine print, claims and cancellation."""
        return json.dumps({"sources": review_evidence(index)}, ensure_ascii=False)

    @tool
    def search_policy(query: str) -> str:
        """Find cited policy clauses for a specific benefit, exclusion, condition or hypothetical scenario."""
        return json.dumps({"sources": index.search(query)}, ensure_ascii=False)

    @tool
    def read_policy_page(page: int) -> str:
        """Read additional wording or table context on a physical page of the uploaded PDF."""
        text = index.pages.get(page, "")
        if not text:
            return json.dumps({"sources": [], "message": "That page has no readable text."})
        return json.dumps({"sources": [{"page": page, "text": text[:6000]}],
                           "truncated": len(text) > 6000}, ensure_ascii=False)

    return [review_policy, search_policy, read_policy_page]
