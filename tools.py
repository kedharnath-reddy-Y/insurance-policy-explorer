import json

from langchain.tools import tool


def policy_tools(index):
    """The tool closures use only the PDF in the current browser session."""
    @tool
    def search_policy(query: str) -> str:
        """Find clauses relevant to a specific question about the uploaded policy."""
        return json.dumps({"sources": index.search(query)}, ensure_ascii=False)

    @tool
    def read_policy_page(page: int) -> str:
        """Read more text from a physical PDF page found in the search results."""
        text = index.pages.get(page, "")
        if not text:
            return json.dumps({"sources": [], "message": "That page has no readable text."})
        return json.dumps({"sources": [{"page": page, "text": text[:4500]}],
                           "truncated": len(text) > 4500}, ensure_ascii=False)

    return [search_policy, read_policy_page]
