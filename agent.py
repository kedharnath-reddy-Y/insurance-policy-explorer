import json

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import TOOLS

SYSTEM = """You are a learning demo for the fictional Cedar PPO and Harbor HMO.
Use search_policies for plan questions. Cite retrieved sections by their exact labels.
For a cost question use compare_mri_cost only for a covered in-network outpatient MRI.
Ask for missing inputs and never invent allowed amounts, deductible balances, or authorization.
Keep a stated allowed amount separate from a billed charge. Use the calculator result for numbers.
Say when the documents are silent. Describe sample-plan terms without promising real coverage.
Do not ask for personal identifiers, medical records, or account information."""


def make_graph(assistant):
    """Assistant proposes tools, ToolNode runs them, then the assistant reads the results."""
    graph = StateGraph(MessagesState)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges("assistant", tools_condition)
    graph.add_edge("tools", "assistant")
    return graph.compile()


def tool_message(name, args):
    call = {"name": name, "args": args, "id": name, "type": "tool_call"}
    return {"messages": [AIMessage(content="", tool_calls=[call])]}


def result_text(result):
    if "message" in result:
        return result["message"]

    if "sources" in result:
        if not result["sources"]:
            return "I found no matching section in the selected policies."
        lines = []
        for item in result["sources"]:
            lines.append(f'**{item["source"]}** — {item["text"]}')
        return "\n\n".join(lines)

    lines = []
    for row in result["estimates"]:
        lines.append(
            f'**{row["plan"]}: ${row["estimated_cost"]:,.2f}.** '
            f'${row["deductible_part"]:,.2f} toward the deductible + '
            f'${row["coinsurance_part"]:,.2f} coinsurance before applying '
            f'the ${row["remaining_out_of_pocket_max"]:,.2f} remaining out-of-pocket limit. '
            f'Sources: {"; ".join(row["sources"])}.'
        )
    return "\n\n".join(lines)


def demo_graph(workflow, plan="both", inputs=None):
    """Run the same tools in a predictable order without a paid model."""
    def assistant(state):
        last = state["messages"][-1]
        if not isinstance(last, ToolMessage):
            query = last.content
            if workflow == "mri":
                query = "In-network MRI imaging authorization coinsurance annual deductible limit"
            return tool_message("search_policies", {"query": query, "plan": plan})
        if workflow == "mri" and last.name == "search_policies":
            return tool_message("compare_mri_cost", inputs or {})
        return {"messages": [AIMessage(content=result_text(json.loads(last.content)))]}

    return make_graph(assistant)


def ai_graph(api_key, model_name):
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model=model_name, api_key=api_key, max_tokens=650, timeout=20, max_retries=1
    ).bind_tools(TOOLS, parallel_tool_calls=False)

    def assistant(state):
        answer = model.invoke([("system", SYSTEM)] + state["messages"])
        return {"messages": [answer]}

    return make_graph(assistant)
