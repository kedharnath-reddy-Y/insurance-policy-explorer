import json
from math import isfinite
from typing import Literal

from langchain.tools import tool

from policies import PLANS, retrieve


@tool
def search_policies(query: str, plan: Literal["both", "cedar", "harbor"] = "both") -> str:
    """Find cited sections in the fictional plans about coverage, exclusions, copays, or MRI rules."""
    return json.dumps({"sources": retrieve(query, plan)})


@tool
def compare_mri_cost(
    allowed_amount: float | None = None,
    cedar_deductible_left: float | None = None,
    harbor_deductible_left: float | None = None,
    cedar_max_left: float | None = None,
    harbor_max_left: float | None = None,
    authorized: bool | None = None,
    in_network: bool | None = None,
) -> str:
    """Estimate one covered in-network outpatient MRI for both plans in USD.

    Use the negotiated allowed amount, the remaining deductible and remaining
    out-of-pocket maximum for each plan, and whether prior authorization is in
    place. Confirm that the service is in network. Do not supply missing values on the user's behalf.
    """
    values = {
        "allowed amount": allowed_amount,
        "Cedar remaining deductible": cedar_deductible_left,
        "Harbor remaining deductible": harbor_deductible_left,
        "Cedar remaining out-of-pocket maximum": cedar_max_left,
        "Harbor remaining out-of-pocket maximum": harbor_max_left,
        "whether prior authorization is in place": authorized,
        "whether the service is in network": in_network,
    }
    missing = [label for label in values if values[label] is None]
    if in_network is False:
        return json.dumps({"message": "This calculator covers in-network MRI scenarios only."})
    if authorized is False:
        return json.dumps({"message": "Both plans require prior authorization. No estimate for this case."})
    if missing:
        return json.dumps({"message": "To estimate the cost, provide " + ", ".join(missing) + "."})

    estimates = []
    for plan_id, deductible, maximum in (
        ("cedar", cedar_deductible_left, cedar_max_left),
        ("harbor", harbor_deductible_left, harbor_max_left),
    ):
        plan = PLANS[plan_id]
        if any(not isfinite(value) or value < 0 for value in (allowed_amount, deductible, maximum)):
            return json.dumps({"message": "Dollar amounts must be finite and nonnegative."})
        if deductible > plan["deductible"] or maximum > plan["out_of_pocket_max"]:
            return json.dumps({"message": f'Remaining amounts exceed the annual limits for {plan["name"]}.'})

        deductible_part = min(allowed_amount, deductible)
        rate = plan["mri_coinsurance"]
        coinsurance_part = (allowed_amount - deductible_part) * rate
        cost = min(deductible_part + coinsurance_part, maximum)
        estimates.append({
            "plan": plan["name"],
            "allowed_amount": allowed_amount,
            "deductible_part": round(deductible_part, 2),
            "coinsurance_rate": rate,
            "coinsurance_part": round(coinsurance_part, 2),
            "remaining_out_of_pocket_max": maximum,
            "estimated_cost": round(cost, 2),
            "sources": [f'{plan["name"]} / MRI and imaging', f'{plan["name"]} / Annual limits'],
        })
    return json.dumps({"estimates": estimates})


TOOLS = [search_policies, compare_mri_cost]
