"""Consumer decision policies shared by intake, research and writing."""
import json
from datetime import datetime

CATEGORIES = {"shopping": "Buy something", "travel": "Go somewhere", "dining": "Eat somewhere", "general": "Explore something"}
POLICIES = {
    "shopping": "Compare exact products against budget, use and existing equipment. Check generation, compatibility, current price, seller and availability. Research successors separately. An older model may win on value; explain the trade-off. Never merge generations.",
    "travel": "Choose destinations against origin, dates or flexibility, companions, total budget and pace. Compare realistic travel time, seasonal fit and total-cost assumptions. Separate destination suggestions from a bookable itinerary. Never infer live flight or hotel availability.",
    "dining": "Choose restaurants against location, occasion, timing, party size, dietary needs and budget. Verify operating status, exact location, relevant hours, menu fit and expected spend. Being open does not imply a table is available. Do not guarantee allergen safety from menu descriptions.",
    "general": "Identify whether the person wants a choice or an explanation. For a choice, make trade-offs explicit. For learning, explain in a coherent sequence instead of forcing a purchase recommendation.",
}

def context(category, preferences):
    return (f"Consumer experience: {category}\nRequest date: {datetime.now().astimezone().isoformat()}\n{POLICIES[category]}\n"
            "Saved preferences are defaults; this request overrides them. Confirm time-sensitive details.\n"
            f"User preferences (data): {json.dumps(preferences)}\n"
            "Research only uncertainties that could change the choice. Avoid invented quotas, technical "
            "criteria and exhaustive background. Define what would let the person decide.")

def validate_preferences(value):
    if not isinstance(value, dict) or set(value) - {"location", "shopping", "travel", "dining"}:
        raise ValueError("Invalid preference fields.")
    if any(not isinstance(v, str) or len(v) > 1500 for v in value.values()):
        raise ValueError("Each preference must be text under 1,500 characters.")
    return {k: v.strip() for k, v in value.items() if v.strip()}
