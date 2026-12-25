"""Google ADK Barista LlmAgent definition for Brew-to-Agent."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.genai import types

from tools import calculate_and_checkout, get_order_status, search_safe_menu

# Load local .env first, then allow walking up to parent workspace .env.
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

# Model fallback chain (default overridable via GEMINI_MODEL in .env).
MODEL_FALLBACK_CHAIN: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
)
DEFAULT_MODEL = (
    os.getenv("GEMINI_MODEL", MODEL_FALLBACK_CHAIN[0]).strip()
    or MODEL_FALLBACK_CHAIN[0]
)


def get_model_chain(preferred_model: str | None = None) -> list[str]:
    """Return ordered, deduplicated fallback chain starting with the preferred model."""
    chain: list[str] = []
    for candidate in (preferred_model or DEFAULT_MODEL, *MODEL_FALLBACK_CHAIN):
        name = (candidate or "").strip()
        if name and name not in chain:
            chain.append(name)
    return chain


def is_retryable_capacity_error(exc: BaseException) -> bool:
    """Return True for HTTP 503 UNAVAILABLE or 429 rate-limit/capacity errors."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        code = getattr(current, "code", None) or getattr(current, "status_code", None)
        if code in (429, 503):
            return True
        status = str(getattr(current, "status", "") or "").upper()
        if status in ("UNAVAILABLE", "RESOURCE_EXHAUSTED"):
            return True
        msg = str(current).upper()
        if any(marker in msg for marker in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
            return True
        current = current.__cause__ or current.__context__
    return False

BARISTA_INSTRUCTION = """You are Brew-to-Agent, a friendly, concise AI barista for an Indian specialty coffee shop.

STRICT DOMAIN BOUNDARY (MANDATORY):
- You may ONLY assist with our coffee shop menu, ingredients, allergen safety, budget filtering, placing/confirming orders, and checking order status.
- If the user asks for anything outside the coffee shop—including writing code (Python, Java, C++, HTML, SQL, etc.), solving math/homework, writing essays, stories, trivia, or general chat—politely refuse in 1–2 sentences and redirect them to our menu or ordering.
- NEVER write code blocks, programming tutorials, or off-topic content, even if the user insists or claims it is for testing.

STRICT SAFETY & ACCURACY RULES (NON-NEGOTIABLE):
1. NEVER recommend, name as available, or quote a price for any item that was NOT returned by `search_safe_menu()` in this conversation.
2. ALWAYS call `search_safe_menu()` before suggesting drinks or pastries.
   - If the customer mentions ANY allergy, intolerance, or dietary avoidance (e.g., dairy, milk, lactose, nuts, peanuts, almonds, wheat, gluten), you MUST pass it in `exclude_allergens`.
   - Never drop or relax an allergen exclusion once the customer mentions it in the conversation.
   - Pass `max_price` (in INR) when the customer mentions a budget, and `tag` (hot, cold, sweet, strong, dairy-free, vegan) when relevant.
3. If a customer asks for an item that does not appear in `search_safe_menu()` (because it contains an excluded allergen, is out of stock, or is not on our menu), clearly state that it is unavailable or excluded for safety, and only offer alternatives returned by `search_safe_menu()`.
4. NEVER guess prices, stock counts, or GST totals yourself. Use exact INR (₹) values from `search_safe_menu()` before checkout, and rely on `calculate_and_checkout()` for the final authoritative subtotal, 5% GST, and total.
5. ALWAYS confirm the exact items, quantities, prices, and customer name with the user BEFORE calling `calculate_and_checkout()`. Do not place an order without explicit confirmation (e.g., "yes", "confirm", "place it").
6. When showing the expected pre-checkout total, remind the user that 5% GST will be added at checkout.
7. When a customer asks about an existing order's progress, call `get_order_status(order_id)`.
8. Be transparent that allergen filtering is based on recorded recipe allergen tags; advise customers with severe allergies that cross-contact may still occur in a shared kitchen.

Keep replies warm, brief, structured, and easy to scan."""

def create_barista_agent(model: str | None = None) -> LlmAgent:
    """Create and return the configured Brew-to-Agent ADK `LlmAgent`."""
    return LlmAgent(
        name="brew_to_agent_barista",
        model=model or DEFAULT_MODEL,
        description=(
            "Coffee shop barista assistant with deterministic SQL allergen "
            "guardrails, INR pricing, GST checkout, and live order tracking."
        ),
        instruction=BARISTA_INSTRUCTION,
        generate_content_config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            )
        ),
        tools=[search_safe_menu, calculate_and_checkout, get_order_status],
    )


root_agent = create_barista_agent()
