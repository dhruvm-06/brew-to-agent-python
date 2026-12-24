"""Deterministic SQLite-backed tools for the Brew-to-Agent ADK barista."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from database import (
    DB_PATH,
    db_session,
    fetch_menu_items,
    fetch_order_by_id,
)
from notifications import get_ntfy_topic, send_push_alert

GST_RATE = Decimal("0.05")

ALLERGEN_SYNONYMS: dict[str, str] = {
    "dairy": "dairy",
    "milk": "dairy",
    "lactose": "dairy",
    "cream": "dairy",
    "butter": "dairy",
    "cheese": "dairy",
    "whey": "dairy",
    "casein": "dairy",
    "nuts": "nuts",
    "nut": "nuts",
    "treenut": "nuts",
    "treenuts": "nuts",
    "almond": "nuts",
    "almonds": "nuts",
    "hazelnut": "nuts",
    "hazelnuts": "nuts",
    "pistachio": "nuts",
    "pistachios": "nuts",
    "walnut": "nuts",
    "walnuts": "nuts",
    "peanut": "nuts",
    "peanuts": "nuts",
    "pecan": "nuts",
    "pecans": "nuts",
    "cashew": "nuts",
    "cashews": "nuts",
    "wheat": "wheat",
    "gluten": "wheat",
    "flour": "wheat",
    "barley": "wheat",
    "rye": "wheat",
}


def normalize_allergens(raw: str) -> str:
    """Normalize free-form allergen names to canonical menu allergen tokens.

    Preserves any unrecognized tokens verbatim so unknown allergens still get
    passed to the SQL exclusion filter.
    """
    if not raw or not raw.strip():
        return ""
    tokens = re.split(r"[,;/|]+", raw.lower())
    normalized: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        cleaned = token.strip()
        if not cleaned:
            continue
        compact = re.sub(r"[^a-z]", "", cleaned)
        mapped = ALLERGEN_SYNONYMS.get(compact, cleaned)
        if mapped not in seen:
            seen.add(mapped)
            normalized.append(mapped)
    return ", ".join(normalized)


def _money(value: Decimal | float | int) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def search_safe_menu(
    exclude_allergens: str = "",
    max_price: float = 0.0,
    tag: str = "",
) -> str:
    """Search in-stock menu items using a deterministic SQL allergen guardrail.

    Executes a parameterized SQL query that strictly excludes any item whose
    allergens contain any listed allergen and excludes all items with
    ``stock <= 0`` BEFORE returning results to the language model.

    Args:
        exclude_allergens: Comma-separated allergens to exclude (e.g.
            ``"dairy, nuts"`` or ``"wheat"``). Common synonyms like ``"milk"``,
            ``"peanut"``, or ``"gluten"`` are mapped automatically.
        max_price: Optional maximum item price in INR. Pass ``0`` or negative
            to disable price filtering.
        tag: Optional comma-separated tag filter (e.g. ``"hot"``, ``"cold"``,
            ``"sweet"``, ``"strong"``, ``"dairy-free"``, ``"vegan"``).

    Returns:
        JSON string containing the active filters and matching safe menu items.
    """
    canonical_allergens = normalize_allergens(exclude_allergens)
    safe_max_price = float(max_price) if max_price and max_price > 0 else 0.0
    clean_tag = tag.strip().lower()

    items = fetch_menu_items(
        exclude_allergens=canonical_allergens,
        max_price=safe_max_price,
        tag=clean_tag,
        in_stock_only=True,
        db_path=DB_PATH,
    )

    formatted_items = [
        {
            "id": item["id"],
            "name": item["name"],
            "category": item["category"],
            "price_inr": float(item["price"]),
            "stock": item["stock"],
            "tags": item["tags"],
            "allergens": item["allergens"] or "none",
        }
        for item in items
    ]

    payload: dict[str, Any] = {
        "filters_applied": {
            "exclude_allergens": canonical_allergens or "none",
            "max_price_inr": safe_max_price if safe_max_price > 0 else "none",
            "tag": clean_tag or "none",
            "in_stock_only": True,
        },
        "count": len(formatted_items),
        "items": formatted_items,
    }
    if not formatted_items:
        payload["message"] = (
            "No in-stock menu items match all requested filters. "
            "Do NOT invent alternatives; inform the user and offer to relax "
            "price or tag filters (never relax allergen exclusions)."
        )
    return json.dumps(payload, indent=2)


def _parse_order_items(items_json: str) -> list[dict[str, Any]]:
    """Parse and structurally validate an order items JSON payload."""
    try:
        parsed = json.loads(items_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid items_json: {exc.msg}") from exc

    if isinstance(parsed, dict) and "items" in parsed:
        parsed = parsed["items"]

    if not isinstance(parsed, list) or not parsed:
        raise ValueError(
            'items_json must be a non-empty JSON list such as '
            '[{"item_id": 1, "quantity": 2}].'
        )

    normalized: list[dict[str, Any]] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            raise ValueError("Each entry in items_json must be a JSON object.")

        item_id = entry.get("item_id", entry.get("id"))
        name = entry.get("name", entry.get("item_name"))
        raw_qty = entry.get("quantity", entry.get("qty", 1))

        if isinstance(raw_qty, bool) or not isinstance(raw_qty, (int, float)):
            raise ValueError(f"Invalid quantity for item entry: {entry}")
        quantity = int(raw_qty)
        if quantity <= 0 or quantity != raw_qty:
            raise ValueError(f"Quantity must be a positive integer: {entry}")

        if item_id is None and not (isinstance(name, str) and name.strip()):
            raise ValueError(
                f"Each item entry must include 'item_id' or 'name': {entry}"
            )

        normalized.append(
            {
                "item_id": int(item_id) if item_id is not None else None,
                "name": name.strip() if isinstance(name, str) else None,
                "quantity": quantity,
            }
        )
    return normalized


def calculate_and_checkout(customer_name: str, items_json: str) -> str:
    """Deterministically price, deduct stock, place an order, and alert kitchen.

    Calculates each line item's subtotal and 5% GST strictly in Python from
    authoritative SQLite menu prices (never trusting LLM-supplied prices),
    atomically deducts stock, inserts the order with status ``'Preparing'``,
    and triggers ``send_push_alert()`` for the barista kitchen.

    Args:
        customer_name: Name of the customer placing the order.
        items_json: JSON list of items to purchase, e.g.
            ``'[{"item_id": 1, "quantity": 2}]'`` or
            ``'[{"name": "Americano", "quantity": 1}]'``.

    Returns:
        JSON string containing the receipt, GST breakdown, order ID, status,
        and push-notification delivery status — or an error payload.
    """
    clean_name = (customer_name or "").strip()
    if not clean_name:
        return json.dumps({"error": "Customer name is required to place an order."})

    try:
        requested = _parse_order_items(items_json)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with db_session(DB_PATH) as conn:
        # Acquire write lock immediately to prevent stock race conditions.
        conn.execute("BEGIN IMMEDIATE")

        resolved_lines: list[dict[str, Any]] = []
        aggregated: dict[int, int] = {}
        item_meta: dict[int, dict[str, Any]] = {}

        for entry in requested:
            if entry["item_id"] is not None:
                row = conn.execute(
                    "SELECT id, name, price, stock, allergens FROM menu_items WHERE id = ?",
                    (entry["item_id"],),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT id, name, price, stock, allergens FROM menu_items WHERE LOWER(name) = LOWER(?)",
                    (entry["name"],),
                ).fetchone()

            if not row:
                label = entry["item_id"] if entry["item_id"] is not None else entry["name"]
                return json.dumps(
                    {
                        "error": f"Menu item '{label}' does not exist. "
                        "Use search_safe_menu() to find valid items."
                    }
                )

            item_id = int(row["id"])
            aggregated[item_id] = aggregated.get(item_id, 0) + entry["quantity"]
            item_meta[item_id] = dict(row)

        subtotal_dec = Decimal("0.00")
        for item_id, qty in aggregated.items():
            meta = item_meta[item_id]
            available = int(meta["stock"])
            if available < qty:
                return json.dumps(
                    {
                        "error": (
                            f"Insufficient stock for '{meta['name']}': "
                            f"requested {qty}, available {available}."
                        )
                    }
                )
            unit_price = _money(meta["price"])
            line_subtotal = _money(unit_price * qty)
            subtotal_dec += line_subtotal
            resolved_lines.append(
                {
                    "item_id": item_id,
                    "name": meta["name"],
                    "unit_price_inr": float(unit_price),
                    "quantity": qty,
                    "subtotal_inr": float(line_subtotal),
                    "allergens": meta["allergens"] or "none",
                }
            )

        gst_dec = _money(subtotal_dec * GST_RATE)
        total_dec = _money(subtotal_dec + gst_dec)

        for line in resolved_lines:
            cur = conn.execute(
                "UPDATE menu_items SET stock = stock - ? WHERE id = ? AND stock >= ?",
                (line["quantity"], line["item_id"], line["quantity"]),
            )
            if cur.rowcount != 1:
                raise RuntimeError(
                    f"Stock update conflict for '{line['name']}'. Please retry."
                )

        order_cur = conn.execute(
            """
            INSERT INTO orders (customer_name, total_amount, status, created_at)
            VALUES (?, ?, 'Preparing', ?)
            """,
            (clean_name, float(total_dec), created_at),
        )
        order_id = int(order_cur.lastrowid)

        for line in resolved_lines:
            conn.execute(
                """
                INSERT INTO order_items (order_id, item_id, quantity, subtotal)
                VALUES (?, ?, ?, ?)
                """,
                (order_id, line["item_id"], line["quantity"], line["subtotal_inr"]),
            )

    summary_lines = ", ".join(
        f"{line['quantity']}x {line['name']}" for line in resolved_lines
    )
    push_ok = send_push_alert(
        topic=get_ntfy_topic(),
        title=f"New Order #{order_id} - {clean_name}",
        message=f"Items: {summary_lines}\nTotal (incl. 5% GST): INR {total_dec:.2f}\nStatus: Preparing",
    )

    return json.dumps(
        {
            "order_id": order_id,
            "customer_name": clean_name,
            "status": "Preparing",
            "created_at": created_at,
            "items": resolved_lines,
            "subtotal_inr": float(subtotal_dec),
            "gst_5_percent_inr": float(gst_dec),
            "total_amount_inr": float(total_dec),
            "kitchen_push_sent": push_ok,
        },
        indent=2,
    )


def get_order_status(order_id: int) -> str:
    """Look up the live status and details of an order in SQLite.

    Args:
        order_id: Numeric order ID returned at checkout.

    Returns:
        JSON string containing the order status, total, timestamp, and items,
        or an error message if the order ID is not found.
    """
    if isinstance(order_id, bool) or int(order_id) <= 0:
        return json.dumps({"error": "order_id must be a positive integer."})

    order = fetch_order_by_id(int(order_id), db_path=DB_PATH)
    if not order:
        return json.dumps({"error": f"Order #{order_id} was not found."})

    return json.dumps(
        {
            "order_id": order["order_id"],
            "customer_name": order["customer_name"],
            "status": order["status"],
            "total_amount_inr": float(order["total_amount"]),
            "created_at": order["created_at"],
            "items": [
                {
                    "item_id": item["item_id"],
                    "name": item["name"],
                    "quantity": item["quantity"],
                    "subtotal_inr": float(item["subtotal"]),
                }
                for item in order["items"]
            ],
        },
        indent=2,
    )
