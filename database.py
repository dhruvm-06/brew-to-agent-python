"""SQLite database schema and data-access helpers for Brew-to-Agent."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path(__file__).resolve().parent / "coffee_shop.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS menu_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    price REAL NOT NULL CHECK (price >= 0),
    stock INTEGER NOT NULL DEFAULT 0 CHECK (stock >= 0),
    tags TEXT NOT NULL DEFAULT '',
    allergens TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_name TEXT NOT NULL,
    total_amount REAL NOT NULL CHECK (total_amount >= 0),
    status TEXT NOT NULL DEFAULT 'Preparing',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id INTEGER NOT NULL,
    item_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    subtotal REAL NOT NULL CHECK (subtotal >= 0),
    FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE,
    FOREIGN KEY (item_id) REFERENCES menu_items(id)
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    message TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_session_id
    ON chat_sessions(session_id, id);

CREATE INDEX IF NOT EXISTS idx_orders_status
    ON orders(status, order_id);
"""


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Create a configured SQLite connection with row dicts and foreign keys."""
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create all required tables if they do not already exist."""
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _split_csv(value: str) -> list[str]:
    return [part.strip().lower() for part in value.split(",") if part.strip()]


def fetch_menu_items(
    exclude_allergens: str = "",
    max_price: float = 0.0,
    tag: str = "",
    in_stock_only: bool = False,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch menu items using parameterized SQL filtering.

    Excludes any item whose comma-separated `allergens` contains any allergen
    in `exclude_allergens` using exact token boundary matching in SQL.
    """
    clauses: list[str] = []
    params: list[Any] = []

    if in_stock_only:
        clauses.append("stock > 0")

    if max_price and max_price > 0:
        clauses.append("price <= ?")
        params.append(float(max_price))

    for req_tag in _split_csv(tag):
        # Match whole comma-separated token regardless of spaces/casing.
        clauses.append(
            "(',' || LOWER(REPLACE(tags, ' ', '')) || ',') LIKE ?"
        )
        params.append(f"%,{req_tag.replace(' ', '')},%")

    for allergen in _split_csv(exclude_allergens):
        clauses.append(
            "(',' || LOWER(REPLACE(allergens, ' ', '')) || ',') NOT LIKE ?"
        )
        params.append(f"%,{allergen.replace(' ', '')},%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        f"SELECT id, name, category, price, stock, tags, allergens "
        f"FROM menu_items {where_sql} ORDER BY category, price, name"
    )

    with db_session(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def save_chat_message(
    session_id: str,
    role: str,
    message: str,
    db_path: Path | str = DB_PATH,
) -> None:
    """Persist a single chat message to `chat_sessions`."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (session_id, role, message, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, message, _utc_now_iso()),
        )


def load_chat_history(
    session_id: str,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Return ordered chat messages for a given session ID."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT session_id, role, message, timestamp
            FROM chat_sessions
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def clear_chat_history(
    session_id: str,
    db_path: Path | str = DB_PATH,
) -> None:
    """Delete chat messages for a given session ID."""
    with db_session(db_path) as conn:
        conn.execute(
            "DELETE FROM chat_sessions WHERE session_id = ?",
            (session_id,),
        )


def fetch_orders(
    status: str | None = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch orders along with their joined line items."""
    with db_session(db_path) as conn:
        if status:
            order_rows = conn.execute(
                """
                SELECT order_id, customer_name, total_amount, status, created_at
                FROM orders
                WHERE status = ?
                ORDER BY order_id DESC
                """,
                (status,),
            ).fetchall()
        else:
            order_rows = conn.execute(
                """
                SELECT order_id, customer_name, total_amount, status, created_at
                FROM orders
                ORDER BY order_id DESC
                """
            ).fetchall()

        orders: list[dict[str, Any]] = []
        for order_row in order_rows:
            order = dict(order_row)
            item_rows = conn.execute(
                """
                SELECT oi.item_id, mi.name, oi.quantity, oi.subtotal
                FROM order_items oi
                JOIN menu_items mi ON mi.id = oi.item_id
                WHERE oi.order_id = ?
                ORDER BY oi.id ASC
                """,
                (order["order_id"],),
            ).fetchall()
            order["items"] = [dict(item) for item in item_rows]
            orders.append(order)
    return orders


def fetch_order_by_id(
    order_id: int,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a single order and its line items by `order_id`."""
    with db_session(db_path) as conn:
        order_row = conn.execute(
            """
            SELECT order_id, customer_name, total_amount, status, created_at
            FROM orders
            WHERE order_id = ?
            """,
            (int(order_id),),
        ).fetchone()
        if not order_row:
            return None

        item_rows = conn.execute(
            """
            SELECT oi.item_id, mi.name, oi.quantity, oi.subtotal
            FROM order_items oi
            JOIN menu_items mi ON mi.id = oi.item_id
            WHERE oi.order_id = ?
            ORDER BY oi.id ASC
            """,
            (int(order_id),),
        ).fetchall()

    order = dict(order_row)
    order["items"] = [dict(item) for item in item_rows]
    return order


def update_order_status(
    order_id: int,
    new_status: str,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any] | None:
    """Update an order's status and return the updated order dict, or None."""
    with db_session(db_path) as conn:
        cur = conn.execute(
            "UPDATE orders SET status = ? WHERE order_id = ?",
            (new_status, int(order_id)),
        )
        if cur.rowcount == 0:
            return None
    return fetch_order_by_id(order_id, db_path=db_path)
