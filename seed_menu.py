"""Seed the Brew-to-Agent SQLite database with 30 realistic menu items."""

from __future__ import annotations

from pathlib import Path

from database import DB_PATH, db_session, init_db

# Tuple format: (name, category, price_inr, stock, tags, allergens)
MENU_SEED: list[tuple[str, str, float, int, str, str]] = [
    # Hot Coffee (8)
    ("Single Origin Espresso", "Hot Coffee", 140.0, 40, "hot, strong, dairy-free, vegan", ""),
    ("Americano", "Hot Coffee", 160.0, 35, "hot, strong, dairy-free, vegan", ""),
    ("Classic Cappuccino", "Hot Coffee", 210.0, 28, "hot, strong", "dairy"),
    ("Flat White", "Hot Coffee", 230.0, 24, "hot, strong", "dairy"),
    ("Vanilla Bean Latte", "Hot Coffee", 250.0, 22, "hot, sweet", "dairy"),
    ("Hazelnut Latte", "Hot Coffee", 270.0, 18, "hot, sweet", "dairy, nuts"),
    ("Oat Milk Cortado", "Hot Coffee", 240.0, 20, "hot, strong, dairy-free, vegan", ""),
    ("Pistachio Rose Latte", "Hot Coffee", 310.0, 0, "hot, sweet", "dairy, nuts"),
    # Cold Coffee (7)
    ("Iced Americano", "Cold Coffee", 170.0, 30, "cold, strong, dairy-free, vegan", ""),
    ("Classic Cold Brew", "Cold Coffee", 220.0, 25, "cold, strong, dairy-free, vegan", ""),
    ("South Indian Filter Cold Brew", "Cold Coffee", 240.0, 16, "cold, strong, dairy-free, vegan", ""),
    ("Iced Caramel Macchiato", "Cold Coffee", 270.0, 20, "cold, sweet", "dairy"),
    ("Almond Milk Iced Latte", "Cold Coffee", 260.0, 18, "cold, dairy-free, vegan", "nuts"),
    ("Oat Milk Iced Mocha", "Cold Coffee", 280.0, 15, "cold, sweet, dairy-free, vegan", ""),
    ("Vietnamese Iced Coffee", "Cold Coffee", 260.0, 0, "cold, sweet, strong", "dairy"),
    # Tea & Non-Coffee (6)
    ("Masala Chai", "Tea & Non-Coffee", 150.0, 32, "hot, sweet, strong", "dairy"),
    ("Black Cardamom Chai", "Tea & Non-Coffee", 130.0, 25, "hot, strong, dairy-free, vegan", ""),
    ("Matcha Oat Latte", "Tea & Non-Coffee", 290.0, 14, "hot, dairy-free, vegan", ""),
    ("Iced Hibiscus Peach Tea", "Tea & Non-Coffee", 190.0, 22, "cold, sweet, dairy-free, vegan", ""),
    ("Belgian Dark Hot Chocolate", "Tea & Non-Coffee", 280.0, 15, "hot, sweet", "dairy"),
    ("Lemon Ginger Mint Cooler", "Tea & Non-Coffee", 160.0, 26, "cold, dairy-free, vegan", ""),
    # Pastries & Bakery (9)
    ("Butter Croissant", "Pastries", 160.0, 14, "hot", "dairy, wheat"),
    ("Almond Croissant", "Pastries", 210.0, 10, "sweet", "dairy, nuts, wheat"),
    ("Pain au Chocolat", "Pastries", 190.0, 12, "sweet", "dairy, wheat"),
    ("Blueberry Oat Muffin", "Pastries", 180.0, 16, "sweet, dairy-free, vegan", "wheat"),
    ("Vegan Dark Chocolate Brownie", "Pastries", 200.0, 12, "sweet, dairy-free, vegan", "wheat"),
    ("Walnut Banana Bread", "Pastries", 190.0, 9, "sweet, dairy-free, vegan", "nuts, wheat"),
    ("Cinnamon Swirl Roll", "Pastries", 220.0, 11, "hot, sweet", "dairy, wheat"),
    ("Peanut Butter Energy Bite", "Pastries", 140.0, 20, "sweet, dairy-free, vegan", "nuts"),
    ("Pecan Sticky Bun", "Pastries", 240.0, 0, "hot, sweet", "dairy, nuts, wheat"),
]


def seed_database(db_path: Path | str = DB_PATH, reset: bool = False) -> int:
    """Ensure schema exists and seed the 30 menu items.

    When `reset=True`, clears existing menu/order tables? No—keeps orders intact
    unless empty; simply upserts menu items by name so seeding is idempotent.
    Returns the total number of menu items in the database after seeding.
    """
    init_db(db_path)
    with db_session(db_path) as conn:
        for name, category, price, stock, tags, allergens in MENU_SEED:
            if reset:
                conn.execute(
                    """
                    INSERT INTO menu_items (name, category, price, stock, tags, allergens)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        category = excluded.category,
                        price = excluded.price,
                        stock = excluded.stock,
                        tags = excluded.tags,
                        allergens = excluded.allergens
                    """,
                    (name, category, price, stock, tags, allergens),
                )
            else:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO menu_items
                        (name, category, price, stock, tags, allergens)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (name, category, price, stock, tags, allergens),
                )
        count = conn.execute("SELECT COUNT(*) FROM menu_items").fetchone()[0]
    return int(count)


if __name__ == "__main__":
    total = seed_database(reset=True)
    print(f"Seeded {total} menu items into {DB_PATH}")
