### `models.py`
```python
from dataclasses import dataclass, field
from typing import List

# --- Exception Hierarchy ---

class ItemNotFoundError(Exception):
    """Raised when an item with the specified SKU does not exist."""
    pass

class InsufficientStockError(Exception):
    """Raised when attempting to sell more stock than is available."""
    def __init__(self, sku: str, required_qty: int, available_qty: int):
        self.sku = sku
        self.required_qty = required_qty
        self.available_qty = available_qty
        super().__init__(
            f"Insufficient stock for SKU '{sku}': "
            f"required {required_qty}, available {available_qty}"
        )

# --- Dataclasses ---

@dataclass
class Item:
    """Represents a stock-keeping unit (SKU) in the shop's inventory."""
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int

@dataclass
class StockMovement:
    """Represents a single change in stock quantity for an item."""
    sku: str
    quantity_delta: int  # positive for receiving, negative for selling
    reason: str
    timestamp: float
```

### `storage.py`
```python
import sqlite3
import time
from typing import List, Optional

import models


class Repository:
    """SQLite-backed data access layer for items and stock movements."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity_delta INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            )
        """)
        self.conn.commit()

    def save_item(self, item: models.Item):
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO items (sku, name, unit_price_cents, reorder_level) "
            "VALUES (?, ?, ?, ?)",
            (item.sku, item.name, item.unit_price_cents, item.reorder_level),
        )
        self.conn.commit()

    def get_item(self, sku: str) -> Optional[models.Item]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM items WHERE sku = ?", (sku,))
        row = cursor.fetchone()
        if row is None:
            return None
        return models.Item(
            sku=row["sku"],
            name=row["name"],
            unit_price_cents=row["unit_price_cents"],
            reorder_level=row["reorder_level"],
        )

    def get_all_items(self) -> List[models.Item]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM items")
        rows = cursor.fetchall()
        return [
            models.Item(
                sku=row["sku"],
                name=row["name"],
                unit_price_cents=row["unit_price_cents"],
                reorder_level=row["reorder_level"],
            )
            for row in rows
        ]

    def save_movement(self, movement: models.StockMovement):
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO movements (sku, quantity_delta, reason, timestamp) "
            "VALUES (?, ?, ?, ?)",
            (
                movement.sku,
                movement.quantity_delta,
                movement.reason,
                movement.timestamp,
            ),
        )
        self.conn.commit()

    def get_movements_for_item(self, sku: str) -> List[models.StockMovement]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM movements WHERE sku = ? ORDER BY timestamp",
            (sku,),
        )
        rows = cursor.fetchall()
        return [
            models.StockMovement(
                sku=row["sku"],
                quantity_delta=row["quantity_delta"],
                reason=row["reason"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    def get_current_stock_count(self, sku: str) -> int:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT COALESCE(SUM(quantity_delta), 0) AS total FROM movements WHERE sku = ?",
            (sku,),
        )
        row = cursor.fetchone()
        return row["total"]

    def delete_all(self):
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM movements")
        cursor.execute("DELETE FROM items")
        self.conn.commit()

    def close(self):
        self.conn.close()
```

### `service.py`
```python
import time

import models
import storage


class StockService:
    """Business logic layer for stock management."""

    def __init__(self, repo: storage.Repository):
        self.repo = repo

    def add_item(self, item: models.Item):
        """Add a new item to the catalog."""
        self.repo.save_item(item)

    def receive_stock(self, sku: str, quantity: int, reason: str):
        """Increase stock for an item. Raises ItemNotFoundError if SKU is unknown."""
        item = self.repo.get_item(sku)
        if item is None:
            raise models.ItemNotFoundError(f"Item with SKU '{sku}' not found")
        if quantity <= 0:
            raise ValueError("Quantity must be positive")
        movement = models.StockMovement(
            sku=sku,
            quantity_delta=quantity,
            reason=reason,
            timestamp=time.time(),
        )
        self.repo.save_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str):
        """Decrease stock for an item. Raises if insufficient stock or unknown SKU."""
        item = self.repo.get_item(sku)
        if item is None:
            raise models.ItemNotFoundError(f"Item with SKU '{sku}' not found")
        if quantity <= 0:
            raise ValueError("Quantity must be positive")

        current_stock = self.repo.get_current_stock_count(sku)
        if quantity > current_stock:
            raise models.InsufficientStockError(
                sku=sku,
                required_qty=quantity,
                available_qty=current_stock,
            )

        movement = models.StockMovement(
            sku=sku,
            quantity_delta=-quantity,
            reason=reason,
            timestamp=time.time(),
        )
        self.repo.save_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        """Return the current stock count for an item."""
        item = self.repo.get_item(sku)
        if item is None:
            raise models.ItemNotFoundError(f"Item with SKU '{sku}' not found")
        return self.repo.get_current_stock_count(sku)

    def get_low_stock_items(self) -> List[models.Item]:
        """Return all items whose current stock is at or below their reorder level."""
        low_stock = []
        for item in self.repo.get_all_items():
            current = self.repo.get_current_stock_count(item.sku)
            if current <= item.reorder_level:
                low_stock.append(item)
        return low_stock

    def get_total_stock_value_cents(self) -> int:
        """Return the total value of all current stock in cents."""
        total_value = 0
        for item in self.repo.get_all_items():
            current = self.repo.get_current_stock_count(item.sku)
            total_value += current * item.unit_price_cents
        return total_value
```

### `test_service.py`
```python
import pytest

from models import Item, ItemNotFoundError, InsufficientStockError
from storage import Repository
from service import StockService


@pytest.fixture
def repo():
    """Create an in-memory repository for each test."""
    r = Repository(":memory:")
    yield r
    r.close()


@pytest.fixture
def service(repo):
    """Create a StockService backed by an in-memory repository."""
    return StockService(repo)


def test_add_item_and_stock(service):
    """Adding an item and receiving stock should result in the correct stock level."""
    item = Item(sku="ABC123", name="Widget", unit_price_cents=1500, reorder_level=5)
    service.add_item(item)

    assert service.get_current_stock("ABC123") == 0

    service.receive_stock("ABC123", 10, "Initial stock")
    assert service.get_current_stock("ABC123") == 10

    service.receive_stock("ABC123", 5, "Restock")
    assert service.get_current_stock("ABC123") == 15


def test_sell_updates_stock(service):
    """Selling stock should decrease the stock level correctly."""
    item = Item(sku="DEF456", name="Gadget", unit_price_cents=2000, reorder_level=3)
    service.add_item(item)
    service.receive_stock("DEF456", 20, "Initial stock")

    service.sell_stock("DEF456", 8, "Customer sale")
    assert service.get_current_stock("DEF456") == 12

    service.sell_stock("DEF456", 5, "Customer sale")
    assert service.get_current_stock("DEF456") == 7


def test_sell_insufficient_raises_error(service):
    """Attempting to sell more than available stock should raise InsufficientStockError."""
    item = Item(sku="GHI789", name="Gizmo", unit_price_cents=3000, reorder_level=2)
    service.add_item(item)
    service.receive_stock("GHI789", 5, "Initial stock")

    with pytest.raises(models.InsufficientStockError) as exc_info:
        service.sell_stock("GHI789", 10, "Too many")

    assert exc_info.value.sku == "GHI789"
    assert exc_info.value.required_qty == 10


def test_sell_unknown_item_raises_error(service):
    """Selling a non-existent item should raise ItemNotFoundError."""
    with pytest.raises(models.ItemNotFoundError):
        service.sell_stock("UNKNOWN", 1, "Test")


def test_low_stock_report(service):
    """Items at or below reorder level should appear in the low-stock report."""
    item_low = Item(sku="LOW001", name="Low Item", unit_price_cents=100, reorder_level=5)
    item_ok = Item(sku="OK001", name="OK Item", unit_price_cents=200, reorder_level=10)
    item_exact = Item(sku="EXACT1", name="Exact Item", unit_price_cents=300, reorder_level=7)

    service.add_item(item_low)
    service.add_item(item_ok)
    service.add_item(item_exact)

    service.receive_stock("LOW001", 3, "Initial")
    service.receive_stock("OK001", 15, "Initial")
    service.receive_stock("EXACT1", 7, "Initial")

    low_stock = service.get_low_stock_items()
    low_skus = {item.sku for item in low_stock}

    assert "LOW001" in low_skus
    assert "EXACT1" in low_skus
    assert "OK001" not in low_skus


def test_stock_value_calculation(service):
    """Total stock value should reflect current quantities and unit prices."""
    item_a = Item(sku="A", name="Product A", unit_price_cents=1000, reorder_level=1)
    item_b = Item(sku="B", name="Product B", unit_price_cents=2500, reorder_level=1)

    service.add_item(item_a)
    service.add_item(item_b)

    service.receive_stock("A", 4, "Initial")
    service.receive_stock("B", 2, "Initial")

    # 4 * 1000 + 2 * 2500 = 4000 + 5000 = 9000
    assert service.get_total_stock_value_cents() == 9000

    service.sell_stock("A", 2, "Sale")
    # 2 * 1000 + 2 * 2500 = 2000 + 5000 = 7000
    assert service.get_total_stock_value_cents() == 7000
```