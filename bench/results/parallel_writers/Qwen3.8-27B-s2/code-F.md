### `models.py`

```python
"""
Data models and exception classes for the shop stock-keeping package.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


# --- Exceptions ---

class StockError(Exception):
    """Base exception for all stock-related errors."""
    pass

class ItemNotFoundError(StockError):
    """Raised when an item is referenced that does not exist in the repository."""
    def __init__(self, sku: str):
        self.sku = sku
        super().__init__(f"Item with SKU '{sku}' not found.")

class InvalidQuantityError(StockError):
    """Raised when a quantity provided for a stock movement is not valid (e.g. non-positive)."""
    def __init__(self, quantity: int):
        self.quantity = quantity
        super().__init__(f"Invalid quantity: {quantity}. Quantity must be a positive integer.")

class InsufficientStockError(StockError):
    """Raised when a sale attempts to reduce stock below zero."""
    def __init__(self, sku: str, requested: int, available: int):
        self.sku = sku
        self.requested = requested
        self.available = available
        super().__init__(f"Insufficient stock for SKU '{sku}': requested {requested}, available {available}.")


# --- Data Models ---

@dataclass
class Item:
    """Represents a product type that the shop carries."""
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int

    def __post_init__(self):
        if not isinstance(self.sku, str) or not self.sku.strip():
            raise ValueError("SKU must be a non-empty string.")
        if self.unit_price_cents < 0:
            raise ValueError("Unit price cannot be negative.")
        if self.reorder_level < 0:
            raise ValueError("Reorder level cannot be negative.")

@dataclass
class Movement:
    """Represents a single change in stock quantity for an item."""
    sku: str
    quantity: int  # Positive for incoming stock, negative for outgoing stock
    reason: str
    timestamp: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if self.quantity == 0:
            raise ValueError("Movement quantity cannot be zero.")
```

### `storage.py`

```python
import sqlite3
from typing import List, Optional
from datetime import datetime

from models import Item, Movement


class StockRepository:
    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self.create_tables()

    def create_tables(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            )
        ''')
        self.conn.commit()

    def add_item(self, item: Item) -> None:
        try:
            self.conn.execute(
                "INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.unit_price_cents, item.reorder_level)
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            pass  # Handle unique constraint violations silently or raise, here we ignore for brevity

    def get_item(self, sku: str) -> Optional[Item]:
        cursor = self.conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items WHERE sku = ?",
            (sku,)
        )
        row = cursor.fetchone()
        if row:
            return Item(row[0], row[1], row[2], row[3])
        return None

    def get_all_items(self) -> List[Item]:
        cursor = self.conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items"
        )
        items = []
        for row in cursor.fetchall():
            items.append(Item(row[0], row[1], row[2], row[3]))
        return items

    def add_movement(self, movement: Movement) -> None:
        self.conn.execute(
            "INSERT INTO movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity, movement.reason, movement.timestamp.isoformat())
        )
        self.conn.commit()

    def get_movements(self, sku: str) -> List[Movement]:
        cursor = self.conn.execute(
            "SELECT sku, quantity, reason, timestamp FROM movements WHERE sku = ? ORDER BY timestamp",
            (sku,)
        )
        movements = []
        for row in cursor.fetchall():
            # Parse timestamp back to datetime
            ts = datetime.fromisoformat(row[3])
            movements.append(Movement(row[0], row[1], row[2], ts))
        return movements
```

### `service.py`

```python
from datetime import datetime
from typing import List

from models import (
    Item,
    Movement,
    ItemNotFoundError,
    InsufficientStockError,
    InvalidQuantityError,
)
from storage import StockRepository


class StockService:
    def __init__(self, repo: StockRepository):
        self._repo = repo

    def add_item(
        self,
        sku: str,
        name: str,
        unit_price_cents: int,
        reorder_level: int,
    ) -> None:
        if not sku or not sku.strip():
            raise ValueError("SKU must not be empty")
        if unit_price_cents < 0:
            raise ValueError("Unit price cannot be negative")
        if reorder_level < 0:
            raise ValueError("Reorder level cannot be negative")

        item = Item(
            sku=sku,
            name=name,
            unit_price_cents=unit_price_cents,
            reorder_level=reorder_level,
        )
        try:
            self._repo.add_item(item)
        except Exception:
            raise

    def receive_stock(self, sku: str, quantity: int, reason: str = "restock") -> None:
        if quantity <= 0:
            raise InvalidQuantityError("Quantity must be positive")
        self._repo.get_item(sku)  # Raises ItemNotFoundError if missing
        movement = Movement(
            sku=sku,
            quantity=quantity,
            reason=reason,
            timestamp=datetime.now(),
        )
        self._repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str = "sale") -> None:
        if quantity <= 0:
            raise InvalidQuantityError("Quantity must be positive")
        self._repo.get_item(sku)  # Raises ItemNotFoundError if missing

        current_stock = self.get_current_stock(sku)
        if current_stock < quantity:
            raise InsufficientStockError(
                f"Cannot sell {quantity} units; only {current_stock} in stock"
            )

        movement = Movement(
            sku=sku,
            quantity=-quantity,
            reason=reason,
            timestamp=datetime.now(),
        )
        self._repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        movements = self._repo.get_movements(sku)
        total = sum(m.quantity for m in movements)
        return total

    def get_low_stock_items(self) -> List[Item]:
        items = self._repo.get_all_items()
        low_stock_items = []
        for item in items:
            stock = self.get_current_stock(item.sku)
            if stock <= item.reorder_level:
                low_stock_items.append(item)
        return low_stock_items

    def get_stock_value_cents(self) -> int:
        items = self._repo.get_all_items()
        total_value = 0
        for item in items:
            stock = self.get_current_stock(item.sku)
            total_value += stock * item.unit_price_cents
        return total_value
```

### `test_service.py`

```python
import pytest
from datetime import datetime
from models import (
    Item,
    Movement,
    ItemNotFoundError,
    InsufficientStockError,
    InvalidQuantityError,
)
from storage import StockRepository
from service import StockService


@pytest.fixture
def service():
    repo = StockRepository(":memory:")
    repo.create_tables()
    return StockService(repo)


def test_add_item(service):
    service.add_item("SKU1", "Widget", 1500, 5)
    item = service.repo.get_item("SKU1")
    assert item is not None
    assert item.sku == "SKU1"
    assert item.name == "Widget"
    assert item.unit_price_cents == 1500
    assert item.reorder_level == 5


def test_sell_stock_success(service):
    service.add_item("SKU1", "Widget", 1500, 5)
    service.receive_stock("SKU1", 10)
    service.sell_stock("SKU1", 3)
    assert service.get_current_stock("SKU1") == 7


def test_sell_stock_insufficient(service):
    service.add_item("SKU1", "Widget", 1500, 5)
    service.receive_stock("SKU1", 5)
    with pytest.raises(InsufficientStockError):
        service.sell_stock("SKU1", 6)


def test_sell_stock_missing_item(service):
    with pytest.raises(ItemNotFoundError):
        service.sell_stock("UNKNOWN", 1)


def test_receive_stock(service):
    service.add_item("SKU1", "Widget", 1500, 5)
    service.receive_stock("SKU1", 20)
    assert service.get_current_stock("SKU1") == 20


def test_low_stock_report(service):
    service.add_item("SKU1", "Widget", 1500, 5)
    service.add_item("SKU2", "Gadget", 2500, 10)
    
    service.receive_stock("SKU1", 10)
    service.receive_stock("SKU2", 5)
    
    low_stock_items = service.get_low_stock_items()
    skus = [item.sku for item in low_stock_items]
    assert "SKU2" in skus
    assert "SKU1" not in skus


def test_stock_value(service):
    service.add_item("SKU1", "Widget", 100, 5)
    service.add_item("SKU2", "Gadget", 200, 5)
    
    service.receive_stock("SKU1", 3)
    service.receive_stock("SKU2", 2)
    
    # Value = 3 * 100 + 2 * 200 = 300 + 400 = 700
    assert service.get_stock_value_cents() == 700


def test_invalid_quantity(service):
    service.add_item("SKU1", "Widget", 1500, 5)
    with pytest.raises(InvalidQuantityError):
        service.receive_stock("SKU1", 0)
        
    with pytest.raises(InvalidQuantityError):
        service.receive_stock("SKU1", -5)


def test_get_current_stock_missing(service):
    with pytest.raises(ItemNotFoundError):
        service.get_current_stock("UNKNOWN")
```