### `models.py`

```python
"""Core data structures and exception classes for the stock keeping package."""

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Item:
    """Represents a product in the shop's inventory."""
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int


@dataclass
class Movement:
    """Represents a change in stock quantity for an item."""
    sku: str
    quantity: int  # signed: positive for incoming, negative for outgoing
    reason: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# --- Exception Classes ---

class ItemNotFoundError(Exception):
    """Raised when an item is not found in the inventory."""
    pass


class InsufficientStockError(Exception):
    """Raised when a sale exceeds the available stock."""
    pass


class InvalidQuantityError(Exception):
    """Raised when an invalid quantity (non-positive or non-integer) is provided."""
    pass
```

### `storage.py`

```python
"""SQLite repository for storing and retrieving items and stock movements."""

import sqlite3
from typing import List, Optional

from models import Item, Movement


class StockRepository:
    """Handles persistence of stock data using SQLite."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")

    def create_tables(self) -> None:
        """Creates the database tables if they do not exist."""
        cursor = self._conn.cursor()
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
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            )
        """)
        self._conn.commit()

    def add_item(self, item: Item) -> None:
        """Inserts a new item into the inventory."""
        cursor = self._conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.unit_price_cents, item.reorder_level)
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            # Unique constraint on SKU
            raise ValueError(f"Item with SKU '{item.sku}' already exists.")

    def get_item(self, sku: str) -> Optional[Item]:
        """Retrieves an item by its SKU. Returns None if not found."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM items WHERE sku = ?", (sku,))
        row = cursor.fetchone()
        if row is None:
            return None
        return Item(
            sku=row["sku"],
            name=row["name"],
            unit_price_cents=row["unit_price_cents"],
            reorder_level=row["reorder_level"]
        )

    def get_all_items(self) -> List[Item]:
        """Retrieves all items in the inventory."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM items")
        rows = cursor.fetchall()
        return [
            Item(
                sku=row["sku"],
                name=row["name"],
                unit_price_cents=row["unit_price_cents"],
                reorder_level=row["reorder_level"]
            )
            for row in rows
        ]

    def add_movement(self, movement: Movement) -> None:
        """Records a stock movement."""
        cursor = self._conn.cursor()
        cursor.execute(
            "INSERT INTO movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity, movement.reason, movement.timestamp.isoformat())
        )
        self._conn.commit()

    def get_movements(self, sku: str) -> List[Movement]:
        """Retrieves all movements for a specific item."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM movements WHERE sku = ? ORDER BY timestamp", (sku,))
        rows = cursor.fetchall()
        movements = []
        for row in rows:
            # Parse timestamp back to datetime
            timestamp_str = row["timestamp"]
            # Handle potential timezone issues if stored without 'Z' or offset
            from datetime import datetime
            try:
                ts = datetime.fromisoformat(timestamp_str)
            except ValueError:
                # Fallback for older Python or specific formats if needed
                ts = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
            
            movements.append(Movement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=ts
            ))
        return movements

    def get_total_quantity(self, sku: str) -> int:
        """Calculates the current total stock quantity for an item based on movements."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT COALESCE(SUM(quantity), 0) FROM movements WHERE sku = ?", (sku,))
        row = cursor.fetchone()
        return row[0] if row else 0

    def close(self):
        """Closes the database connection."""
        self._conn.close()
```

### `service.py`

```python
"""Business logic layer for stock keeping operations."""

from typing import List

from models import (
    Item,
    Movement,
    ItemNotFoundError,
    InsufficientStockError,
    InvalidQuantityError
)
from storage import StockRepository


class StockService:
    """Provides high-level stock management operations over the StockRepository."""

    def __init__(self, repo: StockRepository):
        self.repo = repo
        self.repo.create_tables()

    def add_item(self, sku: str, name: str, unit_price_cents: int, reorder_level: int) -> None:
        """Adds a new item to the inventory."""
        if not sku or not isinstance(sku, str):
            raise ValueError("SKU must be a non-empty string")
        if not name or not isinstance(name, str):
            raise ValueError("Name must be a non-empty string")
        if not isinstance(unit_price_cents, int) or unit_price_cents < 0:
            raise ValueError("Unit price must be a non-negative integer")
        if not isinstance(reorder_level, int) or reorder_level < 0:
            raise ValueError("Reorder level must be a non-negative integer")

        item = Item(
            sku=sku,
            name=name,
            unit_price_cents=unit_price_cents,
            reorder_level=reorder_level
        )
        try:
            self.repo.add_item(item)
        except ValueError as e:
            # Re-raise or wrap if needed, but current impl raises ValueError from repo
            raise e

    def _validate_quantity(self, quantity: int) -> None:
        """Validates that a quantity is a positive integer."""
        if not isinstance(quantity, int):
            raise InvalidQuantityError("Quantity must be an integer")
        if quantity <= 0:
            raise InvalidQuantityError("Quantity must be positive")

    def _ensure_item_exists(self, sku: str) -> Item:
        """Retrieves an item by SKU or raises ItemNotFoundError."""
        item = self.repo.get_item(sku)
        if item is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")
        return item

    def receive_stock(self, sku: str, quantity: int, reason: str = 'restock') -> None:
        """Adds stock to an existing item."""
        self._validate_quantity(quantity)
        item = self._ensure_item_exists(sku)
        
        movement = Movement(
            sku=sku,
            quantity=quantity,  # Positive for incoming
            reason=reason
        )
        self.repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str = 'sale') -> None:
        """Removes stock from an existing item, ensuring stock does not go negative."""
        self._validate_quantity(quantity)
        item = self._ensure_item_exists(sku)
        
        current_stock = self.repo.get_total_quantity(sku)
        
        if current_stock < quantity:
            raise InsufficientStockError(
                f"Insufficient stock for SKU '{sku}'. "
                f"Requested: {quantity}, Available: {current_stock}"
            )
            
        movement = Movement(
            sku=sku,
            quantity=-quantity,  # Negative for outgoing
            reason=reason
        )
        self.repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        """Returns the current stock quantity for an item."""
        self._ensure_item_exists(sku)
        return self.repo.get_total_quantity(sku)

    def get_low_stock_items(self) -> List[Item]:
        """Returns items where current stock is at or below the reorder level."""
        items = self.repo.get_all_items()
        low_stock_items = []
        
        for item in items:
            current_stock = self.repo.get_total_quantity(item.sku)
            if current_stock <= item.reorder_level:
                low_stock_items.append(item)
                
        return low_stock_items

    def get_stock_value_cents(self) -> int:
        """Calculates the total value of all current stock in cents."""
        items = self.repo.get_all_items()
        total_value = 0
        
        for item in items:
            current_stock = self.repo.get_total_quantity(item.sku)
            total_value += current_stock * item.unit_price_cents
            
        return total_value
```

### `test_service.py`

```python
"""Pytest tests for the StockService using an in-memory SQLite database."""

import pytest
from models import ItemNotFoundError, InsufficientStockError, InvalidQuantityError
from storage import StockRepository
from service import StockService


@pytest.fixture
def service():
    """Creates a StockService with an in-memory database for testing."""
    repo = StockRepository(':memory:')
    svc = StockService(repo)
    # Helper to add common test items
    svc.add_item('SKU001', 'Widget', 1000, 5)  # $10.00, reorder at 5
    svc.add_item('SKU002', 'Gadget', 2000, 10)  # $20.00, reorder at 10
    return svc


def test_add_item(service: StockService):
    """Test adding a new item."""
    service.add_item('SKU003', 'Doohickey', 500, 0)
    item = service.repo.get_item('SKU003')
    assert item is not None
    assert item.name == 'Doohickey'
    assert item.unit_price_cents == 500

    # Test duplicate SKU
    with pytest.raises(ValueError):
        service.add_item('SKU003', 'Doohickey', 500, 0)


def test_sell_stock_success(service: StockService):
    """Test selling stock when sufficient quantity exists."""
    service.receive_stock('SKU001', 10)
    service.sell_stock('SKU001', 4)
    
    assert service.get_current_stock('SKU001') == 6


def test_sell_stock_insufficient(service: StockService):
    """Test selling stock when insufficient quantity exists."""
    service.receive_stock('SKU001', 3)
    
    with pytest.raises(InsufficientStockError):
        service.sell_stock('SKU001', 5)


def test_sell_stock_missing_item(service: StockService):
    """Test selling stock for a non-existent item."""
    with pytest.raises(ItemNotFoundError):
        service.sell_stock('MISSING', 1)


def test_receive_stock(service: StockService):
    """Test receiving stock."""
    service.receive_stock('SKU001', 10)
    service.receive_stock('SKU001', 5)
    
    assert service.get_current_stock('SKU001') == 15


def test_low_stock_report(service: StockService):
    """Test low stock reporting."""
    # SKU001 reorder level is 5, SKU002 reorder level is 10
    service.receive_stock('SKU001', 3)  # Below reorder level (3 <= 5)
    service.receive_stock('SKU002', 15)  # Above reorder level (15 > 10)
    
    low_stock = service.get_low_stock_items()
    skus = [item.sku for item in low_stock]
    
    assert 'SKU001' in skus
    assert 'SKU002' not in skus


def test_stock_value(service: StockService):
    """Test stock value calculation."""
    # SKU001: 10 units * 1000 cents = 10000
    # SKU002: 0 units * 2000 cents = 0
    service.receive_stock('SKU001', 10)
    
    assert service.get_stock_value_cents() == 10000
    
    # Add more
    service.receive_stock('SKU002', 2)  # 2 * 2000 = 4000
    assert service.get_stock_value_cents() == 14000


def test_invalid_quantity(service: StockService):
    """Test error cases for invalid quantities."""
    # Zero quantity
    with pytest.raises(InvalidQuantityError):
        service.receive_stock('SKU001', 0)
    
    # Negative quantity
    with pytest.raises(InvalidQuantityError):
        service.receive_stock('SKU001', -5)
    
    # Non-integer quantity
    with pytest.raises(InvalidQuantityError):
        service.receive_stock('SKU001', 5.5)


def test_get_current_stock_missing(service: StockService):
    """Test getting stock for a non-existent item."""
    with pytest.raises(ItemNotFoundError):
        service.get_current_stock('MISSING')
```