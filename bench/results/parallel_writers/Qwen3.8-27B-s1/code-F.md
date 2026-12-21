### `models.py`

```python
"""
models.py

Defines the core data structures and exception hierarchy for the stock management package.
This module contains only definitions using standard library dataclasses and built-in exceptions.
"""

from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class Item:
    """
    Represents a product in the inventory.
    
    Attributes:
        sku (str): Unique Stock Keeping Unit identifier.
        name (str): Human-readable name of the product.
        unit_price_cents (int): Price of the item in cents to avoid floating point issues.
        reorder_level (int): Threshold at which the item is considered low on stock.
    """
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int


@dataclass(frozen=True)
class StockMovement:
    """
    Represents a change in stock quantity for a specific item.
    
    Attributes:
        sku (str): The SKU of the item being moved.
        quantity_delta (int): The amount added or removed. Positive for receiving, negative for selling.
        reason (str): A string describing why the movement occurred.
        timestamp (float): Unix timestamp indicating when the movement happened.
    """
    sku: str
    quantity_delta: int
    reason: str
    timestamp: float


class ItemNotFoundError(Exception):
    """
    Raised when an operation requests an item that does not exist in the system.
    """
    pass


class InsufficientStockError(Exception):
    """
    Raised when attempting to sell more stock than is currently available.
    
    Attributes:
        sku (str): The SKU of the item with insufficient stock.
        required_qty (int): The quantity that was requested to be sold.
    """
    def __init__(self, sku: str, required_qty: int, *args: Any, **kwargs: Any) -> None:
        super().__init__(args, kwargs)
        self.sku = sku
        self.required_qty = required_qty
```

### `storage.py`

```python
"""
Storage layer for the stock management system.

This module provides the `Repository` class, which handles persistence
using SQLite. It manages the database schema and performs CRUD operations
for stock items and movements.
"""

import sqlite3
from typing import List, Optional

from models import Item, StockMovement


class Repository:
    """
    SQLite-based repository for stock items and movements.

    Manages the database connection, schema creation, and data access.
    """

    def __init__(self, db_path: str):
        """
        Initialize the repository with a database path.

        Args:
            db_path: Path to the SQLite database file. Use ':memory:' for in-memory database.
        """
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self.create_tables()

    def create_tables(self):
        """Create the necessary database tables if they do not exist."""
        cursor = self._conn.cursor()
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
                quantity_delta INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            )
        ''')
        self._conn.commit()

    def save_item(self, item: Item):
        """
        Insert or update an item in the database.

        Args:
            item: The Item to save.
        """
        cursor = self._conn.cursor()
        cursor.execute('''
            INSERT INTO items (sku, name, unit_price_cents, reorder_level)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sku) DO UPDATE SET
                name = excluded.name,
                unit_price_cents = excluded.unit_price_cents,
                reorder_level = excluded.reorder_level
        ''', (item.sku, item.name, item.unit_price_cents, item.reorder_level))
        self._conn.commit()

    def get_item(self, sku: str) -> Optional[Item]:
        """
        Retrieve an item by its SKU.

        Args:
            sku: The Stock Keeping Unit to look up.

        Returns:
            The Item object if found, otherwise None.
        """
        cursor = self._conn.cursor()
        cursor.execute('SELECT * FROM items WHERE sku = ?', (sku,))
        row = cursor.fetchone()
        if row is None:
            return None
        return Item(
            sku=row['sku'],
            name=row['name'],
            unit_price_cents=row['unit_price_cents'],
            reorder_level=row['reorder_level']
        )

    def get_all_items(self) -> List[Item]:
        """
        Retrieve all items from the database.

        Returns:
            A list of all Item objects.
        """
        cursor = self._conn.cursor()
        cursor.execute('SELECT * FROM items')
        rows = cursor.fetchall()
        return [
            Item(
                sku=row['sku'],
                name=row['name'],
                unit_price_cents=row['unit_price_cents'],
                reorder_level=row['reorder_level']
            )
            for row in rows
        ]

    def save_movement(self, movement: StockMovement):
        """
        Record a stock movement.

        Args:
            movement: The StockMovement to save.
        """
        cursor = self._conn.cursor()
        cursor.execute('''
            INSERT INTO movements (sku, quantity_delta, reason, timestamp)
            VALUES (?, ?, ?, ?)
        ''', (movement.sku, movement.quantity_delta, movement.reason, movement.timestamp))
        self._conn.commit()

    def get_movements_for_item(self, sku: str) -> List[StockMovement]:
        """
        Retrieve all stock movements for a specific item.

        Args:
            sku: The Stock Keeping Unit to look up movements for.

        Returns:
            A list of StockMovement objects associated with the SKU.
        """
        cursor = self._conn.cursor()
        cursor.execute(
            'SELECT sku, quantity_delta, reason, timestamp FROM movements WHERE sku = ? ORDER BY timestamp',
            (sku,)
        )
        rows = cursor.fetchall()
        return [
            StockMovement(
                sku=row['sku'],
                quantity_delta=row['quantity_delta'],
                reason=row['reason'],
                timestamp=row['timestamp']
            )
            for row in rows
        ]

    def get_current_stock_quantity(self, sku: str) -> int:
        """
        Calculate the current stock quantity for an item based on movements.

        Args:
            sku: The Stock Keeping Unit to check.

        Returns:
            The total quantity in stock (sum of all deltas). Returns 0 if no movements exist.
        """
        cursor = self._conn.cursor()
        cursor.execute(
            'SELECT COALESCE(SUM(quantity_delta), 0) AS total FROM movements WHERE sku = ?',
            (sku,)
        )
        row = cursor.fetchone()
        if row is None:
            return 0
        return int(row['total'])

    def delete_all(self):
        """Delete all items and movements from the database."""
        cursor = self._conn.cursor()
        cursor.execute('DELETE FROM movements')
        cursor.execute('DELETE FROM items')
        self._conn.commit()

    def close(self):
        """Close the database connection."""
        if self._conn:
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
```

### `service.py`

```python
from models import Item, StockMovement, ItemNotFoundError, InsufficientStockError
from storage import Repository


class StockService:
    def __init__(self, repo: Repository):
        self.repo = repo

    def add_item(self, item: Item):
        self.repo.save_item(item)

    def receive_stock(self, sku: str, quantity: int, reason: str):
        if self.repo.get_item(sku) is None:
            raise ItemNotFoundError(f"Item {sku} not found")
        
        movement = StockMovement(sku, quantity, reason, 0.0) # Timestamp placeholder
        self.repo.save_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str):
        item = self.repo.get_item(sku)
        if item is None:
            raise ItemNotFoundError(f"Item {sku} not found")
        
        current_stock = self.get_current_stock(sku)
        if current_stock < quantity:
            raise InsufficientStockError(sku, quantity)
        
        movement = StockMovement(sku, -quantity, reason, 0.0)
        self.repo.save_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        movements = self.repo.get_movements_for_item(sku)
        return sum(m.quantity_delta for m in movements)

    def get_low_stock_items(self) -> list[Item]:
        all_items = self.repo.get_all_items()
        low_stock = []
        for item in all_items:
            if self.get_current_stock(item.sku) <= item.reorder_level:
                low_stock.append(item)
        return low_stock

    def get_total_stock_value_cents(self) -> int:
        all_items = self.repo.get_all_items()
        total = 0
        for item in all_items:
            total += self.get_current_stock(item.sku) * item.unit_price_cents
        return total
```

### `test_service.py`

```python
import pytest
import time
from models import Item, ItemNotFoundError, InsufficientStockError
from storage import Repository
from service import StockService

@pytest.fixture
def service():
    repo = Repository(":memory:")
    repo.create_tables()
    yield StockService(repo)

def test_add_item_and_stock(service: StockService):
    item = Item("SKU1", "Widget", 100, 5)
    service.add_item(item)
    
    service.receive_stock("SKU1", 10, "Initial restock")
    assert service.get_current_stock("SKU1") == 10

def test_sell_updates_stock(service: StockService):
    item = Item("SKU2", "Gadget", 200, 0)
    service.add_item(item)
    service.receive_stock("SKU2", 5, "Restock")
    
    service.sell_stock("SKU2", 3, "Sale")
    assert service.get_current_stock("SKU2") == 2

def test_sell_insufficient_raises_error(service: StockService):
    item = Item("SKU3", "Doohickey", 300, 0)
    service.add_item(item)
    service.receive_stock("SKU3", 2, "Restock")
    
    with pytest.raises(InsufficientStockError) as exc_info:
        service.sell_stock("SKU3", 5, "Sale")
    assert exc_info.value.sku == "SKU3"
    assert exc_info.value.required_qty == 5

def test_sell_unknown_item_raises_error(service: StockService):
    with pytest.raises(ItemNotFoundError):
        service.sell_stock("UNKNOWN", 1, "Sale")

def test_low_stock_report(service: StockService):
    item1 = Item("SKU_A", "Alpha", 100, 5)
    item2 = Item("SKU_B", "Beta", 200, 10)
    
    service.add_item(item1)
    service.add_item(item2)
    
    # SKU_A is at reorder level (5 <= 5), SKU_B is above (0 < 10)
    service.receive_stock("SKU_A", 5, "Restock")
    service.receive_stock("SKU_B", 15, "Restock")
    
    low_stock = service.get_low_stock_items()
    assert len(low_stock) == 1
    assert low_stock[0].sku == "SKU_A"

def test_stock_value_calculation(service: StockService):
    item1 = Item("SKU_V1", "Valuable", 500, 0)
    item2 = Item("SKU_V2", "Less Valuable", 100, 0)
    
    service.add_item(item1)
    service.add_item(item2)
    
    service.receive_stock("SKU_V1", 4, "Restock")
    service.receive_stock("SKU_V2", 10, "Restock")
    
    # Value = (4 * 500) + (10 * 100) = 2000 + 1000 = 3000
    assert service.get_total_stock_value_cents() == 3000
```