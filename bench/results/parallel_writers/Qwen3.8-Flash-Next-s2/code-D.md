### `models.py`

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class Item:
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int

@dataclass
class StockMovement:
    sku: str
    quantity: int
    reason: str
    timestamp: str

class ShopError(Exception):
    """Base exception for shop operations."""
    pass

class ItemNotFound(ShopError):
    """Raised when an item with a given SKU does not exist."""
    pass

class InsufficientStock(ShopError):
    """Raised when attempting to sell more stock than available."""
    pass

class InvalidQuantity(ShopError):
    """Raised when a quantity is invalid (e.g., negative or zero)."""
    pass

class DuplicateItem(ShopError):
    """Raised when attempting to add an item with a SKU that already exists."""
    pass
```

### `storage.py`

```python
import sqlite3
from typing import List

from models import Item, StockMovement, ItemNotFound, DuplicateItem


class Repository:
    def __init__(self, db_path: str) -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.create_tables()

    def create_tables(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stock_movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            )
            """
        )
        self.conn.commit()

    def add_item(self, item: Item) -> None:
        try:
            self.conn.execute(
                "INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.unit_price_cents, item.reorder_level),
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            raise DuplicateItem(f"Item with SKU '{item.sku}' already exists.")

    def get_item(self, sku: str) -> Item:
        row = self.conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items WHERE sku = ?",
            (sku,),
        ).fetchone()

        if row is None:
            raise ItemNotFound(f"Item with SKU '{sku}' not found.")

        return Item(
            sku=row["sku"],
            name=row["name"],
            unit_price_cents=row["unit_price_cents"],
            reorder_level=row["reorder_level"],
        )

    def add_movement(self, movement: StockMovement) -> None:
        self.conn.execute(
            "INSERT INTO stock_movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity, movement.reason, movement.timestamp),
        )
        self.conn.commit()

    def get_movements_for_sku(self, sku: str) -> List[StockMovement]:
        rows = self.conn.execute(
            "SELECT sku, quantity, reason, timestamp FROM stock_movements WHERE sku = ?",
            (sku,),
        ).fetchall()

        return [
            StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    def get_all_items(self) -> List[Item]:
        rows = self.conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items"
        ).fetchall()

        return [
            Item(
                sku=row["sku"],
                name=row["name"],
                unit_price_cents=row["unit_price_cents"],
                reorder_level=row["reorder_level"],
            )
            for row in rows
        ]
```

### `service.py`

```python
from typing import List
from datetime import datetime, timezone

from models import (
    Item,
    StockMovement,
    InsufficientStock,
    InvalidQuantity,
    ItemNotFound,
)
from storage import Repository


class StockService:
    def __init__(self, repo: Repository):
        self.repo = repo

    def add_item(
        self, sku: str, name: str, unit_price_cents: int, reorder_level: int
    ) -> None:
        """
        Adds a new item to the stock system.
        Raises DuplicateItem if the SKU already exists (handled by Repository).
        """
        item = Item(sku, name, unit_price_cents, reorder_level)
        self.repo.add_item(item)

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        """
        Records a stock receipt (positive movement).
        Raises ItemNotFound if the item does not exist.
        Raises InvalidQuantity if the quantity is not positive.
        """
        # Verify item existence (raises ItemNotFound if missing)
        self.repo.get_item(sku)

        if quantity <= 0:
            raise InvalidQuantity("Receive quantity must be positive.")

        timestamp = datetime.now(timezone.utc).isoformat()
        movement = StockMovement(sku, quantity, reason, timestamp)
        self.repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str) -> None:
        """
        Records a stock sale (negative movement).
        Raises ItemNotFound if the item does not exist.
        Raises InvalidQuantity if the quantity is not positive.
        Raises InsufficientStock if selling would result in negative stock.
        """
        # Verify item existence (raises ItemNotFound if missing)
        self.repo.get_item(sku)

        if quantity <= 0:
            raise InvalidQuantity("Sell quantity must be positive.")

        current_stock = self.get_current_stock(sku)

        if current_stock < quantity:
            raise InsufficientStock(
                f"Insufficient stock for {sku}. Current: {current_stock}, Requested: {quantity}"
            )

        timestamp = datetime.now(timezone.utc).isoformat()
        movement = StockMovement(sku, -quantity, reason, timestamp)
        self.repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        """
        Calculates the current stock quantity for a given SKU.
        Raises ItemNotFound if the item does not exist.
        """
        # Verify item existence (raises ItemNotFound if missing)
        self.repo.get_item(sku)

        movements = self.repo.get_movements_for_sku(sku)
        return sum(m.quantity for m in movements)

    def get_low_stock_items(self) -> List[Item]:
        """
        Returns a list of Items where current stock is <= reorder_level.
        """
        low_stock_items = []
        all_items = self.repo.get_all_items()

        for item in all_items:
            current_stock = self.get_current_stock(item.sku)
            if current_stock <= item.reorder_level:
                low_stock_items.append(item)

        return low_stock_items

    def get_total_stock_value_cents(self) -> int:
        """
        Calculates the total value of all stock on hand in cents.
        """
        total_value = 0
        all_items = self.repo.get_all_items()

        for item in all_items:
            current_stock = self.get_current_stock(item.sku)
            if current_stock > 0:
                total_value += current_stock * item.unit_price_cents

        return total_value
```

### `test_service.py`

```python
import pytest
from models import (
    Item,
    StockMovement,
    ShopError,
    ItemNotFound,
    InsufficientStock,
    InvalidQuantity,
    DuplicateItem
)
from storage import Repository
from service import StockService


@pytest.fixture
def service() -> StockService:
    """Setup a fresh in-memory repository and service for each test."""
    repo = Repository(":memory:")
    return StockService(repo)


def test_add_item_and_get_current_stock_zero(service: StockService) -> None:
    """Test that a new item is added and defaults to 0 stock."""
    service.add_item("SKU-1", "Apple", 100, 5)
    assert service.get_current_stock("SKU-1") == 0


def test_receive_stock_and_sell_stock(service: StockService) -> None:
    """Test adding and removing stock."""
    service.add_item("SKU-1", "Apple", 100, 5)
    
    # Receive 10 apples
    service.receive_stock("SKU-1", 10, "Delivery from supplier")
    assert service.get_current_stock("SKU-1") == 10
    
    # Sell 3 apples
    service.sell_stock("SKU-1", 3, "Sold to customer A")
    assert service.get_current_stock("SKU-1") == 7


def test_sell_stock_fails_if_insufficient(service: StockService) -> None:
    """Test that selling more stock than available raises InsufficientStock."""
    service.add_item("SKU-1", "Apple", 100, 5)
    service.receive_stock("SKU-1", 5, "Initial stock")
    
    with pytest.raises(InsufficientStock):
        service.sell_stock("SKU-1", 10, "Attempted oversell")
    
    # Verify stock is unchanged
    assert service.get_current_stock("SKU-1") == 5


def test_sell_stock_fails_if_item_not_found(service: StockService) -> None:
    """Test that selling an unknown item raises ItemNotFound."""
    with pytest.raises(ItemNotFound):
        service.sell_stock("UNKNOWN-1", 1, "Attempted sale of unknown item")


def test_add_item_fails_if_duplicate(service: StockService) -> None:
    """Test that adding an item with an existing SKU raises DuplicateItem."""
    service.add_item("SKU-1", "Apple", 100, 5)
    
    with pytest.raises(DuplicateItem):
        service.add_item("SKU-1", "Red Apple", 120, 3)


def test_receive_stock_fails_if_negative_quantity(service: StockService) -> None:
    """Test that receiving stock with a non-positive quantity raises InvalidQuantity."""
    service.add_item("SKU-1", "Apple", 100, 5)
    
    with pytest.raises(InvalidQuantity):
        service.receive_stock("SKU-1", -5, "Invalid return")
    
    # Also check for zero quantity
    with pytest.raises(InvalidQuantity):
        service.receive_stock("SKU-1", 0, "Invalid zero delivery")


def test_get_low_stock_items(service: StockService) -> None:
    """Test the low stock report identifies items at or below reorder level."""
    # Item 1: Low Stock (Reorder level 5, Current 2)
    service.add_item("SKU-LOW", "Banana", 50, 5)
    service.receive_stock("SKU-LOW", 2, "Initial stock")
    
    # Item 2: High Stock (Reorder level 3, Current 10)
    service.add_item("SKU-HIGH", "Cherry", 20, 3)
    service.receive_stock("SKU-HIGH", 10, "Initial stock")
    
    # Item 3: Exactly at Reorder Level (Reorder level 1, Current 1)
    service.add_item("SKU-EXACT", "Date", 10, 1)
    service.receive_stock("SKU-EXACT", 1, "Initial stock")

    low_items = service.get_low_stock_items()
    skus = [item.sku for item in low_items]
    
    assert "SKU-LOW" in skus
    assert "SKU-EXACT" in skus
    assert "SKU-HIGH" not in skus


def test_get_total_stock_value(service: StockService) -> None:
    """Test calculating the total value of stock on hand."""
    service.add_item("SKU-1", "Apple", 100, 5)
    service.add_item("SKU-2", "Apple", 200, 10)
    
    # SKU-1: 5 items * 100 cents = 500 cents
    service.receive_stock("SKU-1", 5, "Stock 1")
    
    # SKU-2: 2 items * 200 cents = 400 cents
    service.receive_stock("SKU-2", 2, "Stock 2")
    
    total_value = service.get_total_stock_value_cents()
    assert total_value == 500 + 400
```