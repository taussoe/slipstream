### `models.py`

```python
from dataclasses import dataclass
from typing import List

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
    pass

class ItemNotFound(ShopError):
    pass

class InsufficientStock(ShopError):
    pass

class InvalidQuantity(ShopError):
    pass

class DuplicateItem(ShopError):
    pass
```

### `storage.py`

```python
import sqlite3
from typing import List

from models import Item, StockMovement, DuplicateItem, ItemNotFound


class Repository:
    def __init__(self, db_path: str) -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.create_tables()

    def create_tables(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS stock_movements (
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY(sku) REFERENCES items(sku)
            )
            """
        )
        self.conn.commit()

    def add_item(self, item: Item) -> None:
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                "INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.unit_price_cents, item.reorder_level)
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            raise DuplicateItem(f"Item with SKU '{item.sku}' already exists.")

    def get_item(self, sku: str) -> Item:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items WHERE sku = ?",
            (sku,)
        )
        row = cursor.fetchone()
        if row is None:
            raise ItemNotFound(f"Item with SKU '{sku}' not found.")
        return Item(
            sku=row["sku"],
            name=row["name"],
            unit_price_cents=row["unit_price_cents"],
            reorder_level=row["reorder_level"]
        )

    def add_movement(self, movement: StockMovement) -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO stock_movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity, movement.reason, movement.timestamp)
        )
        self.conn.commit()

    def get_movements_for_sku(self, sku: str) -> List[StockMovement]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT sku, quantity, reason, timestamp FROM stock_movements WHERE sku = ? ORDER BY rowid",
            (sku,)
        )
        rows = cursor.fetchall()
        return [
            StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=row["timestamp"]
            )
            for row in rows
        ]

    def get_all_items(self) -> List[Item]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items"
        )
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
```

### `service.py`

```python
from typing import List
from datetime import datetime
from models import Item, StockMovement, ItemNotFound, InsufficientStock, InvalidQuantity
from storage import Repository


class StockService:
    def __init__(self, repo: Repository) -> None:
        self._repo = repo

    def add_item(self, sku: str, name: str, unit_price_cents: int, reorder_level: int) -> None:
        item = Item(sku=sku, name=name, unit_price_cents=unit_price_cents, reorder_level=reorder_level)
        self._repo.add_item(item)

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        if quantity <= 0:
            raise InvalidQuantity(f"Quantity must be positive, got {quantity}")
        # Verify item exists
        self._repo.get_item(sku)
        timestamp = datetime.utcnow().isoformat()
        movement = StockMovement(sku=sku, quantity=quantity, reason=reason, timestamp=timestamp)
        self._repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str) -> None:
        if quantity <= 0:
            raise InvalidQuantity(f"Quantity must be positive, got {quantity}")
        # Verify item exists
        self._repo.get_item(sku)
        current_stock = self._get_current_stock_raw(sku)
        if current_stock < quantity:
            raise InsufficientStock(f"Insufficient stock for {sku}: requested {quantity}, have {current_stock}")
        timestamp = datetime.utcnow().isoformat()
        movement = StockMovement(sku=sku, quantity=-quantity, reason=reason, timestamp=timestamp)
        self._repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        # Verify item exists
        self._repo.get_item(sku)
        return self._get_current_stock_raw(sku)

    def _get_current_stock_raw(self, sku: str) -> int:
        movements = self._repo.get_movements_for_sku(sku)
        return sum(m.quantity for m in movements)

    def get_low_stock_items(self) -> List[Item]:
        items = self._repo.get_all_items()
        low_stock_items = []
        for item in items:
            current = self._get_current_stock_raw(item.sku)
            if current <= item.reorder_level:
                low_stock_items.append(item)
        return low_stock_items

    def get_total_stock_value_cents(self) -> int:
        total_value = 0
        items = self._repo.get_all_items()
        for item in items:
            stock = self._get_current_stock_raw(item.sku)
            total_value += stock * item.unit_price_cents
        return total_value
```

### `test_service.py`

```python
import pytest
from models import Item, StockMovement, ItemNotFound, InsufficientStock, InvalidQuantity, DuplicateItem
from storage import Repository
from service import StockService


@pytest.fixture
def repo():
    return Repository(':memory:')


@pytest.fixture
def service(repo):
    return StockService(repo)


def test_add_item_and_get_current_stock_zero(service):
    service.add_item("SKU1", "Widget", 1000, 5)
    assert service.get_current_stock("SKU1") == 0


def test_receive_stock_and_sell_stock(service):
    service.add_item("SKU1", "Widget", 1000, 5)
    service.receive_stock("SKU1", 10, "Initial stock")
    assert service.get_current_stock("SKU1") == 10
    service.sell_stock("SKU1", 3, "Sold to customer")
    assert service.get_current_stock("SKU1") == 7


def test_sell_stock_fails_if_insufficient(service):
    service.add_item("SKU1", "Widget", 1000, 5)
    service.receive_stock("SKU1", 2, "Initial stock")
    with pytest.raises(InsufficientStock):
        service.sell_stock("SKU1", 5, "Sold to customer")


def test_sell_stock_fails_if_item_not_found(service):
    with pytest.raises(ItemNotFound):
        service.sell_stock("NONEXISTENT", 1, "Sold to customer")


def test_add_item_fails_if_duplicate(service):
    service.add_item("SKU1", "Widget", 1000, 5)
    with pytest.raises(DuplicateItem):
        service.add_item("SKU1", "Another Widget", 1500, 5)


def test_receive_stock_fails_if_negative_quantity(service):
    service.add_item("SKU1", "Widget", 1000, 5)
    with pytest.raises(InvalidQuantity):
        service.receive_stock("SKU1", -5, "Return")


def test_get_low_stock_items(service):
    service.add_item("SKU_LOW", "Low Item", 1000, 10)
    service.add_item("SKU_HIGH", "High Item", 1000, 5)
    
    # SKU_LOW stock 0, reorder 10 -> low
    # SKU_HIGH stock 20, reorder 5 -> high
    service.receive_stock("SKU_HIGH", 20, "Restock")
    
    low_items = service.get_low_stock_items()
    skus = [item.sku for item in low_items]
    
    assert "SKU_LOW" in skus
    assert "SKU_HIGH" not in skus
    assert len(low_items) == 1


def test_get_total_stock_value(service):
    service.add_item("SKU1", "Item A", 1000, 5) # 1000 cents
    service.add_item("SKU2", "Item B", 2000, 5) # 2000 cents
    
    service.receive_stock("SKU1", 10, "Restock") # 10 * 1000 = 10000
    service.receive_stock("SKU2", 5, "Restock")  # 5 * 2000 = 10000
    
    total_value = service.get_total_stock_value_cents()
    assert total_value == 20000
```