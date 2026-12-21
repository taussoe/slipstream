### `models.py`

```python
from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int


@dataclass
class StockMovement:
    sku: str
    quantity_delta: int
    reason: str
    timestamp: float


class ItemNotFoundError(Exception):
    """Raised when an item with the given SKU does not exist."""
    def __init__(self, sku: str):
        self.sku = sku
        super().__init__(f"Item not found: {sku}")


class InsufficientStockError(Exception):
    """Raised when a sale would cause stock to go below zero."""
    def __init__(self, sku: str, required_qty: int):
        self.sku = sku
        self.required_qty = required_qty
        super().__init__(f"Insufficient stock for {sku}: required {required_qty}")
```

### `storage.py`

```python
import sqlite3
from models import Item, StockMovement


class Repository:
    """SQLite-backed repository for stock keeping data."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA foreign_keys = ON")

    def create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity_delta INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            );
            """
        )
        self._conn.commit()

    def save_item(self, item: Item) -> None:
        self._conn.execute(
            "INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)",
            (item.sku, item.name, item.unit_price_cents, item.reorder_level)
        )
        self._conn.commit()

    def get_item(self, sku: str) -> Item | None:
        row = self._conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items WHERE sku = ?",
            (sku,)
        ).fetchone()
        if row is None:
            return None
        return Item(sku=row[0], name=row[1], unit_price_cents=row[2], reorder_level=row[3])

    def get_all_items(self) -> list[Item]:
        rows = self._conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items"
        ).fetchall()
        return [Item(sku=r[0], name=r[1], unit_price_cents=r[2], reorder_level=r[3]) for r in rows]

    def save_movement(self, movement: StockMovement) -> None:
        self._conn.execute(
            "INSERT INTO movements (sku, quantity_delta, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity_delta, movement.reason, movement.timestamp)
        )
        self._conn.commit()

    def get_movements_for_item(self, sku: str) -> list[StockMovement]:
        rows = self._conn.execute(
            "SELECT sku, quantity_delta, reason, timestamp FROM movements WHERE sku = ?",
            (sku,)
        ).fetchall()
        return [StockMovement(sku=r[0], quantity_delta=r[1], reason=r[2], timestamp=r[3]) for r in rows]

    def get_stock_level(self, sku: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(quantity_delta), 0) FROM movements WHERE sku = ?",
            (sku,)
        ).fetchone()
        return row[0] if row is not None else 0

    def delete_all(self) -> None:
        self._conn.execute("DELETE FROM movements")
        self._conn.execute("DELETE FROM items")
        self._conn.commit()
```

### `service.py`

```python
from models import Item, ItemNotFoundError, InsufficientStockError
import storage


class StockService:
    """Business logic for managing shop stock levels and values."""

    def __init__(self, repo: storage.Repository):
        self._repo = repo

    def add_item(self, item: Item) -> None:
        """Persist a new item into the repository."""
        self._repo.save_item(item)

    def get_current_stock(self, sku: str) -> int:
        """Return the current stock count for a given SKU."""
        item = self._repo.get_item(sku)
        if item is None:
            raise ItemNotFoundError(sku)
        return self._repo.get_stock_level(sku)

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        """Increase stock for an item by the given positive quantity."""
        self._verify_item_exists(sku)
        if quantity <= 0:
            raise ValueError("Quantity to receive must be positive")
        
        self._repo.save_movement(
            sku=sku,
            quantity_delta=quantity,
            reason=reason,
            timestamp=__import__('time').time()
        )

    def sell_stock(self, sku: str, quantity: int, reason: str) -> None:
        """Decrease stock for an item by the given positive quantity."""
        self._verify_item_exists(sku)
        if quantity <= 0:
            raise ValueError("Quantity to sell must be positive")
        
        current_stock = self._repo.get_stock_level(sku)
        if quantity > current_stock:
            raise InsufficientStockError(sku, quantity)
        
        self._repo.save_movement(
            sku=sku,
            quantity_delta=-quantity,
            reason=reason,
            timestamp=__import__('time').time()
        )

    def get_low_stock_items(self) -> list[Item]:
        """Return items where current stock is at or below the reorder level."""
        low_stock = []
        for item in self._repo.get_all_items():
            stock = self._repo.get_stock_level(item.sku)
            if stock <= item.reorder_level:
                low_stock.append(item)
        return low_stock

    def get_total_stock_value_cents(self) -> int:
        """Calculate the total value of all current stock in cents."""
        total_value = 0
        for item in self._repo.get_all_items():
            stock = self._repo.get_stock_level(item.sku)
            total_value += stock * item.unit_price_cents
        return total_value

    def _verify_item_exists(self, sku: str) -> None:
        """Helper to ensure an item exists before performing operations."""
        item = self._repo.get_item(sku)
        if item is None:
            raise ItemNotFoundError(sku)
```

### `test_service.py`

```python
import pytest

from models import Item, ItemNotFoundError, InsufficientStockError
from storage import Repository
from service import StockService


@pytest.fixture
def service():
    repo = Repository(":memory:")
    return StockService(repo)


def make_item(sku="SKU1", name="Widget", price=100, reorder=5):
    return Item(sku=sku, name=name, unit_price_cents=price, reorder_level=reorder)


def test_add_item_and_stock(service):
    item = make_item()
    service.add_item(item)
    assert service.get_current_stock(item.sku) == 0
    service.receive_stock(item.sku, 10, "initial")
    assert service.get_current_stock(item.sku) == 10


def test_sell_updates_stock(service):
    item = make_item()
    service.add_item(item)
    service.receive_stock(item.sku, 5, "initial")
    service.sell_stock(item.sku, 3, "sale")
    assert service.get_current_stock(item.sku) == 2


def test_sell_insufficient_raises_error(service):
    item = make_item()
    service.add_item(item)
    service.receive_stock(item.sku, 2, "initial")
    with pytest.raises(InsufficientStockError) as exc:
        service.sell_stock(item.sku, 5, "sale")
    assert exc.value.sku == item.sku
    assert exc.value.required_qty == 5


def test_sell_unknown_item_raises_error(service):
    with pytest.raises(ItemNotFoundError) as exc:
        service.sell_stock("MISSING", 1, "sale")
    assert exc.value.sku == "MISSING"


def test_low_stock_report(service):
    item_a = make_item(sku="A", reorder=5)
    item_b = make_item(sku="B", reorder=2)
    item_c = make_item(sku="C", reorder=1)

    service.add_item(item_a)
    service.add_item(item_b)
    service.add_item(item_c)

    service.receive_stock("A", 4, "initial")
    service.receive_stock("B", 5, "initial")
    service.receive_stock("C", 1, "initial")

    low = service.get_low_stock_items()
    skus = {i.sku for i in low}
    assert skus == {"A", "C"}


def test_stock_value_calculation(service):
    item1 = make_item(sku="X", price=150)
    item2 = make_item(sku="Y", price=200)
    service.add_item(item1)
    service.add_item(item2)

    service.receive_stock("X", 3, "initial")
    service.receive_stock("Y", 4, "initial")

    # 3 * 150 + 4 * 200 = 450 + 800 = 1250
    assert service.get_total_stock_value_cents() == 1250
```