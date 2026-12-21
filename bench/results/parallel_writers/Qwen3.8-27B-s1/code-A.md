### `models.py`

```python
from dataclasses import dataclass
from datetime import datetime


class InvalidStockOperationError(Exception):
    """Raised when a stock operation violates business rules (e.g., negative stock)."""
    pass


class ItemNotFoundError(Exception):
    """Raised when an operation is attempted on an item that does not exist."""
    pass


@dataclass
class Item:
    sku: str
    name: str
    unit_price: int  # in cents
    reorder_level: int

    def __post_init__(self):
        if not self.sku:
            raise ValueError("SKU cannot be empty")
        if not self.name:
            raise ValueError("Name cannot be empty")
        if self.unit_price < 0:
            raise ValueError("Unit price cannot be negative")
        if self.reorder_level < 0:
            raise ValueError("Reorder level cannot be negative")


@dataclass
class StockMovement:
    sku: str
    quantity: int  # signed quantity
    reason: str
    timestamp: datetime

    def __post_init__(self):
        if self.quantity == 0:
            raise ValueError("Quantity cannot be zero")
        if not self.reason:
            raise ValueError("Reason cannot be empty")
        if not self.sku:
            raise ValueError("SKU cannot be empty")
```

### `storage.py`

```python
import sqlite3
from datetime import datetime
from typing import List, Optional

from models import Item, StockMovement


class SQLiteRepository:
    """SQLite-based repository for items and stock movements."""

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cursor = self._conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price INTEGER NOT NULL CHECK (unit_price >= 0),
                reorder_level INTEGER NOT NULL CHECK (reorder_level >= 0)
            );

            CREATE TABLE IF NOT EXISTS stock_movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity != 0),
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (sku) REFERENCES items (sku) ON DELETE CASCADE
            );
        """)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # --- Item operations ---

    def save_item(self, item: Item) -> None:
        cursor = self._conn.cursor()
        cursor.execute(
            """
            INSERT INTO items (sku, name, unit_price, reorder_level)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (sku) DO UPDATE SET
                name = excluded.name,
                unit_price = excluded.unit_price,
                reorder_level = excluded.reorder_level
            """,
            (item.sku, item.name, item.unit_price, item.reorder_level),
        )
        self._conn.commit()

    def get_item(self, sku: str) -> Optional[Item]:
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT sku, name, unit_price, reorder_level FROM items WHERE sku = ?",
            (sku,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return Item(
            sku=row["sku"],
            name=row["name"],
            unit_price=row["unit_price"],
            reorder_level=row["reorder_level"],
        )

    def list_items(self) -> List[Item]:
        cursor = self._conn.cursor()
        cursor.execute("SELECT sku, name, unit_price, reorder_level FROM items")
        return [
            Item(
                sku=row["sku"],
                name=row["name"],
                unit_price=row["unit_price"],
                reorder_level=row["reorder_level"],
            )
            for row in cursor.fetchall()
        ]

    # --- Stock movement operations ---

    def save_movement(self, movement: StockMovement) -> None:
        cursor = self._conn.cursor()
        cursor.execute(
            """
            INSERT INTO stock_movements (sku, quantity, reason, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (
                movement.sku,
                movement.quantity,
                movement.reason,
                movement.timestamp.isoformat(),
            ),
        )
        self._conn.commit()

    def get_movements_for_sku(self, sku: str) -> List[StockMovement]:
        cursor = self._conn.cursor()
        cursor.execute(
            """
            SELECT sku, quantity, reason, timestamp
            FROM stock_movements
            WHERE sku = ?
            ORDER BY id ASC
            """,
            (sku,),
        )
        return [
            StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
            )
            for row in cursor.fetchall()
        ]

    def get_current_stock(self, sku: str) -> int:
        """Returns the current stock count for a given SKU by summing all movements."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT COALESCE(SUM(quantity), 0) FROM stock_movements WHERE sku = ?",
            (sku,),
        )
        row = cursor.fetchone()
        return int(row[0]) if row else 0

    def list_all_movements(self) -> List[StockMovement]:
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT sku, quantity, reason, timestamp FROM stock_movements ORDER BY id ASC"
        )
        return [
            StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
            )
            for row in cursor.fetchall()
        ]
```

### `service.py`

```python
from datetime import datetime
from typing import List

from models import (
    Item,
    ItemNotFoundError,
    InvalidStockOperationError,
    StockMovement,
)
from storage import SQLiteRepository


class StockService:
    """Business logic layer for stock management."""

    def __init__(self, repo: SQLiteRepository):
        self._repo = repo

    def add_item(self, sku: str, name: str, unit_price: int, reorder_level: int) -> Item:
        """Add a new item or update an existing one. Returns the item."""
        item = Item(
            sku=sku,
            name=name,
            unit_price=unit_price,
            reorder_level=reorder_level,
        )
        self._repo.save_item(item)
        return item

    def get_item(self, sku: str) -> Item:
        """Retrieve an item by SKU. Raises ItemNotFoundError if not found."""
        item = self._repo.get_item(sku)
        if item is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")
        return item

    def receive_stock(self, sku: str, quantity: int, reason: str = "Received") -> StockMovement:
        """Receive stock for an item. Quantity must be positive."""
        self.get_item(sku)  # Raises if item doesn't exist
        if quantity <= 0:
            raise InvalidStockOperationError(
                f"Received quantity must be positive, got {quantity}"
            )
        movement = StockMovement(
            sku=sku,
            quantity=quantity,
            reason=reason,
            timestamp=datetime.now(),
        )
        self._repo.save_movement(movement)
        return movement

    def sell_stock(self, sku: str, quantity: int, reason: str = "Sale") -> StockMovement:
        """Sell stock for an item. Quantity must be positive and cannot exceed current stock."""
        self.get_item(sku)  # Raises if item doesn't exist
        if quantity <= 0:
            raise InvalidStockOperationError(
                f"Sale quantity must be positive, got {quantity}"
            )
        current_stock = self._repo.get_current_stock(sku)
        if quantity > current_stock:
            raise InvalidStockOperationError(
                f"Cannot sell {quantity} units of '{sku}': only {current_stock} in stock"
            )
        movement = StockMovement(
            sku=sku,
            quantity=-quantity,
            reason=reason,
            timestamp=datetime.now(),
        )
        self._repo.save_movement(movement)
        return movement

    def current_stock(self, sku: str) -> int:
        """Return the current stock count for an item."""
        self.get_item(sku)  # Raises if item doesn't exist
        return self._repo.get_current_stock(sku)

    def low_stock_report(self) -> List[Item]:
        """Return items whose current stock is at or below their reorder level."""
        items = self._repo.list_items()
        low_stock_items = []
        for item in items:
            stock = self._repo.get_current_stock(item.sku)
            if stock <= item.reorder_level:
                low_stock_items.append(item)
        return low_stock_items

    def stock_value(self) -> int:
        """Return the total stock value in cents across all items."""
        items = self._repo.list_items()
        total_value = 0
        for item in items:
            stock = self._repo.get_current_stock(item.sku)
            total_value += stock * item.unit_price
        return total_value
```

### `test_service.py`

```python
import pytest
from datetime import datetime

from models import ItemNotFoundError, InvalidStockOperationError
from service import StockService
from storage import SQLiteRepository


@pytest.fixture
def service():
    repo = SQLiteRepository(":memory:")
    svc = StockService(repo)
    yield svc
    repo.close()


@pytest.fixture
def sample_item_svc():
    """A service with one item already added."""
    repo = SQLiteRepository(":memory:")
    svc = StockService(repo)
    svc.add_item("SKU-001", "Widget", 1999, 5)
    yield svc
    repo.close()


class TestAddItem:
    def test_add_new_item(self, service):
        item = service.add_item("SKU-A", "Gadget", 499, 3)
        assert item.sku == "SKU-A"
        assert item.name == "Gadget"
        assert item.unit_price == 499
        assert item.reorder_level == 3

    def test_get_item_after_add(self, service):
        service.add_item("SKU-B", "Doohickey", 250, 1)
        item = service.get_item("SKU-B")
        assert item.sku == "SKU-B"
        assert item.name == "Doohickey"

    def test_get_item_not_found(self, service):
        with pytest.raises(ItemNotFoundError, match="not found"):
            service.get_item("MISSING")

    def test_add_item_empty_sku(self, service):
        with pytest.raises(ValueError, match="SKU cannot be empty"):
            service.add_item("", "No SKU", 100, 1)

    def test_add_item_negative_price(self, service):
        with pytest.raises(ValueError, match="Unit price cannot be negative"):
            service.add_item("SKU-C", "Bad Price", -1, 1)


class TestReceiveStock:
    def test_receive_stock(self, sample_item_svc):
        movement = sample_item_svc.receive_stock("SKU-001", 10)
        assert movement.sku == "SKU-001"
        assert movement.quantity == 10
        assert sample_item_svc.current_stock("SKU-001") == 10

    def test_receive_stock_multiple_times(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 5)
        sample_item_svc.receive_stock("SKU-001", 7)
        assert sample_item_svc.current_stock("SKU-001") == 12

    def test_receive_stock_zero_raises(self, sample_item_svc):
        with pytest.raises(InvalidStockOperationError, match="must be positive"):
            sample_item_svc.receive_stock("SKU-001", 0)

    def test_receive_stock_negative_raises(self, sample_item_svc):
        with pytest.raises(InvalidStockOperationError, match="must be positive"):
            sample_item_svc.receive_stock("SKU-001", -3)

    def test_receive_stock_nonexistent_item(self, service):
        with pytest.raises(ItemNotFoundError, match="not found"):
            service.receive_stock("NOPE", 5)


class TestSellStock:
    def test_sell_stock(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 10)
        movement = sample_item_svc.sell_stock("SKU-001", 4)
        assert movement.sku == "SKU-001"
        assert movement.quantity == -4
        assert sample_item_svc.current_stock("SKU-001") == 6

    def test_sell_stock_all(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 5)
        sample_item_svc.sell_stock("SKU-001", 5)
        assert sample_item_svc.current_stock("SKU-001") == 0

    def test_sell_stock_exceeds_stock(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 3)
        with pytest.raises(InvalidStockOperationError, match="only 3 in stock"):
            sample_item_svc.sell_stock("SKU-001", 4)

    def test_sell_stock_no_stock(self, sample_item_svc):
        with pytest.raises(InvalidStockOperationError, match="only 0 in stock"):
            sample_item_svc.sell_stock("SKU-001", 1)

    def test_sell_stock_zero_raises(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 10)
        with pytest.raises(InvalidStockOperationError, match="must be positive"):
            sample_item_svc.sell_stock("SKU-001", 0)

    def test_sell_stock_nonexistent_item(self, service):
        with pytest.raises(ItemNotFoundError, match="not found"):
            service.sell_stock("NOPE", 1)


class TestCurrentStock:
    def test_initial_stock_is_zero(self, sample_item_svc):
        assert sample_item_svc.current_stock("SKU-001") == 0

    def test_stock_after_receiving(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 8)
        assert sample_item_svc.current_stock("SKU-001") == 8

    def test_stock_after_selling(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 10)
        sample_item_svc.sell_stock("SKU-001", 3)
        assert sample_item_svc.current_stock("SKU-001") == 7

    def test_current_stock_nonexistent_item(self, service):
        with pytest.raises(ItemNotFoundError, match="not found"):
            service.current_stock("NOPE")


class TestLowStockReport:
    def test_no_items_means_empty_report(self, service):
        assert service.low_stock_report() == []

    def test_item_at_reorder_level_is_included(self, sample_item_svc):
        # SKU-001 has reorder_level=5, no stock yet, so 0 <= 5
        report = sample_item_svc.low_stock_report()
        assert len(report) == 1
        assert report[0].sku == "SKU-001"

    def test_item_above_reorder_level_not_included(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 10)  # stock=10 > reorder=5
        report = sample_item_svc.low_stock_report()
        assert len(report) == 0

    def test_item_below_reorder_level_is_included(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 3)  # stock=3 < reorder=5
        report = sample_item_svc.low_stock_report()
        assert len(report) == 1
        assert report[0].sku == "SKU-001"

    def test_multiple_items_mixed(self, service):
        service.add_item("A", "Item A", 100, 5)
        service.add_item("B", "Item B", 200, 3)
        service.receive_stock("A", 2)  # stock=2 <= 5
        service.receive_stock("B", 10)  # stock=10 > 3
        report = service.low_stock_report()
        skus = [item.sku for item in report]
        assert "A" in skus
        assert "B" not in skus


class TestStockValue:
    def test_stock_value_empty(self, service):
        assert service.stock_value() == 0

    def test_stock_value_single_item(self, sample_item_svc):
        sample_item_svc.receive_stock("SKU-001", 5)  # 5 * 1999 = 9995
        assert sample_item_svc.stock_value() == 9995

    def test_stock_value_multiple_items(self, service):
        service.add_item("X", "Alpha", 100, 1)
        service.add_item("Y", "Beta", 200, 1)
        service.receive_stock("X", 3)  # 3 * 100 = 300
        service.receive_stock("Y", 2)  # 2 * 200 = 400
        assert service.stock_value() == 700

    def test_stock_value_after_sale(self, service):
        service.add_item("Z", "Gamma", 500, 1)
        service.receive_stock("Z", 4)  # 4 * 500 = 2000
        service.sell_stock("Z", 1)  # stock=3, value=1500
        assert service.stock_value() == 1500
```