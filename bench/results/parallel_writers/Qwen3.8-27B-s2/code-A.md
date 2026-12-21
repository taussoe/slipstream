### `models.py`

```python
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional


class StockError(Exception):
    """Base exception for stock keeping errors."""
    pass


class ItemNotFoundError(StockError):
    """Raised when an item is not found."""
    pass


class InsufficientStockError(StockError):
    """Raised when a sale would result in negative stock."""
    pass


class InvalidInputError(StockError):
    """Raised when input data is invalid."""
    pass


@dataclass
class Item:
    """Represents a stockable item."""
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int

    def __post_init__(self):
        if not self.sku or not self.sku.strip():
            raise InvalidInputError("SKU cannot be empty")
        if not self.name or not self.name.strip():
            raise InvalidInputError("Item name cannot be empty")
        if self.unit_price_cents < 0:
            raise InvalidInputError("Unit price cannot be negative")
        if self.reorder_level < 0:
            raise InvalidInputError("Reorder level cannot be negative")

    @property
    def unit_price_dollars(self) -> float:
        """Return unit price in dollars."""
        return self.unit_price_cents / 100.0


@dataclass
class Movement:
    """Represents a stock movement (in or out)."""
    sku: str
    quantity: int  # signed: positive for inbound, negative for outbound
    reason: str
    timestamp: Optional[datetime] = None

    def __post_init__(self):
        if not self.sku or not self.sku.strip():
            raise InvalidInputError("SKU cannot be empty")
        if self.quantity == 0:
            raise InvalidInputError("Quantity cannot be zero for a movement")
        if not self.reason or not self.reason.strip():
            raise InvalidInputError("Reason cannot be empty")
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)
```

### `storage.py`

```python
import sqlite3
from pathlib import Path
from typing import List, Optional

from models import Item, Movement


class Repository:
    """SQLite repository for items and stock movements."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0),
                reorder_level INTEGER NOT NULL CHECK (reorder_level >= 0)
            );

            CREATE TABLE IF NOT EXISTS movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity != 0),
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            );
        """)
        self.conn.commit()

    def close(self):
        """Close the database connection."""
        self.conn.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # Item operations

    def save_item(self, item: Item) -> None:
        """Insert a new item. Raises sqlite3.IntegrityError if SKU exists."""
        cursor = self.conn.cursor()
        cursor.execute(
            """INSERT INTO items (sku, name, unit_price_cents, reorder_level)
               VALUES (?, ?, ?, ?)""",
            (item.sku, item.name, item.unit_price_cents, item.reorder_level),
        )
        self.conn.commit()

    def get_item(self, sku: str) -> Optional[Item]:
        """Retrieve an item by SKU. Returns None if not found."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM items WHERE sku = ?", (sku,))
        row = cursor.fetchone()
        if row is None:
            return None
        return Item(
            sku=row["sku"],
            name=row["name"],
            unit_price_cents=row["unit_price_cents"],
            reorder_level=row["reorder_level"],
        )

    def get_all_items(self) -> List[Item]:
        """Retrieve all items."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM items ORDER BY sku")
        rows = cursor.fetchall()
        return [
            Item(
                sku=row["sku"],
                name=row["name"],
                unit_price_cents=row["unit_price_cents"],
                reorder_level=row["reorder_level"],
            )
            for row in rows
        ]

    def delete_item(self, sku: str) -> None:
        """Delete an item. Also removes associated movements."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM movements WHERE sku = ?", (sku,))
        cursor.execute("DELETE FROM items WHERE sku = ?", (sku,))
        self.conn.commit()

    # Movement operations

    def save_movement(self, movement: Movement) -> None:
        """Record a stock movement."""
        cursor = self.conn.cursor()
        timestamp_iso = movement.timestamp.isoformat()
        cursor.execute(
            """INSERT INTO movements (sku, quantity, reason, timestamp)
               VALUES (?, ?, ?, ?)""",
            (movement.sku, movement.quantity, movement.reason, timestamp_iso),
        )
        self.conn.commit()

    def get_movements_for_sku(self, sku: str) -> List[Movement]:
        """Retrieve all movements for a given SKU, ordered by time."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM movements WHERE sku = ? ORDER BY timestamp ASC, id ASC",
            (sku,),
        )
        rows = cursor.fetchall()
        return [
            Movement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=self._parse_timestamp(row["timestamp"]),
            )
            for row in rows
        ]

    def get_current_stock(self, sku: str) -> int:
        """Calculate current stock level for an item by summing movements."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT COALESCE(SUM(quantity), 0) AS total FROM movements WHERE sku = ?",
            (sku,),
        )
        row = cursor.fetchone()
        return row["total"] if row else 0

    @staticmethod
    def _parse_timestamp(timestamp_str: str):
        from datetime import datetime
        return datetime.fromisoformat(timestamp_str)
```

### `service.py`

```python
from typing import List, Tuple

from models import Item, Movement, ItemNotFoundError, InsufficientStockError, InvalidInputError
from storage import Repository


class StockService:
    """Business logic for stock keeping operations."""

    def __init__(self, repository: Repository):
        self._repo = repository

    def add_item(self, sku: str, name: str, unit_price_cents: int, reorder_level: int) -> Item:
        """
        Add a new item to the catalog.
        Raises InvalidInputError if the SKU already exists.
        """
        if self._repo.get_item(sku) is not None:
            raise InvalidInputError(f"Item with SKU '{sku}' already exists")
        item = Item(sku=sku, name=name, unit_price_cents=unit_price_cents, reorder_level=reorder_level)
        self._repo.save_item(item)
        return item

    def receive_stock(self, sku: str, quantity: int, reason: str = "Stock received") -> Movement:
        """
        Record an inbound stock movement.
        quantity must be positive.
        """
        if quantity <= 0:
            raise InvalidInputError("Quantity for receiving stock must be positive")
        if self._repo.get_item(sku) is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")
        movement = Movement(sku=sku, quantity=quantity, reason=reason)
        self._repo.save_movement(movement)
        return movement

    def sell_stock(self, sku: str, quantity: int, reason: str = "Sale") -> Movement:
        """
        Record an outbound stock movement (sale).
        Refuses the sale if it would drive stock below zero.
        quantity must be positive.
        """
        if quantity <= 0:
            raise InvalidInputError("Quantity for selling stock must be positive")
        if self._repo.get_item(sku) is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")

        current_stock = self._repo.get_current_stock(sku)
        if current_stock - quantity < 0:
            raise InsufficientStockError(
                f"Cannot sell {quantity} units of '{sku}': only {current_stock} in stock"
            )

        movement = Movement(sku=sku, quantity=-quantity, reason=reason)
        self._repo.save_movement(movement)
        return movement

    def current_stock(self, sku: str) -> int:
        """
        Return the current stock level for an item.
        Raises ItemNotFoundError if the item does not exist.
        """
        if self._repo.get_item(sku) is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")
        return self._repo.get_current_stock(sku)

    def low_stock_report(self) -> List[Tuple[Item, int]]:
        """
        Return a list of (item, current_stock) tuples for all items
        whose current stock is at or below their reorder level.
        """
        items = self._repo.get_all_items()
        report = []
        for item in items:
            stock = self._repo.get_current_stock(item.sku)
            if stock <= item.reorder_level:
                report.append((item, stock))
        return report

    def stock_value_cents(self) -> int:
        """
        Return the total value of all current stock in cents.
        """
        items = self._repo.get_all_items()
        total = 0
        for item in items:
            stock = self._repo.get_current_stock(item.sku)
            total += stock * item.unit_price_cents
        return total

    def get_item(self, sku: str) -> Item:
        """
        Retrieve an item by SKU.
        Raises ItemNotFoundError if not found.
        """
        item = self._repo.get_item(sku)
        if item is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")
        return item

    def get_movements(self, sku: str) -> List[Movement]:
        """
        Retrieve all movements for a given SKU.
        Raises ItemNotFoundError if the item does not exist.
        """
        if self._repo.get_item(sku) is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")
        return self._repo.get_movements_for_sku(sku)
```

### `test_service.py`

```python
import pytest

from models import ItemNotFoundError, InsufficientStockError, InvalidInputError
from storage import Repository
from service import StockService


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


@pytest.fixture
def service(repo):
    return StockService(repo)


class TestAddItem:
    def test_add_item_success(self, service):
        item = service.add_item("SKU-001", "Widget", 999, 5)
        assert item.sku == "SKU-001"
        assert item.name == "Widget"
        assert item.unit_price_cents == 999
        assert item.reorder_level == 5

    def test_add_item_duplicate_sku_raises(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        with pytest.raises(InvalidInputError):
            service.add_item("SKU-001", "Widget", 999, 5)

    def test_add_item_empty_sku_raises(self, service):
        with pytest.raises(InvalidInputError):
            service.add_item("", "Widget", 999, 5)

    def test_add_item_negative_price_raises(self, service):
        with pytest.raises(InvalidInputError):
            service.add_item("SKU-001", "Widget", -100, 5)

    def test_add_item_negative_reorder_level_raises(self, service):
        with pytest.raises(InvalidInputError):
            service.add_item("SKU-001", "Widget", 999, -1)


class TestReceiveStock:
    def test_receive_stock_success(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        movement = service.receive_stock("SKU-001", 10, "Initial stock")
        assert movement.sku == "SKU-001"
        assert movement.quantity == 10
        assert movement.reason == "Initial stock"

    def test_receive_stock_zero_raises(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        with pytest.raises(InvalidInputError):
            service.receive_stock("SKU-001", 0)

    def test_receive_stock_negative_raises(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        with pytest.raises(InvalidInputError):
            service.receive_stock("SKU-001", -5)

    def test_receive_stock_unknown_sku_raises(self, service):
        with pytest.raises(ItemNotFoundError):
            service.receive_stock("UNKNOWN", 10)


class TestSellStock:
    def test_sell_stock_success(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        movement = service.sell_stock("SKU-001", 3, "Customer sale")
        assert movement.sku == "SKU-001"
        assert movement.quantity == -3
        assert movement.reason == "Customer sale"

    def test_sell_stock_insufficient_raises(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 5)
        with pytest.raises(InsufficientStockError):
            service.sell_stock("SKU-001", 6)

    def test_sell_stock_zero_raises(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        with pytest.raises(InvalidInputError):
            service.sell_stock("SKU-001", 0)

    def test_sell_stock_negative_raises(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        with pytest.raises(InvalidInputError):
            service.sell_stock("SKU-001", -3)

    def test_sell_stock_unknown_sku_raises(self, service):
        with pytest.raises(ItemNotFoundError):
            service.sell_stock("UNKNOWN", 1)

    def test_sell_to_zero_is_allowed(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 5)
        movement = service.sell_stock("SKU-001", 5)
        assert movement.quantity == -5

    def test_sell_past_zero_raises(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 5)
        service.sell_stock("SKU-001", 5)
        with pytest.raises(InsufficientStockError):
            service.sell_stock("SKU-001", 1)


class TestCurrentStock:
    def test_current_stock_initially_zero(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        assert service.current_stock("SKU-001") == 0

    def test_current_stock_after_receiving(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        assert service.current_stock("SKU-001") == 10

    def test_current_stock_after_selling(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        service.sell_stock("SKU-001", 4)
        assert service.current_stock("SKU-001") == 6

    def test_current_stock_multiple_movements(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        service.sell_stock("SKU-001", 3)
        service.receive_stock("SKU-001", 5)
        service.sell_stock("SKU-001", 2)
        assert service.current_stock("SKU-001") == 10

    def test_current_stock_unknown_sku_raises(self, service):
        with pytest.raises(ItemNotFoundError):
            service.current_stock("UNKNOWN")


class TestLowStockReport:
    def test_no_items_empty_report(self, service):
        assert service.low_stock_report() == []

    def test_item_above_reorder_level_not_in_report(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        report = service.low_stock_report()
        assert len(report) == 0

    def test_item_at_reorder_level_in_report(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 5)
        report = service.low_stock_report()
        assert len(report) == 1
        item, stock = report[0]
        assert item.sku == "SKU-001"
        assert stock == 5

    def test_item_below_reorder_level_in_report(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 3)
        report = service.low_stock_report()
        assert len(report) == 1
        item, stock = report[0]
        assert item.sku == "SKU-001"
        assert stock == 3

    def test_zero_stock_item_in_report(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        report = service.low_stock_report()
        assert len(report) == 1
        item, stock = report[0]
        assert stock == 0

    def test_multiple_items_mixed_statuses(self, service):
        service.add_item("SKU-001", "Widget A", 999, 5)
        service.add_item("SKU-002", "Widget B", 499, 3)
        service.add_item("SKU-003", "Widget C", 299, 2)

        service.receive_stock("SKU-001", 10)  # above reorder level
        service.receive_stock("SKU-002", 3)   # at reorder level
        service.receive_stock("SKU-003", 1)   # below reorder level

        report = service.low_stock_report()
        skus = [item.sku for item, _ in report]
        assert "SKU-001" not in skus
        assert "SKU-002" in skus
        assert "SKU-003" in skus
        assert len(report) == 2


class TestStockValue:
    def test_stock_value_empty(self, service):
        assert service.stock_value_cents() == 0

    def test_stock_value_single_item(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10)
        assert service.stock_value_cents() == 9990

    def test_stock_value_multiple_items(self, service):
        service.add_item("SKU-001", "Widget A", 100, 5)
        service.add_item("SKU-002", "Widget B", 50, 3)
        service.receive_stock("SKU-001", 10)  # 10 * 100 = 1000
        service.receive_stock("SKU-002", 20)  # 20 * 50 = 1000
        assert service.stock_value_cents() == 2000

    def test_stock_value_after_sales(self, service):
        service.add_item("SKU-001", "Widget", 100, 5)
        service.receive_stock("SKU-001", 10)
        service.sell_stock("SKU-001", 4)
        assert service.stock_value_cents() == 600

    def test_stock_value_zero_stock_item(self, service):
        service.add_item("SKU-001", "Widget A", 100, 5)
        service.add_item("SKU-002", "Widget B", 50, 3)
        service.receive_stock("SKU-001", 10)
        service.receive_stock("SKU-002", 5)
        service.sell_stock("SKU-002", 5)  # sell all of SKU-002
        assert service.stock_value_cents() == 1000  # only SKU-001 remains


class TestGetItem:
    def test_get_item_success(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        item = service.get_item("SKU-001")
        assert item.sku == "SKU-001"
        assert item.name == "Widget"

    def test_get_item_not_found_raises(self, service):
        with pytest.raises(ItemNotFoundError):
            service.get_item("UNKNOWN")


class TestGetMovements:
    def test_get_movements_success(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        service.receive_stock("SKU-001", 10, "Inbound")
        service.sell_stock("SKU-001", 3, "Sale")
        movements = service.get_movements("SKU-001")
        assert len(movements) == 2
        assert movements[0].quantity == 10
        assert movements[1].quantity == -3

    def test_get_movements_no_movements(self, service):
        service.add_item("SKU-001", "Widget", 999, 5)
        movements = service.get_movements("SKU-001")
        assert movements == []

    def test_get_movements_unknown_sku_raises(self, service):
        with pytest.raises(ItemNotFoundError):
            service.get_movements("UNKNOWN")
```