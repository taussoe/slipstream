### `models.py`

```python
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Item:
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int


@dataclass
class Movement:
    sku: str
    quantity: int
    reason: str
    timestamp: datetime = field(default_factory=datetime.now)


class ItemNotFoundError(Exception):
    pass


class InsufficientStockError(Exception):
    pass


class InvalidQuantityError(Exception):
    pass
```

### `storage.py`

```python
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from models import Item, Movement


class StockRepository:
    def __init__(self, db_path: str):
        import sqlite3
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA foreign_keys=ON")
        self.create_tables()

    def create_tables(self) -> None:
        cursor = self._conn.cursor()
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
            CREATE TABLE IF NOT EXISTS movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            )
            """
        )
        self._conn.commit()

    def add_item(self, item: Item) -> None:
        try:
            self._conn.execute(
                """
                INSERT INTO items (sku, name, unit_price_cents, reorder_level)
                VALUES (?, ?, ?, ?)
                """,
                (item.sku, item.name, item.unit_price_cents, item.reorder_level),
            )
            self._conn.commit()
        except Exception as e:
            raise Exception(f"Failed to add item: {e}")

    def get_item(self, sku: str) -> Optional[Item]:
        cursor = self._conn.execute(
            """
            SELECT sku, name, unit_price_cents, reorder_level FROM items WHERE sku = ?
            """,
            (sku,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return Item(
            sku=row[0],
            name=row[1],
            unit_price_cents=row[2],
            reorder_level=row[3],
        )

    def get_all_items(self) -> List[Item]:
        cursor = self._conn.execute(
            """
            SELECT sku, name, unit_price_cents, reorder_level FROM items
            """
        )
        return [
            Item(sku=row[0], name=row[1], unit_price_cents=row[2], reorder_level=row[3])
            for row in cursor.fetchall()
        ]

    def add_movement(self, movement: Movement) -> None:
        try:
            self._conn.execute(
                """
                INSERT INTO movements (sku, quantity, reason, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (movement.sku, movement.quantity, movement.reason, movement.timestamp.isoformat()),
            )
            self._conn.commit()
        except Exception as e:
            raise Exception(f"Failed to add movement: {e}")

    def get_movements(self, sku: str) -> List[Movement]:
        cursor = self._conn.execute(
            """
            SELECT sku, quantity, reason, timestamp FROM movements WHERE sku = ? ORDER BY id
            """,
            (sku,),
        )
        movements = []
        for row in cursor.fetchall():
            movements.append(
                Movement(
                    sku=row[0],
                    quantity=row[1],
                    reason=row[2],
                    timestamp=datetime.fromisoformat(row[3]),
                )
            )
        return movements
```

### `service.py`

```python
"""Business logic for stock keeping."""

from typing import List

from models import (
    InsufficientStockError,
    InvalidQuantityError,
    Item,
    ItemNotFoundError,
    Movement,
)
from storage import StockRepository


class StockService:
    def __init__(self, repo: StockRepository):
        self._repo = repo

    def add_item(self, sku: str, name: str, unit_price_cents: int, reorder_level: int) -> None:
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
            reorder_level=reorder_level,
        )
        self._repo.add_item(item)

    def receive_stock(self, sku: str, quantity: int, reason: str = "restock") -> None:
        self._validate_item_exists(sku)
        if not isinstance(quantity, int) or quantity <= 0:
            raise InvalidQuantityError("Quantity must be a positive integer")

        movement = Movement(sku=sku, quantity=quantity, reason=reason)
        self._repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str = "sale") -> None:
        self._validate_item_exists(sku)
        if not isinstance(quantity, int) or quantity <= 0:
            raise InvalidQuantityError("Quantity must be a positive integer")

        current_stock = self.get_current_stock(sku)
        if quantity > current_stock:
            raise InsufficientStockError(
                f"Cannot sell {quantity} units of {sku}; only {current_stock} in stock"
            )

        movement = Movement(sku=sku, quantity=-quantity, reason=reason)
        self._repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        self._validate_item_exists(sku)
        movements = self._repo.get_movements(sku)
        return sum(m.quantity for m in movements)

    def get_low_stock_items(self) -> List[Item]:
        items = self._repo.get_all_items()
        low_stock = []
        for item in items:
            current_stock = self.get_current_stock(item.sku)
            if current_stock <= item.reorder_level:
                low_stock.append(item)
        return low_stock

    def get_stock_value_cents(self) -> int:
        items = self._repo.get_all_items()
        total_value = 0
        for item in items:
            current_stock = self.get_current_stock(item.sku)
            total_value += current_stock * item.unit_price_cents
        return total_value

    def _validate_item_exists(self, sku: str) -> None:
        item = self._repo.get_item(sku)
        if item is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found")
```

### `test_service.py`

```python
import pytest
from datetime import datetime, timezone

from models import Item, Movement, ItemNotFoundError, InsufficientStockError, InvalidQuantityError
from storage import StockRepository
from service import StockService


@pytest.fixture
def repo():
    return StockRepository(':memory:')


@pytest.fixture
def service(repo):
    svc = StockService(repo)
    svc.add_item('SKU-001', 'Widget', 100, 5)
    return svc


def test_add_item(repo):
    repo.create_tables()
    service = StockService(repo)
    service.add_item('A-1', 'Apple', 50, 10)
    item = repo.get_item('A-1')
    assert item is not None
    assert item.sku == 'A-1'
    assert item.name == 'Apple'
    assert item.unit_price_cents == 50
    assert item.reorder_level == 10


def test_sell_stock_success(service, repo):
    service.receive_stock('SKU-001', 10)
    assert repo.get_item('SKU-001').reorder_level == 5
    # We need to verify current stock. Let's use a helper or query.
    # StockService doesn't expose get_movements directly, but get_current_stock does.
    assert service.get_current_stock('SKU-001') == 10
    
    service.sell_stock('SKU-001', 4)
    assert service.get_current_stock('SKU-001') == 6


def test_sell_stock_insufficient(service):
    service.receive_stock('SKU-001', 3)
    assert service.get_current_stock('SKU-001') == 3
    with pytest.raises(InsufficientStockError):
        service.sell_stock('SKU-001', 4)


def test_sell_stock_missing_item(repo):
    service = StockService(repo)
    with pytest.raises(ItemNotFoundError):
        service.sell_stock('UNKNOWN', 1)


def test_receive_stock(service):
    service.receive_stock('SKU-001', 5, reason='initial_batch')
    assert service.get_current_stock('SKU-001') == 5


def test_low_stock_report(service):
    # Item SKU-001 has reorder_level 5
    service.receive_stock('SKU-001', 4) # Stock 4, Reorder 5 -> Low
    assert service.get_current_stock('SKU-001') == 4
    
    items = service.get_low_stock_items()
    assert len(items) == 1
    assert items[0].sku == 'SKU-001'
    assert items[0].name == 'Widget'

    # Add stock to go above reorder level
    service.receive_stock('SKU-001', 2) # Stock 6, Reorder 5 -> Not Low
    items = service.get_low_stock_items()
    assert len(items) == 0


def test_stock_value(service):
    # Item SKU-001 price is 100 cents
    service.receive_stock('SKU-001', 10)
    assert service.get_current_stock('SKU-001') == 10
    
    # Add another item to verify total
    service.add_item('SKU-002', 'Gadget', 200, 0)
    service.receive_stock('SKU-002', 5)
    
    # Total Value = (10 * 100) + (5 * 200) = 1000 + 1000 = 2000
    assert service.get_stock_value_cents() == 2000


def test_invalid_quantity(service):
    service.receive_stock('SKU-001', 10)
    
    with pytest.raises(InvalidQuantityError):
        service.sell_stock('SKU-001', 0)
    
    with pytest.raises(InvalidQuantityError):
        service.sell_stock('SKU-001', -5)
        
    with pytest.raises(InvalidQuantityError):
        service.receive_stock('SKU-001', 0)


def test_get_current_stock_missing(repo):
    service = StockService(repo)
    with pytest.raises(ItemNotFoundError):
        service.get_current_stock('MISSING-SKU')
```