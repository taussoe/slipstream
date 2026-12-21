### `models.py`

```python
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Item:
    sku: str
    name: str
    price_cents: int
    reorder_level: int


@dataclass
class StockMovement:
    sku: str
    quantity: int
    reason: str
    timestamp: datetime


class ShopException(Exception):
    """Base exception for all shop-related errors."""
    pass


class UnknownItemError(ShopException):
    """Raised when an operation is attempted on a SKU that does not exist."""

    def __init__(self, sku: str):
        self.sku = sku
        super().__init__(f"Unknown SKU: '{sku}'")


class NegativeStockError(ShopException):
    """Raised when an operation would cause the stock quantity to go below zero."""

    def __init__(self, sku: str, attempted_quantity: int, current_stock: int):
        self.sku = sku
        self.attempted_quantity = attempted_quantity
        self.current_stock = current_stock
        super().__init__(
            f"Attempted to sell {attempted_quantity} of '{sku}', but only {current_stock} are in stock."
        )
```

### `storage.py`

```python
import sqlite3
from datetime import datetime
from typing import List, Optional

from models import Item, StockMovement


class StockRepository:
    """
    SQLite-based repository for storing items and stock movements.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path)
        self.connection.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cursor = self.connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                price_cents INTEGER NOT NULL,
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
        self.connection.commit()

    def add_item(self, item: Item) -> None:
        cursor = self.connection.cursor()
        try:
            cursor.execute(
                "INSERT INTO items (sku, name, price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.price_cents, item.reorder_level)
            )
            self.connection.commit()
        except sqlite3.IntegrityError:
            raise ValueError(f"Item with SKU '{item.sku}' already exists.")

    def get_item(self, sku: str) -> Optional[Item]:
        cursor = self.connection.cursor()
        cursor.execute("SELECT sku, name, price_cents, reorder_level FROM items WHERE sku = ?", (sku,))
        row = cursor.fetchone()
        if row is None:
            return None
        return Item(
            sku=row["sku"],
            name=row["name"],
            price_cents=row["price_cents"],
            reorder_level=row["reorder_level"]
        )

    def get_all_items(self) -> List[Item]:
        cursor = self.connection.cursor()
        cursor.execute("SELECT sku, name, price_cents, reorder_level FROM items")
        rows = cursor.fetchall()
        return [
            Item(
                sku=row["sku"],
                name=row["name"],
                price_cents=row["price_cents"],
                reorder_level=row["reorder_level"]
            )
            for row in rows
        ]

    def add_movement(self, movement: StockMovement) -> None:
        cursor = self.connection.cursor()
        # Ensure the item exists before adding a movement
        cursor.execute("SELECT 1 FROM items WHERE sku = ?", (movement.sku,))
        if cursor.fetchone() is None:
            raise ValueError(f"Cannot add movement: Item with SKU '{movement.sku}' does not exist.")
            
        cursor.execute(
            "INSERT INTO movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (
                movement.sku,
                movement.quantity,
                movement.reason,
                movement.timestamp.isoformat()
            )
        )
        self.connection.commit()

    def get_movements(self, sku: str) -> List[StockMovement]:
        cursor = self.connection.cursor()
        cursor.execute(
            "SELECT sku, quantity, reason, timestamp FROM movements WHERE sku = ? ORDER BY id ASC",
            (sku,)
        )
        rows = cursor.fetchall()
        return [
            StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=datetime.fromisoformat(row["timestamp"])
            )
            for row in rows
        ]

    def get_all_movements(self) -> List[StockMovement]:
        cursor = self.connection.cursor()
        cursor.execute("SELECT sku, quantity, reason, timestamp FROM movements ORDER BY id ASC")
        rows = cursor.fetchall()
        return [
            StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=datetime.fromisoformat(row["timestamp"])
            )
            for row in rows
        ]

    def close(self) -> None:
        if self.connection:
            self.connection.close()
```

### `service.py`

```python
from typing import List
from models import Item, StockMovement, UnknownItemError, NegativeStockError
from storage import StockRepository
from datetime import datetime


class ShopService:
    """
    Business logic for stock keeping.
    
    Depends on a StockRepository for data persistence.
    """

    def __init__(self, repository: StockRepository):
        self._repository = repository

    def add_item(self, item: Item) -> None:
        """
        Adds a new item to the inventory.
        """
        self._repository.add_item(item)

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        """
        Adds a positive stock movement for the given SKU.
        """
        self._validate_sku(sku)
        if quantity <= 0:
            raise ValueError("Quantity must be positive for receiving stock.")
        
        movement = StockMovement(
            sku=sku,
            quantity=quantity,
            reason=reason,
            timestamp=datetime.now(timezone.utc)
        )
        self._repository.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int) -> None:
        """
        Sells stock, ensuring stock does not go below zero.
        """
        self._validate_sku(sku)
        if quantity <= 0:
            raise ValueError("Quantity must be positive for selling stock.")

        current_stock = self.get_current_stock(sku)
        if quantity > current_stock:
            raise NegativeStockError(sku, quantity, current_stock)

        movement = StockMovement(
            sku=sku,
            quantity=-quantity,
            reason='Sale',
            timestamp=datetime.now(timezone.utc)
        )
        self._repository.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        """
        Calculates the current stock level by summing all movements for the SKU.
        """
        self._validate_sku(sku)
        movements = self._repository.get_movements(sku)
        return sum(m.quantity for m in movements)

    def get_low_stock_report(self) -> List[Item]:
        """
        Returns a list of items where the current stock is at or below the reorder level.
        """
        low_stock_items = []
        all_items = self._repository.get_all_items()
        
        for item in all_items:
            current_stock = self.get_current_stock(item.sku)
            if current_stock <= item.reorder_level:
                low_stock_items.append(item)
        
        return low_stock_items

    def get_total_stock_value_cents(self) -> int:
        """
        Calculates the total value of all stock in cents.
        """
        total_value = 0
        all_items = self._repository.get_all_items()
        
        for item in all_items:
            current_stock = self.get_current_stock(item.sku)
            total_value += current_stock * item.price_cents
            
        return total_value

    def _validate_sku(self, sku: str) -> None:
        """
        Helper to ensure an item with the given SKU exists.
        Raises UnknownItemError if not found.
        """
        if self._repository.get_item(sku) is None:
            raise UnknownItemError(sku)
```

### `test_service.py`

```python
import pytest
from datetime import datetime, timezone
from storage import StockRepository
from service import ShopService
from models import Item, StockMovement, ShopException, UnknownItemError, NegativeStockError


@pytest.fixture
def repository():
    return StockRepository(':memory:')


@pytest.fixture
def service(repository):
    return ShopService(repository)


@pytest.fixture
def sample_item():
    return Item(sku='SKU-001', name='Widget', price_cents=500, reorder_level=5)


def test_add_item(service, sample_item):
    service.add_item(sample_item)
    loaded_item = service._repository.get_item(sample_item.sku)
    assert loaded_item is not None
    assert loaded_item.sku == sample_item.sku
    assert loaded_item.name == sample_item.name


def test_receive_stock(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock(sku='SKU-001', quantity=10, reason='Initial Delivery')
    current_stock = service.get_current_stock('SKU-001')
    assert current_stock == 10


def test_receive_stock_negative_quantity(service, sample_item):
    service.add_item(sample_item)
    with pytest.raises(ValueError):
        service.receive_stock(sku='SKU-001', quantity=-5, reason='Bad Input')


def test_receive_stock_unknown_sku(service, sample_item):
    service.add_item(sample_item)
    with pytest.raises(UnknownItemError):
        service.receive_stock(sku='UNKNOWN', quantity=10, reason='Unknown Item')


def test_sell_stock(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock(sku='SKU-001', quantity=10, reason='Initial Delivery')
    service.sell_stock(sku='SKU-001', quantity=5)
    current_stock = service.get_current_stock('SKU-001')
    assert current_stock == 5


def test_sell_stock_to_zero(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock(sku='SKU-001', quantity=5, reason='Initial Delivery')
    service.sell_stock(sku='SKU-001', quantity=5)
    current_stock = service.get_current_stock('SKU-001')
    assert current_stock == 0


def test_sell_stock_below_zero(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock(sku='SKU-001', quantity=5, reason='Initial Delivery')
    with pytest.raises(NegativeStockError) as excinfo:
        service.sell_stock(sku='SKU-001', quantity=6)
    
    assert excinfo.value.sku == 'SKU-001'
    assert excinfo.value.attempted_quantity == 6
    assert excinfo.value.current_stock == 5


def test_sell_stock_negative_quantity(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock(sku='SKU-001', quantity=10, reason='Initial Delivery')
    with pytest.raises(ValueError):
        service.sell_stock(sku='SKU-001', quantity=-5)


def test_sell_stock_unknown_sku(service, sample_item):
    service.add_item(sample_item)
    with pytest.raises(UnknownItemError):
        service.sell_stock(sku='UNKNOWN', quantity=1)


def test_get_current_stock_unknown_sku(service, sample_item):
    service.add_item(sample_item)
    with pytest.raises(UnknownItemError):
        service.get_current_stock('UNKNOWN')


def test_get_low_stock_report_empty(service):
    assert service.get_low_stock_report() == []


def test_get_low_stock_report(service, sample_item):
    service.add_item(sample_item)
    # Low stock: 2 items, reorder level is 5
    service.receive_stock(sku='SKU-001', quantity=2, reason='Initial Delivery')
    
    # High stock
    other_item = Item(sku='SKU-002', name='Gadget', price_cents=1000, reorder_level=5)
    service.add_item(other_item)
    service.receive_stock(sku='SKU-002', quantity=20, reason='Initial Delivery')

    report = service.get_low_stock_report()
    assert len(report) == 1
    assert report[0].sku == 'SKU-001'
    assert report[0].reorder_level == 5


def test_get_total_stock_value_cents(service):
    item1 = Item(sku='SKU-A', name='A', price_cents=100, reorder_level=0)
    item2 = Item(sku='SKU-B', name='B', price_cents=200, reorder_level=0)
    
    service.add_item(item1)
    service.add_item(item2)
    
    # 10 * 100 + 5 * 200 = 1000 + 1000 = 2000 cents
    service.receive_stock(sku='SKU-A', quantity=10, reason='In')
    service.receive_stock(sku='SKU-B', quantity=5, reason='In')
    
    total_value = service.get_total_stock_value_cents()
    assert total_value == 2000


def test_get_total_stock_value_cents_empty(service):
    assert service.get_total_stock_value_cents() == 0
```