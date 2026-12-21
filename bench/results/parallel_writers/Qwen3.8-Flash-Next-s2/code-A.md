### `models.py`
```python
import dataclasses
import datetime
from typing import Optional

class StockError(Exception):
    """Base exception for stock keeping errors."""
    pass

class ItemNotFound(StockError):
    """Raised when an item does not exist."""
    pass

class InsufficientStock(StockError):
    """Raised when trying to sell more than available."""
    pass

class InvalidQuantity(StockError):
    """Raised for invalid quantity inputs."""
    pass

@dataclasses.dataclass
class Item:
    sku: str
    name: str
    unit_price_cents: int
    reorder_level: int

@dataclasses.dataclass
class Movement:
    sku: str
    quantity: int  # Signed: positive for receipt, negative for sale
    reason: str
    timestamp: datetime.datetime
```

### `storage.py`
```python
import sqlite3
import datetime
from typing import List, Optional
from models import Item, Movement

class StockRepository:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)
        self.conn.commit()

    def add_item(self, item: Item) -> None:
        try:
            cur = self.conn.cursor()
            cur.execute(
                "INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.unit_price_cents, item.reorder_level)
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            raise ValueError(f"Item with SKU {item.sku} already exists") from None

    def get_item(self, sku: str) -> Optional[Item]:
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM items WHERE sku = ?", (sku,))
        row = cur.fetchone()
        if row is None:
            return None
        return Item(
            sku=row['sku'],
            name=row['name'],
            unit_price_cents=row['unit_price_cents'],
            reorder_level=row['reorder_level']
        )

    def list_all_items(self) -> List[Item]:
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM items")
        return [
            Item(
                sku=row['sku'],
                name=row['name'],
                unit_price_cents=row['unit_price_cents'],
                reorder_level=row['reorder_level']
            )
            for row in cur.fetchall()
        ]

    def add_movement(self, movement: Movement) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity, movement.reason, movement.timestamp.isoformat())
        )
        self.conn.commit()

    def get_movements_for_sku(self, sku: str) -> List[Movement]:
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM movements WHERE sku = ? ORDER BY id", (sku,))
        return [
            Movement(
                sku=row['sku'],
                quantity=row['quantity'],
                reason=row['reason'],
                timestamp=datetime.datetime.fromisoformat(row['timestamp'])
            )
            for row in cur.fetchall()
        ]

    def close(self):
        self.conn.close()
```

### `service.py`
```python
import datetime
from typing import List, Optional
from models import Item, Movement, ItemNotFound, InsufficientStock, InvalidQuantity
from storage import StockRepository

class StockService:
    def __init__(self, repository: StockRepository):
        self.repo = repository

    def add_item(self, item: Item) -> None:
        if item.unit_price_cents < 0:
            raise InvalidQuantity("Unit price cannot be negative")
        if item.reorder_level < 0:
            raise InvalidQuantity("Reorder level cannot be negative")
        self.repo.add_item(item)

    def get_item(self, sku: str) -> Item:
        item = self.repo.get_item(sku)
        if item is None:
            raise ItemNotFound(f"Item {sku} not found")
        return item

    def receive_stock(self, sku: str, quantity: int, reason: str = "Restock") -> None:
        self.get_item(sku)  # Ensure item exists
        if quantity <= 0:
            raise InvalidQuantity("Quantity to receive must be positive")
        
        movement = Movement(
            sku=sku,
            quantity=quantity,
            reason=reason,
            timestamp=datetime.datetime.now()
        )
        self.repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str = "Sale") -> None:
        self.get_item(sku)  # Ensure item exists
        if quantity <= 0:
            raise InvalidQuantity("Quantity to sell must be positive")
        
        current_stock = self.get_current_stock(sku)
        if current_stock < quantity:
            raise InsufficientStock(f"Not enough stock for {sku}. Available: {current_stock}, Requested: {quantity}")
        
        movement = Movement(
            sku=sku,
            quantity=-quantity,
            reason=reason,
            timestamp=datetime.datetime.now()
        )
        self.repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        self.get_item(sku)  # Ensure item exists
        movements = self.repo.get_movements_for_sku(sku)
        return sum(movement.quantity for movement in movements)

    def get_low_stock_report(self) -> List[Item]:
        items = self.repo.list_all_items()
        low_stock_items = []
        for item in items:
            current_stock = self.get_current_stock(item.sku)
            if current_stock <= item.reorder_level:
                low_stock_items.append(item)
        return low_stock_items

    def get_stock_value_in_cents(self) -> int:
        total_value = 0
        for item in self.repo.list_all_items():
            stock = self.get_current_stock(item.sku)
            total_value += stock * item.unit_price_cents
        return total_value
```

### `test_service.py`
```python
import pytest
import datetime
from models import Item, Movement, ItemNotFound, InsufficientStock, InvalidQuantity
from storage import StockRepository
from service import StockService

@pytest.fixture
def service():
    repo = StockRepository(':memory:')
    return StockService(repo)

@pytest.fixture
def sample_item():
    return Item(sku="ABC123", name="Widget", unit_price_cents=1000, reorder_level=5)

def test_add_item_and_get_item(service, sample_item):
    service.add_item(sample_item)
    retrieved = service.get_item("ABC123")
    assert retrieved.name == "Widget"
    assert retrieved.unit_price_cents == 1000
    assert retrieved.reorder_level == 5

def test_add_item_negative_price_raises(service):
    with pytest.raises(InvalidQuantity):
        service.add_item(Item("X", "Bad", -10, 5))

def test_get_item_not_found(service):
    with pytest.raises(ItemNotFound):
        service.get_item("NONEXISTENT")

def test_receive_stock(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock("ABC123", 10)
    assert service.get_current_stock("ABC123") == 10

def test_receive_stock_invalid_quantity(service, sample_item):
    service.add_item(sample_item)
    with pytest.raises(InvalidQuantity):
        service.receive_stock("ABC123", 0)
    with pytest.raises(InvalidQuantity):
        service.receive_stock("ABC123", -5)

def test_receive_stock_nonexistent_item(service):
    with pytest.raises(ItemNotFound):
        service.receive_stock("NONEXISTENT", 10)

def test_sell_stock_success(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock("ABC123", 20)
    service.sell_stock("ABC123", 15)
    assert service.get_current_stock("ABC123") == 5

def test_sell_stock_insufficient_stock(service, sample_item):
    service.add_item(sample_item)
    service.receive_stock("ABC123", 5)
    with pytest.raises(InsufficientStock):
        service.sell_stock("ABC123", 10)

def test_sell_stock_invalid_quantity(service, sample_item):
    service.add_item(sample_item)
    with pytest.raises(InvalidQuantity):
        service.sell_stock("ABC123", 0)

def test_sell_stock_nonexistent_item(service):
    with pytest.raises(ItemNotFound):
        service.sell_stock("NONEXISTENT", 1)

def test_get_current_stock_nonexistent_item(service):
    with pytest.raises(ItemNotFound):
        service.get_current_stock("NONEXISTENT")

def test_low_stock_report(service):
    item1 = Item("A", "Item A", 100, 5)  # Low stock
    item2 = Item("B", "Item B", 100, 2)  # High stock
    service.add_item(item1)
    service.add_item(item2)
    
    service.receive_stock("A", 3)
    service.receive_stock("B", 10)
    
    low_stock = service.get_low_stock_report()
    assert len(low_stock) == 1
    assert low_stock[0].sku == "A"

def test_stock_value(service):
    item1 = Item("A", "Item A", 100, 5)  # 100 cents
    item2 = Item("B", "Item B", 200, 1)  # 200 cents
    service.add_item(item1)
    service.add_item(item2)
    
    service.receive_stock("A", 10)  # Value: 1000
    service.receive_stock("B", 5)   # Value: 1000
    service.sell_stock("B", 2)       # Remaining: 3 -> Value: 600
    
    # Total value = 10*100 + 3*200 = 1000 + 600 = 1600
    assert service.get_stock_value_in_cents() == 1600
```