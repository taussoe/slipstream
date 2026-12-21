```python
### models.py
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
    quantity: int
    reason: str
    timestamp: str

class ShopError(Exception):
    """Base exception for shop-related errors."""
    pass

class ItemNotFound(ShopError):
    """Raised when an item with the given SKU is not found."""
    pass

class InsufficientStock(ShopError):
    """Raised when there is not enough stock to fulfill a sale."""
    pass

class InvalidQuantity(ShopError):
    """Raised when an invalid quantity is provided."""
    pass

class DuplicateItem(ShopError):
    """Raised when trying to add an item with an existing SKU."""
    pass
```

### storage.py
```python
import sqlite3
import json
from typing import List
from models import Item, StockMovement, DuplicateItem, ItemNotFound

class Repository:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.create_tables()

    def create_tables(self):
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            )
        ''')
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (sku) REFERENCES items(sku)
            )
        ''')
        self.conn.commit()

    def add_item(self, item: Item) -> None:
        try:
            self.conn.execute(
                "INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.unit_price_cents, item.reorder_level)
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            raise DuplicateItem(f"Item with SKU '{item.sku}' already exists.")

    def get_item(self, sku: str) -> Item:
        cursor = self.conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items WHERE sku = ?",
            (sku,)
        )
        row = cursor.fetchone()
        if row is None:
            raise ItemNotFound(f"Item with SKU '{sku}' not found.")
        return Item(sku=row[0], name=row[1], unit_price_cents=row[2], reorder_level=row[3])

    def add_movement(self, movement: StockMovement) -> None:
        self.conn.execute(
            "INSERT INTO movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity, movement.reason, movement.timestamp)
        )
        self.conn.commit()

    def get_movements_for_sku(self, sku: str) -> List[StockMovement]:
        # Check if item exists to ensure consistency, though not strictly required if FKs are on
        # But get_movements doesn't raise ItemNotFound per interface, just returns list (potentially empty)
        cursor = self.conn.execute(
            "SELECT sku, quantity, reason, timestamp FROM movements WHERE sku = ?",
            (sku,)
        )
        rows = cursor.fetchall()
        return [StockMovement(sku=r[0], quantity=r[1], reason=r[2], timestamp=r[3]) for r in rows]

    def get_all_items(self) -> List[Item]:
        cursor = self.conn.execute(
            "SELECT sku, name, unit_price_cents, reorder_level FROM items"
        )
        rows = cursor.fetchall()
        return [Item(sku=r[0], name=r[1], unit_price_cents=r[2], reorder_level=r[3]) for r in rows]
```

### service.py
```python
from datetime import datetime
from typing import List
from models import Item, StockMovement, ItemNotFound, InsufficientStock, InvalidQuantity, DuplicateItem
from storage import Repository

class StockService:
    def __init__(self, repo: Repository):
        self.repo = repo

    def add_item(self, sku: str, name: str, unit_price_cents: int, reorder_level: int) -> None:
        item = Item(sku=sku, name=name, unit_price_cents=unit_price_cents, reorder_level=reorder_level)
        self.repo.add_item(item)

    def _get_current_stock(self, sku: str) -> int:
        # Helper to avoid repeated code, but public get_current_stock uses it
        self.repo.get_item(sku) # Ensure item exists, raises ItemNotFound if not
        movements = self.repo.get_movements_for_sku(sku)
        return sum(m.quantity for m in movements)

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        if quantity <= 0:
            raise InvalidQuantity("Quantity must be positive.")
        # Ensure item exists
        self.repo.get_item(sku) # Raises ItemNotFound
        movement = StockMovement(
            sku=sku,
            quantity=quantity,
            reason=reason,
            timestamp=datetime.utcnow().isoformat()
        )
        self.repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str) -> None:
        if quantity <= 0:
            raise InvalidQuantity("Quantity must be positive.")
        # Ensure item exists
        self.repo.get_item(sku) # Raises ItemNotFound
        
        current_stock = self._get_current_stock(sku)
        if current_stock < quantity:
            raise InsufficientStock(f"Insufficient stock for SKU '{sku}'. Available: {current_stock}, Requested: {quantity}")
        
        movement = StockMovement(
            sku=sku,
            quantity=-quantity,
            reason=reason,
            timestamp=datetime.utcnow().isoformat()
        )
        self.repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        return self._get_current_stock(sku)

    def get_low_stock_items(self) -> List[Item]:
        all_items = self.repo.get_all_items()
        low_stock_items = []
        for item in all_items:
            current_stock = self._get_current_stock(item.sku)
            if current_stock <= item.reorder_level:
                low_stock_items.append(item)
        return low_stock_items

    def get_total_stock_value_cents(self) -> int:
        all_items = self.repo.get_all_items()
        total_value = 0
        for item in all_items:
            current_stock = self._get_current_stock(item.sku)
            total_value += current_stock * item.unit_price_cents
        return total_value
```

### test_service.py
```python
import pytest
from models import ItemNotFound, InsufficientStock, InvalidQuantity, DuplicateItem
from storage import Repository
from service import StockService

@pytest.fixture
def repo():
    return Repository(':memory:')

@pytest.fixture
def service(repo):
    return StockService(repo)

def test_add_item_and_get_current_stock_zero(service):
    service.add_item("SKU1", "Test Item", 1000, 10)
    stock = service.get_current_stock("SKU1")
    assert stock == 0

def test_receive_stock_and_sell_stock(service):
    service.add_item("SKU1", "Test Item", 1000, 10)
    service.receive_stock("SKU1", 50, "Initial Stock")
    stock = service.get_current_stock("SKU1")
    assert stock == 50
    
    service.sell_stock("SKU1", 10, "Sale")
    stock = service.get_current_stock("SKU1")
    assert stock == 40

def test_sell_stock_fails_if_insufficient(service):
    service.add_item("SKU1", "Test Item", 1000, 10)
    service.receive_stock("SKU1", 5, "Initial Stock")
    
    with pytest.raises(InsufficientStock):
        service.sell_stock("SKU1", 10, "Sale")

def test_sell_stock_fails_if_item_not_found(service):
    with pytest.raises(ItemNotFound):
        service.sell_stock("NONEXISTENT", 10, "Sale")

def test_add_item_fails_if_duplicate(service):
    service.add_item("SKU1", "Test Item", 1000, 10)
    
    with pytest.raises(DuplicateItem):
        service.add_item("SKU1", "Test Item", 1000, 10)

def test_receive_stock_fails_if_negative_quantity(service):
    service.add_item("SKU1", "Test Item", 1000, 10)
    
    with pytest.raises(InvalidQuantity):
        service.receive_stock("SKU1", -10, "Correction")

def test_get_low_stock_items(service):
    # Item 1: Low stock
    service.add_item("LOW_STOCK", "Low Stock Item", 1000, 5)
    service.receive_stock("LOW_STOCK", 5, "Initial Stock")
    # Sell some to make it low? 
    # Wait: 5 received, reorder level 5. Current stock 5. 5 <= 5. So it is low stock.
    # But let's make it clearer by selling some.
    service.sell_stock("LOW_STOCK", 1, "Sale")
    # Current stock: 4. Reorder: 5. 4 <= 5 -> Low stock.

    # Item 2: High stock
    service.add_item("HIGH_STOCK", "High Stock Item", 1000, 5)
    service.receive_stock("HIGH_STOCK", 100, "Initial Stock")
    # Current stock: 100. Reorder: 5. 100 > 5 -> Not low stock.

    # Item 3: Exactly at reorder
    service.add_item("EXACT_STOCK", "Exact Stock Item", 1000, 10)
    service.receive_stock("EXACT_STOCK", 10, "Initial Stock")
    # Current stock: 10. Reorder: 10. 10 <= 10 -> Low stock.

    low_stock_items = service.get_low_stock_items()
    skus = [item.sku for item in low_stock_items]
    
    assert "LOW_STOCK" in skus
    assert "EXACT_STOCK" in skus
    assert "HIGH_STOCK" not in skus
    assert len(low_stock_items) == 2

def test_get_total_stock_value(service):
    # Item 1: 10 units @ 1000 cents = 10,000 cents
    service.add_item("SKU1", "Item 1", 1000, 5)
    service.receive_stock("SKU1", 10, "Stock")
    
    # Item 2: 5 units @ 2000 cents = 10,000 cents
    service.add_item("SKU2", "Item 2", 2000, 5)
    service.receive_stock("SKU2", 5, "Stock")
    
    # Item 3: 0 units
    service.add_item("SKU3", "Item 3", 3000, 5)
    
    total_value = service.get_total_stock_value_cents()
    expected_value = (10 * 1000) + (5 * 2000) + (0 * 3000)
    assert total_value == expected_value
    assert total_value == 20000
```