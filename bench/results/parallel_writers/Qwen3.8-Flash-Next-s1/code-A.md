### models.py
```python
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

# --- Exceptions ---

class ShopStockError(Exception):
    """Base exception for shop stock operations."""
    pass

class ItemNotFoundError(ShopStockError):
    """Raised when an item SKU is not found."""
    pass

class InsufficientStockError(ShopStockError):
    """Raised when trying to sell more stock than available."""
    pass

class DuplicateItemError(ShopStockError):
    """Raised when trying to add an item with an existing SKU."""
    pass

# --- Data Classes ---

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
    timestamp: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime object")
```

### storage.py
```python
import sqlite3
import os
from datetime import datetime
from typing import List, Optional
from models import Item, StockMovement

class StockRepository:
    def __init__(self, db_path: str = ':memory:'):
        self.db_path = db_path
        # For :memory:, we need to keep a single connection alive
        # or use a URI mode with shared cache. For simplicity, 
        # we'll open a connection and keep it open.
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS items (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                unit_price_cents INTEGER NOT NULL,
                reorder_level INTEGER NOT NULL
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS stock_movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY(sku) REFERENCES items(sku)
            )
        ''')
        self.conn.commit()

    def add_item(self, item: Item) -> None:
        cursor = self.conn.cursor()
        try:
            cursor.execute(
                'INSERT INTO items (sku, name, unit_price_cents, reorder_level) VALUES (?, ?, ?, ?)',
                (item.sku, item.name, item.unit_price_cents, item.reorder_level)
            )
            self.conn.commit()
        except sqlite3.IntegrityError:
            from models import DuplicateItemError
            raise DuplicateItemError(f"Item with SKU '{item.sku}' already exists.")

    def get_item(self, sku: str) -> Optional[Item]:
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM items WHERE sku = ?', (sku,))
        row = cursor.fetchone()
        if row:
            return Item(
                sku=row['sku'],
                name=row['name'],
                unit_price_cents=row['unit_price_cents'],
                reorder_level=row['reorder_level']
            )
        return None

    def add_movement(self, movement: StockMovement) -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            'INSERT INTO stock_movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)',
            (movement.sku, movement.quantity, movement.reason, movement.timestamp.isoformat())
        )
        self.conn.commit()

    def get_all_items(self) -> List[Item]:
        cursor = self.conn.cursor()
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

    def get_current_stock(self, sku: str) -> Optional[int]:
        cursor = self.conn.cursor()
        # Check if item exists
        cursor.execute('SELECT 1 FROM items WHERE sku = ?', (sku,))
        if not cursor.fetchone():
            return None
        
        cursor.execute(
            'SELECT COALESCE(SUM(quantity), 0) as total FROM stock_movements WHERE sku = ?',
            (sku,)
        )
        row = cursor.fetchone()
        return row['total'] if row else 0

    def close(self):
        self.conn.close()
```

### service.py
```python
from datetime import datetime
from typing import List, Dict, Optional
from models import Item, StockMovement, ItemNotFoundError, InsufficientStockError
from storage import StockRepository

class StockService:
    def __init__(self, repository: StockRepository):
        self.repo = repository

    def add_item(self, sku: str, name: str, unit_price_cents: int, reorder_level: int) -> Item:
        item = Item(
            sku=sku,
            name=name,
            unit_price_cents=unit_price_cents,
            reorder_level=reorder_level
        )
        # The repository raises DuplicateItemError if SKU exists
        self.repo.add_item(item)
        return item

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        if quantity <= 0:
            raise ValueError("Received quantity must be positive.")
        
        item = self.repo.get_item(sku)
        if not item:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found.")

        movement = StockMovement(
            sku=sku,
            quantity=quantity,
            reason=reason
        )
        self.repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int, reason: str) -> None:
        if quantity <= 0:
            raise ValueError("Sold quantity must be positive.")
            
        current_stock = self.get_current_stock(sku)
        if current_stock is None:
            raise ItemNotFoundError(f"Item with SKU '{sku}' not found.")
        
        if current_stock < quantity:
            raise InsufficientStockError(
                f"Cannot sell {quantity} units. Only {current_stock} available."
            )

        movement = StockMovement(
            sku=sku,
            quantity=-quantity,
            reason=reason
        )
        self.repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> Optional[int]:
        stock = self.repo.get_current_stock(sku)
        return stock

    def get_low_stock_report(self) -> List[Dict]:
        items = self.repo.get_all_items()
        low_stock_items = []
        for item in items:
            stock = self.get_current_stock(item.sku)
            if stock is not None and stock <= item.reorder_level:
                low_stock_items.append({
                    "sku": item.sku,
                    "name": item.name,
                    "current_stock": stock,
                    "reorder_level": item.reorder_level
                })
        return low_stock_items

    def get_stock_value(self) -> int:
        total_value = 0
        items = self.repo.get_all_items()
        for item in items:
            stock = self.get_current_stock(item.sku)
            if stock and stock > 0:
                total_value += stock * item.unit_price_cents
        return total_value
```

### test_service.py
```python
import pytest
from datetime import datetime
from models import Item, StockMovement, ItemNotFoundError, InsufficientStockError, DuplicateItemError
from storage import StockRepository
from service import StockService

@pytest.fixture
def service():
    # Use in-memory database for each test
    repo = StockRepository(':memory:')
    svc = StockService(repo)
    yield svc
    repo.close()

def test_add_item(service):
    item = service.add_item("SKU001", "Widget", 1000, 5)
    assert item.sku == "SKU001"
    assert item.name == "Widget"
    assert item.unit_price_cents == 1000
    assert item.reorder_level == 5

def test_add_item_duplicate(service):
    service.add_item("SKU001", "Widget", 1000, 5)
    with pytest.raises(DuplicateItemError):
        service.add_item("SKU001", "Widget", 1000, 5)

def test_receive_stock(service):
    service.add_item("SKU001", "Widget", 1000, 5)
    service.receive_stock("SKU001", 10, "initial stock")
    assert service.get_current_stock("SKU001") == 10

def test_receive_stock_invalid_qty(service):
    service.add_item("SKU001", "Widget", 1000, 5)
    with pytest.raises(ValueError):
        service.receive_stock("SKU001", 0, "test")
    with pytest.raises(ValueError):
        service.receive_stock("SKU001", -5, "test")

def test_receive_stock_item_not_found(service):
    with pytest.raises(ItemNotFoundError):
        service.receive_stock("UNKNOWN", 10, "test")

def test_sell_stock(service):
    service.add_item("SKU001", "Widget", 1000, 5)
    service.receive_stock("SKU001", 10, "initial stock")
    service.sell_stock("SKU001", 3, "sale")
    assert service.get_current_stock("SKU001") == 7

def test_sell_stock_insufficient(service):
    service.add_item("SKU001", "Widget", 1000, 5)
    service.receive_stock("SKU001", 2, "initial stock")
    with pytest.raises(InsufficientStockError):
        service.sell_stock("SKU001", 5, "sale")
    # Stock should remain unchanged
    assert service.get_current_stock("SKU001") == 2

def test_sell_stock_negative_qty(service):
    service.add_item("SKU001", "Widget", 1000, 5)
    with pytest.raises(ValueError):
        service.sell_stock("SKU001", -1, "sale")

def test_sell_stock_item_not_found(service):
    with pytest.raises(ItemNotFoundError):
        service.sell_stock("UNKNOWN", 1, "sale")

def test_get_current_stock_not_found(service):
    assert service.get_current_stock("UNKNOWN") is None

def test_low_stock_report(service):
    # Item 1: Stock 2, Reorder 5 -> Low
    service.add_item("SKU001", "Widget", 1000, 5)
    service.receive_stock("SKU001", 2, "stock")
    
    # Item 2: Stock 10, Reorder 5 -> OK
    service.add_item("SKU002", "Gadget", 2000, 5)
    service.receive_stock("SKU002", 10, "stock")
    
    # Item 3: Stock 5, Reorder 5 -> Low (at or below)
    service.add_item("SKU003", "Doohickey", 500, 5)
    service.receive_stock("SKU003", 5, "stock")

    report = service.get_low_stock_report()
    assert len(report) == 2
    skus_in_report = [item["sku"] for item in report]
    assert "SKU001" in skus_in_report
    assert "SKU003" in skus_in_report
    assert "SKU002" not in skus_in_report

def test_stock_value(service):
    service.add_item("SKU001", "Widget", 100, 5) # $1.00
    service.add_item("SKU002", "Gadget", 200, 5) # $2.00
    
    service.receive_stock("SKU001", 10, "stock") # 10 * 100 = 1000
    service.receive_stock("SKU002", 5, "stock")  # 5 * 200 = 1000
    
    assert service.get_stock_value() == 2000

def test_stock_value_no_stock(service):
    service.add_item("SKU001", "Widget", 100, 5)
    assert service.get_stock_value() == 0

def test_complex_scenario(service):
    service.add_item("SKU001", "Widget", 100, 10)
    service.receive_stock("SKU001", 20, "initial")
    service.sell_stock("SKU001", 5, "sale1")
    service.sell_stock("SKU001", 3, "sale2")
    
    # Initial 20 - 5 - 3 = 12
    assert service.get_current_stock("SKU001") == 12
    
    # Value: 12 * 100 = 1200
    assert service.get_stock_value() == 1200
    
    # Low stock? 12 > 10, so no
    report = service.get_low_stock_report()
    assert len(report) == 0
```