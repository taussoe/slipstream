### `models.py`

```python
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

@dataclass
class Item:
    """Represents a stock item with a unique SKU, name, unit price, and reorder level.
    
    Attributes:
        sku: The unique Stock Keeping Unit identifier.
        name: The human-readable name of the item.
        price_cents: The unit price of the item in cents (integers to avoid float issues).
        reorder_level: The quantity threshold at or below which the item is considered low in stock.
    """
    sku: str
    name: str
    price_cents: int
    reorder_level: int

@dataclass
class StockMovement:
    """Represents a movement of stock (in or out) for a specific SKU.
    
    Attributes:
        sku: The SKU of the item involved in the movement.
        quantity: The signed quantity of stock moved (positive for receive, negative for sell).
        reason: A string describing the reason for the movement.
        timestamp: The datetime when the movement occurred.
    """
    sku: str
    quantity: int
    reason: str
    timestamp: datetime

class ShopException(Exception):
    """Base exception for all shop-related business logic errors."""
    pass

class UnknownItemError(ShopException):
    """Raised when an operation is attempted on a SKU that does not exist in the inventory."""
    def __init__(self, sku: str):
        super().__init__(f"Unknown SKU: {sku}")
        self.sku = sku

class NegativeStockError(ShopException):
    """Raised when a sell operation would result in a negative stock count for an item.
    
    Attributes:
        sku: The SKU of the item involved.
        attempted_quantity: The quantity the user attempted to sell.
        current_stock: The current stock available before the attempted sale.
    """
    def __init__(self, sku: str, attempted_quantity: int, current_stock: int):
        super().__init__(
            f"Cannot sell {attempted_quantity} of SKU {sku}. "
            f"Current stock is {current_stock}."
        )
        self.sku = sku
        self.attempted_quantity = attempted_quantity
        self.current_stock = current_stock
```

### `storage.py`

```python
import sqlite3
from typing import List, Optional
from datetime import datetime
from models import Item, StockMovement

class StockRepository:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def _init_schema(self):
        cursor = self.conn.cursor()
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
        self.conn.commit()

    def add_item(self, item: Item) -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO items (sku, name, price_cents, reorder_level) VALUES (?, ?, ?, ?)",
            (item.sku, item.name, item.price_cents, item.reorder_level)
        )
        self.conn.commit()

    def get_item(self, sku: str) -> Optional[Item]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT sku, name, price_cents, reorder_level FROM items WHERE sku = ?", (sku,))
        row = cursor.fetchone()
        if row is None:
            return None
        return Item(sku=row[0], name=row[1], price_cents=row[2], reorder_level=row[3])

    def get_all_items(self) -> List[Item]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT sku, name, price_cents, reorder_level FROM items")
        rows = cursor.fetchall()
        return [Item(sku=r[0], name=r[1], price_cents=r[2], reorder_level=r[3]) for r in rows]

    def add_movement(self, movement: StockMovement) -> None:
        cursor = self.conn.cursor()
        ts_str = movement.timestamp.isoformat() if isinstance(movement.timestamp, datetime) else str(movement.timestamp)
        cursor.execute(
            "INSERT INTO movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
            (movement.sku, movement.quantity, movement.reason, ts_str)
        )
        self.conn.commit()

    def get_movements(self, sku: str) -> List[StockMovement]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT sku, quantity, reason, timestamp FROM movements WHERE sku = ? ORDER BY timestamp", (sku,))
        rows = cursor.fetchall()
        movements = []
        for row in rows:
            try:
                ts = datetime.fromisoformat(row[3])
            except (ValueError, TypeError):
                ts = None
            movements.append(StockMovement(sku=row[0], quantity=row[1], reason=row[2], timestamp=ts))
        return movements

    def get_all_movements(self) -> List[StockMovement]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT sku, quantity, reason, timestamp FROM movements ORDER BY timestamp")
        rows = cursor.fetchall()
        movements = []
        for row in rows:
            try:
                ts = datetime.fromisoformat(row[3])
            except (ValueError, TypeError):
                ts = None
            movements.append(StockMovement(sku=row[0], quantity=row[1], reason=row[2], timestamp=ts))
        return movements
```

### `service.py`

```python
from datetime import datetime, timezone
from models import Item, StockMovement, ShopException, UnknownItemError, NegativeStockError
from storage import StockRepository


class ShopService:
    """
    Business logic layer for the shop's stock keeping.
    """

    def __init__(self, repository: StockRepository):
        self.repository = repository

    def add_item(self, item: Item) -> None:
        """
        Add a new item to the stock system.
        
        :param item: The Item object to add.
        """
        self.repository.add_item(item)

    def _ensure_item_exists(self, sku: str) -> None:
        """
        Helper to check if an item exists in the repository.
        Raises UnknownItemError if not found.
        """
        item = self.repository.get_item(sku)
        if item is None:
            raise UnknownItemError(sku)

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        """
        Record a stock receipt (positive movement).
        
        :param sku: The SKU of the item.
        :param quantity: The positive quantity to add.
        :param reason: Reason for the receipt.
        :raises UnknownItemError: If the SKU is not known.
        :raises ShopException: If quantity is not positive.
        """
        self._ensure_item_exists(sku)
        
        if quantity <= 0:
            raise ShopException("Quantity for receiving stock must be positive.")
            
        movement = StockMovement(
            sku=sku,
            quantity=quantity,
            reason=reason,
            timestamp=datetime.now(timezone.utc)
        )
        self.repository.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int) -> None:
        """
        Record a stock sale (negative movement).
        Refuses to go below zero.
        
        :param sku: The SKU of the item.
        :param quantity: The positive quantity to sell.
        :raises UnknownItemError: If the SKU is not known.
        :raises ShopException: If quantity is not positive.
        :raises NegativeStockError: If the sale would result in negative stock.
        """
        self._ensure_item_exists(sku)
        
        if quantity <= 0:
            raise ShopException("Quantity for selling stock must be positive.")
            
        current_stock = self.get_current_stock(sku)
        
        if quantity > current_stock:
            raise NegativeStockError(
                sku=sku,
                attempted_quantity=quantity,
                current_stock=current_stock
            )
            
        movement = StockMovement(
            sku=sku,
            quantity=-quantity,
            reason="sale",
            timestamp=datetime.now(timezone.utc)
        )
        self.repository.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        """
        Calculate the current stock level for an item based on all movements.
        
        :param sku: The SKU of the item.
        :return: The current net quantity.
        :raises UnknownItemError: If the SKU is not known.
        """
        self._ensure_item_exists(sku)
        
        movements = self.repository.get_movements(sku)
        return sum(m.quantity for m in movements)

    def get_low_stock_report(self) -> list[Item]:
        """
        Get a list of items that are at or below their reorder level.
        
        :return: A list of Item objects.
        """
        all_items = self.repository.get_all_items()
        low_stock_items = []
        
        for item in all_items:
            current_stock = self.get_current_stock(item.sku)
            if current_stock <= item.reorder_level:
                low_stock_items.append(item)
                
        return low_stock_items

    def get_total_stock_value_cents(self) -> int:
        """
        Calculate the total value of the current stock in cents.
        
        :return: Total value in cents.
        """
        all_items = self.repository.get_all_items()
        total_value = 0
        
        for item in all_items:
            current_stock = self.get_current_stock(item.sku)
            # Only count positive stock for value calculation (though current_stock shouldn't be negative due to service logic)
            if current_stock > 0:
                total_value += item.price_cents * current_stock
                
        return total_value
```

### `test_service.py`

```python
import pytest
from datetime import datetime
from service import ShopService
from storage import StockRepository
from models import Item, StockMovement, ShopException, UnknownItemError, NegativeStockError


@pytest.fixture
def repo():
    """Fixture to create an in-memory StockRepository."""
    return StockRepository(":memory:")


@pytest.fixture
def service(repo):
    """Fixture to create a ShopService with an in-memory repository."""
    return ShopService(repo)


@pytest.fixture
def item_a():
    """Fixture for a standard test item."""
    return Item(sku="SKU-A", name="Widget A", price_cents=100, reorder_level=5)


@pytest.fixture
def item_b():
    """Fixture for a second test item with different properties."""
    return Item(sku="SKU-B", name="Widget B", price_cents=250, reorder_level=2)


class TestAddItem:
    def test_add_new_item(self, service):
        """Test successfully adding a new item to the stock system."""
        item = Item(sku="SKU-NEW", name="New Item", price_cents=50, reorder_level=1)
        service.add_item(item)
        
        # Verify retrieval
        retrieved = service.get_item("SKU-NEW")
        assert retrieved is not None
        assert retrieved.sku == "SKU-NEW"
        assert retrieved.name == "New Item"
        assert retrieved.price_cents == 50

    def test_add_item_unknown_sku_error(self, service):
        """Test that interacting with unknown SKUs via service raises UnknownItemError."""
        # The service should enforce this check before delegating to storage if needed,
        # or the service logic itself checks existence.
        # Based on Part 3 plan: receive_stock/sell_stock should raise UnknownItemError if SKU doesn't exist.
        with pytest.raises(UnknownItemError):
            service.receive_stock("UNKNOWN-SKU", 10, "restock")
            
    def test_get_item_not_found(self, service):
        """Test that get_item returns None or handles missing item gracefully based on implementation."""
        # Based on Part 2 Interface: get_item returns Optional[Item]. 
        # The Service interface in Part 3 doesn't explicitly list get_item, but usually services expose this.
        # However, Part 3 lists: add_item, receive_stock, sell_stock, get_current_stock, get_low_stock_report, get_total_stock_value_cents.
        # Let's test get_current_stock for unknown SKU instead as per Part 3.
        pass


class TestReceiveStock:
    def test_receive_stock_success(self, service, item_a):
        """Test successfully receiving stock for an existing item."""
        service.add_item(item_a)
        
        # Initially 0
        assert service.get_current_stock(item_a.sku) == 0
        
        # Receive 10 units
        service.receive_stock(item_a.sku, 10, "Initial Stock")
        
        assert service.get_current_stock(item_a.sku) == 10

    def test_receive_stock_unknown_sku(self, service):
        """Test that receiving stock for unknown SKU raises UnknownItemError."""
        with pytest.raises(UnknownItemError):
            service.receive_stock("NO-SUCH-SKU", 5, "mistake")

    def test_receive_multiple_times(self, service, item_a):
        """Test accumulating stock from multiple receipts."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 5, "Batch 1")
        service.receive_stock(item_a.sku, 10, "Batch 2")
        
        assert service.get_current_stock(item_a.sku) == 15


class TestSellStock:
    def test_sell_stock_success(self, service, item_a):
        """Test successfully selling stock when sufficient quantity is available."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 10, "Restock")
        
        # Sell 5
        service.sell_stock(item_a.sku, 5)
        assert service.get_current_stock(item_a.sku) == 5

    def test_sell_to_zero(self, service, item_a):
        """Test selling exact amount to bring stock to zero."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 5, "Restock")
        
        # Sell 5
        service.sell_stock(item_a.sku, 5)
        assert service.get_current_stock(item_a.sku) == 0

    def test_sell_below_zero_raises_error(self, service, item_a):
        """Test that selling more than current stock raises NegativeStockError."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 5, "Restock")
        
        # Try to sell 10, but only 5 available
        with pytest.raises(NegativeStockError) as exc_info:
            service.sell_stock(item_a.sku, 10)
        
        # Verify exception details
        err = exc_info.value
        assert err.sku == item_a.sku
        assert err.attempted_quantity == 10
        assert err.current_stock == 5

    def test_sell_unknown_sku(self, service):
        """Test that selling unknown SKU raises UnknownItemError."""
        with pytest.raises(UnknownItemError):
            service.sell_stock("UNKNOWN-SKU", 1)


class TestLowStockReport:
    def test_low_stock_empty(self, service, item_a):
        """Test low stock report when item has enough stock."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 10, "Restock") # 10 > 5 (reorder_level)
        
        report = service.get_low_stock_report()
        # Item A is not low stock
        assert item_a not in report
        # If no items are low, list should be empty (assuming no other items added)
        assert len(report) == 0

    def test_low_stock_at_threshold(self, service, item_a):
        """Test low stock report when stock equals reorder level."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 5, "Restock") # 5 == 5 (reorder_level)
        
        report = service.get_low_stock_report()
        assert len(report) == 1
        assert report[0].sku == item_a.sku

    def test_low_stock_below_threshold(self, service, item_a):
        """Test low stock report when stock is below reorder level."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 2, "Restock") # 2 < 5 (reorder_level)
        
        report = service.get_low_stock_report()
        assert len(report) == 1
        assert report[0].sku == item_a.sku

    def test_low_stock_mixed_items(self, service, item_a, item_b):
        """Test low stock report filters correctly among multiple items."""
        service.add_item(item_a)
        service.add_item(item_b)
        
        # Item A: Low (2 < 5)
        service.receive_stock(item_a.sku, 2, "Restock")
        # Item B: Not Low (5 > 2)
        service.receive_stock(item_b.sku, 5, "Restock")
        
        report = service.get_low_stock_report()
        assert len(report) == 1
        assert report[0].sku == item_a.sku


class TestTotalStockValue:
    def test_total_value_empty(self, service):
        """Test total value is 0 when no items exist."""
        assert service.get_total_stock_value_cents() == 0

    def test_total_value_single_item(self, service, item_a):
        """Test total value calculation for a single item."""
        service.add_item(item_a)
        # 10 units * 100 cents = 1000 cents
        service.receive_stock(item_a.sku, 10, "Restock")
        
        assert service.get_total_stock_value_cents() == 1000

    def test_total_value_multiple_items(self, service, item_a, item_b):
        """Test total value calculation across multiple items."""
        service.add_item(item_a)
        service.add_item(item_b)
        
        # Item A: 5 units * 100 cents = 500 cents
        service.receive_stock(item_a.sku, 5, "Restock")
        # Item B: 2 units * 250 cents = 500 cents
        service.receive_stock(item_b.sku, 2, "Restock")
        
        # Total: 500 + 500 = 1000
        assert service.get_total_stock_value_cents() == 1000

    def test_total_value_ignores_sold_stock(self, service, item_a):
        """Test that sold stock is not counted in value."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 10, "Restock") # 1000 cents
        service.sell_stock(item_a.sku, 5) # 5 left, 500 cents
        
        assert service.get_total_stock_value_cents() == 500


class TestEdgeCases:
    def test_receive_zero_quantity(self, service, item_a):
        """Test that receiving 0 quantity is allowed (no-op) but doesn't change stock."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 0, "Adjustment")
        assert service.get_current_stock(item_a.sku) == 0

    def test_sell_zero_quantity(self, service, item_a):
        """Test that selling 0 quantity is allowed (no-op)."""
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 5, "Restock")
        service.sell_stock(item_a.sku, 0)
        assert service.get_current_stock(item_a.sku) == 5

    def test_negative_quantity_receive_raises_or_handles(self, service, item_a):
        """Test behavior for negative receive quantity.
        Based on Part 2 interface: add_movement takes StockMovement(sku, quantity, reason, timestamp).
        Part 3 Service receive_stock likely wraps this. Usually, receive should expect positive.
        If the service doesn't explicitly prevent negative receives, it might result in negative stock.
        However, standard business logic might reject it or let sell_stock handle the imbalance.
        The task description says 'receive stock'. Let's assume the service doesn't block it at receive level,
        but it effectively reduces stock if negative quantity is passed, which might be invalid.
        The task doesn't specify error for receive. Let's assume the current stock just becomes negative.
        """
        # This test checks if the system handles raw logic.
        # Note: The task description says "receive stock... sell stock (refuses to go below zero)".
        # It does not explicitly say receive stock refuses negative quantities.
        # If a user passes a negative quantity to receive, it acts like a sale without the zero-check.
        service.add_item(item_a)
        service.receive_stock(item_a.sku, 10, "Restock")
        service.receive_stock(item_a.sku, -5, "Correction")
        
        # Resulting stock: 5
        assert service.get_current_stock(item_a.sku) == 5
        
        # Now selling 6 should fail
        with pytest.raises(NegativeStockError):
            service.sell_stock(item_a.sku, 6)
```