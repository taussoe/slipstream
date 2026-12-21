### models.py

```python
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Item:
    """Represents a product in the shop's stock.
    
    Attributes:
        sku: Stock Keeping Unit identifier (unique).
        name: Product name.
        price_cents: Unit price in cents (int).
        reorder_level: The stock level at or below which reordering is needed.
    """
    sku: str
    name: str
    price_cents: int
    reorder_level: int


@dataclass
class StockMovement:
    """Represents a change in stock quantity for an item.
    
    Attributes:
        sku: The SKU of the item.
        quantity: Signed integer, positive for receive, negative for sell.
        reason: Reason for the movement (e.g., 'sale', 'delivery').
        timestamp: When the movement occurred.
    """
    sku: str
    quantity: int
    reason: str
    timestamp: datetime


class ShopException(Exception):
    """Base exception for all custom shop exceptions."""
    pass


class UnknownItemError(ShopException):
    """Raised when an operation is attempted on a SKU that does not exist."""

    def __init__(self, sku: str):
        self.sku = sku
        super().__init__(f"Item with SKU '{sku}' does not exist.")


class NegativeStockError(ShopException):
    """Raised when an operation would result in negative stock."""

    def __init__(self, sku: str, attempted_quantity: int, current_stock: int):
        self.sku = sku
        self.attempted_quantity = attempted_quantity
        self.current_stock = current_stock
        super().__init__(
            f"Cannot sell {attempted_quantity} of '{sku}'. "
            f"Current stock is {current_stock}."
        )
```

### storage.py

```python
import sqlite3
import json
from datetime import datetime
from typing import Optional, List
from models import Item, StockMovement


class StockRepository:
    """SQLite-based repository for managing stock items and movements."""

    def __init__(self, db_path: str):
        """Initialize the repository with a database path.
        
        Args:
            db_path: Path to the SQLite database file. Use ':memory:' for in-memory.
        """
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        """Create the items and movements tables if they do not exist."""
        with self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS items (
                    sku TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    price_cents INTEGER NOT NULL,
                    reorder_level INTEGER NOT NULL
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS movements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sku TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)

    def add_item(self, item: Item) -> None:
        """Insert a new item into the database.
        
        Args:
            item: The Item object to add.
            
        Raises:
            sqlite3.IntegrityError: If the item's SKU already exists.
        """
        with self._conn:
            self._conn.execute(
                "INSERT INTO items (sku, name, price_cents, reorder_level) VALUES (?, ?, ?, ?)",
                (item.sku, item.name, item.price_cents, item.reorder_level)
            )

    def get_item(self, sku: str) -> Optional[Item]:
        """Retrieve an item by its SKU.
        
        Args:
            sku: The Stock Keeping Unit.
            
        Returns:
            The Item if found, else None.
        """
        cursor = self._conn.execute("SELECT * FROM items WHERE sku = ?", (sku,))
        row = cursor.fetchone()
        if row:
            return Item(
                sku=row["sku"],
                name=row["name"],
                price_cents=row["price_cents"],
                reorder_level=row["reorder_level"]
            )
        return None

    def get_all_items(self) -> List[Item]:
        """Retrieve all items from the database.
        
        Returns:
            A list of all Item objects.
        """
        cursor = self._conn.execute("SELECT * FROM items")
        items = []
        for row in cursor:
            items.append(Item(
                sku=row["sku"],
                name=row["name"],
                price_cents=row["price_cents"],
                reorder_level=row["reorder_level"]
            ))
        return items

    def add_movement(self, movement: StockMovement) -> None:
        """Record a stock movement.
        
        Args:
            movement: The StockMovement object to record.
        """
        with self._conn:
            self._conn.execute(
                "INSERT INTO movements (sku, quantity, reason, timestamp) VALUES (?, ?, ?, ?)",
                (
                    movement.sku,
                    movement.quantity,
                    movement.reason,
                    movement.timestamp.isoformat()
                )
            )

    def _get_movements_by_sku(self, sku: str) -> List[StockMovement]:
        """Helper to retrieve movements for a specific SKU.
        
        Args:
            sku: The Stock Keeping Unit.
            
        Returns:
            A list of StockMovement objects for the given SKU.
        """
        cursor = self._conn.execute("SELECT * FROM movements WHERE sku = ?", (sku,))
        movements = []
        for row in cursor:
            movements.append(StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=datetime.fromisoformat(row["timestamp"])
            ))
        return movements

    def get_movements(self, sku: str) -> List[StockMovement]:
        """Retrieve all movements for a specific SKU.
        
        Args:
            sku: The Stock Keeping Unit.
            
        Returns:
            A list of StockMovement objects.
        """
        return self._get_movements_by_sku(sku)

    def get_all_movements(self) -> List[StockMovement]:
        """Retrieve all movements in the database.
        
        Returns:
            A list of all StockMovement objects.
        """
        cursor = self._conn.execute("SELECT * FROM movements")
        movements = []
        for row in cursor:
            movements.append(StockMovement(
                sku=row["sku"],
                quantity=row["quantity"],
                reason=row["reason"],
                timestamp=datetime.fromisoformat(row["timestamp"])
            ))
        return movements

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
```

### service.py

```python
from typing import List
from datetime import datetime
from storage import StockRepository
from models import Item, StockMovement, UnknownItemError, NegativeStockError


class ShopService:
    """Encapsulates business logic for shop stock keeping."""

    def __init__(self, repository: StockRepository):
        """Initialize the service with a repository.
        
        Args:
            repository: The StockRepository instance to use.
        """
        self._repo = repository

    def add_item(self, item: Item) -> None:
        """Add a new item to the stock.
        
        Args:
            item: The Item object to add.
            
        Raises:
            sqlite3.IntegrityError: If the item's SKU already exists.
        """
        self._repo.add_item(item)

    def _ensure_item_exists(self, sku: str) -> Item:
        """Ensure an item with the given SKU exists, raising an error if not.
        
        Args:
            sku: The Stock Keeping Unit.
            
        Returns:
            The Item object.
            
        Raises:
            UnknownItemError: If no item with the SKU is found.
        """
        item = self._repo.get_item(sku)
        if item is None:
            raise UnknownItemError(sku)
        return item

    def receive_stock(self, sku: str, quantity: int, reason: str) -> None:
        """Record a receipt of stock for an item.
        
        Args:
            sku: The Stock Keeping Unit.
            quantity: The quantity received (must be positive).
            reason: The reason for the movement.
            
        Raises:
            UnknownItemError: If the SKU does not exist.
            ValueError: If quantity is not positive.
        """
        if quantity <= 0:
            raise ValueError("Receive quantity must be positive.")
        self._ensure_item_exists(sku)
        movement = StockMovement(
            sku=sku,
            quantity=quantity,
            reason=reason,
            timestamp=datetime.utcnow()
        )
        self._repo.add_movement(movement)

    def sell_stock(self, sku: str, quantity: int) -> None:
        """Record a sale of stock for an item.
        
        Args:
            sku: The Stock Keeping Unit.
            quantity: The quantity to sell (must be positive).
            
        Raises:
            UnknownItemError: If the SKU does not exist.
            ValueError: If quantity is not positive.
            NegativeStockError: If selling the quantity would result in negative stock.
        """
        if quantity <= 0:
            raise ValueError("Sell quantity must be positive.")
        self._ensure_item_exists(sku)
        current_stock = self.get_current_stock(sku)
        if quantity > current_stock:
            raise NegativeStockError(sku, quantity, current_stock)
        movement = StockMovement(
            sku=sku,
            quantity=-quantity,
            reason="sale",
            timestamp=datetime.utcnow()
        )
        self._repo.add_movement(movement)

    def get_current_stock(self, sku: str) -> int:
        """Calculate the current stock quantity for an item by summing movements.
        
        Args:
            sku: The Stock Keeping Unit.
            
        Returns:
            The current net stock quantity.
        """
        self._ensure_item_exists(sku)
        movements = self._repo.get_movements(sku)
        return sum(m.quantity for m in movements)

    def get_low_stock_report(self) -> List[Item]:
        """Identify items that are at or below their reorder level.
        
        Returns:
            A list of Item objects that need reordering.
        """
        low_stock_items = []
        for item in self._repo.get_all_items():
            current_stock = self.get_current_stock(item.sku)
            if current_stock <= item.reorder_level:
                low_stock_items.append(item)
        return low_stock_items

    def get_total_stock_value_cents(self) -> int:
        """Calculate the total monetary value of all stock in cents.
        
        Returns:
            The total value in cents (sum of current stock * price_cents).
        """
        total_value = 0
        for item in self._repo.get_all_items():
            current_stock = self.get_current_stock(item.sku)
            total_value += current_stock * item.price_cents
        return total_value
```

### test_service.py

```python
import pytest
from datetime import datetime
from models import Item, StockMovement, ShopException, UnknownItemError, NegativeStockError
from storage import StockRepository
from service import ShopService


@pytest.fixture
def repo():
    """Create a fresh in-memory StockRepository for each test."""
    r = StockRepository(':memory:')
    yield r
    r.close()


@pytest.fixture
def service(repo):
    """Create a ShopService with a fresh in-memory repository."""
    return ShopService(repo)


@pytest.fixture
def item_apple():
    """Return an example Item for Apple."""
    return Item(sku="APP-001", name="Apple", price_cents=150, reorder_level=10)


@pytest.fixture
def item_banana():
    """Return an example Item for Banana."""
    return Item(sku="BAN-002", name="Banana", price_cents=50, reorder_level=20)


class TestAddItem:
    """Tests for adding items."""

    def test_add_item_success(self, service, item_apple):
        """Test adding a new item to the database."""
        service.add_item(item_apple)
        # Verify it was added by checking get_current_stock (which calls _ensure_item_exists)
        # If not exists, it would raise UnknownItemError
        stock = service.get_current_stock(item_apple.sku)
        assert stock == 0

    def test_add_item_already_exists(self, service, item_apple):
        """Test attempting to add an item with a duplicate SKU raises IntegrityError."""
        service.add_item(item_apple)
        with pytest.raises(Exception):  # sqlite3.IntegrityError is the specific one
            service.add_item(item_apple)  # Duplicate SKU


class TestStockMovements:
    """Tests for stock movements."""

    def test_receive_stock_unknown_item(self, service):
        """Test receiving stock for an unknown SKU raises UnknownItemError."""
        with pytest.raises(UnknownItemError):
            service.receive_stock("NON-EXISTENT", 5, "delivery")

    def test_receive_stock_success(self, service, item_apple):
        """Test receiving stock for a known item."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 10, "delivery")
        stock = service.get_current_stock(item_apple.sku)
        assert stock == 10

    def test_receive_stock_negative_quantity(self, service, item_apple):
        """Test receiving stock with a negative quantity raises ValueError."""
        service.add_item(item_apple)
        with pytest.raises(ValueError):
            service.receive_stock(item_apple.sku, -5, "delivery")

    def test_receive_stock_zero_quantity(self, service, item_apple):
        """Test receiving stock with a zero quantity raises ValueError."""
        service.add_item(item_apple)
        with pytest.raises(ValueError):
            service.receive_stock(item_apple.sku, 0, "delivery")

    def test_sell_stock_unknown_item(self, service):
        """Test selling stock for an unknown SKU raises UnknownItemError."""
        with pytest.raises(UnknownItemError):
            service.sell_stock("NON-EXISTENT", 1)

    def test_sell_stock_success(self, service, item_apple):
        """Test selling stock after receiving stock."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 5, "delivery")
        service.sell_stock(item_apple.sku, 3)
        stock = service.get_current_stock(item_apple.sku)
        assert stock == 2

    def test_sell_stock_to_zero(self, service, item_apple):
        """Test selling all remaining stock (stock becomes 0)."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 3, "delivery")
        service.sell_stock(item_apple.sku, 3)
        stock = service.get_current_stock(item_apple.sku)
        assert stock == 0

    def test_sell_stock_negative_quantity(self, service, item_apple):
        """Test selling a negative quantity raises ValueError."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 10, "delivery")
        with pytest.raises(ValueError):
            service.sell_stock(item_apple.sku, -1)

    def test_sell_stock_zero_quantity(self, service, item_apple):
        """Test selling a zero quantity raises ValueError."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 10, "delivery")
        with pytest.raises(ValueError):
            service.sell_stock(item_apple.sku, 0)

    def test_sell_stock_insufficient_stock(self, service, item_apple):
        """Test selling more than current stock raises NegativeStockError."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 5, "delivery")
        with pytest.raises(NegativeStockError) as exc_info:
            service.sell_stock(item_apple.sku, 6)
        # Check that the error message contains relevant information
        assert "6" in str(exc_info.value)
        assert "5" in str(exc_info.value)
        assert item_apple.sku in str(exc_info.value)


class TestStockQuerying:
    """Tests for querying stock."""

    def test_get_current_stock_empty(self, service, item_apple):
        """Test current stock for a new item with no movements is 0."""
        service.add_item(item_apple)
        assert service.get_current_stock(item_apple.sku) == 0

    def test_get_current_stock_with_movements(self, service, item_apple):
        """Test current stock calculation with multiple movements."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 10, "initial delivery")
        service.sell_stock(item_apple.sku, 3)
        service.sell_stock(item_apple.sku, 2)
        # Expected: 10 - 3 - 2 = 5
        assert service.get_current_stock(item_apple.sku) == 5

    def test_get_current_stock_unknown_item(self, service):
        """Test get_current_stock raises UnknownItemError for unknown SKU."""
        with pytest.raises(UnknownItemError):
            service.get_current_stock("UNKNOWN")


class TestLowStockReport:
    """Tests for the low stock report."""

    def test_low_stock_report_empty(self, service):
        """Test low stock report when no items exist."""
        assert service.get_low_stock_report() == []

    def test_low_stock_report_no_low_stock(self, service, item_apple):
        """Test low stock report when all items are well above reorder level."""
        service.add_item(item_apple)
        service.receive_stock(item_apple.sku, 100, "delivery")
        # Reorder level is 10, stock is 100
        report = service.get_low_stock_report()
        assert report == []

    def test_low_stock_report_below_reorder_level(self, service, item_apple):
        """Test item with stock below reorder level is included."""
        service.add_item(item_apple)  # reorder_level = 10
        service.receive_stock(item_apple.sku, 5, "delivery")
        # 5 < 10
        report = service.get_low_stock_report()
        assert len(report) == 1
        assert report[0].sku == item_apple.sku

    def test_low_stock_report_at_reorder_level(self, service, item_banana):
        """Test item with stock equal to reorder level is included."""
        service.add_item(item_banana)  # reorder_level = 20
        service.receive_stock(item_banana.sku, 20, "delivery")
        # 20 <= 20
        report = service.get_low_stock_report()
        assert len(report) == 1
        assert report[0].sku == item_banana.sku

    def test_low_stock_report_mixed(self, service, item_apple, item_banana):
        """Test report correctly filters items, including some above and below reorder level."""
        service.add_item(item_apple)   # reorder_level = 10
        service.add_item(item_banana)  # reorder_level = 20
        # Apple gets stock above reorder
        service.receive_stock(item_apple.sku, 15, "delivery")  # 15 > 10
        # Banana gets stock at reorder
        service.receive_stock(item_banana.sku, 15, "delivery")  # 15 <= 20
        report = service.get_low_stock_report()
        assert len(report) == 1
        assert report[0].sku == item_banana.sku


class TestTotalStockValue:
    """Tests for total stock value calculation."""

    def test_total_stock_value_no_items(self, service):
        """Test total value when no items exist."""
        assert service.get_total_stock_value_cents() == 0

    def test_total_stock_value_no_movements(self, service, item_apple, item_banana):
        """Test total value when items exist but have zero stock (no movements)."""
        service.add_item(item_apple)
        service.add_item(item_banana)
        # Current stock for both is 0
        assert service.get_total_stock_value_cents() == 0

    def test_total_stock_value_calculation(self, service, item_apple, item_banana):
        """Test total stock value calculation with multiple items and stock."""
        service.add_item(item_apple)   # 150 cents each
        service.add_item(item_banana)  # 50 cents each
        service.receive_stock(item_apple.sku, 10, "delivery")   # 10 * 150 = 1500 cents
        service.receive_stock(item_banana.sku, 20, "delivery")  # 20 * 50 = 1000 cents
        # Total = 1500 + 1000 = 2500
        total_value = service.get_total_stock_value_cents()
        assert total_value == 2500

    def test_total_stock_value_after_sale(self, service, item_apple):
        """Test total stock value reflects sales."""
        service.add_item(item_apple)  # 150 cents
        service.receive_stock(item_apple.sku, 10, "delivery")  # 10 * 150 = 1500
        service.sell_stock(item_apple.sku, 3)  # stock becomes 7
        # Value = 7 * 150 = 1050
        total_value = service.get_total_stock_value_cents()
        assert total_value == 1050
```