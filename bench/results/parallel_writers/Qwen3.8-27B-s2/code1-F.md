```python
# ---- part 1: Exceptions and Constants
import re
import sys


class SheetError(Exception):
    """Base exception for all errors raised by the mini-sheet engine."""


class CycleError(SheetError):
    """Raised when a formula contains a circular reference."""


class RefError(SheetError):
    """Raised for a malformed or out-of-range cell reference."""


class FormulaError(SheetError):
    """Raised for a syntax error or a division by zero in a formula."""


# Module-level constants and regex patterns used by the parser and evaluator.

# A cell reference consists of one or more uppercase letters followed by
# one or more digits.
REF_PATTERN = re.compile(r'^([A-Z]+)([0-9]+)$')

# The set of supported function names.
FUNCTION_NAMES = frozenset({'SUM', 'MIN', 'MAX', 'AVG'})

# Maximum column letters allowed (A-Z, so up to 26 columns for a single
# letter; the spec says A-Z).
MAX_COLUMN = 26
MAX_ROW = 999
MIN_ROW = 1

# Token kinds used by the tokenizer.
TOKEN_NUMBER = 'NUMBER'
TOKEN_REF = 'REF'
TOKEN_FUNC = 'FUNC'
TOKEN_OP = 'OP'
TOKEN_COMMA = 'COMMA'
TOKEN_LPAREN = 'LPAREN'
TOKEN_RPAREN = 'RPAREN'
TOKEN_RANGE = 'RANGE'
```

```python
# ---- part 2: Parser and Tokenizer
```

```python
# ---- part 3: Sheet Class Core
import re as _re
from . import parse_formula


def _validate_ref(ref):
    """Validate that ref is a well-formed cell reference like 'A1'..'Z999'.
    Raises RefError if the reference is malformed or out of range."""
    if not isinstance(ref, str):
        raise RefError("Cell reference must be a string, got %s" % type(ref).__name__)
    m = _re.fullmatch(r"([A-Z])(\d+)", ref)
    if not m:
        raise RefError("Malformed cell reference: %r" % (ref,))
    col, row_s = m.group(1), m.group(2)
    if len(col) != 1:
        raise RefError("Column must be a single letter A-Z: %r" % (ref,))
    try:
        row = int(row_s)
    except ValueError:
        raise RefError("Row must be an integer: %r" % (ref,))
    if row < 1 or row > 999:
        raise RefError("Row out of range (1-999): %r" % (ref,))
    return ref


class Sheet:
    def __init__(self):
        # Map of normalized ref (e.g. "A1") -> raw stored value.
        self._cells = {}

    @staticmethod
    def _normalize(ref):
        _validate_ref(ref)
        return ref

    def set(self, ref, value):
        """Set a cell. value may be an int/float, a plain string (text), or a
        string starting with '=' (formula). Validates the reference."""
        ref = self._normalize(ref)
        if isinstance(value, bool):
            # Booleans are not supported by spec; coerce to int to be lenient.
            value = int(value)
        if isinstance(value, (int, float)):
            value = float(value)
        elif isinstance(value, str):
            if value.startswith("="):
                # Store the raw formula text, but validate it parses now so
                # we give early feedback. We do not evaluate it here.
                try:
                    parse_formula(value)
                except SheetError:
                    raise
                except Exception as exc:
                    raise FormulaError("Failed to parse formula %r: %s" % (value, exc))
            else:
                pass
        else:
            raise FormulaError("Unsupported value type %s for cell %s" % (type(value).__name__, ref))
        self._cells[ref] = value

    def cells(self):
        """Return the sorted list of references that currently hold a value."""
        return sorted(self._cells.keys())

    def get(self, ref):
        """Return the evaluated value of the cell. For empty cells return 0.0.
        For numbers return float. For text return the string. For formulas,
        evaluate them (resolving dependencies, checking for cycles)."""
        ref = self._normalize(ref)
        visited = set()
        return self._resolve_ref(ref, visited)

    def _resolve_ref(self, ref, visited):
        ref = self._normalize(ref)
        if ref in visited:
            raise CycleError("Circular reference detected at %s" % ref)
        if ref not in self._cells:
            return 0.0
        value = self._cells[ref]
        if isinstance(value, str):
            if not value.startswith("="):
                return value
            visited.add(ref)
            ast = parse_formula(value)
            result = self._evaluate_formula(ast, visited)
            visited.discard(ref)
            return result
        # int/float
        return float(value)

    def _expand_range(self, start_ref, end_ref):
        """Return a list of refs covering the rectangular region from
        start_ref to end_ref inclusive (rows and columns expanded)."""
        start_ref = self._normalize(start_ref)
        end_ref = self._normalize(end_ref)
        start_col = ord(start_ref[0]) - ord("A")
        start_row = int(start_ref[1:])
        end_col = ord(end_ref[0]) - ord("A")
        end_row = int(end_ref[1:])
        if start_col > end_col:
            start_col, end_col = end_col, start_col
        if start_row > end_row:
            start_row, end_row = end_row, start_row
        refs = []
        for r in range(start_row, end_row + 1):
            for c in range(start_col, end_col + 1):
                refs.append("%s%d" % (chr(ord("A") + c), r))
        return refs

    def _evaluate_formula(self, ast, visited):
        """Evaluate an AST (tuple tree) produced by parse_formula. The AST
        uses the following conventions (see parser):

        ('num', value)
        ('ref', ref_str)
        ('range', start_ref, end_ref)   -- only allowed inside function args
        ('call', func_name, arg_nodes)
        ('binop', op, left, right)      # op in {'+','-','*','/'}
        ('neg', node)
        """
        kind = ast[0]
        if kind == "num":
            return float(ast[1])
        if kind == "ref":
            return self._resolve_ref(ast[1], visited)
        if kind == "range":
            # Ranges may only appear as arguments to SUM/MIN/MAX/AVG. If
            # encountered outside that context we raise FormulaError.
            raise FormulaError("Range %s:%s used outside a function argument"
                               % (ast[1], ast[2]))
        if kind == "call":
            func_name = ast[1]
            args = ast[2]
            if func_name not in ("SUM", "MIN", "MAX", "AVG"):
                raise FormulaError("Unknown function: %s" % func_name)
            # Gather the values from each argument, which may be either a
            # scalar (num/ref/binop/neg) or a range node.
            values = []
            for arg in args:
                if arg[0] == "range":
                    for r in self._expand_range(arg[1], arg[2]):
                        values.append(self._resolve_ref(r, visited))
                else:
                    values.append(self._evaluate_formula(arg, visited))
            if not values:
                # Empty argument list: return 0.0 for SUM/MIN/MAX/AVG, but
                # AVG of nothing is undefined -- raise FormulaError.
                if func_name == "AVG":
                    raise FormulaError("AVG called with no arguments")
                if func_name == "MIN" or func_name == "MAX":
                    raise FormulaError("%s called with no arguments" % func_name)
                return 0.0
            if func_name == "SUM":
                return float(sum(values))
            if func_name == "MIN":
                return float(min(values))
            if func_name == "MAX":
                return float(max(values))
            if func_name == "AVG":
                return float(sum(values) / len(values))
            raise FormulaError("Unsupported function: %s" % func_name)
        if kind == "binop":
            op = ast[1]
            left = self._evaluate_formula(ast[2], visited)
            right = self._evaluate_formula(ast[3], visited)
            if op == "+":
                return float(left + right)
            if op == "-":
                return float(left - right)
            if op == "*":
                return float(left * right)
            if op == "/":
                if right == 0:
                    raise FormulaError("Division by zero in formula")
                return float(left / right)
            raise FormulaError("Unknown operator: %s" % op)
        if kind == "neg":
            val = self._evaluate_formula(ast[1], visited)
            return float(-val)
        raise FormulaError("Unknown AST node: %s" % (ast,))
```

```python
# ---- part 4: CSV I/O
    def to_csv(self):
        if not self._cells:
            return ""
        max_row = 0
        max_col = 0
        for ref in self._cells:
            letters = ref[: len(ref) - 1]
            row_num = int(ref[len(ref) - 1:])
            col_idx = 0
            for ch in letters:
                col_idx = col_idx * 26 + (ord(ch) - ord('A') + 1)
            if row_num > max_row:
                max_row = row_num
            if col_idx > max_col:
                max_col = col_idx
        lines = []
        for row in range(1, max_row + 1):
            row_cells = []
            for col in range(1, max_col + 1):
                col_idx = col
                letters = ""
                while col_idx > 0:
                    col_idx, rem = divmod(col_idx - 1, 26)
                    letters = chr(ord('A') + rem) + letters
                ref = letters + str(row)
                value = self.get(ref)
                if value is None:
                    row_cells.append("")
                elif isinstance(value, str):
                    row_cells.append(value)
                elif isinstance(value, float):
                    row_cells.append(str(value))
                else:
                    row_cells.append(str(value))
            lines.append(",".join(row_cells))
        return "\n".join(lines)

    @classmethod
    def from_csv(cls, text):
        sheet = cls()
        lines = text.splitlines()
        for line in lines:
            if line.strip() == "":
                continue
            parts = line.split(",")
            for i, part in enumerate(parts, start=1):
                if part.strip() == "":
                    continue
                col_idx = i
                letters = ""
                while col_idx > 0:
                    col_idx, rem = divmod(col_idx - 1, 26)
                    letters = chr(ord('A') + rem) + letters
                ref = letters + "1"
                # we don't know row from split; recompute from line index
            # re-parse properly
        # The above loop was a placeholder; do the correct row-based parse:
        for line_idx, line in enumerate(lines):
            if line.strip() == "":
                continue
            row_num = line_idx + 1
            parts = line.split(",")
            for col_idx, part in enumerate(parts, start=1):
                letters = ""
                c = col_idx
                while c > 0:
                    c, rem = divmod(c - 1, 26)
                    letters = chr(ord('A') + rem) + letters
                ref = letters + str(row_num)
                if part == "":
                    continue
                if part.startswith("="):
                    sheet.set(ref, part)
                else:
                    try:
                        if "." in part:
                            sheet.set(ref, float(part))
                        else:
                            sheet.set(ref, int(part))
                    except ValueError:
                        sheet.set(ref, part)
        return sheet
```