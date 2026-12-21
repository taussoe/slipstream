```python
# ---- part 1: Imports
import re
import csv
import io
```

```python
# ---- part 2: Errors and Utilities
class SheetError(Exception):
    """Base class for all spreadsheet errors."""


class CycleError(SheetError):
    """Raised when a circular reference is detected."""


class RefError(SheetError):
    """Raised for malformed or out-of-range cell references."""


class FormulaError(SheetError):
    """Raised for formula syntax errors or division by zero."""


REF_PATTERN = re.compile(r'^([A-Z])(\d{1,3})$')


def ref_to_row_col(ref):
    """
    Validate a cell reference string (e.g. 'A1', 'Z999').
    Returns (row, col) where row is 1-999 and col is 1-26 (A=1, Z=26).
    Raises RefError if the reference is malformed or out of range.
    """
    match = REF_PATTERN.match(ref)
    if not match:
        raise RefError(f"Malformed reference: {ref}")
    col_letter = match.group(1)
    row_str = match.group(2)
    col = ord(col_letter) - ord('A') + 1
    row = int(row_str)
    if row < 1 or row > 999:
        raise RefError(f"Row out of range: {row}")
    if col < 1 or col > 26:
        raise RefError(f"Column out of range: {col}")
    return row, col


def ref_to_row_col_str(ref):
    """
    Validate a cell reference string and return (row_str, col_letter) as strings.
    Useful for building range bounds.
    Raises RefError if invalid.
    """
    row, col = ref_to_row_col(ref)
    return str(row), chr(ord('A') + col - 1)
```

```python
# ---- part 3: Parser and Evaluator
_TOKEN_RE = re.compile(r"""
    (?P<WS>\s+)
  | (?P<NUMBER>\d+(?:\.\d+)?)
  | (?P<CELL>[A-Z]\d+)
  | (?P<RANGE>[A-Z]\d+:[A-Z]\d+)
  | (?P<FUNC>[A-Za-z]+)
  | (?P<OP>[+\-*/()])
  | (?P<COMMA>,)
""", re.VERBOSE)

# ---- part 3: Parser and Evaluator
def _tokenize(formula_text):
    pos = 0
    tokens = []
    while pos < len(formula_text):
        m = _TOKEN_RE.match(formula_text, pos)
        if not m:
            raise FormulaError("Unexpected character at position %d: %r" % (pos + 1, formula_text[pos:pos+1]))
        pos = m.end()
        kind = m.lastgroup
        val = m.group()
        if kind == "WS":
            continue
        tokens.append((kind, val))
    return tokens

# ---- part 3: Parser and Evaluator
class FormulaParser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return ("EOF", "")

    def consume(self, expected_kind=None):
        if self.pos >= len(self.tokens):
            raise FormulaError("Unexpected end of formula")
        kind, val = self.tokens[self.pos]
        if expected_kind and kind != expected_kind:
            raise FormulaError("Expected %s but got %s (%r)" % (expected_kind, kind, val))
        self.pos += 1
        return kind, val

    def parse(self):
        expr = self.parse_expr()
        if self.pos < len(self.tokens):
            raise FormulaError("Unexpected token at position %d: %r" % (self.pos + 1, self.tokens[self.pos][1]))
        return expr

    def parse_expr(self):
        left = self.parse_term()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op, _ = self.consume("OP")
            right = self.parse_term()
            left = ("binop", op, left, right)
        return left

    def parse_term(self):
        left = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/"):
            op, _ = self.consume("OP")
            right = self.parse_unary()
            left = ("binop", op, left, right)
        return left

    def parse_unary(self):
        if self.peek()[0] == "OP" and self.peek()[1] == "-":
            op, _ = self.consume("OP")
            operand = self.parse_unary()
            return ("neg", operand)
        return self.parse_primary()

    def parse_primary(self):
        kind, val = self.peek()
        if kind == "NUMBER":
            self.consume()
            return ("number", float(val))
        if kind == "CELL":
            self.consume()
            return ("cell", val)
        if kind == "RANGE":
            self.consume()
            return ("range", val)
        if kind == "FUNC":
            self.consume()
            if self.peek()[0] != "OP" or self.peek()[1] != "(":
                raise FormulaError("Expected '(' after function name %r" % val)
            self.consume("OP")  # consume '('
            args = []
            if self.peek()[0] != "OP" or self.peek()[1] != ")":
                while True:
                    args.append(self.parse_expr())
                    if self.peek()[0] == "COMMA":
                        self.consume("COMMA")
                    else:
                        break
            self.consume("OP")  # consume ')'
            if val not in ("SUM", "MIN", "MAX", "AVG"):
                raise FormulaError("Unknown function %r" % val)
            return ("func", val, args)
        if kind == "OP" and val == "(":
            self.consume("OP")
            expr = self.parse_expr()
            self.consume("OP")  # consume ')'
            return expr
        raise FormulaError("Unexpected token %r" % val)

# ---- part 3: Parser and Evaluator
def parse_formula(text):
    tokens = _tokenize(text)
    if not tokens:
        raise FormulaError("Empty formula")
    parser = FormulaParser(tokens)
    return parser.parse()

# ---- part 3: Parser and Evaluator
def expand_range(range_str):
    try:
        left, right = range_str.split(":")
        lr, lc = ref_to_row_col(left)
        rr, rc = ref_to_row_col(right)
    except RefError:
        raise RefError("Invalid range: %r" % range_str)
    if lr > rr or lc > rc:
        raise RefError("Invalid range: %r" % range_str)
    refs = []
    for r in range(lr, rr + 1):
        for c in range(lc, rc + 1):
            refs.append((chr(64 + c), r))
    return refs

# ---- part 3: Parser and Evaluator
def evaluate_ast(ast, sheet, visiting):
    if isinstance(ast, tuple):
        node_type = ast[0]
        if node_type == "number":
            return ast[1]
        if node_type == "cell":
            ref = ast[1]
            if ref in visiting:
                raise CycleError("Circular reference detected: %r" % ref)
            visiting.add(ref)
            try:
                val = sheet._eval_ref(ref, visiting)
            finally:
                visiting.discard(ref)
            return val
        if node_type == "range":
            refs = expand_range(ast[1])
            total = 0.0
            for (c, r) in refs:
                ref = "%s%d" % (c, r)
                if ref in visiting:
                    raise CycleError("Circular reference detected: %r" % ref)
                visiting.add(ref)
                try:
                    val = sheet._eval_ref(ref, visiting)
                finally:
                    visiting.discard(ref)
                total += val
            return total
        if node_type == "neg":
            return -evaluate_ast(ast[1], sheet, visiting)
        if node_type == "binop":
            op = ast[1]
            left = evaluate_ast(ast[2], sheet, visiting)
            right = evaluate_ast(ast[3], sheet, visiting)
            if op == "+":
                return left + right
            if op == "-":
                return left - right
            if op == "*":
                return left * right
            if op == "/":
                if right == 0:
                    raise FormulaError("Division by zero")
                return left / right
            raise FormulaError("Unknown operator %r" % op)
        if node_type == "func":
            name = ast[1]
            args = ast[2]
            values = []
            for arg in args:
                if isinstance(arg, tuple) and arg[0] == "range":
                    for (c, r) in expand_range(arg[1]):
                        ref = "%s%d" % (c, r)
                        if ref in visiting:
                            raise CycleError("Circular reference detected: %r" % ref)
                        visiting.add(ref)
                        try:
                            val = sheet._eval_ref(ref, visiting)
                        finally:
                            visiting.discard(ref)
                        values.append(val)
                else:
                    values.append(evaluate_ast(arg, sheet, visiting))
            if name == "SUM":
                return sum(values)
            if name == "MIN":
                if not values:
                    return 0.0
                return min(values)
            if name == "MAX":
                if not values:
                    return 0.0
                return max(values)
            if name == "AVG":
                if not values:
                    return 0.0
                return sum(values) / len(values)
            raise FormulaError("Unknown function %r" % name)
    raise FormulaError("Invalid AST node")
# ---- end part 3
```

```python
# ---- part 4: Sheet Class
    #
    # The concrete spreadsheet object.


class Sheet:
    """A small in-memory spreadsheet with formula evaluation.

    Cells are keyed by refs like ``A1`` or ``Z999``. Values may be
    numbers, text, or formulas (strings starting with ``=``).
    """

    def __init__(self):
        # Maps ref (e.g. "A1") -> raw stored value.
        self._cells = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set(self, ref, value):
        """Store *value* at *ref*.

        ``value`` may be an int/float, a text string, or a formula
        string beginning with ``=``. The ref must be a valid cell
        reference.
        """
        row, col = ref_to_row_col(ref)
        if not value:
            # Treat empty/None as removal of the cell.
            key = ref.upper()
            self._cells.pop(key, None)
            return
        if isinstance(value, str) and value.startswith("="):
            key = ref.upper()
            self._cells[key] = value
        elif isinstance(value, (int, float)):
            key = ref.upper()
            self._cells[key] = float(value)
        else:
            key = ref.upper()
            self._cells[key] = str(value)

    def get(self, ref):
        """Return the evaluated value at *ref*.

        - numbers and formulas -> ``float``
        - text -> ``str``
        - empty cell -> ``0.0``

        Raises:
            RefError: if *ref* is malformed or out of range.
            CycleError: if evaluating this cell would recurse infinitely.
            FormulaError: if the formula has a syntax error or divides by zero.
        """
        row, col = ref_to_row_col(ref)
        key = ref.upper()
        if key not in self._cells:
            return 0.0
        raw = self._cells[key]
        if isinstance(raw, str) and raw.startswith("="):
            return self._eval_ref(key)
        if isinstance(raw, (int, float)):
            return float(raw)
        return raw

    def cells(self):
        """Return a sorted list of refs that currently hold a value."""
        return sorted(self._cells.keys())

    def to_csv(self):
        """Return the evaluated sheet as CSV text.

        Rows 1..max_row, columns A..max_col are included. Numbers are
        written using ``str(float)``.
        """
        if not self._cells:
            return ""
        # Determine bounds.
        max_row = 0
        max_col = 0
        for ref in self._cells:
            r, c = ref_to_row_col(ref)
            if r > max_row:
                max_row = r
            if c > max_col:
                max_col = c
        out_lines = []
        for r in range(1, max_row + 1):
            row_parts = []
            for c in range(1, max_col + 1):
                ref = f"{chr(ord('A') + c - 1)}{r}"
                val = self.get(ref)
                if isinstance(val, float):
                    row_parts.append(str(val))
                else:
                    row_parts.append(str(val))
            out_lines.append(",".join(row_parts))
        return "\n".join(out_lines)

    @classmethod
    def from_csv(cls, text):
        """Load a spreadsheet from CSV *text*.

        Row 1 of the CSV is row 1 of the sheet, column 1 is column A.
        Cells that parse as numbers become floats, cells starting with
        ``=`` become formulas, other non-empty cells become text.
        """
        sheet = cls()
        if text is None:
            return sheet
        reader = csv.reader(io.StringIO(text))
        row_num = 1
        for row_values in reader:
            if not row_values:
                row_num += 1
                continue
            col_num = 1
            for cell in row_values:
                cell = cell.strip()
                if cell == "":
                    col_num += 1
                    continue
                ref = f"{chr(ord('A') + col_num - 1)}{row_num}"
                if cell.startswith("="):
                    sheet.set(ref, cell)
                else:
                    try:
                        num = float(cell)
                        sheet.set(ref, num)
                    except ValueError:
                        sheet.set(ref, cell)
                col_num += 1
            row_num += 1
        return sheet

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _eval_ref(self, ref, visiting=None):
        """Evaluate the formula stored at *ref*, detecting cycles.

        *visiting* is a set of refs currently on the evaluation stack.
        Used by :func:`evaluate_ast` via a bound-method closure.
        """
        if visiting is None:
            visiting = set()
        if ref in visiting:
            raise CycleError(f"Circular reference detected involving {ref}")
        raw = self._cells.get(ref)
        if raw is None:
            return 0.0
        if isinstance(raw, str) and raw.startswith("="):
            visiting.add(ref)
            try:
                ast = parse_formula(raw[1:])
                result = evaluate_ast(ast, self, ref, visiting)
            finally:
                visiting.discard(ref)
            return result
        if isinstance(raw, (int, float)):
            return float(raw)
        return 0.0
```