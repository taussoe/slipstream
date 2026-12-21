```python
# ---- part 1: imports_and_exceptions
"""minisheet.py — a small spreadsheet engine (standard library only)."""

import re
import csv
from collections import deque


class SheetError(Exception):
    """Base class for all minisheet errors."""


class CycleError(SheetError):
    """Raised when a formula depends on itself (circular reference)."""


class RefError(SheetError):
    """Raised for a malformed or out-of-range cell reference."""


class FormulaError(SheetError):
    """Raised for a formula syntax error or a division by zero."""
# ---- part 1: imports_and_exceptions
```

```python
# ---- part 2: ref_parsing
_REF_RE = re.compile(r'^([A-Z])([1-9][0-9]{0,2})$')


def parse_ref(ref_str):
    """Parse a cell reference string into a (col_idx, row_idx) tuple.

    col_idx is 0-based (A -> 0, B -> 1, ...), row_idx is 1-based.
    Raises RefError if the reference is malformed or out of range.
    """
    if not isinstance(ref_str, str):
        raise RefError(f"Cell reference must be a string, got {type(ref_str).__name__}")
    match = _REF_RE.match(ref_str)
    if not match:
        raise RefError(f"Malformed cell reference: {ref_str!r}")
    col_letter = match.group(1)
    row_num = int(match.group(2))
    if row_num < 1 or row_num > 999:
        raise RefError(f"Row out of range (1-999): {ref_str!r}")
    col_idx = ord(col_letter) - ord('A')
    return (col_idx, row_num)


def ref_from_idx(col, row):
    """Convert a 0-based column index and 1-based row number back to a reference string.

    Raises RefError if col is not in 0-25 or row is not in 1-999.
    """
    if col < 0 or col > 25:
        raise RefError(f"Column out of range (A-Z): {col}")
    if row < 1 or row > 999:
        raise RefError(f"Row out of range (1-999): {row}")
    return f"{chr(ord('A') + col)}{row}"
```

```python
# ---- part 3: lexer
```

```python
# ---- part 4: parser_ast
#
# AST representation as lightweight classes.
#
# The recursive-descent parser handles:
#   expression  := term (('+' | '-') term)*
#   term        := unary (('*' | '/') unary)*
#   unary       := '-' unary | atom
#   atom        := NUM | REF | FUNC '(' args ')' | '(' expression ')'
#   args        := arg (',' arg)*
#   arg         := expression [':' expression]    # range if colon present

class _Num:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class _Ref:
    __slots__ = ("col", "row", "ref_str")

    def __init__(self, col, row, ref_str):
        self.col = col
        self.row = row
        self.ref_str = ref_str


class _BinOp:
    __slots__ = ("op", "left", "right")

    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right


class _UnaryOp:
    __slots__ = ("op", "operand")

    def __init__(self, op, operand):
        self.op = op
        self.operand = operand


class _Call:
    __slots__ = ("name", "args")

    def __init__(self, name, args):
        self.name = name
        self.args = args


class _Range:
    __slots__ = ("start", "end")

    def __init__(self, start, end):
        self.start = start
        self.end = end


def parse_tokens(tokens):
    """Parse a list of tokens into an AST node.

    tokens: list of (kind, value) tuples produced by tokenize().
    Returns the root AST node (or None for an empty token list,
    which will be rejected by the caller as a syntax error).
    """
    parser = _Parser(tokens)
    result = parser.parse_expression()
    if not parser.at_end():
        raise FormulaError(
            f"unexpected token {parser.peek()!r} at position {parser.pos}"
        )
    return result


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def advance(self):
        tok = self.peek()
        if tok is None:
            raise FormulaError("unexpected end of formula")
        self.pos += 1
        return tok

    def at_end(self):
        return self.pos >= len(self.tokens)

    # expression := term (('+' | '-') term)*
    def parse_expression(self):
        left = self.parse_term()
        while True:
            tok = self.peek()
            if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
                self.advance()
                right = self.parse_term()
                left = _BinOp(tok[1], left, right)
            else:
                break
        return left

    # term := unary (('*' | '/') unary)*
    def parse_term(self):
        left = self.parse_unary()
        while True:
            tok = self.peek()
            if tok is not None and tok[0] == "OP" and tok[1] in ("*", "/"):
                self.advance()
                right = self.parse_unary()
                left = _BinOp(tok[1], left, right)
            else:
                break
        return left

    # unary := '-' unary | atom
    def parse_unary(self):
        tok = self.peek()
        if tok is not None and tok[0] == "OP" and tok[1] == "-":
            self.advance()
            operand = self.parse_unary()
            return _UnaryOp("-", operand)
        return self.parse_atom()

    # atom := NUM | REF | FUNC '(' args ')' | '(' expression ')'
    def parse_atom(self):
        tok = self.peek()
        if tok is None:
            raise FormulaError("unexpected end of formula in atom")

        kind, value = tok

        if kind == "NUM":
            self.advance()
            return _Num(value)

        if kind == "REF":
            self.advance()
            col, row = parse_ref(value)
            return _Ref(col, row, value)

        if kind == "FUNC":
            self.advance()  # consume FUNC
            next_tok = self.peek()
            if next_tok is None or next_tok[0] != "LPAREN":
                raise FormulaError(
                    f"expected '(' after function name {value}"
                )
            self.advance()  # consume LPAREN

            args = []
            if not self.at_end():
                next = self.peek()
                if not (next[0] == "RPAREN"):
                    while True:
                        arg = self.parse_argument()
                        args.append(arg)
                        nxt = self.peek()
                        if nxt is not None and nxt[0] == "COMMA":
                            self.advance()
                            continue
                        break
                else:
                    # zero-arg function call – allow it syntactically,
                    # the evaluator will decide if that is valid.
                    pass

            end_tok = self.peek()
            if end_tok is None or end_tok[0] != "RPAREN":
                raise FormulaError(f"expected ')' after arguments of {value}")
            self.advance()  # consume RPAREN
            return _Call(value, args)

        if kind == "LPAREN":
            self.advance()
            node = self.parse_expression()
            end_tok = self.peek()
            if end_tok is None or end_tok[0] != "RPAREN":
                raise FormulaError("expected ')' in parenthesized expression")
            self.advance()
            return node

        raise FormulaError(f"unexpected token {tok!r} in atom")

    # arg := expression [':' expression]
    # If a colon follows the first expression, the pair forms a _Range.
    def parse_argument(self):
        left = self.parse_expression()
        tok = self.peek()
        if tok is not None and tok[0] == "COLON":
            self.advance()
            right = self.parse_expression()
            return _Range(left, right)
        return left
```

```python
# ---- part 5: evaluator_core
def _eval_ast(node, sheet, visiting):
    kind = node[0]
    if kind == 'num':
        return float(node[1])
    if kind == 'ref':
        ref = node[1]
        return sheet._eval_ref(ref, visiting)
    if kind == 'unary':
        val = _eval_ast(node[1], sheet, visiting)
        if val == 0.0:
            return 0.0
        return -val
    if kind == 'binop':
        op = node[1]
        left = _eval_ast(node[2], sheet, visiting)
        right = _eval_ast(node[3], sheet, visiting)
        if op == '+':
            return left + right
        if op == '-':
            return left - right
        if op == '*':
            return left * right
        if op == '/':
            if right == 0.0:
                raise FormulaError("division by zero")
            return left / right
        raise FormulaError("unknown operator: %s" % (op,))
    if kind == 'call':
        name = node[1]
        if name not in ('SUM', 'MIN', 'MAX', 'AVG'):
            raise FormulaError("unknown function: %s" % (name,))
        values = []
        for arg in node[2]:
            argkind = arg[0]
            if argkind == 'range':
                col_start, row_start, col_end, row_end = arg[1]
                if col_start > col_end:
                    col_start, col_end = col_end, col_start
                if row_start > row_end:
                    row_start, row_end = row_end, row_start
                for row in range(row_start, row_end + 1):
                    for col in range(col_start, col_end + 1):
                        rref = ref_from_idx(col, row)
                        values.append(sheet._eval_ref(rref, visiting))
            else:
                values.append(_eval_ast(arg, sheet, visiting))
        if name == 'SUM':
            return sum(values)
        if name == 'MIN':
            return min(values)
        if name == 'MAX':
            return max(values)
        if name == 'AVG':
            if not values:
                raise FormulaError("AVG of no values")
            return sum(values) / float(len(values))
        raise FormulaError("unknown function: %s" % (name,))
    raise FormulaError("unknown node kind: %s" % (kind,))
# ---- part 5 end
```

```python
# ---- part 6: sheet_class_init
class Sheet:
    """A small spreadsheet engine with cells, formulas, and CSV I/O."""

    def __init__(self):
        self._cells = {}
```

```python
# ---- part 7: sheet_class_set_get
    def set(self, ref: str, value):
        """Store a value (int, float, or str) in the given cell reference.

        The reference is validated; the raw value is stored as-is.
        Strings beginning with '=' are treated as formulas; other strings
        as text; numbers as numbers.
        """
        # Validate the reference (raises RefError if malformed/out of range).
        parse_ref(ref)
        self._cells[ref] = value

    def get(self, ref: str):
        """Return the evaluated value of the given cell reference.

        Numbers and formulas are returned as float. Text cells are returned
        as str. Empty (unset) cells are returned as 0.0.
        """
        # Validate the reference (raises RefError if malformed/out of range).
        parse_ref(ref)
        if ref not in self._cells:
            return 0.0
        raw = self._cells[ref]
        if isinstance(raw, str):
            if raw.startswith('='):
                return self._eval_ref(ref, set())
            return raw
        return float(raw)

    def _eval_ref(self, ref: str, visiting: set):
        """Internal: evaluate the cell at ``ref``, adding it to the
        in-progress ``visiting`` set for cycle detection. Returns a float."""
        if ref in visiting:
            raise CycleError(f"circular reference involving {ref!r}")
        visiting.add(ref)
        try:
            raw = self._cells.get(ref)
            if raw is None:
                return 0.0
            if isinstance(raw, str):
                if raw.startswith('='):
                    tokens = tokenize(raw)
                    ast = parse_tokens(tokens)
                    return eval_ast(ast, self, visiting)
                return 0.0
            return float(raw)
        finally:
            visiting.discard(ref)
# ---- end part 7
```

```python
# ---- part 8: sheet_class_io
    def cells(self) -> list[str]:
        """Return a sorted list of the refs that hold a value."""
        return sorted(self._cells.keys())

    def to_csv(self) -> str:
        """Return the evaluated sheet as CSV text.

        Rows run from 1 to the largest row used and columns from A to the
        largest column used.  Numbers are written with ``str(float)`` and
        empty cells are written as the empty string.
        """
        if not self._cells:
            return ""

        max_col = 0
        max_row = 0
        for ref in self._cells:
            col, row = parse_ref(ref)
            if col > max_col:
                max_col = col
            if row > max_row:
                max_row = row

        out_lines = []
        for row in range(1, max_row + 1):
            row_fields = []
            for col in range(0, max_col + 1):
                ref = ref_from_idx(col, row)
                value = self.get(ref)
                if isinstance(value, str):
                    row_fields.append(value)
                else:
                    row_fields.append(str(float(value)))
            out_lines.append(",".join(row_fields))

        return "\n".join(out_lines)

    @classmethod
    def from_csv(cls, text: str) -> "Sheet":
        """Build a Sheet by loading CSV text.

        Row 1 of the text becomes row 1 of the sheet and column 1 becomes
        column A.  Non-empty cells that parse as numbers become numbers,
        cells that start with '=' become formulas, and all other non-empty
        cells become text.
        """
        sheet = cls()
        reader = csv.reader(io.StringIO(text))
        for row_num, row_fields in enumerate(reader, start=1):
            for col_num, field in enumerate(row_fields, start=1):
                if field == "":
                    continue
                col = col_num - 1
                row = row_num
                ref = ref_from_idx(col, row)
                if field.startswith("="):
                    value = field
                else:
                    try:
                        as_float = float(field)
                        value = as_float
                    except ValueError:
                        value = field
                sheet.set(ref, value)
        return sheet
```