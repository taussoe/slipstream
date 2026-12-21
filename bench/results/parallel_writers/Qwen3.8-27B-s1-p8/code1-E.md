```python
# ---- part 1: imports_and_exceptions
"""
minisheet.py – A small spreadsheet engine (standard library only).

Cells are identified by a column letter (A-Z) and a row number (1-999).
The module provides the :class:`Sheet` class, an expression lexer/parser,
an evaluator, and CSV import/export helpers.

Exception hierarchy
-------------------
SheetError
  CycleError    – circular reference detected while evaluating
  RefError      – malformed or out-of-range cell reference
  FormulaError  – syntax error, unknown function, or division by zero
"""

import csv
import re
from collections import deque


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------

class SheetError(Exception):
    """Base exception for all spreadsheet errors."""


class CycleError(SheetError):
    """Raised when evaluating a formula that indirectly references itself."""


class RefError(SheetError):
    """Raised when a cell reference is malformed or outside the valid range."""


class FormulaError(SheetError):
    """Raised for formula syntax errors or illegal operations (e.g. divide by zero)."""
```

```python
# ---- part 2: ref_parsing
import re

_REF_RE = re.compile(r'^([A-Z])([1-9][0-9]{0,2})$')


def parse_ref(ref: str) -> tuple[int, int]:
    """Parse a cell reference string (e.g. 'A1', 'BZ999' is invalid, 'B12') into (col_idx, row_idx).
    
    col_idx is 0-based (A=0, B=1, ..., Z=25).
    row_idx is 1-based (as in the reference string).
    
    Raises RefError if the reference is malformed or out of range.
    """
    if not isinstance(ref, str):
        raise RefError(f"Reference must be a string, got {type(ref).__name__}")
    m = _REF_RE.match(ref)
    if not m:
        raise RefError(f"Invalid cell reference: {ref!r}")
    col_letter = m.group(1)
    row_str = m.group(2)
    col_idx = ord(col_letter) - ord('A')  # 0-25
    row_idx = int(row_str)                 # 1-999
    if col_idx < 0 or col_idx > 25:
        raise RefError(f"Column out of range in reference: {ref!r}")
    if row_idx < 1 or row_idx > 999:
        raise RefError(f"Row out of range in reference: {ref!r}")
    return (col_idx, row_idx)


def ref_from_idx(col: int, row: int) -> str:
    """Convert 0-based column index and 1-based row number to a reference string.
    
    Raises RefError if col or row are out of valid range.
    """
    if not (0 <= col <= 25):
        raise RefError(f"Column index {col} out of range (0-25)")
    if not (1 <= row <= 999):
        raise RefError(f"Row number {row} out of range (1-999)")
    col_letter = chr(ord('A') + col)
    return f"{col_letter}{row}"
```

```python
# ---- part 3: lexer
import re


class _Tokenizer:
    def __init__(self, text):
        self.text = text
        self.pos = 0

    def peek(self):
        if self.pos < len(self.text):
            return self.text[self.pos]
        return None

    def advance(self):
        ch = self.text[self.pos]
        self.pos += 1
        return ch

    def skip_whitespace(self):
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1


def tokenize(formula: str) -> list:
    """Tokenize a formula string into a list of tokens.
    
    Each token is a tuple (type, value) where type is one of:
    'NUM', 'REF', 'FUNC', 'OP', 'LPAREN', 'RPAREN', 'COMMA', 'COLON'
    
    Raises FormulaError on illegal characters or malformed tokens.
    """
    tokens = []
    tokenizer = _Tokenizer(formula)
    tokenizer.skip_whitespace()
    
    while tokenizer.pos < len(tokenizer.text):
        ch = tokenizer.peek()
        
        # Skip whitespace
        if ch.isspace():
            tokenizer.skip_whitespace()
            continue
        
        # Single character operators and punctuation
        if ch in '+-*/():,':
            if ch == '-':
                # Check if unary minus (preceded by operator, opening paren, or nothing)
                prev_type = tokens[-1][0] if tokens else None
                if prev_type in ('OP', 'LPAREN', 'COMMA', 'COLON') or prev_type is None:
                    tokens.append(('OP', '-'))
                    tokenizer.advance()
                else:
                    # Binary minus
                    tokens.append(('OP', '-'))
                    tokenizer.advance()
            else:
                if ch == '(':
                    tokens.append(('LPAREN', ch))
                elif ch == ')':
                    tokens.append(('RPAREN', ch))
                elif ch == ',':
                    tokens.append(('COMMA', ch))
                elif ch == ':':
                    tokens.append(('COLON', ch))
                else:
                    tokens.append(('OP', ch))
                tokenizer.advance()
                continue
        
        if ch == ':':
            tokens.append(('COLON', ':'))
            tokenizer.advance()
            continue
        
        # Numbers
        if ch.isdigit() or (ch == '.' and tokenizer.pos + 1 < len(tokenizer.text) and tokenizer.text[tokenizer.pos + 1].isdigit()):
            num_str = ''
            has_dot = False
            while tokenizer.pos < len(tokenizer.text) and (tokenizer.peek().isdigit() or tokenizer.peek() == '.'):
                c = tokenizer.peek()
                if c == '.':
                    if has_dot:
                        raise FormulaError(f"Invalid number format in formula at position {tokenizer.pos}")
                    has_dot = True
                num_str += c
                tokenizer.advance()
            tokens.append(('NUM', float(num_str)))
            continue
        
        # Cell references (A-Z followed by 1-999)
        if ch.isalpha():
            ref_str = ''
            while tokenizer.pos < len(tokenizer.text) and (tokenizer.peek().isalpha() or tokenizer.peek().isdigit()):
                ref_str += tokenizer.peek()
                tokenizer.advance()
            
            # Check if it's a function name
            if ref_str.upper() in ('SUM', 'MIN', 'MAX', 'AVG'):
                tokens.append(('FUNC', ref_str.upper()))
            else:
                # Validate as cell reference
                m = re.match(r'^([A-Z])([1-9][0-9]{0,2})$', ref_str)
                if not m:
                    raise FormulaError(f"Invalid identifier or reference: {ref_str!r}")
                col_letter = m.group(1)
                row_str = m.group(2)
                col_idx = ord(col_letter) - ord('A')
                row_idx = int(row_str)
                if col_idx < 0 or col_idx > 25 or row_idx < 1 or row_idx > 999:
                    raise FormulaError(f"Invalid cell reference: {ref_str!r}")
                tokens.append(('REF', ref_str))
            continue
        
        raise FormulaError(f"Illegal character in formula: {ch!r}")
    
    return tokens
```

```python
# ---- part 4: parser_ast
# AST node classes

class Num:
    def __init__(self, value):
        self.value = value

class Ref:
    def __init__(self, ref):
        self.ref = ref

class BinOp:
    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right

class UnaryOp:
    def __init__(self, op, operand):
        self.op = op
        self.operand = operand

class Call:
    def __init__(self, func, args):
        self.func = func
        self.args = args

class Range:
    def __init__(self, start_ref, end_ref):
        self.start_ref = start_ref
        self.end_ref = end_ref


def _parse_expr(tokens, pos):
    """Parse a full expression: sum of terms."""
    left, pos = _parse_term(tokens, pos)
    while pos < len(tokens) and tokens[pos][0] == 'OP' and tokens[pos][1] in ('+', '-'):
        op = tokens[pos][1]
        pos += 1
        right, pos = _parse_term(tokens, pos)
        left = BinOp(op, left, right)
    return left, pos

def _parse_term(tokens, pos):
    """Parse a term: product of factors."""
    left, pos = _parse_factor(tokens, pos)
    while pos < len(tokens) and tokens[pos][0] == 'OP' and tokens[pos][1] in ('*', '/'):
        op = tokens[pos][1]
        pos += 1
        right, pos = _parse_factor(tokens, pos)
        left = BinOp(op, left, right)
    return left, pos

def _parse_factor(tokens, pos):
    """Parse a factor: unary operators or primary."""
    if pos < len(tokens) and tokens[pos][0] == 'OP' and tokens[pos][1] in ('+', '-'):
        op = tokens[pos][1]
        pos += 1
        operand, pos = _parse_factor(tokens, pos)
        return UnaryOp(op, operand), pos
    return _parse_primary(tokens, pos)

def _parse_primary(tokens, pos):
    """Parse a primary expression: number, ref, range, call, or parenthesized expr."""
    if pos >= len(tokens):
        raise FormulaError("Unexpected end of expression")
    token = tokens[pos]
    
    if token[0] == 'NUM':
        return Num(float(token[1])), pos + 1
    
    if token[0] == 'REF':
        ref = token[1]
        # Check if next is COLON (range)
        if pos + 1 < len(tokens) and tokens[pos + 1][0] == 'COLON':
            pos += 2
            if pos >= len(tokens) or tokens[pos][0] != 'REF':
                raise FormulaError("Range end must be a cell reference")
            end_ref = tokens[pos][1]
            return Range(ref, end_ref), pos + 1
        return Ref(ref), pos + 1
    
    if token[0] == 'FUNC':
        func = token[1]
        pos += 1
        if pos >= len(tokens) or tokens[pos][0] != 'LPAREN':
            raise FormulaError(f"Function {func} must be followed by '('")
        pos += 1  # skip '('
        args = []
        if pos < len(tokens) and tokens[pos][0] != 'RPAREN':
            args.append(_parse_arg(tokens, pos)[0])
            pos = _parse_arg(tokens, pos)[1] if False else args and pos
            while pos < len(tokens) and tokens[pos][0] == 'COMMA':
                pos += 1
                args.append(_parse_arg(tokens, pos)[0])
                pos = args and pos if False else _parse_arg_result_pos(tokens, pos, args)
        if pos >= len(tokens) or tokens[pos][0] != 'RPAREN':
            raise FormulaError(f"Expected ')' in function call for {func}")
        pos += 1
        return Call(func, args), pos
    
    if token[0] == 'LPAREN':
        pos += 1
        expr, pos = _parse_expr(tokens, pos)
        if pos >= len(tokens) or tokens[pos][0] != 'RPAREN':
            raise FormulaError("Expected ')' after parenthesized expression")
        pos += 1
        return expr, pos
    
    raise FormulaError(f"Unexpected token: {token[0]} {token[1]!r}")

def _parse_arg(tokens, pos):
    """Parse an argument (expression or range)."""
    return _parse_primary_or_range(tokens, pos)

def _parse_primary_or_range(tokens, pos):
    """Parse primary that can be a range or expression."""
    if pos < len(tokens) and tokens[pos][0] == 'REF':
        start_ref = tokens[pos][1]
        if pos + 1 < len(tokens) and tokens[pos + 1][0] == 'COLON':
            pos += 2
            if pos >= len(tokens) or tokens[pos][0] != 'REF':
                raise FormulaError("Range end must be a cell reference")
            end_ref = tokens[pos][1]
            return Range(start_ref, end_ref), pos + 1
        return Ref(start_ref), pos + 1
    return _parse_expr(tokens, pos)

def parse_tokens(tokens):
    """Parse a list of tokens into an AST (a nested tuple).
    
    Returns a nested tuple representation:
    ('Num', value)
    ('Ref', ref_str)
    ('Range', start_ref, end_ref)
    ('UnaryOp', op, operand_ast)
    ('BinOp', op, left_ast, right_ast)
    ('Call', func_name, [arg_ast, ...])
    """
    if not tokens:
        raise FormulaError("Empty formula")
    ast, pos = _parse_expr(tokens, 0)
    if pos != len(tokens):
        raise FormulaError(f"Unexpected token after end of expression: {tokens[pos]}")
    return _to_tuple(ast)

def _to_tuple(node):
    """Convert AST object to a tuple representation for eval_ast."""
    if isinstance(node, Num):
        return ('Num', node.value)
    if isinstance(node, Ref):
        return ('Ref', node.ref)
    if isinstance(node, Range):
        return ('Range', node.start_ref, node.end_ref)
    if isinstance(node, UnaryOp):
        return ('UnaryOp', node.op, _to_tuple(node.operand))
    if isinstance(node, BinOp):
        return ('BinOp', node.op, _to_tuple(node.left), _to_tuple(node.right))
    if isinstance(node, Call):
        return ('Call', node.func, [_to_tuple(a) for a in node.args])
    raise FormulaError(f"Unknown AST node type: {type(node).__name__}")
```

```python
# ---- part 5: evaluator_core
def eval_ast(node, sheet, visiting):
    """Recursively evaluate an AST node to a float value."""
    kind = node[0]

    if kind == 'Num':
        return float(node[1])

    if kind == 'Ref':
        ref = node[1]
        return sheet._eval_ref(ref, visiting)

    if kind == 'Range':
        start_ref, end_ref = node[1], node[2]
        sc, sr = parse_ref(start_ref)
        ec, er = parse_ref(end_ref)
        # Handle reversed ranges (e.g., B3:A1)
        c_start, c_end = min(sc, ec), max(sc, ec)
        r_start, r_end = min(sr, er), max(sr, er)
        total = 0.0
        for c in range(c_start, c_end + 1):
            for r in range(r_start, r_end + 1):
                ref = ref_from_idx(c, r)
                total += sheet._eval_ref(ref, visiting)
        return total

    if kind == 'UnaryOp':
        op = node[1]
        val = eval_ast(node[2], sheet, visiting)
        if op == '-':
            return -val
        if op == '+':
            return val
        raise FormulaError(f"Unknown unary operator: {op!r}")

    if kind == 'BinOp':
        op = node[1]
        left = eval_ast(node[2], sheet, visiting)
        right = eval_ast(node[3], sheet, visiting)
        if op == '+':
            return left + right
        if op == '-':
            return left - right
        if op == '*':
            return left * right
        if op == '/':
            if right == 0.0:
                raise FormulaError("Division by zero")
            return left / right
        raise FormulaError(f"Unknown binary operator: {op!r}")

    if kind == 'Call':
        func_name = node[1].upper()
        args = node[2]
        if func_name not in ('SUM', 'MIN', 'MAX', 'AVG'):
            raise FormulaError(f"Unknown function: {func_name}")
        
        values = []
        for arg in args:
            val = eval_ast(arg, sheet, visiting)
            values.append(val)
        
        if func_name == 'SUM':
            return sum(values)
        if func_name == 'MIN':
            if not values:
                raise FormulaError(f"{func_name} requires at least one argument")
            return min(values)
        if func_name == 'MAX':
            if not values:
                raise FormulaError(f"{func_name} requires at least one argument")
            return max(values)
        if func_name == 'AVG':
            if not values:
                raise FormulaError(f"{func_name} requires at least one argument")
            return sum(values) / len(values)
        
        raise FormulaError(f"Unhandled function: {func_name}")

    raise FormulaError(f"Unknown AST node type: {kind}")
```

```python
# ---- part 6: sheet_class_init
class Sheet:
    """A small spreadsheet engine supporting numbers, text, and formulas."""

    def __init__(self):
        """Initialize an empty spreadsheet.

        Attributes:
            _cells: A dictionary mapping reference strings (e.g., 'A1')
                    to their raw stored values (int, float, or str).
        """
        self._cells = {}
```

```python
# ---- part 7: sheet_class_set_get
# Part 7 continues from Part 6 (Sheet class init)

    def set(self, ref: str, value) -> None:
        """Set a cell's value (number, text string, or formula string)."""
        parse_ref(ref)  # validates; raises RefError if bad
        self._cells[ref] = value

    def get(self, ref: str) -> "float | str":
        """Return the evaluated value of a cell.

        Numbers and formulas evaluate to float; text returns the string;
        empty cells return 0.0.
        """
        parse_ref(ref)
        raw = self._cells.get(ref)
        if raw is None:
            return 0.0
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        if isinstance(raw, str):
            if raw.startswith('='):
                tokens = tokenize(raw[1:])
                ast = parse_tokens(tokens)
                visiting = {ref}
                return eval_ast(ast, self, visiting)
            return raw
        # Fallback for unexpected stored types
        return float(raw)

    def _eval_ref(self, ref: str, visiting: set) -> float:
        """Internal helper: evaluate a reference, propagating CycleError."""
        if ref in visiting:
            raise CycleError(f"Circular reference detected involving {ref}")
        visiting.add(ref)
        try:
            raw = self._cells.get(ref)
            if raw is None:
                return 0.0
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return float(raw)
            if isinstance(raw, str):
                if raw.startswith('='):
                    tokens = tokenize(raw[1:])
                    ast = parse_tokens(tokens)
                    return eval_ast(ast, self, visiting)
                # Non-formula text in a numeric context: treat as 0.0
                return 0.0
            return float(raw)
        finally:
            visiting.discard(ref)
```

```python
# ---- part 8: sheet_class_io
    def cells(self) -> list[str]:
        return sorted(self._cells)

    def to_csv(self) -> str:
        if not self._cells:
            return ""
        max_row = 0
        max_col = 0
        for ref in self._cells:
            c, r = parse_ref(ref)
            if c > max_col:
                max_col = c
            if r > max_row:
                max_row = r
        lines = []
        for row in range(1, max_row + 1):
            row_vals = []
            for col in range(0, max_col + 1):
                ref = ref_from_idx(col, row)
                val = self.get(ref)
                if isinstance(val, float):
                    row_vals.append(str(val))
                else:
                    row_vals.append(str(val))
            lines.append(",".join(row_vals))
        return "\n".join(lines)

    @classmethod
    def from_csv(cls, text: str) -> "Sheet":
        sheet = cls()
        import io
        reader = csv.reader(io.StringIO(text))
        row = 0
        for record in reader:
            row += 1
            if row > 999:
                raise RefError(f"CSV row {row} exceeds maximum row 999")
            col = 0
            for value in record:
                col += 1
                if col > 26:
                    raise RefError(f"CSV column {col} exceeds maximum column Z")
                ref = ref_from_idx(col - 1, row)
                if value == "":
                    continue
                if value.startswith("="):
                    sheet.set(ref, value)
                else:
                    try:
                        num = float(value)
                        sheet.set(ref, num)
                    except ValueError:
                        sheet.set(ref, value)
        return sheet
```