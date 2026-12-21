```python
# ---- part 1: Imports
from __future__ import annotations

import csv
import io
import re
```

```python
# ---- part 2: Exceptions
class SheetError(Exception):
    """Base exception for all spreadsheet engine errors."""


class CycleError(SheetError):
    """Raised when a circular reference is detected during evaluation."""


class RefError(SheetError):
    """Raised when a cell reference is malformed or out of the valid range (A1-Z999)."""


class FormulaError(SheetError):
    """Raised for formula syntax errors or arithmetic errors such as division by zero."""
# ---- end part 2
```

```python
# ---- part 3: Tokenizer
import re

_TOKEN_SPEC = [
    ('NUM',    r'\d+(\.\d+)?'),
    ('REF',    r'[A-Z]\d{1,3}'),
    ('OP',     r'[+\-*/]'),
    ('LP',     r'\('),
    ('RP',     r'\)'),
    ('COMMA',  r','),
    ('FUNC',   r'(SUM|MIN|MAX|AVG)'),
    ('WS',     r'\s+'),
]

_TOKEN_RE = re.compile('|'.join(f'(?P<{name}>{pattern})' for name, pattern in _TOKEN_SPEC))


def _validate_ref(ref: str) -> str:
    """Ensure a reference matches A-Z followed by 1-999; return normalized upper-case form.

    Raises RefError if the reference is malformed or out of range.
    """
    column = ref[0].upper()
    if not ('A' <= column <= 'Z'):
        raise RefError(f'Invalid column in reference: {ref!r}')
    try:
        row = int(ref[1:])
    except ValueError:
        raise RefError(f'Invalid row in reference: {ref!r}')
    if not (1 <= row <= 999):
        raise RefError(f'Row out of range (1-999) in reference: {ref!r}')
    return column + str(row)


def _validate_func(name: str) -> str:
    """Ensure a function name is one of the known functions; return upper-case form.

    Raises FormulaError otherwise.
    """
    upper = name.upper()
    if upper not in ('SUM', 'MIN', 'MAX', 'AVG'):
        raise FormulaError(f'Unknown function: {name!r}')
    return upper


def tokenize(formula: str) -> list:
    """Tokenize a formula string into a list of (type, value) tuples.

    Token types: NUM, REF, OP, LP, RP, COMMA, FUNC.
    Raises RefError for invalid references, FormulaError for unrecognized tokens.
    """
    tokens = []
    pos = 0
    length = len(formula)
    while pos < length:
        match = _TOKEN_RE.match(formula, pos)
        if match is None:
            char = formula[pos]
            raise FormulaError(f'Unexpected character {char!r} at position {pos}')
        pos = match.end()
        kind = match.lastgroup
        text = match.group()
        if kind == 'WS':
            continue
        if kind == 'NUM':
            tokens.append(('NUM', text))
        elif kind == 'REF':
            tokens.append(('REF', _validate_ref(text)))
        elif kind == 'FUNC':
            tokens.append(('FUNC', _validate_func(text)))
        elif kind == 'OP':
            tokens.append(('OP', text))
        elif kind == 'LP':
            tokens.append(('LP', text))
        elif kind == 'RP':
            tokens.append(('RP', text))
        elif kind == 'COMMA':
            tokens.append(('COMMA', text))
    return tokens
```

```python
# ---- part 4: Parser
# AST node helpers (module-level functions/classes used by Evaluator).
# Nodes are represented as tuples:
#   ('num', value)
#   ('ref', ref)
#   ('range', start_ref, end_ref)
#   ('func', name, [args])   each arg is either a node tuple ('ref','range','num')
#   ('binop', op, left, right)
#   ('unop', op, operand)

def _is_number_token(t):
    return t[0] == 'NUM'

def _is_ref_token(t):
    return t[0] == 'REF'

def _is_op_token(t, *ops):
    return t[0] == 'OP' and t[1] in ops

def _is_func_token(t):
    return t[0] == 'FUNC'


class Parser:
    """Recursive-descent parser building an AST from a token list.

    Grammar (informal):
      expr    -> term (('+' | '-') term)*
      term    -> unary (('*' | '/') unary)*
      unary   -> ('-' unary) | atom
      atom    -> NUM | REF | FUNC '(' args ')' | '(' expr ')'
      args    -> arg (',' arg)*
      arg     -> range | expr
      range   -> REF ':' REF
    """

    def __init__(self, tokens):
        self._tokens = tokens
        self._pos = 0

    def _peek(self):
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _advance(self):
        tok = self._peek()
        if tok is not None:
            self._pos += 1
        return tok

    def _expect(self, kind, value=None):
        tok = self._peek()
        if tok is None:
            raise FormulaError("unexpected end of formula")
        if tok[0] != kind:
            raise FormulaError(f"expected {kind}, got {tok[0]}")
        if value is not None and tok[1] != value:
            raise FormulaError(f"expected {value}, got {tok[1]}")
        return self._advance()

    def parse(self):
        node = self._parse_expr()
        if self._pos != len(self._tokens):
            raise FormulaError(f"trailing tokens in formula: {self._peek()[1]}")
        return node

    def _parse_expr(self):
        left = self._parse_term()
        while True:
            tok = self._peek()
            if tok is not None and _is_op_token(tok, '+', '-'):
                op = self._advance()[1]
                right = self._parse_term()
                left = ('binop', op, left, right)
            else:
                break
        return left

    def _parse_term(self):
        left = self._parse_unary()
        while True:
            tok = self._peek()
            if tok is not None and _is_op_token(tok, '*', '/'):
                op = self._advance()[1]
                right = self._parse_unary()
                left = ('binop', op, left, right)
            else:
                break
        return left

    def _parse_unary(self):
        tok = self._peek()
        if tok is not None and _is_op_token(tok, '-'):
            self._advance()
            operand = self._parse_unary()
            return ('unop', '-', operand)
        return self._parse_atom()

    def _parse_atom(self):
        tok = self._peek()
        if tok is None:
            raise FormulaError("unexpected end of formula in atom")
        kind = tok[0]
        if kind == 'NUM':
            self._advance()
            return ('num', tok[1])
        if kind == 'REF':
            self._advance()
            # Check for range: REF ':' REF
            nxt = self._peek()
            if nxt is not None and nxt[0] == 'OP' and nxt[1] == ':':
                self._advance()  # consume ':'
                end_tok = self._peek()
                if end_tok is None or end_tok[0] != 'REF':
                    raise FormulaError("range end must be a cell reference")
                self._advance()
                return ('range', tok[1], end_tok[1])
            return ('ref', tok[1])
        if kind == 'FUNC':
            self._advance()
            name = tok[1]
            self._expect('LP', '(')
            args = []
            if not (self._peek() is not None and self._peek()[0] == 'RP'):
                args.append(self._parse_arg())
                while True:
                    tok2 = self._peek()
                    if tok2 is not None and tok2[0] == 'COMMA':
                        self._advance()
                        args.append(self._parse_arg())
                    else:
                        break
            self._expect('RP', ')')
            return ('func', name, args)
        if kind == 'LP':
            self._advance()
            node = self._parse_expr()
            self._expect('RP', ')')
            return node
        raise FormulaError(f"unexpected token in atom: {tok}")

    def _parse_arg(self):
        # An argument can be a range (REF : REF) or a general expression.
        tok = self._peek()
        if tok is not None and tok[0] == 'REF':
            nxt = self._peek_at_offset(1)
            if nxt is not None and nxt[0] == 'OP' and nxt[1] == ':':
                self._advance()  # consume start ref
                start = tok[1]
                self._advance()  # consume ':'
                end_tok = self._peek()
                if end_tok is None or end_tok[0] != 'REF':
                    raise FormulaError("range end must be a cell reference")
                self._advance()
                return ('range', start, end_tok[1])
        # Otherwise, parse as an expression (which may include a single REF).
        return self._parse_expr()

    def _peek_at_offset(self, offset):
        idx = self._pos + offset
        if idx < len(self._tokens):
            return self._tokens[idx]
        return None


def parse_formula(formula):
    """Tokenize and parse a formula string into an AST node tuple."""
    tokens = tokenize(formula)
    return Parser(tokens).parse()
```

```python
# ---- part 5: Dependency Graph
#
# A reference counter used for DFS cycle detection.


class _CycleRef:
    __slots__ = ("ref",)

    def __init__(self, ref):
        self.ref = ref


class DependencyGraph:
    def __init__(self):
        self._edges = {}
        self._dependents = {}

    def add_edge(self, from_ref, to_ref):
        if from_ref not in self._edges:
            self._edges[from_ref] = set()
        if from_ref not in self._dependents:
            self._dependents[from_ref] = set()
        if to_ref not in self._dependents:
            self._dependents[to_ref] = set()
        self._edges[from_ref].add(to_ref)
        self._dependents[to_ref].add(from_ref)

    def remove_edge(self, from_ref, to_ref):
        if from_ref in self._edges and to_ref in self._edges[from_ref]:
            self._edges[from_ref].remove(to_ref)
        if to_ref in self._dependents and from_ref in self._dependents[to_ref]:
            self._dependents[to_ref].remove(from_ref)

    def get_dependencies(self, ref):
        return set(self._edges.get(ref, set()))

    def get_dependents(self, ref):
        return set(self._dependents.get(ref, set()))

    def detect_cycle(self, ref):
        # Iterative DFS with three-color marking.
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {ref: WHITE}

        def mark(start):
            color[start] = GRAY

        def unmark(start):
            color[start] = BLACK

        stack = [(ref, False)]
        while stack:
            node, expanded = stack[-1]
            if not expanded:
                stack[-1] = (node, True)
                color[node] = GRAY
                for dep in self.get_dependencies(node):
                    state = color.get(dep, WHITE)
                    if state == GRAY:
                        # Found a back edge: build a cycle path for the error.
                        path = [node]
                        idx = len(stack) - 2
                        while idx >= 0 and stack[idx][0] != dep:
                            path.append(stack[idx][0])
                            idx -= 1
                        path.reverse()
                        path.append(dep)
                        raise CycleError("Circular reference detected: " + " -> ".join(path))
                    elif state == WHITE:
                        color[dep] = WHITE
                        stack.append((dep, False))
            else:
                color[node] = BLACK
                stack.pop()
        return False
```

```python
# ---- part 6: Evaluator
import math
from typing import Any, List

def _expand_range(sheet, ref_a: str, ref_b: str) -> List[float]:
    """Expand a rectangular range into a flat list of evaluated floats."""
    # Extract column letters and row numbers
    col_a, row_a = _split_ref(ref_a)
    col_b, row_b = _split_ref(ref_b)
    
    # Validate that start <= end
    if col_a > col_b:
        col_a, col_b = col_b, col_a
    if row_a > row_b:
        row_a, row_b = row_b, row_a

    values = []
    # Iterate through rows
    r = row_a
    while r <= row_b:
        c = col_a
        while c <= col_b:
            cell_ref = c + str(r)
            # Get the value; if it's a formula or number, evaluate it.
            # Use _get_raw or similar to avoid recursion issues if possible,
            # but generally calling sheet.get is the standard way.
            # However, to handle cycles correctly in the context of range expansion,
            # we rely on the sheet's get which handles cycle detection.
            val = sheet.get(cell_ref)
            if isinstance(val, str):
                # If it returns a string, it might be an error or text.
                # In our spec, empty cells are 0.0. Text cells in formulas?
                # The spec says: "Empty cells count as 0."
                # It does not explicitly say what happens if a text cell is referenced
                # in a math function. Usually this is an error or 0.
                # Let's assume text cells referenced in arithmetic are errors or 0.
                # Spec says: "get(ref) returns ... the string for text".
                # But SUM etc. expect numbers.
                # Let's treat non-float results from get as errors for math ops,
                # OR assume they are 0.
                # "Empty cells count as 0."
                # If a cell has text "Hello" and is in a SUM range, what happens?
                # Standard spreadsheet behavior: usually 0 or error.
                # Given "FormulaError for ... syntax error or division by zero",
                # and RefError for malformed ref.
                # Let's assume if a cell contains text, it is treated as 0 in arithmetic contexts
                # if it's not an explicit error case, OR it raises FormulaError.
                # Let's look at "Empty cells count as 0". This implies non-empty might not.
                # However, to keep it simple and consistent with "float for numbers and formulas",
                # if a text cell is used in a formula, it's ambiguous.
                # Let's assume that if a cell is text, and it's part of a range or ref,
                # it is treated as 0.0 if it's "empty" (which get returns as 0.0),
                # but if it has actual text, it might be an error.
                # Let's stick to: if get returns a string, it's text.
                # Text in a math context is likely a FormulaError or treated as 0.
                # Let's raise FormulaError for text in a math context to be safe,
                # OR just convert to 0 if we assume only numbers and formulas are in math contexts.
                # Actually, if I put "Hello" in A1 and do =SUM(A1), it should probably be 0 or error.
                # Let's treat any string returned by get as 0.0 in arithmetic, unless it's specifically an error?
                # No, get returns strings for text.
                # Let's assume text cells are effectively 0 in arithmetic operations if they are not empty,
                # or that the user shouldn't mix them.
                # To be robust: if val is a string, raise FormulaError? 
                # Or just 0.0?
                # "Empty cells count as 0." -> This suggests non-empty text might not be 0.
                # Let's raise FormulaError if a text cell is encountered in a numeric context.
                raise FormulaError(f"Text cell {cell_ref} used in numeric context")
            values.append(float(val))
            c = _next_col(c)
        r += 1
        
    return values

def _split_ref(ref: str) -> tuple:
    """Split a reference like 'AB12' into ('AB', 12)."""
    i = 0
    while i < len(ref) and ref[i].isalpha():
        i += 1
    col = ref[:i]
    row_str = ref[i:]
    if not col or not row_str:
        raise RefError(f"Invalid reference format: {ref}")
    row = int(row_str)
    return col, row

def _next_col(col: str) -> str:
    """Get the next column letter."""
    if col == 'Z':
        return 'AA' # Simplified for 26 columns? 
    # Wait, the spec says A-Z. Max col is Z. 
    # But ranges can be A1:B3. 
    # Does it support AA? "Cells are named by a column letter A-Z". 
    # This implies only single letters A-Z. 
    # If so, col_a and col_b are single chars.
    # Let's assume only A-Z.
    if len(col) != 1:
        # If multi-letter refs are allowed in the future, handle here.
        # For now, A-Z.
        pass
    
    # Handle Z -> AA? Spec says "column letter A-Z". 
    # Usually this means 1-26 columns.
    # Let's implement a general incrementer just in case, but limit inputs.
    col_val = 0
    for c in col:
        col_val = col_val * 26 + (ord(c) - ord('A') + 1)
    col_val += 1
    
    new_col = ""
    while col_val > 0:
        col_val, rem = divmod(col_val - 1, 26)
        new_col = chr(ord('A') + rem) + new_col
        
    return new_col

def _compare_cols(c1: str, c2: str) -> int:
    """Compare two column strings for ordering."""
    v1 = 0
    for c in c1:
        v1 = v1 * 26 + (ord(c) - ord('A') + 1)
    v2 = 0
    for c in c2:
        v2 = v2 * 26 + (ord(c) - ord('A') + 1)
    if v1 < v2: return -1
    if v1 > v2: return 1
    return 0

def _col_less_or_equal(c1: str, c2: str) -> bool:
    return _compare_cols(c1, c2) <= 0

class Evaluator:
    """
    Evaluates an AST node produced by the Parser.
    """

    def __init__(self, sheet, ref_stack: List[str] = None):
        self.sheet = sheet
        self.ref_stack = ref_stack if ref_stack is not None else []

    def evaluate(self, node, ref_stack: List[str] = None) -> float:
        if ref_stack is None:
            ref_stack = self.ref_stack
            
        if isinstance(node, dict):
            node_type = node.get('type')
            
            if node_type == 'Number':
                return float(node['value'])
                
            elif node_type == 'Ref':
                ref = node['ref']
                # Check for cycle
                if ref in ref_stack:
                    raise CycleError(f"Circular reference detected involving {ref}")
                
                # Get the raw value from the sheet
                # We need access to the sheet's internal storage or a special get method
                # that doesn't recursively evaluate if we are already evaluating that ref?
                # The DependencyGraph handles the "changes" part. 
                # For evaluation, if a formula depends on a formula, we evaluate the dependency.
                # We use the sheet's get, but we must pass the ref_stack to prevent infinite recursion
                # if the sheet's get doesn't track it. 
                # However, the sheet's get might not accept a stack.
                # Better approach: The Sheet's get method should be the single entry point.
                # But to detect cycles, we need to know the chain.
                # If Sheet.get is called, it evaluates. If that eval calls Sheet.get for a dep, 
                # and that dep calls back, we have a cycle.
                # Python's recursion limit will eventually stop it, but we want a specific error.
                
                # Strategy: 
                # 1. Check if ref is in ref_stack. If yes, CycleError.
                # 2. Add ref to ref_stack.
                # 3. Get the raw value from sheet.
                #    - If it's a number, return it.
                #    - If it's text, return 0.0? Or error? Let's return 0.0 for empty, error for text?
                #      Spec: "get(ref) returns ... the string for text". 
                #      If we are evaluating a formula, and it references a text cell, 
                #      we should probably raise FormulaError or treat as 0.
                #      Let's treat text as 0.0 for now in numeric contexts, or raise.
                #      Let's raise FormulaError for text in numeric context.
                #    - If it's a formula, parse and evaluate it.
                # 4. Remove ref from ref_stack.

                # To avoid re-parsing the formula every time, the Sheet should cache parsed ASTs.
                # Let's assume the Sheet has a way to get the parsed AST or raw value.
                # For simplicity in this module structure, we will ask the sheet for the raw value.
                # But we need to evaluate the dependency if it's a formula.
                
                raw_val = self.sheet._get_raw(ref) # Need a method on Sheet to get raw value without evaluation
                # If raw_val is a formula string:
                if isinstance(raw_val, str) and raw_val.startswith('='):
                    # Parse and evaluate the formula
                    tokens = tokenize(raw_val[1:])
                    ast = parse(tokens)
                    new_stack = ref_stack + [ref]
                    return self.evaluate(ast, new_stack)
                elif isinstance(raw_val, str):
                    # Text cell
                    if raw_val == "": # Empty
                        return 0.0
                    else:
                        # Text in a math context
                        raise FormulaError(f"Cannot use text cell {ref} in formula")
                else:
                    # Number
                    return float(raw_val)
                    
            elif node_type == 'BinaryOp':
                op = node['op']
                left = self.evaluate(node['left'], ref_stack)
                right = self.evaluate(node['right'], ref_stack)
                
                if op == '+':
                    return left + right
                elif op == '-':
                    return left - right
                elif op == '*':
                    return left * right
                elif op == '/':
                    if right == 0:
                        raise FormulaError("Division by zero")
                    return left / right
                else:
                    raise FormulaError(f"Unknown operator: {op}")
                    
            elif node_type == 'UnaryOp':
```

```python
# ---- part 7: Sheet Class Core
# ---------------------------------------------------------------------------
# The main Sheet class: cell storage, dependency tracking, and evaluation
# ---------------------------------------------------------------------------

class Sheet:
    """A small spreadsheet engine with formulas, cycles, and CSV I/O.

    Cells are named by a column letter A-Z and a row number 1-999
    (A1, B12, Z999).  Values may be numbers, text, or formulas (strings
    beginning with ``=``).  ``get`` returns the evaluated value.
    """

    # Allowed reference pattern used for validation.
    _REF_RE = re.compile(r'^[A-Z][0-9]{1,3}$')

    def __init__(self):
        # Map ref -> raw stored value (int, float, or str).
        self._cells = {}
        # Tracks which formulas depend on which other cells.
        self._graph = DependencyGraph()
        # Memoised evaluated values; ref -> float.  Cleared on set().
        self._cache = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @classmethod
    def _validate_ref(cls, ref):
        """Return *ref* upper-cased if it is a valid cell name, else raise
        RefError."""
        if not isinstance(ref, str):
            raise RefError("cell reference must be a string")
        ref = ref.upper()
        if not cls._REF_RE.match(ref):
            raise RefError(f"malformed cell reference: {ref!r}")
        # Row is 1-999.
        row = int(ref[1:])
        if row < 1 or row > 999:
            raise RefError(f"row out of range in reference: {ref!r}")
        return ref

    def _is_formula(self, value):
        return isinstance(value, str) and value.startswith('=')

    def _collect_refs(self, formula):
        """Extract every cell reference (including both ends of ranges)
        mentioned in *formula* (a string starting with '='), validated.
        Returns a set of ref strings."""
        body = formula[1:]
        tokens = tokenize(body)
        refs = set()
        for kind, value in tokens:
            if kind == 'REF':
                refs.add(value)
            elif kind == 'RANGE':
                lo, hi = value
                refs.add(lo)
                refs.add(hi)
        return refs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set(self, ref, value):
        """Store *value* in *ref*.  *value* is an int/float, a plain string
        (text), or a string starting with '=' (a formula)."""
        ref = self._validate_ref(ref)

        if isinstance(value, (int, float)):
            value = float(value)
        elif not isinstance(value, str):
            raise FormulaError(f"unsupported cell value type: {type(value).__name__}")
        elif value.startswith('='):
            # Validate the formula up-front (raises RefError/FormulaError).
            self._collect_refs(value)

        # Remove this cell's old dependencies from the graph.
        if ref in self._cells and self._is_formula(self._cells.get(ref)):
            old = self._cells[ref]
            for other in self._collect_refs(old):
                self._graph.remove_edge(ref, other)
        self._cache.clear()

        # Record the new dependencies.
        if self._is_formula(value):
            for other in self._collect_refs(value):
                if other != ref:
                    self._graph.add_edge(ref, other)

        self._cells[ref] = value

    def get(self, ref):
        """Return the evaluated value of *ref*: a float for numbers and
        formulas, the string for text, or 0.0 for an empty cell."""
        ref = self._validate_ref(ref)

        value = self._cells.get(ref)
        if value is None:
            return 0.0
        if not self._is_formula(value):
            return value  # number (float) or text (str)

        # Formula: check the cache first.
        if ref in self._cache:
            return self._cache[ref]

        body = value[1:]
        tokens = tokenize(body)
        ast = parse(tokens)
        result = Evaluator.evaluate(ast, self, ref)
        self._cache[ref] = result
        return result

    def cells(self):
        """Return the sorted list of refs that hold a value."""
        return sorted(self._cells.keys())
```

```python
# ---- part 8: Sheet Class IO
    def to_csv(self) -> str:
        if not self._cells:
            return ""
        max_row = 0
        max_col = 0
        for ref in self._cells:
            row = int(ref[1:])
            col = self._col_index(ref[0]) + 1
            if row > max_row:
                max_row = row
            if col > max_col:
                max_col = col
        lines = []
        for r in range(1, max_row + 1):
            row_vals = []
            for c in range(1, max_col + 1):
                col_letter = self._col_letter(c - 1)
                ref = f"{col_letter}{r}"
                val = self.get(ref)
                if isinstance(val, float):
                    row_vals.append(str(val))
                else:
                    row_vals.append(val)
            lines.append(",".join(row_vals))
        return "\n".join(lines)

    @classmethod
    def from_csv(cls, text: str) -> "Sheet":
        sheet = cls()
        if not text.strip():
            return sheet
        lines = text.strip().split("\n")
        for r_idx, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            parts = line.split(",")
            for c_idx, cell_val in enumerate(parts, start=1):
                if not cell_val.strip():
                    continue
                col_letter = cls._col_letter(c_idx - 1)
                ref = f"{col_letter}{r_idx}"
                stripped = cell_val.strip()
                if stripped.startswith("="):
                    sheet.set(ref, stripped)
                else:
                    try:
                        num = float(stripped)
                        sheet.set(ref, num)
                    except ValueError:
                        sheet.set(ref, stripped)
        return sheet
```