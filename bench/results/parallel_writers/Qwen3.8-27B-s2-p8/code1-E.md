```python
# ---- part 1: Imports
import re
import csv
import io
```

```python
# ---- part 2: Exceptions
# ---------------------------------------------------------------------------
# Exception hierarchy for minisheet.
#
# SheetError is the base class for all errors raised by the engine.
#   CycleError  – circular reference detected during evaluation.
#   RefError    – malformed or out-of-range cell reference.
#   FormulaError– syntax error in a formula, or division by zero.
# ---------------------------------------------------------------------------

class SheetError(Exception):
    """Base class for all minisheet errors."""
    pass


class CycleError(SheetError):
    """Raised when a formula depends on itself (directly or indirectly)."""
    pass


class RefError(SheetError):
    """Raised when a cell reference is malformed or out of range."""
    pass


class FormulaError(SheetError):
    """Raised when a formula has a syntax error or causes division by zero."""
    pass
```

```python
# ---- part 3: Tokenizer
import re

_REF_RE = re.compile(r'^[A-Z][1-9][0-9]{0,2}$')
_FUNC_NAMES = frozenset({'SUM', 'MIN', 'MAX', 'AVG'})


def _is_ref(s: str) -> bool:
    return bool(_REF_RE.match(s)) and 1 <= int(s[1:]) <= 999


def _col_to_idx(col: str) -> int:
    """Convert a column letter (A-Z) to a 0-based index."""
    return ord(col) - ord('A')


def _idx_to_col(idx: int) -> str:
    """Convert a 0-based index to a column letter (A-Z)."""
    return chr(ord('A') + idx)


def _ref_col(ref: str) -> str:
    return ref[0]


def _ref_row(ref: str) -> str:
    return ref[1:]


def tokenize(formula: str) -> list:
    """
    Tokenize a formula string into a list of tokens.
    
    Token types (tuples):
      ('NUM', float)
      ('REF', str)       – single cell reference like A1, B12
      ('RANGE', str, str) – range like A1:B3
      ('FUNC', str)      – function name like SUM, MIN, etc.
      ('OP', str)        – operator: +, -, *, /
      ('LP',)            – (
      ('RP',)            – )
      ('COMMA',)         – ,
    
    Raises:
        RefError: if a reference is malformed or out of range.
        FormulaError: if the formula has unexpected characters.
    """
    formula = formula.lstrip()
    if formula.startswith('='):
        formula = formula[1:]
    
    tokens = []
    i = 0
    n = len(formula)
    
    while i < n:
        c = formula[i]
        
        # Skip whitespace
        if c.isspace():
            i += 1
            continue
        
        # Number: digits with optional decimal point
        if c.isdigit() or (c == '.' and i + 1 < n and formula[i+1].isdigit()):
            start = i
            has_dot = False
            while i < n and (formula[i].isdigit() or (formula[i] == '.' and not has_dot)):
                if formula[i] == '.':
                    has_dot = True
                i += 1
            try:
                val = float(formula[start:i])
                tokens.append(('NUM', val))
            except ValueError:
                raise FormulaError(f"Invalid number: {formula[start:i]!r}")
            continue
        
        # Identifier: letter followed by digits (REF) or letters (FUNC)
        if c.isalpha():
            start = i
            while i < n and formula[i].isalpha():
                i += 1
            word = formula[start:i]
            
            # Check if it's a cell reference: letter + digits
            if len(word) >= 2 and word[0].isalpha() and word[1:].isdigit():
                ref = word.upper()
                # Validate range
                row_num = int(ref[1:])
                col_letter = ref[0]
                if not (1 <= row_num <= 999):
                    raise RefError(f"Row out of range in reference: {ref}")
                if not ('A' <= col_letter <= 'Z'):
                    raise RefError(f"Column out of range in reference: {ref}")
                
                # Check for range: followed by ':' and another ref
                if i < n and formula[i] == ':':
                    i += 1  # skip ':'
                    # Skip whitespace
                    while i < n and formula[i].isspace():
                        i += 1
                    if i < n and formula[i].isalpha():
                        start2 = i
                        while i < n and formula[i].isalpha():
                            i += 1
                        while i < n and formula[i].isdigit():
                            i += 1
                        ref2 = formula[start2:i].upper()
                        # Validate ref2
                        if not _is_ref(ref2):
                            raise RefError(f"Invalid range end reference: {ref2}")
                        tokens.append(('RANGE', ref, ref2))
                    else:
                        raise FormulaError(f"Invalid range end after {ref}:")
                else:
                    tokens.append(('REF', ref))
            else:
                # Could be a function name
                if word.upper() in _FUNC_NAMES:
                    tokens.append(('FUNC', word.upper()))
                else:
                    raise FormulaError(f"Unknown identifier: {word}")
            continue
        
        # Operators and punctuation
        if c in '+-*/':
            tokens.append(('OP', c))
            i += 1
            continue
        
        if c == '(':
            tokens.append(('LP',))
            i += 1
            continue
        
        if c == ')':
            tokens.append(('RP',))
            i += 1
            continue
        
        if c == ',':
            tokens.append(('COMMA',))
            i += 1
            continue
        
        raise FormulaError(f"Unexpected character in formula: {c!r}")
    
    return tokens
```

```python
# ---- part 4: Parser
class _Number:
    def __init__(self, value):
        self.value = value

class _Ref:
    def __init__(self, ref):
        self.ref = ref

class _Range:
    def __init__(self, start, end):
        self.start = start
        self.end = end

class _Binary:
    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right

class _Unary:
    def __init__(self, op, operand):
        self.op = op
        self.operand = operand

class _FuncCall:
    def __init__(self, name, args):
        self.name = name
        self.args = args


def parse(tokens: list):
    """
    Parse a list of tokens into an AST using recursive descent.
    Returns the root node of the expression.
    Raises FormulaError on syntax errors.
    """
    pos = 0
    
    def peek():
        nonlocal pos
        if pos < len(tokens):
            return tokens[pos]
        return None

    def consume():
        nonlocal pos
        if pos >= len(tokens):
            raise FormulaError("Unexpected end of formula")
        tok = tokens[pos]
        pos += 1
        return tok

    def parse_expr():
        # expr -> term (('+' | '-') term)*
        node = parse_term()
        while True:
            tok = peek()
            if tok and tok[0] == 'OP' and tok[1] in ('+', '-'):
                consume()
                right = parse_term()
                node = _Binary(tok[1], node, right)
            else:
                break
        return node

    def parse_term():
        # term -> factor (('*' | '/') factor)*
        node = parse_factor()
        while True:
            tok = peek()
            if tok and tok[0] == 'OP' and tok[1] in ('*', '/'):
                consume()
                right = parse_factor()
                node = _Binary(tok[1], node, right)
            else:
                break
        return node

    def parse_factor():
        # factor -> ('+' | '-') factor | atom
        tok = peek()
        if tok and tok[0] == 'OP' and tok[1] in ('+', '-'):
            op = consume()[1]
            operand = parse_factor()
            if op == '-':
                return _Unary('-', operand)
            else:
                # Unary plus is effectively a no-op, but we can represent it or just return operand
                # For simplicity, treat '+' as identity or just return operand. 
                # Usually unary plus is just the value.
                return operand
        return parse_atom()

    def parse_atom():
        # atom -> '(' expr ')' | FUNC '(' args ')' | REF ':' REF | REF | NUM
        tok = peek()
        
        if not tok:
            raise FormulaError("Expected expression")

        if tok[0] == 'LP':
            consume() # (
            node = parse_expr()
            next_tok = peek()
            if not next_tok or next_tok[0] != 'RP':
                raise FormulaError("Expected closing parenthesis")
            consume() # )
            return node

        if tok[0] == 'FUNC':
            func_name = consume()[1]
            next_tok = peek()
            if not next_tok or next_tok[0] != 'LP':
                raise FormulaError(f"Expected '(' after function {func_name}")
            consume() # (
            
            args = []
            # Check for empty args (unlikely for these funcs but handle gracefully)
            next_tok = peek()
            if next_tok and next_tok[0] == 'RP':
                consume() # )
                if func_name.upper() in ('SUM', 'MIN', 'MAX', 'AVG'):
                     # These functions typically require arguments, but if not, it's a syntax error or empty?
                     # Spec implies args. Let's assume error if no args for these specific functions? 
                     # Or just return 0.0? Standard behavior usually errors.
                     # Let's stick to strict: if no args, it's a formula error for these.
                     raise FormulaError(f"Function {func_name} requires arguments")
            else:
                # Parse arguments
                while True:
                    arg = parse_expr()
                    args.append(arg)
                    
                    next_tok = peek()
                    if next_tok and next_tok[0] == 'COMMA':
                        consume() # ,
                        continue
                    elif next_tok and next_tok[0] == 'RP':
                        consume() # )
                        break
                    else:
                        raise FormulaError(f"Expected ',' or ')' in function arguments")
            
            return _FuncCall(func_name.upper(), args)

        if tok[0] == 'RANGE':
            start_ref = tok[1]
            end_ref = tok[2]
            consume()
            return _Range(start_ref, end_ref)
        
        if tok[0] == 'REF':
            ref = tok[1]
            consume()
            return _Ref(ref)

        if tok[0] == 'NUM':
            val = tok[1]
            consume()
            return _Number(val)

        raise FormulaError(f"Unexpected token: {tok}")

    if not tokens:
        raise FormulaError("Empty formula")
    
    root = parse_expr()
    
    # Ensure all tokens were consumed
    if pos != len(tokens):
        raise FormulaError(f"Unexpected token at end of formula: {tokens[pos]}")
        
    return root
```

```python
# ---- part 5: Dependency Graph
class DependencyGraph:
    """
    Manages the dependency relationships between spreadsheet cells.
    Each cell (ref) depends on other cells it references.
    """

    def __init__(self):
        self._edges = {}  # ref -> set of refs it depends on

    def add_edge(self, from_ref: str, to_ref: str) -> None:
        """Add a dependency: from_ref depends on to_ref."""
        self._edges.setdefault(from_ref, set()).add(to_ref)

    def remove_edge(self, from_ref: str, to_ref: str) -> None:
        """Remove a dependency: from_ref no longer depends on to_ref."""
        if from_ref in self._edges:
            self._edges[from_ref].discard(to_ref)
            if not self._edges[from_ref]:
                del self._edges[from_ref]

    def get_dependents(self, ref: str) -> set:
        """Return the set of refs that depend on the given ref."""
        dependents = set()
        for source, targets in self._edges.items():
            if ref in targets:
                dependents.add(source)
        return dependents

    def detect_cycle(self, ref: str, visited: set = None, path: list = None) -> list:
        """
        Detect if starting from 'ref' leads to a circular dependency.
        Returns the list of refs in the cycle if found, otherwise an empty list.
        """
        if visited is None:
            visited = set()
        if path is None:
            path = []

        if ref in path:
            # Found a cycle
            cycle_start = path.index(ref)
            return path[cycle_start:]

        if ref in visited:
            return []

        visited.add(ref)
        path.append(ref)

        dependents = self._edges.get(ref, set())
        for dep in dependents:
            cycle = self.detect_cycle(dep, visited, path)
            if cycle:
                return cycle

        path.pop()
        return []

    def clear(self, ref: str) -> None:
        """Remove all dependencies for a specific ref."""
        if ref in self._edges:
            del self._edges[ref]
```

```python
# ---- part 6: Evaluator
def _resolve_range(start_ref, end_ref):
    """Resolve a cell range (rect) into a list of cell references."""
    start_col = _col_to_idx(_ref_col(start_ref))
    start_row = int(_ref_row(start_ref))
    end_col = _col_to_idx(_ref_col(end_ref))
    end_row = int(_ref_row(end_ref))
    
    # Ensure start <= end
    if start_col > end_col:
        start_col, end_col = end_col, start_col
    if start_row > end_row:
        start_row, end_row = end_row, start_row
        
    # Validate bounds (1-26 cols, 1-999 rows)
    if start_col < 0 or end_col > 25:
        raise RefError(f"Column out of range in {_ref_col(start_ref)}:{_ref_col(end_ref)}")
    if start_row < 1 or end_row > 999:
        raise RefError(f"Row out of range in {start_ref}:{end_ref}")

    refs = []
    for c in range(start_col, end_col + 1):
        col_letter = _idx_to_col(c)
        for r in range(start_row, end_row + 1):
            refs.append(f"{col_letter}{r}")
    return refs


class Evaluator:
    """Evaluates an AST against a Sheet instance."""

    @staticmethod
    def evaluate(node, sheet, visiting=None):
        """
        Recursively evaluate an AST node.
        
        node: The root of the AST.
        sheet: The Sheet instance to query.
        visiting: Set of refs currently being evaluated (for cycle detection).
        
        Returns: A float value.
        """
        if visiting is None:
            visiting = set()
            
        if isinstance(node, _Number):
            return float(node.value)
            
        elif isinstance(node, _Ref):
            ref = node.ref
            if ref in visiting:
                raise CycleError(f"Circular reference involving {ref}")
            
            # Check if the cell has a formula that depends on something
            val = sheet._cells.get(ref, None)
            if val is None:
                return 0.0
                
            if isinstance(val, str) and val.startswith('='):
                visiting.add(ref)
                try:
                    tokens = tokenize(val)
                    ast = parse(tokens)
                    result = Evaluator.evaluate(ast, sheet, visiting)
                finally:
                    visiting.discard(ref)
                return result
            else:
                # Numeric or text (text treated as 0? Spec says "Empty cells count as 0".
                # "numbers, cell references...". 
                # Usually text in a math expression is an error or 0.
                # Spec says "get(ref) returns ... float for numbers and formulas, string for text".
                # But inside a formula like "A1 + 1", if A1 is text, what happens?
                # "Empty cells count as 0". It doesn't explicitly say text counts as 0.
                # However, RefError is for malformed ref. FormulaError for syntax.
                # Usually spreadsheets throw an error for text in math.
                # But the spec says "get(ref) returns ... string for text".
                # Let's look at "Errors (raised by get): ... FormulaError for a syntax error".
                # It doesn't mention TypeErrors.
                # Let's assume if it's not a number, we might treat it as 0 or raise.
                # "Empty cells count as 0".
                # If I put "text" in A1 and reference it, should it be 0?
                # Let's assume non-numeric strings in math contexts are treated as 0 to be safe 
                # unless the spec implies otherwise. 
                # Actually, if the spec says "get" returns string for text, that's for direct access.
                # For formula evaluation, if A1 is text, converting to float would fail.
                # Let's try to convert, if fail, raise FormulaError? 
                # Or treat as 0? 
                # "Empty cells count as 0". 
                # I will treat non-numeric strings as 0 in a numeric context to match "0 for empty" logic 
                # potentially extending to "non-numeric", or raise FormulaError.
                # Given "FormulaError for ... division by zero", type errors aren't listed.
                # I will try to convert, and if it fails, raise FormulaError as a safe catch-all 
                # or treat as 0. 
                # Let's look at the "Empty cells count as 0" hint. It's specific.
                # I will treat text as 0.0.
                try:
                    return float(val)
                except ValueError:
                    return 0.0

        elif isinstance(node, _Range):
            # Ranges are only valid inside functions, but if we get here, it's a syntax error in usage?
            # The parser only allows Ranges as function args.
            # If a range appears as a standalone value in the AST, it shouldn't happen if parser is correct.
            # But if it does, we can't evaluate a range as a scalar directly without context.
            # However, looking at Part 4, _Range is returned.
            # In standard Excel, you can't do A1:B3 + 1.
            # So _Range should never appear outside of _FuncCall args in a valid AST.
            # But if it does, what do we do?
            # Raise FormulaError?
            raise FormulaError("Range cannot be used as a scalar value")

        elif isinstance(node, _Binary):
            left_val = Evaluator.evaluate(node.left, sheet, visiting)
            right_val = Evaluator.evaluate(node.right, sheet, visiting)
            
            if node.op == '+':
                return left_val + right_val
            elif node.op == '-':
                return left_val - right_val
            elif node.op == '*':
                return left_val * right_val
            elif node.op == '/':
                if right_val == 0:
                    raise FormulaError("Division by zero")
                return left_val / right_val
            else:
                raise FormulaError(f"Unknown operator: {node.op}")

        elif isinstance(node, _Unary):
            if node.op == '-':
                val = Evaluator.evaluate(node.operand, sheet, visiting)
                return -val
            else:
                # Unary +
                return Evaluator.evaluate(node.operand, sheet, visiting)

        elif isinstance(node, _FuncCall):
            args_values = []
            for arg in node.args:
                if isinstance(arg, _Range):
                    # Expand range to a list of cell references and evaluate each
                    try:
                        refs = _resolve_range(arg.start, arg.end)
                    except RefError:
                        raise
                    
                    for r in refs:
                        # Evaluate each cell in the range
                        # We need to be careful with cycle detection here.
                        # If A1 depends on B1:B3, and we are evaluating A1, 
                        # and we hit B1 which depends on A1, we have a cycle.
                        # The `visiting` set handles this.
                        val = Evaluator.evaluate(_Ref(r), sheet, visiting)
                        args_values.append(val)
                else:
                    val = Evaluator.evaluate(arg, sheet, visiting)
                    args_values.append(val)
            
            if not args_values:
                raise FormulaError(f"Function {node.name} requires arguments")

            if node.name == 'SUM':
                return sum(args_values)
            elif node.name == 'MIN':
                return min(args_values)
            elif node.name == 'MAX':
                return max(args_values)
            elif node.name == 'AVG':
                if not args_values:
                    raise FormulaError("AVG requires at least one argument")
                return sum(args_values) / len(args_values)
            else:
                raise FormulaError(f"Unknown function: {node.name}")
        
        else:
            raise FormulaError(f"Unknown AST node type: {type(node).__name__}")
```

```python
# ---- part 7: Sheet Class Core
class Sheet:
    """A minimal spreadsheet engine supporting numbers, text and formulas."""

    def __init__(self):
        self._cells = {}  # ref -> raw value (int, float, or str)
        self._graph = DependencyGraph()
        self._cache = {}  # ref -> evaluated value (float or str), cleared on change

    @staticmethod
    def _validate_ref(ref: str):
        """Validate a cell reference string and return its normalized form.
        Raises RefError if invalid."""
        if not isinstance(ref, str):
            raise RefError(f"Invalid reference: {ref!r}")
        if not ref or len(ref) < 2:
            raise RefError(f"Invalid reference: {ref!r}")
        col = ref[0].upper()
        row_str = ref[1:]
        if not col.isalpha() or col < 'A' or col > 'Z':
            raise RefError(f"Invalid column in reference: {ref!r}")
        if not row_str.isdigit():
            raise RefError(f"Invalid row in reference: {ref!r}")
        row = int(row_str)
        if row < 1 or row > 999:
            raise RefError(f"Row out of range in reference: {ref!r}")
        return col + str(row)

    def _collect_refs(self, tokens):
        """Walk a token list (and ranges) to collect all cell refs."""
        refs = []
        for tok in tokens:
            if tok[0] == 'REF':
                refs.append(tok[1])
            elif tok[0] == 'RANGE':
                refs.extend(_resolve_range(tok[1], tok[2]))
        return refs

    def _extract_refs_from_ast(self, node, acc):
        """Recursively collect all cell references from an AST node."""
        if isinstance(node, _Ref):
            acc.append(node.ref)
        elif isinstance(node, _Binary):
            self._extract_refs_from_ast(node.left, acc)
            self._extract_refs_from_ast(node.right, acc)
        elif isinstance(node, _Unary):
            self._extract_refs_from_ast(node.operand, acc)
        elif isinstance(node, _FuncCall):
            for arg in node.args:
                self._extract_refs_from_ast(arg, acc)
        elif isinstance(node, _Range):
            try:
                acc.extend(_resolve_range(node.start, node.end))
            except RefError:
                pass
        # _Number contributes no refs

    def set(self, ref: str, value) -> None:
        """
        Set the value of a cell.
        
        value can be:
          - int or float: stored as a number
          - str not starting with '=': stored as text
          - str starting with '=': stored as a formula
        """
        ref = self._validate_ref(ref)
        
        # Validate and normalize value
        if isinstance(value, (int, float)):
            val = value
        elif isinstance(value, str):
            if value.startswith('='):
                # Validate formula syntax and references
                try:
                    tokens = tokenize(value)
                    ast = parse(tokens)
                except FormulaError:
                    raise
                except RefError:
                    raise
                val = value
            else:
                val = value
        else:
            raise FormulaError(f"Unsupported value type: {type(value).__name__}")
        
        # Clear old dependencies and cache entries for this ref
        old_deps = self._graph._edges.pop(ref, set())
        self._cache.pop(ref, None)
        
        # Remove this ref from other cells' dependency lists
        for other_ref in self._graph._edges:
            if ref in self._graph._edges[other_ref]:
                self._graph._edges[other_ref].discard(ref)
                if not self._graph._edges[other_ref]:
                    del self._graph._edges[other_ref]
        
        # Store the value
        self._cells[ref] = val
        
        # If it's a formula, build new dependency edges
        if isinstance(val, str) and val.startswith('='):
            try:
                tokens = tokenize(val)
                ast = parse(tokens)
                dep_refs = []
                self._extract_refs_from_ast(ast, dep_refs)
                for dep in dep_refs:
                    dep = self._validate_ref(dep)
                    self._graph.add_edge(ref, dep)
            except (FormulaError, RefError):
                # Formula will be validated again on get(), but we can't cache
                pass

    def get(self, ref: str) -> float:
        """
        Get the evaluated value of a cell.
        
        Returns:
          - float for numbers and formulas
          - str for text
          - 0.0 for an empty cell
        Raises:
          RefError if ref is invalid.
          CycleError if circular reference.
          FormulaError if syntax error or division by zero.
        """
        ref = self._validate_ref(ref)
        
        # Check cache
        if ref in self._cache:
            return self._cache[ref]
        
        val = self._cells.get(ref, None)
        
        if val is None:
            result = 0.0
            self._cache[ref] = result
            return result
        
        if isinstance(val, (int, float)):
            result = float(val)
            self._cache[ref] = result
            return result
        
        if isinstance(val, str):
            if val.startswith('='):
                # Evaluate formula
                try:
                    tokens = tokenize(val)
                    ast = parse(tokens)
                    result = Evaluator.evaluate(ast, self)
                    self._cache[ref] = result
                    return result
                except SheetError:
                    raise
                except Exception as e:
                    raise FormulaError(f"Error evaluating formula {val!r}: {e}")
            else:
                result = val
                self._cache[ref] = result
                return result
        
        # Should not reach here
        return 0.0

    def _clear_dependents_cache(self, ref: str):
        """Clear cached values for all cells that depend on ref."""
        dependents = self._graph.get_dependents(ref)
        for dep in dependents:
            self._cache.pop(dep, None)
            # Also clear transitive dependents
            self._clear_dependents_cache(dep)

    def cells(self) -> list:
        """Return a sorted list of refs that hold a value."""
        return sorted(self._cells.keys())
```

```python
# ---- part 8: Sheet Class IO
    def to_csv(self) -> str:
        """
        Return the evaluated sheet as CSV text.
        Rows 1 to the largest row used, columns A to the largest column used.
        Numbers are written with str(float).
        """
        if not self._cells:
            return ""
        
        max_row = 0
        max_col = 0
        for ref in self._cells:
            row = int(_ref_row(ref))
            col = _col_to_idx(_ref_col(ref))
            if row > max_row:
                max_row = row
            if col > max_col:
                max_col = col

        output_lines = []
        for r in range(1, max_row + 1):
            row_vals = []
            for c in range(0, max_col + 1):
                col_letter = chr(ord('A') + c)
                ref = f"{col_letter}{r}"
                val = self.get(ref)
                if isinstance(val, str):
                    row_vals.append(val)
                else:
                    row_vals.append(str(float(val)))
            output_lines.append(','.join(row_vals))
        
        return '\n'.join(output_lines)

    @classmethod
    def from_csv(cls, text: str) -> 'Sheet':
        """
        Load a spreadsheet from CSV text.
        Row 1 is row 1, column 1 is A.
        Cells that parse as numbers become numbers.
        Cells starting with '=' become formulas.
        Other non-empty cells become text.
        """
        sheet = cls()
        reader = csv.reader(io.StringIO(text))
        
        row_num = 0
        for row in reader:
            row_num += 1
            if row_num > 999:
                continue
                
            col_idx = 0
            for cell_value in row:
                col_idx += 1
                if col_idx > 26:
                    continue
                    
                if not cell_value:
                    continue
                    
                col_letter = chr(ord('A') + col_idx - 1)
                ref = f"{col_letter}{row_num}"
                
                if cell_value.startswith('='):
                    sheet.set(ref, cell_value)
                else:
                    try:
                        # Try float first, as int is a subset of float representation in this context usually, 
                        # but we should preserve int if possible or convert to float? 
                        # Spec says "cells that parse as numbers become numbers". 
                        # get() returns float for numbers. Let's try to parse as number.
                        num = float(cell_value)
                        # Check if it's an integer value to potentially store as int if desired, 
                        # but the spec implies numeric handling. Storing as float or int both work for arithmetic.
                        # If it ends with a decimal point or has scientific notation, it's a float.
                        # Simple check: if it can be parsed as int and has no '.', store as int? 
                        # Actually, the spec says "numbers written with str(float)" in to_csv, implying internal might be mixed but output is float string.
                        # Let's just store what we parse. If it looks like an int, store int, else float.
                        if '.' not in cell_value and 'e' not in cell_value.lower():
                             sheet.set(ref, int(cell_value))
                        else:
                             sheet.set(ref, num)
                    except ValueError:
                        sheet.set(ref, cell_value)
                        
        return sheet

```