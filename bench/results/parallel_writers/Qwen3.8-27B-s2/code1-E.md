```python
# ---- part 1: Exceptions and Constants
import re


class SheetError(Exception):
    """Base exception for all spreadsheet errors."""
    pass


class CycleError(SheetError):
    """Raised when a formula contains a circular reference."""
    pass


class RefError(SheetError):
    """Raised for malformed or out-of-range cell references."""
    pass


class FormulaError(SheetError):
    """Raised for syntax errors in formulas or division by zero."""
    pass


# Valid cell reference pattern: A-Z followed by 1-999
REF_PATTERN = re.compile(r'^([A-Z])([1-9][0-9]{0,2})$')

# Function names
FUNC_NAMES = {'SUM', 'MIN', 'MAX', 'AVG'}

# Operator set
OPERATORS = {'+', '-', '*', '/'}
```

```python
# ---- part 2: Parser and Tokenizer
import re

# Token types
TK_NUMBER = 'NUMBER'
TK_CELL = 'CELL'
TK_FUNC = 'FUNC'
TK_OP = 'OP'
TK_LPAREN = 'LPAREN'
TK_RPAREN = 'RPAREN'
TK_COMMA = 'COMMA'
TK_COLON = 'COLON'

# AST node types
NODE_NUMBER = 'NUMBER'
NODE_CELL = 'CELL'
NODE_FUNC = 'FUNC'
NODE_BINOP = 'BINOP'
NODE_UNOP = 'UNOP'


def tokenize(formula_str):
    """Tokenize a formula string into a list of (type, value) tuples."""
    tokens = []
    i = 0
    n = len(formula_str)
    
    while i < n:
        ch = formula_str[i]
        
        if ch.isspace():
            i += 1
            continue
            
        if ch == '(':
            tokens.append((TK_LPAREN, '('))
            i += 1
        elif ch == ')':
            tokens.append((TK_RPAREN, ')'))
            i += 1
        elif ch == ',':
            tokens.append((TK_COMMA, ','))
            i += 1
        elif ch == ':':
            tokens.append((TK_COLON, ':'))
            i += 1
        elif ch in '+-*/':
            tokens.append((TK_OP, ch))
            i += 1
        elif ch.isdigit() or ch == '.':
            # Parse number
            start = i
            has_dot = False
            while i < n and (formula_str[i].isdigit() or formula_str[i] == '.'):
                if formula_str[i] == '.':
                    if has_dot:
                        raise FormulaError(f"Invalid number at position {start}")
                    has_dot = True
                i += 1
            num_str = formula_str[start:i]
            try:
                num_val = float(num_str)
            except ValueError:
                raise FormulaError(f"Invalid number '{num_str}'")
            tokens.append((TK_NUMBER, num_val))
        elif ch.isalpha():
            # Parse identifier: could be cell ref or function name
            start = i
            while i < n and (formula_str[i].isalpha() or formula_str[i].isdigit()):
                i += 1
            ident = formula_str[start:i]
            
            # Check if it's a function name
            if ident.upper() in FUNC_NAMES:
                tokens.append((TK_FUNC, ident.upper()))
            else:
                # Check if it's a cell reference
                # Must be single letter followed by digits
                if len(ident) >= 2 and len(ident) <= 4 and ident[0].isalpha() and ident[1:].isdigit():
                    # Validate the reference
                    ref_str = ident.upper()
                    if REF_PATTERN.match(ref_str):
                        col = ref_str[0]
                        row = int(ref_str[1:])
                        if 1 <= row <= 999:
                            tokens.append((TK_CELL, ref_str))
                        else:
                            raise RefError(f"Row out of range: {ref_str}")
                    else:
                        raise RefError(f"Invalid cell reference: {ref_str}")
                else:
                    raise RefError(f"Invalid identifier: {ident}")
        else:
            raise FormulaError(f"Unexpected character '{ch}' at position {i}")
            
    return tokens


def parse_formula(formula_str):
    """Parse a formula string into an AST. Returns a tuple (node_type, data)."""
    tokens = tokenize(formula_str)
    if not tokens:
        raise FormulaError("Empty formula")
    
    pos = 0
    
    def peek():
        if pos < len(tokens):
            return tokens[pos]
        return None
    
    def advance():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        return tok
    
    def expect(token_type, value=None):
        nonlocal pos
        if pos >= len(tokens):
            raise FormulaError(f"Unexpected end of formula, expected {token_type}")
        tok = tokens[pos]
        if tok[0] != token_type:
            raise FormulaError(f"Expected {token_type}, got {tok[0]}")
        if value is not None and tok[1] != value:
            raise FormulaError(f"Expected '{value}', got '{tok[1]}'")
        pos += 1
        return tok
    
    def parse_expr():
        """Parse additive expression: term ((+|-) term)*"""
        left = parse_term()
        while pos < len(tokens) and tokens[pos][0] == TK_OP and tokens[pos][1] in ('+', '-'):
            op = advance()[1]
            right = parse_term()
            left = (NODE_BINOP, (op, left, right))
        return left
    
    def parse_term():
        """Parse multiplicative expression: factor ((*|/) factor)*"""
        left = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == TK_OP and tokens[pos][1] in ('*', '/'):
            op = advance()[1]
            right = parse_factor()
            left = (NODE_BINOP, (op, left, right))
        return left
    
    def parse_factor():
        """Parse factor: (+|-)* primary"""
        ops = []
        while pos < len(tokens) and tokens[pos][0] == TK_OP and tokens[pos][1] in ('+', '-'):
            op = advance()[1]
            if op == '-':
                ops.append('-')
            else:
                ops.append('+')
        
        primary = parse_primary()
        
        for op in reversed(ops):
            if op == '-':
                primary = (NODE_UNOP, primary)
            # unary plus is a no-op
    
    def parse_primary():
        """Parse primary: number | cell | func_call | (expr)"""
        if pos >= len(tokens):
            raise FormulaError("Unexpected end of formula")
        
        tok_type, tok_val = tokens[pos]
        
        if tok_type == TK_NUMBER:
            advance()
            return (NODE_NUMBER, tok_val)
        
        if tok_type == TK_CELL:
            advance()
            return (NODE_CELL, tok_val)
        
        if tok_type == TK_FUNC:
            advance()
            # Expect opening parenthesis
            expect(TK_LPAREN, '(')
            args = []
            if peek() and peek()[0] != TK_RPAREN:
                # Parse first argument
                arg = parse_arg()
                args.append(arg)
                # Parse remaining arguments
                while pos < len(tokens) and tokens[pos][0] == TK_COMMA:
                    advance()  # consume comma
                    arg = parse_arg()
                    args.append(arg)
            expect(TK_RPAREN, ')')
            return (NODE_FUNC, (tok_val, args))
        
        if tok_type == TK_LPAREN:
            advance()  # consume '('
            expr = parse_expr()
            expect(TK_RPAREN, ')')
            return expr
        
        raise FormulaError(f"Unexpected token: {tok_type} '{tok_val}'")
    
    def parse_arg():
        """Parse a function argument: expr or range."""
        # Check if it could be a range: CELL : CELL
        if pos < len(tokens) and tokens[pos][0] == TK_CELL:
            # Look ahead to see if followed by COLON
            if pos + 1 < len(tokens) and tokens[pos+1][0] == TK_COLON:
                # It's a range
                cell1 = advance()[1]
                advance()  # consume colon
                if pos >= len(tokens) or tokens[pos][0] != TK_CELL:
                    raise FormulaError("Expected cell reference after ':'")
                cell2 = advance()[1]
                
                # Parse range into (row1, row2, col1, col2)
                col1 = cell1[0]
                row1 = int(cell1[1:])
                col2 = cell2[0]
                row2 = int(cell2[1:])
                return ("RANGE", (row1, row2, col1, col2))
        
        # Otherwise, it's an expression
        return parse_expr()
    
    result = parse_expr()
    
    if pos != len(tokens):
        raise FormulaError(f"Unexpected token at end: {tokens[pos]}")
    
    return result
```

```python
# ---- part 3: Sheet Class Core
class Sheet:
    def __init__(self):
        self._cells = {}

    def set(self, ref, value):
        ref = ref.upper()
        self._cells[ref] = value

    def _resolve_ref(self, ref, visited):
        ref = ref.upper()
        if ref in visited:
            raise CycleError(f"Circular reference involving {ref}")
        visited = visited | {ref}
        if ref not in self._cells:
            return 0.0
        value = self._cells[ref]
        if isinstance(value, str) and value.startswith('='):
            ast = parse_formula(value)
            result = self._evaluate_formula(ast, visited)
            return result
        if isinstance(value, (int, float)):
            return float(value)
        return float(value)

    def _expand_range(self, col1, row1, col2, row2):
        c1, c2 = min(col1, col2), max(col1, col2)
        r1, r2 = min(row1, row2), max(row1, row2)
        cells = []
        for col_code in range(ord(c1), ord(c2) + 1):
            col = chr(col_code)
            for row in range(r1, r2 + 1):
                cells.append(f"{col}{row}")
        return cells

    def _evaluate_formula(self, node, visited):
        node_type, node_data = node
        if node_type == NODE_NUMBER:
            return float(node_data)
        if node_type == NODE_CELL:
            return self._resolve_ref(node_data, visited)
        if node_type == NODE_UNOP:
            val = self._evaluate_formula(node_data, visited)
            return -val
        if node_type == NODE_BINOP:
            op, left_node, right_node = node_data
            left_val = self._evaluate_formula(left_node, visited)
            right_val = self._evaluate_formula(right_node, visited)
            if op == '+':
                return left_val + right_val
            elif op == '-':
                return left_val - right_val
            elif op == '*':
                return left_val * right_val
            elif op == '/':
                if right_val == 0.0:
                    raise FormulaError("Division by zero")
                return left_val / right_val
        if node_type == NODE_FUNC:
            func_name, args = node_data
            if func_name == "AVG" and not args:
                raise FormulaError("AVG requires at least one argument")
            values = []
            for arg_node in args:
                if isinstance(arg_node, tuple) and arg_node[0] == "RANGE":
                    r1, r2, c1, c2 = arg_node
                    range_cells = self._expand_range(c1, r1, c2, r2)
                    for cell_ref in range_cells:
                        val = self._resolve_ref(cell_ref, visited)
                        values.append(val)
                else:
                    val = self._evaluate_formula(arg_node, visited)
                    values.append(val)
            
            if func_name == "SUM":
                return sum(values)
            elif func_name == "MIN":
                return min(values)
            elif func_name == "MAX":
                return max(values)
            elif func_name == "AVG":
                return sum(values) / len(values)
        raise FormulaError("Unknown AST node type")

    def get(self, ref):
        ref = ref.upper()
        return self._resolve_ref(ref, set())

    def cells(self):
        return sorted(self._cells.keys())

```

```python
# ---- part 4: CSV I/O
    def to_csv(self) -> str:
        if not self._cells:
            return ""
        # Determine max row and max column letter
        max_row = 0
        max_col_letter = "A"
        for ref in self._cells:
            r = int(ref[1:])
            c = ref[0]
            if r > max_row:
                max_row = r
            if c > max_col_letter:
                max_col_letter = c

        # Build list of columns from A to max_col_letter
        columns = []
        for code in range(ord("A"), ord(max_col_letter) + 1):
            columns.append(chr(code))

        lines = []
        for row in range(1, max_row + 1):
            row_cells = []
            for col in columns:
                ref = col + str(row)
                val = self.get(ref)
                # Format: numbers with str(float), text as-is
                if isinstance(val, float):
                    row_cells.append(str(val))
                else:
                    row_cells.append(str(val))
            lines.append(",".join(row_cells))
        return "\n".join(lines)

    @classmethod
    def from_csv(cls, text: str) -> "Sheet":
        sheet = cls()
        if not text:
            return sheet

        lines = text.splitlines()
        for idx, line in enumerate(lines, start=1):
            if not line:
                continue
            parts = line.split(",")
            for col_idx, cell_value in enumerate(parts):
                if not cell_value:
                    continue
                col_letter = chr(ord("A") + col_idx)
                if col_idx > 25:
                    raise RefError(f"Column index {col_idx} exceeds A-Z range")
                ref = f"{col_letter}{idx}"

                # Determine type
                if cell_value.startswith("="):
                    # Formula
                    sheet.set(ref, cell_value)
                else:
                    # Try to parse as number
                    try:
                        num = float(cell_value)
                        sheet.set(ref, num)
                    except ValueError:
                        # Text
                        sheet.set(ref, cell_value)
        return sheet
```