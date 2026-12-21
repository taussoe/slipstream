```python
# ---- part 1: Imports
import re
import csv
import io

```

```python
# ---- part 2: Errors and Utilities
import re


class SheetError(Exception):
    """Base exception for all mini-sheet errors."""
    pass


class CycleError(SheetError):
    """Raised when a circular reference is detected."""
    pass


class RefError(SheetError):
    """Raised for malformed or out-of-range cell references."""
    pass


class FormulaError(SheetError):
    """Raised for formula syntax errors or division by zero."""
    pass


REF_PATTERN = re.compile(r'^([A-Z])(\d{1,3})$')


def ref_to_row_col(ref):
    """
    Convert a cell reference string like 'B12' to a (row, col) tuple.
    Row is an int (1-999), col is an int representing the column index (A=1, B=2, ..., Z=26).
    Raises RefError if the reference is malformed or out of range.
    """
    if not isinstance(ref, str):
        raise RefError(f"Invalid reference: {ref!r}")
    
    match = REF_PATTERN.match(ref)
    if not match:
        raise RefError(f"Malformed reference: {ref!r}")
    
    col_letter = match.group(1)
    row_str = match.group(2)
    
    # Calculate column index (A=1, B=2, etc.)
    col = 0
    for c in col_letter:
        col = col * 26 + (ord(c) - ord('A') + 1)
    
    row = int(row_str)
    
    if row < 1 or row > 999:
        raise RefError(f"Row out of range: {row}")
    if col < 1 or col > 26:
        raise RefError(f"Column out of range: {col_letter}")
        
    return (row, col)


def row_col_to_ref(row, col):
    """
    Convert a (row, col) tuple to a reference string like 'B12'.
    Row is an int (1-999), col is an int (1=A, 2=B, ..., 26=Z).
    Raises RefError if row or col is out of range.
    """
    if not isinstance(row, int) or not isinstance(col, int):
        raise RefError(f"Invalid row/col types: {row!r}, {col!r}")
    if row < 1 or row > 999:
        raise RefError(f"Row out of range: {row}")
    if col < 1 or col > 26:
        raise RefError(f"Column out of range: {col}")
    
    col_letter = ''
    temp_col = col
    while temp_col > 0:
        temp_col, remainder = divmod(temp_col - 1, 26)
        col_letter = chr(ord('A') + remainder) + col_letter
        
    return f"{col_letter}{row}"


def validate_ref(ref):
    """
    Validate that a reference is a string and parse it to ensure it's valid.
    Raises RefError if invalid. Returns the (row, col) tuple.
    """
    return ref_to_row_col(ref)
```

```python
# ---- part 3: Parser and Evaluator
import re


class FormulaParser:
    """
    Tokenizes and parses spreadsheet formulas into an AST.
    """

    def __init__(self, formula):
        self.text = formula
        self.pos = 0
        self.tokens = []
        self.token_pos = 0
        self._tokenize()

    def _tokenize(self):
        """Convert formula text into a list of tokens."""
        token_pattern = re.compile(
            r'(?P<NUMBER>\d+\.?\d*)'
            r'|(?P<REF>[A-Z]+\d+)'
            r'|(?P<NAME>[A-Z]+)'
            r'|(?P<OP>[-+*/(),])'
            r'|(?P<WS>\s+)'
        )
        
        for match in token_pattern.finditer(self.text):
            kind = match.lastgroup
            value = match.group()
            if kind == 'WS':
                continue
            self.tokens.append((kind, value))

    def _peek(self):
        if self.token_pos < len(self.tokens):
            return self.tokens[self.token_pos]
        return None

    def _consume(self):
        token = self.tokens[self.token_pos]
        self.token_pos += 1
        return token

    def _expect(self, kind, value=None):
        token = self._peek()
        if token is None or token[0] != kind:
            raise FormulaError(f"Expected {kind} but found {token}")
        if value and token[1] != value:
            raise FormulaError(f"Expected {value} but found {token[1]}")
        return self._consume()

    def parse(self):
        """Parse the entire formula."""
        if not self.tokens:
            raise FormulaError("Empty formula")
        
        node = self._parse_expression()
        
        # Check if we consumed all tokens
        if self.token_pos < len(self.tokens):
            raise FormulaError(f"Unexpected token: {self.tokens[self.token_pos]}")
        
        return node

    def _parse_expression(self):
        """Parse addition and subtraction (lowest precedence)."""
        node = self._parse_term()
        while self._peek() and self._peek()[0] == 'OP' and self._peek()[1] in '+-':
            op = self._consume()[1]
            right = self._parse_term()
            node = ('binop', op, node, right)
        return node

    def _parse_term(self):
        """Parse multiplication and division (higher precedence)."""
        node = self._parse_unary()
        while self._peek() and self._peek()[0] == 'OP' and self._peek()[1] in '*/':
            op = self._consume()[1]
            right = self._parse_unary()
            node = ('binop', op, node, right)
        return node

    def _parse_unary(self):
        """Parse unary operators."""
        if self._peek() and self._peek()[0] == 'OP' and self._peek()[1] == '-':
            self._consume()
            operand = self._parse_unary()
            return ('unary', '-', operand)
        if self._peek() and self._peek()[0] == 'OP' and self._peek()[1] == '+':
            self._consume()
            operand = self._parse_unary()
            return ('unary', '+', operand)
        return self._parse_atom()

    def _parse_atom(self):
        """Parse atoms: numbers, references, function calls, or parenthesized expressions."""
        token = self._peek()
        if token is None:
            raise FormulaError("Unexpected end of formula")
        
        kind, value = token

        if kind == 'NUMBER':
            self._consume()
            return ('number', float(value))
        
        if kind == 'REF':
            self._consume()
            return ('ref', value)
        
        if kind == 'NAME':
            self._consume()
            # Check if it's a function call
            if self._peek() and self._peek()[0] == 'OP' and self._peek()[1] == '(':
                self._consume()  # consume '('
                args = []
                if not (self._peek() and self._peek()[0] == 'OP' and self._peek()[1] == ')'):
                    while True:
                        arg = self._parse_expression()
                        args.append(arg)
                        if self._peek() and self._peek()[0] == 'OP' and self._peek()[1] == ',':
                            self._consume()  # consume ','
                        else:
                            break
                self._expect('OP', ')')
                return ('call', value, args)
            else:
                raise FormulaError(f"Unknown name: {value}")
        
        if kind == 'OP' and value == '(':
            self._consume()
            node = self._parse_expression()
            self._expect('OP', ')')
            return node
        
        raise FormulaError(f"Unexpected token: {value}")


def parse_formula(formula):
    """Parse a formula string into an AST. Returns the AST."""
    parser = FormulaParser(formula)
    return parser.parse()


def expand_range(range_ref, sheet):
    """
    Expand a range reference like 'A1:B3' into a list of cell references.
    If range_ref is just a single ref, returns [range_ref].
    """
    if ':' not in range_ref:
        # It's a single reference or expression - validate it's a valid ref
        ref_to_row_col(range_ref)
        return [range_ref]
    
    start, end = range_ref.split(':')
    start = start.strip()
    end = end.strip()
    
    if ':' in start or ':' in end:
        raise FormulaError(f"Invalid range: {range_ref}")
    
    r1, c1 = ref_to_row_col(start)
    r2, c2 = ref_to_row_col(end)
    
    min_r, max_r = min(r1, r2), max(r1, r2)
    min_c, max_c = min(c1, c2), max(c1, c2)
    
    refs = []
    for r in range(min_r, max_r + 1):
        for c in range(min_c, max_c + 1):
            refs.append(row_col_to_ref(r, c))
    
    return refs


def evaluate_ast(ast, sheet, current_ref):
    """
    Evaluate an AST node, resolving cell references and function calls.
    Uses the sheet's _visiting set for cycle detection.
    """
    node_type = ast[0]
    
    if node_type == 'number':
        return ast[1]
    
    if node_type == 'ref':
        ref = ast[1]
        ref_to_row_col(ref)  # Validate
        if ref in sheet._visiting:
            raise CycleError(f"Circular reference detected: {ref} depends on itself via {current_ref}")
        
        val = sheet.get(ref)
        if isinstance(val, str):
            try:
                return float(val)
            except ValueError:
                raise FormulaError(f"Cannot convert text '{val}' to number")
        return float(val)
    
    if node_type == 'unary':
        op = ast[1]
        operand = evaluate_ast(ast[2], sheet, current_ref)
        if op == '-':
            return -operand
        else:
            return operand
    
    if node_type == 'binop':
        op = ast[1]
        left = evaluate_ast(ast[2], sheet, current_ref)
        right = evaluate_ast(ast[3], sheet, current_ref)
        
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
    
    if node_type == 'call':
        func_name = ast[1].upper()
        args = ast[2]
        
        if func_name in ('SUM', 'MIN', 'MAX', 'AVG'):
            # Expand arguments: each arg is either a range or an expression
            values = []
            for arg in args:
                # Check if it's a simple range or ref
                if arg[0] == 'ref':
                    ref = arg[1]
                    refs = expand_range(ref, sheet)
                    for r in refs:
                        val = sheet.get(r)
                        if isinstance(val, str):
                            try:
                                values.append(float(val))
                            except ValueError:
                                values.append(0.0)
                        else:
                            values.append(float(val))
                elif arg[0] == 'number':
                    values.append(ast[1] if False else arg[1])
                else:
                    # Evaluate the expression
                    val = evaluate_ast(arg, sheet, current_ref)
                    values.append(val)
            
            if not values:
                if func_name == 'SUM':
                    return 0.0
                elif func_name == 'AVG':
                    raise FormulaError("AVG requires at least one value")
                else:
                    raise FormulaError(f"{func_name} requires at least one value")
            
            if func_name == 'SUM':
                return sum(values)
            elif func_name == 'MIN':
                return min(values)
            elif func_name == 'MAX':
                return max(values)
            elif func_name == 'AVG':
                return sum(values) / len(values)
        else:
            raise FormulaError(f"Unknown function: {func_name}")
    
    raise FormulaError(f"Unknown AST node type: {node_type}")
```

```python
# ---- part 4: Sheet Class
class Sheet:
    def __init__(self):
        self._cells = {}
        self._visiting = set()

    def set(self, ref, value):
        row, col = ref_to_row_col(ref)
        self._cells[(row, col)] = value

    def get(self, ref):
        row, col = ref_to_row_col(ref)
        if (row, col) not in self._cells:
            return 0.0
        
        val = self._cells[(row, col)]
        
        if isinstance(val, str) and val.startswith('='):
            return self._eval_ref(ref)
        
        if isinstance(val, (int, float)):
            return float(val)
            
        return val

    def _eval_ref(self, ref):
        row, col = ref_to_row_col(ref)
        if ref in self._visiting:
            raise CycleError(f"Circular reference detected at {ref}")
        
        self._visiting.add(ref)
        try:
            val = self._cells[(row, col)]
            if isinstance(val, str) and val.startswith('='):
                formula = val[1:]
                ast = parse_formula(formula)
                result = evaluate_ast(ast, self, ref)
                return result
            else:
                return self.get(ref)
        finally:
            self._visiting.discard(ref)

    def cells(self):
        return [f"{col_letter}{row}" for (row, col) in sorted(self._cells.keys(), key=lambda x: (x[1], x[0])) for col_letter in [chr(64 + col)]]

    def to_csv(self):
        if not self._cells:
            return ""
        
        max_row = max(r for r, _ in self._cells.keys())
        max_col = max(c for _, c in self._cells.keys())
        
        buf = io.StringIO()
        writer = csv.writer(buf)
        
        for r in range(1, max_row + 1):
            row_data = []
            for c in range(1, max_col + 1):
                ref = f"{chr(64 + c)}{r}"
                val = self.get(ref)
                if isinstance(val, float):
                    row_data.append(str(val))
                else:
                    row_data.append(val)
            writer.writerow(row_data)
            
        return buf.getvalue()

    @classmethod
    def from_csv(cls, text):
        sheet = cls()
        reader = csv.reader(io.StringIO(text))
        
        row_idx = 0
        for row in reader:
            row_idx += 1
            for col_idx, val in enumerate(row):
                if not val:
                    continue
                
                ref = f"{chr(64 + col_idx + 1)}{row_idx}"
                try:
                    num = float(val)
                    sheet.set(ref, num)
                except ValueError:
                    if val.startswith('='):
                        sheet.set(ref, val)
                    else:
                        sheet.set(ref, val)
                        
        return sheet
```