```python
import re
import csv
import io

class SheetError(Exception):
    pass

class CycleError(SheetError):
    pass

class RefError(SheetError):
    pass

class FormulaError(SheetError):
    pass

REF_PATTERN = re.compile(r'^([A-Z])([0-9]{1,3})$')

def ref_to_row_col(ref: str) -> tuple:
    """Convert a cell reference string to (row, col_letter) or raise RefError."""
    if not isinstance(ref, str):
        raise RefError(f"Invalid reference type: {type(ref)}")
    ref = ref.strip()
    if not REF_PATTERN.match(ref):
        raise RefError(f"Malformed reference: {ref}")
    col_letter = ref[0]
    row_str = ref[1:]
    row = int(row_str)
    if row < 1 or row > 999:
        raise RefError(f"Row out of range in reference: {ref}")
    return row, col_letter

def ref_to_row_col_str(ref: str) -> tuple:
    """Convert a cell reference string to (row_int, col_letter_str) or raise RefError."""
    return ref_to_row_col(ref)

# Part 3: section Parser and Evaluator

TOKEN_PATTERN = re.compile(r'''
    (?P<NUMBER>\d+(?:\.\d+)?)
  | (?P<CELLREF>[A-Z][0-9]{1,3})
  | (?P<FUNCTION>[A-Z]+)
  | (?P<LPAREN>\()
  | (?P<RPAREN>\))
  | (?P<COMMA>,)
  | (?P<PLUS>\+)
  | (?P<MINUS>-)
  | (?P<STAR>\*)
  | (?P<SLASH>/)
  | (?P<COLON>:)
  | (?P<WHITESPACE>\s+)
''', re.VERBOSE)

class FormulaParser:
    def __init__(self, text: str):
        self.text = text
        self.tokens = []
        self.pos = 0
        self._tokenize()

    def _tokenize(self):
        pos = 0
        while pos < len(self.text):
            match = TOKEN_PATTERN.match(self.text, pos)
            if not match:
                raise FormulaError(f"Unexpected character at position {pos}: '{self.text[pos]}'")
            kind = match.lastgroup
            value = match.group()
            if kind == 'WHITESPACE':
                pos = match.end()
                continue
            self.tokens.append((kind, value))
            pos = match.end()
        self.tokens.append(('END', ''))

    def peek(self):
        return self.tokens[self.pos]

    def consume(self):
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self):
        ast = self.parse_expression()
        if self.peek()[0] != 'END':
            raise FormulaError(f"Unexpected token after expression: {self.peek()}")
        return ast

    def parse_expression(self):
        node = self.parse_term()
        while True:
            kind, _ = self.peek()
            if kind == 'PLUS':
                self.consume()
                right = self.parse_term()
                node = ('add', node, right)
            elif kind == 'MINUS':
                self.consume()
                right = self.parse_term()
                node = ('sub', node, right)
            else:
                break
        return node

    def parse_term(self):
        node = self.parse_unary()
        while True:
            kind, _ = self.peek()
            if kind == 'STAR':
                self.consume()
                right = self.parse_unary()
                node = ('mul', node, right)
            elif kind == 'SLASH':
                self.consume()
                right = self.parse_unary()
                node = ('div', node, right)
            else:
                break
        return node

    def parse_unary(self):
        kind, value = self.peek()
        if kind == 'MINUS':
            self.consume()
            operand = self.parse_unary()
            return ('neg', operand)
        elif kind == 'PLUS':
            self.consume()
            operand = self.parse_unary()
            return operand
        else:
            return self.parse_primary()

    def parse_primary(self):
        kind, value = self.peek()
        if kind == 'NUMBER':
            self.consume()
            return ('num', float(value))
        elif kind == 'CELLREF':
            self.consume()
            # Check if it's a range
            if self.peek()[0] == 'COLON':
                self.consume()
                k2, v2 = self.peek()
                if k2 != 'CELLREF':
                    raise FormulaError(f"Expected cell reference after ':' in range, got {k2}")
                self.consume()
                return ('range', value, v2)
            return ('ref', value)
        elif kind == 'FUNCTION':
            self.consume()
            name = value.upper()
            if name not in ('SUM', 'MIN', 'MAX', 'AVG'):
                raise FormulaError(f"Unknown function: {name}")
            if self.peek()[0] != 'LPAREN':
                raise FormulaError(f"Expected '(' after function {name}")
            self.consume()
            args = []
            if self.peek()[0] == 'RPAREN':
                self.consume()
            else:
                while True:
                    arg = self.parse_expression()
                    args.append(arg)
                    kind, _ = self.peek()
                    if kind == 'COMMA':
                        self.consume()
                    elif kind == 'RPAREN':
                        break
                    else:
                        raise FormulaError(f"Expected ',' or ')' in function arguments, got {kind}")
            self.consume()  # consume RPAREN
            return ('func', name, args)
        elif kind == 'LPAREN':
            self.consume()
            node = self.parse_expression()
            if self.peek()[0] != 'RPAREN':
                raise FormulaError("Missing closing parenthesis")
            self.consume()
            return node
        else:
            raise FormulaError(f"Unexpected token in expression: {kind} ({value})")

def parse_formula(text: str):
    if not text.startswith('='):
        raise FormulaError(f"Formula must start with '=', got: {text}")
    expr_text = text[1:].strip()
    if not expr_text:
        raise FormulaError("Empty formula")
    parser = FormulaParser(expr_text)
    return parser.parse()

def expand_range(start_ref: str, end_ref: str) -> list:
    """Expand a range into a list of cell references."""
    row1, col1 = ref_to_row_col(start_ref)
    row2, col2 = ref_to_row_col(end_ref)
    
    # Convert col letters to indices
    col1_idx = ord(col1) - ord('A')
    col2_idx = ord(col2) - ord('A')
    
    if col1_idx > col2_idx:
        col1_idx, col2_idx = col2_idx, col1_idx
    if row1 > row2:
        row1, row2 = row2, row1
    
    refs = []
    for col_idx in range(col1_idx, col2_idx + 1):
        col_letter = chr(ord('A') + col_idx)
        for row in range(row1, row2 + 1):
            refs.append(f"{col_letter}{row}")
    return refs

def evaluate_ast(ast, sheet, visiting=None):
    """Evaluate an AST node in the context of a Sheet."""
    if visiting is None:
        visiting = set()
    
    node_type = ast[0]
    
    if node_type == 'num':
        return ast[1]
    
    elif node_type == 'ref':
        ref = ast[1]
        return sheet._eval_ref(ref, visiting)
    
    elif node_type == 'range':
        start_ref, end_ref = ast[1], ast[2]
        refs = expand_range(start_ref, end_ref)
        values = []
        for ref in refs:
            values.append(sheet._eval_ref(ref, visiting))
        return values
    
    elif node_type == 'func':
        name, args = ast[1], ast[2]
        flat_values = []
        for arg in args:
            result = evaluate_ast(arg, sheet, visiting)
            if isinstance(result, list):
                flat_values.extend(result)
            else:
                flat_values.append(result)
        
        if not flat_values:
            if name == 'AVG':
                raise FormulaError("AVG of empty range")
            if name == 'SUM':
                return 0.0
            if name == 'MIN' or name == 'MAX':
                raise FormulaError(f"{name} of empty range")
        
        if name == 'SUM':
            return sum(flat_values)
        elif name == 'MIN':
            return min(flat_values)
        elif name == 'MAX':
            return max(flat_values)
        elif name == 'AVG':
            return sum(flat_values) / len(flat_values)
        else:
            raise FormulaError(f"Unknown function: {name}")
    
    elif node_type == 'neg':
        operand = ast[1]
        return -evaluate_ast(operand, sheet, visiting)
    
    elif node_type == 'add':
        left = evaluate_ast(ast[1], sheet, visiting)
        right = evaluate_ast(ast[2], sheet, visiting)
        return left + right
    
    elif node_type == 'sub':
        left = evaluate_ast(ast[1], sheet, visiting)
        right = evaluate_ast(ast[2], sheet, visiting)
        return left - right
    
    elif node_type == 'mul':
        left = evaluate_ast(ast[1], sheet, visiting)
        right = evaluate_ast(ast[2], sheet, visiting)
        return left * right
    
    elif node_type == 'div':
        left = evaluate_ast(ast[1], sheet, visiting)
        right = evaluate_ast(ast[2], sheet, visiting)
        if right == 0:
            raise FormulaError("Division by zero")
        return left / right
    
    else:
        raise FormulaError(f"Unknown AST node type: {node_type}")

# Part 4: section Sheet Class

class Sheet:
    def __init__(self):
        self._cells = {}  # ref -> value (int, float, str)
        self._formulas = {}  # ref -> formula string (for refs that have formulas)
        self._cache = {}  # ref -> evaluated value (cache)
        self._dirty = set()  # refs that need re-evaluation

    def set(self, ref: str, value) -> None:
        """Set a cell's value. Can be int, float, str (text or formula)."""
        row, col = ref_to_row_col(ref)
        ref = f"{col}{row}"
        
        if isinstance(value, str) and value.startswith('='):
            # It's a formula
            # Invalidate cache for this cell
            if ref in self._cache:
                del self._cache[ref]
            self._cells[ref] = value
            self._formulas[ref] = value
            self._dirty.add(ref)
        elif isinstance(value, (int, float)):
            if ref in self._cache:
                del self._cache[ref]
            self._cells[ref] = float(value)
            if ref in self._formulas:
                del self._formulas[ref]
            self._dirty.add(ref)
        elif isinstance(value, str):
            if ref in self._cache:
                del self._cache[ref]
            self._cells[ref] = value
            if ref in self._formulas:
                del self._formulas[ref]
            self._dirty.add(ref)
        else:
            raise RefError(f"Unsupported value type: {type(value)}")

    def get(self, ref: str):
        """Get the evaluated value of a cell."""
        row, col = ref_to_row_col(ref)
        ref = f"{col}{row}"
        return self._eval_ref(ref, set())

    def _eval_ref(self, ref: str, visiting: set):
        """Evaluate a reference, with cycle detection."""
        if ref in visiting:
            raise CycleError(f"Circular reference detected involving {ref}")
        
        # Check if we have a cached value and it's not dirty
        if ref in self._cache and ref not in self._dirty:
            return self._cache[ref]
        
        if ref not in self._cells:
            # Empty cell
            return 0.0
        
        value = self._cells[ref]
        
        if isinstance(value, str) and value.startswith('='):
            # It's a formula, evaluate it
            visiting.add(ref)
            try:
                ast = parse_formula(value)
                result = evaluate_ast(ast, self, visiting)
            finally:
                visiting.discard(ref)
            
            if not isinstance(result, (int, float)):
                raise FormulaError(f"Formula in {ref} did not evaluate to a number: {result}")
            
            self._cache[ref] = float(result)
            self._dirty.discard(ref)
            return float(result)
        elif isinstance(value, str):
            # Text
            if ref in self._cache:
                del self._cache[ref]
            return value
        else:
            # Number
            if ref in self._cache:
                del self._cache[ref]
            result = float(value)
            self._cache[ref] = result
            self._dirty.discard(ref)
            return result

    def cells(self) -> list:
        """Return sorted list of refs that hold a value."""
        return sorted(self._cells.keys())

    def to_csv(self) -> str:
        """Return the evaluated sheet as CSV text."""
        if not self._cells:
            return ""
        
        # Find max row and max column
        max_row = 0
        max_col = 0
        for ref in self._cells:
            row, col = ref_to_row_col(ref)
            if row > max_row:
                max_row = row
            if ord(col) > max_col:
                max_col = ord(col)
        
        # Build CSV
        output = []
        for row in range(1, max_row + 1):
            row_values = []
            for col_idx in range(0, max_col - ord('A') + 1):
                col_letter = chr(ord('A') + col_idx)
                ref = f"{col_letter}{row}"
                value = self.get(ref)
                if isinstance(value, str):
                    # Check if it needs quoting
                    if ',' in value or '"' in value or '\n' in value:
                        row_values.append(f'"{value.replace("\"", "\"\"")}"')
                    else:
                        row_values.append(value)
                else:
                    row_values.append(str(value))
            output.append(",".join(row_values))
        
        return "\n".join(output)

    @classmethod
    def from_csv(cls, text: str) -> 'Sheet':
        """Load a Sheet from CSV text."""
        sheet = cls()
        
        if not text or not text.strip():
            return sheet
        
        # Parse CSV
        reader = csv.reader(io.StringIO(text))
        row_num = 0
        for row in reader:
            row_num += 1
            if row_num > 999:
                raise RefError(f"Row {row_num} exceeds maximum row 999")
            for col_idx, cell_value in enumerate(row):
                if col_idx >= 26:
                    raise RefError(f"Column index {col_idx} exceeds 26 columns (A-Z)")
                col_letter = chr(ord('A') + col_idx)
                ref = f"{col_letter}{row_num}"
                
                if cell_value == "":
                    continue
                elif cell_value.startswith('='):
                    sheet.set(ref, cell_value)
                else:
                    # Try to parse as number
                    try:
                        num_val = float(cell_value)
                        # Check if it's actually an integer
                        if num_val == int(num_val) and '.' not in cell_value:
                            sheet.set(ref, int(cell_value))
                        else:
                            sheet.set(ref, num_val)
                    except ValueError:
                        sheet.set(ref, cell_value)
        
        return sheet