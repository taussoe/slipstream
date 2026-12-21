```python
import re
import csv
import io
import math

class SheetError(Exception):
    """Base exception for sheet errors."""
    pass

class RefError(SheetError):
    """Raised for malformed or out-of-range references."""
    pass

class CycleError(SheetError):
    """Raised for circular references."""
    pass

class FormulaError(SheetError):
    """Raised for syntax errors or division by zero in formulas."""
    pass

# Token definitions
# Matches:
# 1. Cell ref: [A-Z][1-9]\d{0,2} (A1 to Z999)
# 2. Number: \d+(\.\d+)?
# 3. Identifier: [A-Za-z_][A-Za-z0-9_]* (for functions)
# 4. Operators: + - * / ( ) , :
# 5. Whitespace

TOKEN_PATTERN = re.compile(r"""
    (?P<ref>[A-Z]\d{1,3})      # Cell reference
  | (?P<num>\d+(\.\d+)?)       # Number
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)  # Identifier (function names)
  | (?P<op>[+\-*/(),:])        # Operators and punctuation
  | (?P<ws>\s+)                # Whitespace
""", re.VERBOSE)

class Sheet:
    def __init__(self):
        self._cells = {}  # ref -> value (int, float, or str)
    
    @staticmethod
    def _validate_ref(ref):
        """Validate a reference string like 'A1', 'B12', 'Z999'."""
        if not isinstance(ref, str):
            raise RefError(f"Invalid reference: {ref}")
        if not ref or len(ref) < 2:
            raise RefError(f"Invalid reference: {ref}")
        col = ref[0]
        row_str = ref[1:]
        if not col.isalpha() or not col.isupper():
            raise RefError(f"Invalid column in reference: {ref}")
        if not row_str.isdigit():
            raise RefError(f"Invalid row in reference: {ref}")
        row = int(row_str)
        if row < 1 or row > 999:
            raise RefError(f"Row out of range (1-999) in reference: {ref}")
        if col not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            raise RefError(f"Column out of range (A-Z) in reference: {ref}")
        return ref
    
    @staticmethod
    def _ref_to_col_row(ref):
        """Convert ref like 'A1' to (col_index, row) where A=0, row is int."""
        Sheet._validate_ref(ref)
        col = ref[0]
        row = int(ref[1:])
        col_idx = ord(col) - ord('A')
        return col_idx, row
    
    @staticmethod
    def _col_row_to_ref(col_idx, row):
        """Convert (col_index, row) to ref like 'A1'."""
        if col_idx < 0 or col_idx > 25:
            raise RefError(f"Column index out of range: {col_idx}")
        if row < 1 or row > 999:
            raise RefError(f"Row out of range: {row}")
        col = chr(ord('A') + col_idx)
        return f"{col}{row}"
    
    @staticmethod
    def _get_range(c1, r1, c2, r2):
        """Generate list of refs in a rectangle from (c1,r1) to (c2,r2)."""
        # Ensure c1<=c2, r1<=r2
        if c1 > c2:
            c1, c2 = c2, c1
        if r1 > r2:
            r1, r2 = r2, r1
        refs = []
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                refs.append(Sheet._col_row_to_ref(c, r))
        return refs
    
    def set(self, ref, value):
        """Set the value of a cell.
        
        Args:
            ref: Cell reference like 'A1', 'B12'.
            value: int, float, or string. Strings starting with '=' are formulas.
        
        Raises:
            RefError: If ref is invalid.
        """
        ref = self._validate_ref(ref)
        
        if isinstance(value, (int, float)):
            self._cells[ref] = float(value)
        elif isinstance(value, str):
            if value.startswith('='):
                # Store the formula without the leading '='
                self._cells[ref] = value[1:].strip()
            else:
                self._cells[ref] = value
        else:
            raise ValueError(f"Invalid value type: {type(value)}")
    
    def _get_raw(self, ref):
        """Get the raw stored value of a cell.
        
        Returns:
            float for numbers, string for text/formulas, None for empty.
        """
        return self._cells.get(ref)
    
    def get(self, ref, _visiting=None):
        """Get the evaluated value of a cell.
        
        Args:
            ref: Cell reference.
            _visiting: Internal parameter for cycle detection (set of refs currently being evaluated).
        
        Returns:
            float for numbers and formulas, string for text, 0.0 for empty cells.
        
        Raises:
            CycleError: If circular reference detected.
            RefError: If ref is invalid.
            FormulaError: If formula has syntax error or division by zero.
        """
        ref = self._validate_ref(ref)
        
        if _visiting is None:
            _visiting = set()
        
        if ref in _visiting:
            raise CycleError(f"Circular reference detected involving {ref}")
        
        raw = self._get_raw(ref)
        
        if raw is None:
            return 0.0
        
        if isinstance(raw, float):
            return raw
        
        if isinstance(raw, str):
            # Check if it looks like a formula
            # Raw formula was stored without the '='
            if not raw.strip():
                return 0.0
            
            # If it starts with something that isn't a formula indicator, 
            # but we stored it as text. 
            # Wait, in set(), if string doesn't start with '=', we store it as-is (text).
            # If it starts with '=', we store the rest as a formula string.
            # So if raw is a string, it's either text or a formula.
            # How to distinguish? 
            # In set(), if value.startswith('='), we strip '=' and store. 
            # Otherwise we store as text.
            # So we need to know if it's a formula. 
            # The spec says: "a string that does not start with '=' (text), or a string that starts with '=' (a formula)".
            # And get() returns "the string for text".
            # So if the raw stored value is a string that was originally text, return it.
            # If it was a formula, evaluate it.
            
            # But how do we know? 
            # We stored formula without '='. 
            # Text is stored as-is.
            # A text string could look like a formula (e.g. "SUM(A1)"). 
            # But the spec says: "a string that does not start with '=' (text)". 
            # So if the original input was "SUM(A1)" (no '='), it's text.
            # If the original input was "=SUM(A1)", we stored "SUM(A1)".
            # So in get(), if raw is a string, we need to know if it's text or formula.
            
            # Problem: we lost the information. 
            # Solution: we need to store it differently.
            # Let's store text as ('text', value) and formulas as ('formula', formula_string).
            # Or we can prefix formulas internally.
            
            # Let's fix set() to store tuples or use a different structure.
            
            # Actually, let's reconsider. The spec says get() returns "the string for text".
            # So if it's text, return the string.
            # If it's a formula, evaluate and return float.
            
            # We need to distinguish. Let's modify _cells to store:
            # - float for numbers
            # - ('text', str) for text
            # - ('formula', str) for formulas
            
            pass
        
        raise FormulaError("Internal error: unexpected value type")
    
    def set(self, ref, value):
        """Set the value of a cell.
        
        Args:
            ref: Cell reference like 'A1', 'B12'.
            value: int, float, or string. Strings starting with '=' are formulas.
        
        Raises:
            RefError: If ref is invalid.
        """
        ref = self._validate_ref(ref)
        
        if isinstance(value, (int, float)):
            self._cells[ref] = float(value)
        elif isinstance(value, str):
            if value.startswith('='):
                # Store the formula without the leading '='
                formula = value[1:].strip()
                self._cells[ref] = ('formula', formula)
            else:
                self._cells[ref] = ('text', value)
        else:
            raise ValueError(f"Invalid value type: {type(value)}")
    
    def _get_raw(self, ref):
        """Get the raw stored value of a cell.
        
        Returns:
            float for numbers, ('text', str) for text, ('formula', str) for formulas, None for empty.
        """
        return self._cells.get(ref)
    
    def get(self, ref, _visiting=None):
        """Get the evaluated value of a cell.
        
        Args:
            ref: Cell reference.
            _visiting: Internal parameter for cycle detection (set of refs currently being evaluated).
        
        Returns:
            float for numbers and formulas, string for text, 0.0 for empty cells.
        
        Raises:
            CycleError: If circular reference detected.
            RefError: If ref is invalid.
            FormulaError: If formula has syntax error or division by zero.
        """
        ref = self._validate_ref(ref)
        
        if _visiting is None:
            _visiting = set()
        
        if ref in _visiting:
            raise CycleError(f"Circular reference detected involving {ref}")
        
        raw = self._get_raw(ref)
        
        if raw is None:
            return 0.0
        
        if isinstance(raw, float):
            return raw
        
        if isinstance(raw, tuple):
            tag, val = raw
            if tag == 'text':
                return val
            elif tag == 'formula':
                _visiting.add(ref)
                try:
                    result = self._evaluate_formula(val, _visiting)
                    return result
                finally:
                    _visiting.discard(ref)
        
        raise FormulaError("Internal error: unexpected value type")
    
    def _evaluate_formula(self, formula, _visiting):
        """Evaluate a formula string.
        
        Args:
            formula: The formula string (without leading '=').
            _visiting: Set of refs currently being evaluated (for cycle detection).
        
        Returns:
            The evaluated result as a float.
        
        Raises:
            FormulaError: If syntax error or division by zero.
            CycleError: If circular reference detected.
            RefError: If invalid reference.
        """
        formula = formula.strip()
        if not formula:
            raise FormulaError("Empty formula")
        
        # Tokenize
        tokens = []
        pos = 0
        while pos < len(formula):
            m = TOKEN_PATTERN.match(formula, pos)
            if not m:
                raise FormulaError(f"Unexpected character in formula: '{formula[pos]}' at position {pos}")
            
            tok_type = m.lastgroup
            tok_val = m.group()
            
            if tok_type == 'ws':
                pos = m.end()
                continue
            
            tokens.append((tok_type, tok_val))
            pos = m.end()
        
        if not tokens:
            raise FormulaError("Empty formula")
        
        # Parse
        parser = _Parser(tokens, self, _visiting)
        result = parser.parse_expression()
        
        # Check if all tokens were consumed
        if parser.pos < len(tokens):
            raise FormulaError(f"Unexpected tokens remaining: {tokens[parser.pos:]}")
        
        if not isinstance(result, (int, float)):
            raise FormulaError(f"Formula did not evaluate to a number: {result}")
        
        return float(result)

class _Parser:
    """Recursive descent parser for spreadsheet formulas."""
    
    def __init__(self, tokens, sheet, _visiting):
        self.tokens = tokens
        self.pos = 0
        self.sheet = sheet
        self._visiting = _visiting
    
    def _peek(self):
        """Peek at the current token without consuming it."""
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None
    
    def _advance(self):
        """Consume and return the current token."""
        tok = self._peek()
        if tok is None:
            raise FormulaError("Unexpected end of formula")
        self.pos += 1
        return tok
    
    def _expect(self, tok_type, tok_val=None):
        """Expect a specific token type (and optionally value)."""
        tok = self._peek()
        if tok is None:
            raise FormulaError(f"Expected '{tok_val or tok_type}', but reached end of formula")
        t, v = tok
        if t != tok_type:
            raise FormulaError(f"Expected '{tok_val or tok_type}', but got '{v}'")
        if tok_val is not None and v != tok_val:
            raise FormulaError(f"Expected '{tok_val}', but got '{v}'")
        return self._advance()
    
    def parse_expression(self):
        """Parse an expression: term (('+' | '-') term)*"""
        left = self.parse_term()
        while True:
            tok = self._peek()
            if tok and tok[0] == 'op' and tok[1] in ('+', '-'):
                self._advance()
                right = self.parse_term()
                if tok[1] == '+':
                    left = left + right
                else:
                    left = left - right
            else:
                break
        return left
    
    def parse_term(self):
        """Parse a term: factor (('*' | '/') factor)*"""
        left = self.parse_factor()
        while True:
            tok = self._peek()
            if tok and tok[0] == 'op' and tok[1] in ('*', '/'):
                self._advance()
                right = self.parse_factor()
                if tok[1] == '*':
                    left = left * right
                else:
                    if right == 0:
                        raise FormulaError("Division by zero")
                    left = left / right
            else:
                break
        return left
    
    def parse_factor(self):
        """Parse a factor: unary minus | number | cell ref | function | parenthesized expr"""
        tok = self._peek()
        if tok is None:
            raise FormulaError("Unexpected end of formula, expected factor")
        
        t, v = tok
        
        # Unary minus
        if t == 'op' and v == '-':
            self._advance()
            operand = self.parse_factor()
            return -operand
        
        # Number
        if t == 'num':
            self._advance()
            return float(v)
        
        # Cell reference
        if t == 'ref':
            self._advance()
            return self.sheet.get(v, self._visiting)
        
        # Function call
        if t == 'id':
            func_name = v.upper()
            self._advance()
            
            # Check for known functions
            if func_name in ('SUM', 'MIN', 'MAX', 'AVG'):
                return self._parse_function(func_name)
            else:
                raise FormulaError(f"Unknown function: {v}")
        
        # Parenthesized expression
        if t == 'op' and v == '(':
            self._advance()
            result = self.parse_expression()
            self._expect('op', ')')
            return result
        
        raise FormulaError(f"Unexpected token: {v}")
    
    def _parse_function(self, func_name):
        """Parse function arguments: comma-separated list of ranges or expressions."""
        self._expect('op', '(')
        
        args = []
        if self._peek() and self._peek() == ('op', ')'):
            self._advance()
            # No arguments
            if func_name in ('SUM', 'MIN', 'MAX', 'AVG'):
                raise FormulaError(f"{func_name} requires at least one argument")
            return 0.0
        
        while True:
            # Parse argument: either a range (ref:ref) or an expression
            arg = self._parse_arg()
            args.append(arg)
            
            tok = self._peek()
            if tok and tok == ('op', ','):
                self._advance()
            elif tok and tok == ('op', ')'):
                self._advance()
                break
            else:
                raise FormulaError(f"Expected ',' or ')' after argument, got {tok}")
        
        if func_name == 'SUM':
            return sum(args)
        elif func_name == 'MIN':
            if not args:
                raise FormulaError("MIN requires at least one argument")
            return min(args)
        elif func_name == 'MAX':
            if not args:
                raise FormulaError("MAX requires at least one argument")
            return max(args)
        elif func_name == 'AVG':
            if not args:
                raise FormulaError("AVG requires at least one argument")
            return sum(args) / len(args)
        
        raise FormulaError(f"Unknown function: {func_name}")
    
    def _parse_arg(self):
        """Parse a single function argument: a range or an expression."""
        # First, parse what looks like a factor
        tok = self._peek()
        if tok is None:
            raise FormulaError("Expected argument, but reached end of formula")
        
        t, v = tok
        
        # If it's a ref, check if it's followed by ':' (range)
        if t == 'ref':
            # Save current position to potentially backtrack
            saved_pos = self.pos
            ref1 = v
            self._advance()
            
            # Check for ':'
            tok2 = self._peek()
            if tok2 and tok2 == ('op', ':'):
                self._advance()
                # Parse second ref
                tok3 = self._peek()
                if tok3 is None or tok3[0] != 'ref':
                    raise FormulaError("Expected cell reference after ':' in range")
                ref2 = tok3[1]
                self._advance()
                
                # Validate refs
                c1, r1 = self.sheet._ref_to_col_row(ref1)
                c2, r2 = self.sheet._ref_to_col_row(ref2)
                
                refs = self.sheet._get_range(c1, r1, c2, r2)
                values = [self.sheet.get(ref, self._visiting) for ref in refs]
                return values
            
            # Not a range, just a single ref
            return self.sheet.get(ref1, self._visiting)
        
        # Otherwise, it's an expression
        expr = self.parse_expression()
        return expr
    
    def cells(self):
        """Return the sorted list of refs that hold a value."""
        return sorted(self._cells.keys())
    
    def to_csv(self):
        """Return the evaluated sheet as CSV text."""
        if not self._cells:
            return ""
        
        # Find max row and max col
        max_row = 0
        max_col = 0
        for ref in self._cells:
            c, r = self._ref_to_col_row(ref)
            max_row = max(max_row, r)
            max_col = max(max_col, c)
        
        output = []
        for r in range(1, max_row + 1):
            row_vals = []
            for c in range(0, max_col + 1):
                ref = self._col_row_to_ref(c, r)
                val = self.get(ref)
                if isinstance(val, str):
                    row_vals.append(val)
                else:
                    row_vals.append(str(float(val)))
            output.append(",".join(row_vals))
        
        return "\n".join(output)
    
    @classmethod
    def from_csv(cls, text):
        """Load CSV text into a Sheet.
        
        Row 1 is row 1, column 1 is A.
        Cells that parse as numbers become numbers.
        Cells starting with '=' become formulas.
        Other non-empty cells become text.
        """
        sheet = cls()
        if not text.strip():
            return sheet
        
        lines = text.split('\n')
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            # Parse CSV line
            reader = csv.reader(io.StringIO(line))
            for j, cell in enumerate(reader):
                if j >= 26:  # Max column Z
                    break
                ref = cls._col_row_to_ref(j, i + 1)
                
                cell = cell.strip()
                if not cell:
                    continue
                
                if cell.startswith('='):
                    sheet.set(ref, cell)
                else:
                    # Try to parse as number
                    try:
                        num = float(cell)
                        sheet.set(ref, num)
                    except ValueError:
                        sheet.set(ref, cell)
        
        return sheet

# Test helper functions
if __name__ == "__main__":
    # Basic test
    s = Sheet()
    s.set('A1', 5)
    s.set('A2', 3)
    s.set('A3', '=A1+A2')
    print(f"A3 = {s.get('A3')}")  # 8.0
    
    s.set('B1', 10)
    s.set('B2', '=SUM(A1:A2)')
    print(f"B2 = {s.get('B2')}")  # 8.0
    
    s.set('C1', '=AVERAGE(A1:A2)')
    print(f"C1 = {s.get('C1')}")  # 4.0