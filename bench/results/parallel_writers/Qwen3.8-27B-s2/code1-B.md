```python
import re
import csv
import io

# Part 1: section Exceptions and Constants

class SheetError(Exception):
    """Base exception for all sheet errors."""
    pass

class CycleError(SheetError):
    """Raised when a circular reference is detected."""
    pass

class RefError(SheetError):
    """Raised for malformed or out-of-range references."""
    pass

class FormulaError(SheetError):
    """Raised for syntax errors or division by zero."""
    pass

# Regex for valid cell references: A-Z followed by 1-999
REF_REGEX = re.compile(r'^[A-Z]\d{1,3}$')

# Part 2: section Parser and Tokenizer

class Token:
    def __init__(self, type, value):
        self.type = type
        self.value = value
    
    def __repr__(self):
        return f"Token({self.type}, {self.value!r})"

def tokenize(formula_str):
    """
    Tokenize a formula string into a list of Token objects.
    Tokens: NUMBER, REF, FUNC, OP, COMMA, LPAREN, RPAREN
    """
    tokens = []
    i = 0
    s = formula_str
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
            continue
        elif c.isdigit() or c == '.':
            j = i
            while j < len(s) and (s[j].isdigit() or s[j] == '.'):
                j += 1
            num_str = s[i:j]
            tokens.append(Token('NUMBER', num_str))
            i = j
        elif c.isalpha():
            j = i
            while j < len(s) and s[j].isalpha():
                j += 1
            word = s[i:j]
            # Check if it's a function name
            if word.upper() in ('SUM', 'MIN', 'MAX', 'AVG'):
                tokens.append(Token('FUNC', word.upper()))
            else:
                # Check if it looks like a cell reference (letter + digits)
                # The word might include digits if not separated, but our tokenizer splits alpha/digit
                # So "A1" would be tokenized as "A" then "1"? No, we need to handle ref properly.
                # Let's refine: if the next char after alpha block is digit, it might be a ref.
                # Actually, standard tokenizer: letters are identifiers. "A1" is letter 'A' followed by digit '1'.
                # We need to combine them into a REF token if the pattern matches a cell ref.
                # Let's look ahead.
                # The word is just letters. If the next character is a digit, and the whole thing matches [A-Z]\d{1,3}, it's a ref.
                # But wait, "SUM" is letters. "A1" is letter then digit.
                # Let's re-tokenize more carefully.
                
                # If we read a letter sequence, check if it's immediately followed by digits.
                k = j
                if k < len(s) and s[k].isdigit():
                    # Consume digits
                    m = k
                    while m < len(s) and s[m].isdigit():
                        m += 1
                    potential_ref = s[i:m]
                    if REF_REGEX.match(potential_ref):
                        tokens.append(Token('REF', potential_ref))
                        i = m
                    else:
                        # Malformed ref? E.g. A1000 or AA1
                        tokens.append(Token('REF', potential_ref)) # Let parser/validator catch it
                        i = m
                else:
                    # Just a letter sequence, not a ref (shouldn't happen for valid formulas unless bad input)
                    # Could be a text reference? No, only A-Z + 1-999 are refs.
                    # So this is an identifier. But we only allow functions and refs.
                    # If it's not a function, it's likely an error.
                    tokens.append(Token('IDENT', word))
                    i = j
            continue
        elif c == '(':
            tokens.append(Token('LPAREN', c))
            i += 1
        elif c == ')':
            tokens.append(Token('RPAREN', c))
            i += 1
        elif c == ',':
            tokens.append(Token('COMMA', c))
            i += 1
        elif c in '+-*/':
            tokens.append(Token('OP', c))
            i += 1
        else:
            raise FormulaError(f"Unexpected character in formula: {c}")
    return tokens

# AST Nodes
class Node:
    pass

class NumberNode(Node):
    def __init__(self, value):
        self.value = value

class RefNode(Node):
    def __init__(self, ref):
        self.ref = ref

class BinOpNode(Node):
    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right

class UnaryOpNode(Node):
    def __init__(self, op, operand):
        self.op = op
        self.operand = operand

class FuncNode(Node):
    def __init__(self, name, args):
        self.name = name
        self.args = args # List of (arg_type, arg_value) where arg_type is 'REF_RANGE' or 'EXPR'
                         # Actually, let's store raw token sequences for args and let evaluator parse them?
                         # No, better to parse them into nodes or special range nodes.
                         # A range is like A1:B3. We need a RangeNode.

class RangeNode(Node):
    def __init__(self, start_ref, end_ref):
        self.start_ref = start_ref
        self.end_ref = end_ref

def parse_formula(formula_str):
    """
    Parse a formula string into an AST root node.
    Raises FormulaError for syntax errors.
    """
    if formula_str.startswith('='):
        formula_str = formula_str[1:]
    else:
        raise FormulaError("Formula must start with '='")
    
    tokens = tokenize(formula_str)
    if not tokens:
        raise FormulaError("Empty formula")
    
    parser = Parser(tokens)
    ast = parser.parse_expression()
    if parser.current < len(parser.tokens):
        raise FormulaError(f"Unexpected token at end: {parser.tokens[parser.current]}")
    return ast

class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.current = 0
    
    def peek(self):
        if self.current < len(self.tokens):
            return self.tokens[self.current]
        return None
    
    def consume(self, expected_type=None):
        token = self.peek()
        if token is None:
            raise FormulaError("Unexpected end of formula")
        if expected_type and token.type != expected_type:
            raise FormulaError(f"Expected {expected_type}, got {token.type} ({token.value})")
        self.current += 1
        return token
    
    def parse_expression(self):
        """
        expression := term (('+' | '-') term)*
        """
        left = self.parse_term()
        while self.peek() and self.peek().type == 'OP' and self.peek().value in ('+', '-'):
            op = self.consume('OP').value
            right = self.parse_term()
            left = BinOpNode(op, left, right)
        return left
    
    def parse_term(self):
        """
        term := factor (('*' | '/') factor)*
        """
        left = self.parse_factor()
        while self.peek() and self.peek().type == 'OP' and self.peek().value in ('*', '/'):
            op = self.consume('OP').value
            right = self.parse_factor()
            left = BinOpNode(op, left, right)
        return left
    
    def parse_factor(self):
        """
        factor := ('+' | '-') factor | primary
        """
        if self.peek() and self.peek().type == 'OP' and self.peek().value in ('+', '-'):
            op = self.consume('OP').value
            operand = self.parse_factor()
            if op == '-':
                return UnaryOpNode('-', operand)
            else:
                return operand # Unary plus is no-op
        return self.parse_primary()
    
    def parse_primary(self):
        token = self.peek()
        if token is None:
            raise FormulaError("Unexpected end of formula in primary")
        
        if token.type == 'NUMBER':
            self.consume()
            try:
                return NumberNode(float(token.value))
            except ValueError:
                raise FormulaError(f"Invalid number: {token.value}")
        
        elif token.type == 'REF':
            self.consume()
            ref_str = token.value
            # Validate ref syntax: [A-Z]\d{1,3}
            if not REF_REGEX.match(ref_str):
                raise RefError(f"Malformed reference: {ref_str}")
            # Check range: col A-Z, row 1-999
            col = ref_str[0]
            row = int(ref_str[1:])
            if not ('A' <= col <= 'Z') or not (1 <= row <= 999):
                raise RefError(f"Reference out of range: {ref_str}")
            return RefNode(ref_str)
        
        elif token.type == 'FUNC':
            func_name = self.consume().value
            if self.peek() is None or self.peek().type != 'LPAREN':
                raise FormulaError(f"Expected '(' after function {func_name}")
            self.consume('LPAREN')
            
            args = []
            if self.peek() and self.peek().type == 'RPAREN':
                # Empty args
                self.consume('RPAREN')
                raise FormulaError(f"Function {func_name} requires at least one argument")
            
            while True:
                # Parse an argument: either a range (REF:REF) or an expression
                # Look ahead to see if it's a ref followed by ':' and another ref
                saved_current = self.current
                arg = self.parse_arg(func_name)
                args.append(arg)
                
                if self.peek() and self.peek().type == 'COMMA':
                    self.consume('COMMA')
                    continue
                elif self.peek() and self.peek().type == 'RPAREN':
                    break
                else:
                    raise FormulaError(f"Expected ',' or ')' in function {func_name}")
            
            self.consume('RPAREN')
            return FuncNode(func_name, args)
        
        elif token.type == 'LPAREN':
            self.consume('LPAREN')
            expr = self.parse_expression()
            self.consume('RPAREN')
            return expr
        
        else:
            raise FormulaError(f"Unexpected token in primary: {token}")
    
    def parse_arg(self, func_name):
        """
        Parse a function argument. Can be a range (A1:B3) or an expression.
        """
        token = self.peek()
        if token is None:
            raise FormulaError("Unexpected end of formula in argument")
        
        # Check for range: REF : REF
        if token.type == 'REF':
            ref1 = token.value
            # Look ahead for ':'
            next_idx = self.current + 1
            if next_idx < len(self.tokens) and self.tokens[next_idx].type == 'OP' and self.tokens[next_idx].value == ':':
                # Consume ref1, ':', ref2
                self.consume('REF')
                self.consume('OP') # ':'
                token2 = self.peek()
                if token2 is None or token2.type != 'REF':
                    raise FormulaError("Expected reference after ':' in range")
                ref2 = self.consume('REF').value
                
                # Validate refs
                if not REF_REGEX.match(ref1):
                    raise RefError(f"Malformed reference in range: {ref1}")
                if not REF_REGEX.match(ref2):
                    raise RefError(f"Malformed reference in range: {ref2}")
                
                # Normalize order
                start_ref, end_ref = self._normalize_range(ref1, ref2)
                return RangeNode(start_ref, end_ref)
        
        # Otherwise, parse as expression
        return self.parse_expression()
    
    def _normalize_range(self, ref1, ref2):
        """
        Normalize a range so that start_ref is top-left and end_ref is bottom-right.
        """
        def parse_ref(ref):
            col = ref[0]
            row = int(ref[1:])
            return col, row
        
        c1, r1 = parse_ref(ref1)
        c2, r2 = parse_ref(ref2)
        
        # Ensure start is top-left (min col, min row)
        if ord(c1) > ord(c2):
            c1, c2 = c2, c1
            r1, r2 = r2, r1
        
        if r1 > r2:
            r1, r2 = r2, r1
            
        start_ref = f"{c1}{r1}"
        end_ref = f"{c2}{r2}"
        return start_ref, end_ref

# Part 3: section Sheet Class Core

class Sheet:
    def __init__(self):
        self.cells = {} # ref -> raw value (number, string)
    
    def _validate_ref(self, ref):
        if not isinstance(ref, str):
            raise RefError("Reference must be a string")
        if not REF_REGEX.match(ref):
            raise RefError(f"Malformed reference: {ref}")
        col = ref[0]
        row = int(ref[1:])
        if not ('A' <= col <= 'Z') or not (1 <= row <= 999):
            raise RefError(f"Reference out of range: {ref}")
    
    def set(self, ref, value):
        self._validate_ref(ref)
        if isinstance(value, (int, float)):
            self.cells[ref] = float(value)
        elif isinstance(value, str):
            if value.startswith('='):
                # Validate formula syntax
                try:
                    parse_formula(value)
                except FormulaError:
                    raise
                except RefError:
                    raise
                self.cells[ref] = value
            else:
                self.cells[ref] = value
        else:
            raise FormulaError("Value must be a number or string")
    
    def get(self, ref):
        self._validate_ref(ref)
        if ref not in self.cells:
            return 0.0
        value = self.cells[ref]
        if isinstance(value, str) and value.startswith('='):
            return self._evaluate_formula(ref, value, set())
        elif isinstance(value, (int, float)):
            return float(value)
        else:
            return value
    
    def _evaluate_formula(self, ref, formula_str, visited):
        if ref in visited:
            raise CycleError(f"Circular reference detected involving {ref}")
        
        visited.add(ref)
        
        ast = parse_formula(formula_str)
        result = self._eval_node(ast, visited)
        
        visited.discard(ref)
        return result
    
    def _eval_node(self, node, visited):
        if isinstance(node, NumberNode):
            return node.value
        
        elif isinstance(node, RefNode):
            return self._resolve_ref(node.ref, visited)
        
        elif isinstance(node, BinOpNode):
            left = self._eval_node(node.left, visited)
            right = self._eval_node(node.right, visited)
            if node.op == '+':
                return left + right
            elif node.op == '-':
                return left - right
            elif node.op == '*':
                return left * right
            elif node.op == '/':
                if right == 0:
                    raise FormulaError("Division by zero")
                return left / right
            else:
                raise FormulaError(f"Unknown operator: {node.op}")
        
        elif isinstance(node, UnaryOpNode):
            operand = self._eval_node(node.operand, visited)
            if node.op == '-':
                return -operand
            else:
                return operand
        
        elif isinstance(node, FuncNode):
            values = []
            for arg in node.args:
                if isinstance(arg, RangeNode):
                    # Expand range
                    range_values = self._expand_range(arg, visited)
                    values.extend(range_values)
                else:
                    value = self._eval_node(arg, visited)
                    values.append(value)
            
            if node.name == 'SUM':
                return sum(values)
            elif node.name == 'MIN':
                return min(values)
            elif node.name == 'MAX':
                return max(values)
            elif node.name == 'AVG':
                if not values:
                    raise FormulaError("AVG requires at least one argument")
                return sum(values) / len(values)
            else:
                raise FormulaError(f"Unknown function: {node.name}")
        
        else:
            raise FormulaError(f"Unknown node type: {type(node)}")
    
    def _resolve_ref(self, ref, visited):
        self._validate_ref(ref)
        if ref not in self.cells:
            return 0.0
        value = self.cells[ref]
        if isinstance(value, str) and value.startswith('='):
            return self._evaluate_formula(ref, value, visited)
        elif isinstance(value, (int, float)):
            return float(value)
        else:
            # Text in a formula context? Should be treated as 0 or error?
            # Spec says "Empty cells count as 0". Text is not empty.
            # Let's assume text in formula context is an error or 0.
            # Usually spreadsheets error out. But spec doesn't specify.
            # Let's return 0.0 for consistency with empty cells if forced to be numeric.
            return 0.0
    
    def _expand_range(self, range_node, visited):
        start_ref = range_node.start_ref
        end_ref = range_node.end_ref
        
        c1 = start_ref[0]
        r1 = int(start_ref[1:])
        c2 = end_ref[0]
        r2 = end_ref[1:]
        
        values = []
        for col in range(ord(c1), ord(c2) + 1):
            col_letter = chr(col)
            for row in range(r1, r2 + 1):
                ref = f"{col_letter}{row}"
                value = self._resolve_ref(ref, visited)
                values.append(value)
        return values
    
    def cells(self):
        return sorted(self.cells.keys())
    
    def to_csv(self):
        if not self.cells:
            return ""
        
        # Find bounds
        max_row = 0
        max_col = 0
        for ref in self.cells:
            row = int(ref[1:])
            col_idx = ord(ref[0]) - ord('A')
            max_row = max(max_row, row)
            max_col = max(max_col, col_idx)
        
        output = []
        for row in range(1, max_row + 1):
            row_values = []
            for col_idx in range(0, max_col + 1):
                col_letter = chr(ord('A') + col_idx)
                ref = f"{col_letter}{row}"
                value = self.get(ref)
                if isinstance(value, float):
                    row_values.append(str(value))
                else:
                    row_values.append(str(value))
            output.append(','.join(row_values))
        
        return '\n'.join(output)
    
    @classmethod
    def from_csv(cls, text):
        sheet = cls()
        if not text or not text.strip():
            return sheet
        
        lines = text.strip().split('\n')
        for row_idx, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            # Parse CSV line
            reader = csv.reader([line])
            try:
                row_values = next(reader)
            except StopIteration:
                continue
            
            for col_idx, value_str in enumerate(row_values):
                col_letter = chr(ord('A') + col_idx)
                ref = f"{col_letter}{row_idx}"
                
                # Determine type
                if value_str.strip() == '':
                    continue # Skip empty
                
                value = value_str.strip()
                if value.startswith('='):
                    sheet.set(ref, value)
                else:
                    # Try to parse as number
                    try:
                        num = float(value)
                        sheet.set(ref, num)
                    except ValueError:
                        sheet.set(ref, value)
        
        return sheet

# Part 4: section CSV I/O
# Already implemented in Sheet class above