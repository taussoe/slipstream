```python
import csv
import io
import re
from decimal import Decimal


class SheetError(Exception):
    pass


class CycleError(SheetError):
    pass


class RefError(SheetError):
    pass


class FormulaError(SheetError):
    pass


_REF_RE = re.compile(r'^[A-Z](\d{1,3})$')


class Sheet:
    def __init__(self):
        self._cells = {}  # ref -> value (str for formula, int/float for number, str for text)

    @staticmethod
    def _parse_ref(ref):
        """Parse a reference string like 'A1' into (col_letter, row_int).
        Raises RefError if malformed or out of range."""
        if not isinstance(ref, str):
            raise RefError(f"Reference must be a string: {ref!r}")
        m = _REF_RE.match(ref)
        if not m:
            raise RefError(f"Malformed reference: {ref!r}")
        row = int(m.group(1))
        if row < 1 or row > 999:
            raise RefError(f"Row out of range: {ref!r}")
        return ref[0], row

    @staticmethod
    def _col_to_idx(col):
        """Convert column letter(s) to 0-based index. Single letter A-Z -> 0-25."""
        if len(col) != 1:
            raise RefError(f"Column must be a single letter A-Z: {col!r}")
        idx = ord(col) - ord('A')
        if idx < 0 or idx > 25:
            raise RefError(f"Column out of range: {col!r}")
        return idx

    @staticmethod
    def _idx_to_col(idx):
        """Convert 0-based index to column letter."""
        if idx < 0 or idx > 25:
            raise RefError(f"Column index out of range: {idx}")
        return chr(ord('A') + idx)

    def _ref_to_pos(self, ref):
        col, row = self._parse_ref(ref)
        return self._col_to_idx(col), row

    def set(self, ref, value):
        """Set a cell. ref is a string like 'A1'. value is int, float, or str."""
        if not isinstance(ref, str):
            raise RefError(f"Reference must be a string: {ref!r}")
        col, row = self._parse_ref(ref)
        idx = self._col_to_idx(col)
        self._cells[ref] = value

    def get(self, ref):
        """Get the evaluated value of a cell.
        Returns:
          - float for numbers and formulas
          - string for text
          - 0.0 for empty cell
        Raises:
          - CycleError for circular reference
          - RefError for malformed/out-of-range reference
          - FormulaError for syntax error or division by zero
        """
        if not isinstance(ref, str):
            raise RefError(f"Reference must be a string: {ref!r}")
        col, row = self._parse_ref(ref)
        idx = self._col_to_idx(col)

        if ref not in self._cells:
            return 0.0

        value = self._cells[ref]

        if isinstance(value, str) and value.startswith('='):
            return self._eval_formula(value, ref, set())

        if isinstance(value, (int, float)):
            return float(value)

        if isinstance(value, str):
            return value

        return 0.0

    def _eval_formula(self, formula, origin, visiting):
        """Evaluate a formula string (without leading '=')."""
        expr = formula[1:] if formula.startswith('=') else formula
        try:
            result = self._eval_expr(expr, origin, visiting)
        except RefError:
            raise
        except ZeroDivisionError:
            raise FormulaError("Division by zero")
        except FormulaError:
            raise
        except Exception as e:
            raise FormulaError(f"Formula evaluation error: {e}")

        if not isinstance(result, (int, float)):
            raise FormulaError(f"Formula did not evaluate to a number: {result!r}")
        return float(result)

    def _eval_expr(self, expr, origin, visiting):
        """Evaluate a single expression (number, cell ref, function call, or arithmetic)."""
        expr = expr.strip()
        if not expr:
            raise FormulaError("Empty expression")

        # Check if it's a function call
        func_match = re.match(r'^(SUM|MIN|MAX|AVG)\s*\((.*)\)$', expr, re.IGNORECASE)
        if func_match:
            func_name = func_match.group(1).upper()
            args_str = func_match.group(2)
            args = self._split_args(args_str)
            values = []
            for arg in args:
                arg_vals = self._eval_arg(arg, origin, visiting)
                values.extend(arg_vals)
            if not values:
                if func_name in ('SUM', 'MIN', 'MAX', 'AVG'):
                    # SUM with no args -> 0, AVG with no args -> error?
                    # Spec says empty cells count as 0. But empty arg list is ambiguous.
                    if func_name == 'SUM':
                        return 0.0
                    raise FormulaError(f"{func_name} requires at least one argument")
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

        # Try to parse as a range: A1:B3
        range_match = re.match(r'^([A-Z]\d{1,3}):([A-Z]\d{1,3})$', expr)
        if range_match:
            ref1 = range_match.group(1)
            ref2 = range_match.group(2)
            values = self._expand_range(ref1, ref2, origin, visiting)
            return values  # This shouldn't happen for non-function args, but handle it

        # Try to parse as a single cell reference
        cell_match = re.match(r'^([A-Z])(\d{1,3})$', expr)
        if cell_match:
            ref = cell_match.group(1) + cell_match.group(2)
            return self._get_cell_value(ref, origin, visiting)

        # Otherwise, evaluate as arithmetic expression
        return self._eval_arithmetic(expr, origin, visiting)

    def _eval_arg(self, arg, origin, visiting):
        """Evaluate a single argument in a function call. Returns a list of values."""
        arg = arg.strip()
        if not arg:
            return [0.0]  # Empty argument treated as 0

        # Check if it's a range
        range_match = re.match(r'^([A-Z]\d{1,3}):([A-Z]\d{1,3})$', arg)
        if range_match:
            ref1 = range_match.group(1)
            ref2 = range_match.group(2)
            return self._expand_range(ref1, ref2, origin, visiting)

        # Check if it's a single cell reference
        cell_match = re.match(r'^([A-Z])(\d{1,3})$', arg)
        if cell_match:
            ref = cell_match.group(1) + cell_match.group(2)
            val = self._get_cell_value(ref, origin, visiting)
            return [val]

        # Otherwise, evaluate as an expression
        val = self._eval_arithmetic(arg, origin, visiting)
        return [val]

    def _get_cell_value(self, ref, origin, visiting):
        """Get the value of a cell, handling recursion and cycle detection."""
        if ref not in self._cells:
            return 0.0

        value = self._cells[ref]

        if isinstance(value, str) and value.startswith('='):
            if ref in visiting:
                raise CycleError(f"Circular reference detected involving {ref}")
            new_visiting = visiting | {ref}
            return self._eval_formula(value, ref, new_visiting)

        if isinstance(value, (int, float)):
            return float(value)

        if isinstance(value, str):
            # Text cells in formulas? Spec says functions take numbers.
            # But arithmetic with text is undefined. Let's treat as 0.0 or error?
            # Spec says "Empty cells count as 0". Text is not empty.
            # For arithmetic, text should probably cause an error, but spec doesn't specify.
            # Let's return 0.0 for text in numeric context to be safe, or raise FormulaError.
            # Actually, if you reference a text cell in a formula, it's an error.
            raise FormulaError(f"Cell {ref} contains text, not a number")

        return 0.0

    def _expand_range(self, ref1, ref2, origin, visiting):
        """Expand a range like A1:B3 into a list of values for all cells in the rectangle."""
        try:
            c1, r1 = self._parse_ref(ref1)
            c2, r2 = self._parse_ref(ref2)
        except RefError:
            raise

        i1 = self._col_to_idx(c1)
        i2 = self._col_to_idx(c2)

        min_col = min(i1, i2)
        max_col = max(i1, i2)
        min_row = min(r1, r2)
        max_row = max(r1, r2)

        values = []
        for i in range(min_col, max_col + 1):
            col_letter = self._idx_to_col(i)
            for r in range(min_row, max_row + 1):
                ref = f"{col_letter}{r}"
                val = self._get_cell_value(ref, origin, visiting)
                values.append(val)
        return values

    def _split_args(self, args_str):
        """Split function arguments by commas, respecting parentheses."""
        args = []
        depth = 0
        current = ''
        for ch in args_str:
            if ch == '(':
                depth += 1
                current += ch
            elif ch == ')':
                depth -= 1
                current += ch
            elif ch == ',' and depth == 0:
                args.append(current)
                current = ''
            else:
                current += ch
        if current.strip():
            args.append(current)
        return args

    def _eval_arithmetic(self, expr, origin, visiting):
        """Evaluate an arithmetic expression with +, -, *, /, unary minus, parentheses.
        Cell references are substituted with their values."""
        # Tokenize
        tokens = self._tokenize(expr, origin, visiting)
        # Parse and evaluate
        return self._parse_expr(tokens, 0)[0]

    def _tokenize(self, expr, origin, visiting):
        """Tokenize the expression into a list of tokens.
        Numbers are converted to float values.
        Cell references are converted to their evaluated float values.
        Operators and parens are kept as strings."""
        tokens = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
                continue
            if ch in '+-*/()':
                # Handle unary minus
                if ch == '-':
                    # Check if it's a unary minus (start of expression or after operator/open paren)
                    if not tokens or tokens[-1] in ('+', '-', '*', '/', '('):
                        # Look ahead to see if next is a number or cell ref
                        j = i + 1
                        # Skip spaces
                        while j < n and expr[j].isspace():
                            j += 1
                        if j < n:
                            # Check if it's a number
                            num_match = re.match(r'^(\d+\.?\d*|\.\d+)', expr[j:])
                            if num_match:
                                num_str = num_match.group(1)
                                val = float(num_str)
                                tokens.append(-val)
                                i = j + len(num_str)
                                continue
                            # Check if it's a cell ref
                            cell_match = re.match(r'^([A-Z])(\d{1,3})', expr[j:])
                            if cell_match:
                                ref = cell_match.group(1) + cell_match.group(2)
                                try:
                                    val = self._get_cell_value(ref, origin, visiting)
                                except RefError:
                                    raise
                                tokens.append(-val)
                                i = j + len(ref)
                                continue
                        # If it's a unary minus but what follows isn't a number or cell, it's an error
                        # Actually, for now, just treat as binary or error later
                        # Let's just add it as a unary token and handle in parser
                        tokens.append('UNARY_MINUS')
                        i += 1
                        continue
                    else:
                        tokens.append('-')
                        i += 1
                        continue
                else:
                    tokens.append(ch)
                    i += 1
            elif ch.isdigit() or ch == '.':
                # Parse a number
                j = i
                while j < n and (expr[j].isdigit() or expr[j] == '.'):
                    j += 1
                num_str = expr[i:j]
                try:
                    val = float(num_str)
                except ValueError:
                    raise FormulaError(f"Invalid number: {num_str}")
                tokens.append(val)
                i = j
            elif ch.isalpha():
                # Parse a cell reference
                j = i
                while j < n and expr[j].isalpha():
                    j += 1
                col_str = expr[i:j]
                # Must be single letter
                if len(col_str) != 1:
                    raise FormulaError(f"Invalid column in reference: {expr[i:j]}")
                # Parse row
                k = j
                while k < n and expr[k].isdigit():
                    k += 1
                if k == j:
                    raise FormulaError(f"Invalid cell reference: {expr[i:j]}")
                row_str = expr[j:k]
                try:
                    row_num = int(row_str)
                except ValueError:
                    raise FormulaError(f"Invalid row in reference: {expr[i:j]}")
                if row_num < 1 or row_num > 999:
                    raise RefError(f"Row out of range in reference: {expr[i:k]}")
                ref = col_str + row_str
                val = self._get_cell_value(ref, origin, visiting)
                tokens.append(val)
                i = k
            else:
                raise FormulaError(f"Unexpected character in expression: {ch}")
        return tokens

    def _parse_expr(self, tokens, pos):
        """Parse expression: term ((+|-) term)*"""
        left, pos = self._parse_term(tokens, pos)
        while pos < len(tokens) and tokens[pos] in ('+', '-'):
            op = tokens[pos]
            right, pos = self._parse_term(tokens, pos + 1)
            if op == '+':
                left = left + right
            else:
                left = left - right
        return left, pos

    def _parse_term(self, tokens, pos):
        """Parse term: factor ((*|/) factor)*"""
        left, pos = self._parse_factor(tokens, pos)
        while pos < len(tokens) and tokens[pos] in ('*', '/'):
            op = tokens[pos]
            right, pos = self._parse_factor(tokens, pos + 1)
            if op == '*':
                left = left * right
            else:
                if right == 0:
                    raise FormulaError("Division by zero")
                left = left / right
        return left, pos

    def _parse_factor(self, tokens, pos):
        """Parse factor: number, '(' expr ')', or UNARY_MINUS factor"""
        if pos >= len(tokens):
            raise FormulaError("Unexpected end of expression")

        token = tokens[pos]

        if isinstance(token, float):
            return token, pos + 1

        if token == 'UNARY_MINUS':
            val, pos = self._parse_factor(tokens, pos + 1)
            return -val, pos

        if token == '(':
            if pos + 1 >= len(tokens) or tokens[pos + 1] == ')':
                raise FormulaError("Empty parentheses")
            val, pos = self._parse_expr(tokens, pos + 1)
            if pos >= len(tokens) or tokens[pos] != ')':
                raise FormulaError("Missing closing parenthesis")
            return val, pos + 1

        raise FormulaError(f"Unexpected token: {token}")

    def cells(self):
        """Return the sorted list of refs that hold a value."""
        return sorted(self._cells.keys())

    def to_csv(self):
        """Return the evaluated sheet as CSV text."""
        if not self._cells:
            return ''

        # Find max row and max col
        max_row = 0
        max_col_idx = 0
        for ref in self._cells:
            col, row = self._parse_ref(ref)
            idx = self._col_to_idx(col)
            if row > max_row:
                max_row = row
            if idx > max_col_idx:
                max_col_idx = idx

        output = io.StringIO()
        writer = csv.writer(output)

        for row in range(1, max_row + 1):
            row_data = []
            for col_idx in range(0, max_col_idx + 1):
                col_letter = self._idx_to_col(col_idx)
                ref = f"{col_letter}{row}"
                value = self.get(ref)
                if isinstance(value, float):
                    row_data.append(str(value))
                elif isinstance(value, str):
                    row_data.append(value)
                else:
                    row_data.append(str(value))
            writer.writerow(row_data)

        return output.getvalue()

    @classmethod
    def from_csv(cls, text):
        """Load a sheet from CSV text."""
        sheet = cls()
        reader = csv.reader(io.StringIO(text))
        for row_idx, row_data in enumerate(reader, start=1):
            if row_idx > 999:
                break
            for col_idx, cell in enumerate(row_data, start=1):
                if col_idx > 26:  # A-Z is 1-26
                    break
                if not cell:
                    continue

                col_letter = cls._idx_to_col(col_idx - 1)
                ref = f"{col_letter}{row_idx}"

                # Check if it's a formula
                if cell.startswith('='):
                    sheet.set(ref, cell)
                else:
                    # Try to parse as number
                    try:
                        num_val = float(cell)
                        # Check if it's an integer
                        if '.' not in cell and 'e' not in cell.lower():
                            sheet.set(ref, int(cell))
                        else:
                            sheet.set(ref, num_val)
                    except ValueError:
                        sheet.set(ref, cell)

        return sheet
```