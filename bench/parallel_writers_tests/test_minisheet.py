"""Hidden tests of parallel_writers.py's single-file task (code1): the API its task text specifies, nothing more."""
import pytest

import minisheet as ms


def sheet(**cells):
    s = ms.Sheet()
    for ref, v in cells.items():
        s.set(ref, v)
    return s


def test_numbers_text_empty():
    s = sheet(A1=3, A2=2.5, B1="apples")
    assert s.get("A1") == 3.0 and isinstance(s.get("A1"), float)
    assert s.get("A2") == 2.5
    assert s.get("B1") == "apples"
    assert s.get("C7") == 0.0


def test_arithmetic_precedence():
    s = sheet(A1="=1+2*3", A2="=(1+2)*3", A3="=10/4", A4="=-2+5", A5="=2*-3")
    assert s.get("A1") == 7.0
    assert s.get("A2") == 9.0
    assert s.get("A3") == 2.5
    assert s.get("A4") == 3.0
    assert s.get("A5") == -6.0


def test_references():
    s = sheet(A1=4, A2=6, A3="=A1*A2+1")
    assert s.get("A3") == 25.0


def test_empty_reference_is_zero():
    assert sheet(A1="=B9+1").get("A1") == 1.0


def test_functions_ranges():
    s = sheet(A1=1, A2=2, B1=3, B2=4)
    s.set("C1", "=SUM(A1:B2)")
    s.set("C2", "=MIN(A1:B2)")
    s.set("C3", "=MAX(A1:B2)")
    s.set("C4", "=AVG(A1:B2)")
    s.set("C5", "=SUM(A1, B2, 10)")
    s.set("C6", "=SUM(A1:A2, B1)")
    assert [s.get(f"C{i}") for i in range(1, 7)] == [10.0, 1.0, 4.0, 2.5, 15.0, 6.0]


def test_nested():
    s = sheet(A1=2, A2=3)
    s.set("B1", "=MAX(A1:A2)*SUM(A1:A2)-1")
    assert s.get("B1") == 14.0


def test_dependency_update():
    s = sheet(A1=1, A2="=A1*10", A3="=A2+1")
    assert s.get("A3") == 11.0
    s.set("A1", 5)
    assert s.get("A2") == 50.0
    assert s.get("A3") == 51.0


def test_cycle():
    s = sheet(A1="=B1+1", B1="=A1+1")
    with pytest.raises(ms.CycleError):
        s.get("A1")
    with pytest.raises(ms.CycleError):
        sheet(A1="=A1").get("A1")


def test_bad_reference():
    with pytest.raises(ms.RefError):
        sheet(A1="=A0+1").get("A1")
    with pytest.raises((ms.RefError, ms.FormulaError)):   # a malformed range or a syntax error: both fit the task
        sheet(A1="=SUM(A1:)").get("A1")


def test_formula_errors():
    with pytest.raises(ms.FormulaError):
        sheet(A1="=1+").get("A1")
    with pytest.raises(ms.FormulaError):
        sheet(A1="=(1+2").get("A1")
    with pytest.raises(ms.FormulaError):
        sheet(A1="=1/0").get("A1")


def test_error_hierarchy():
    for e in (ms.CycleError, ms.RefError, ms.FormulaError):
        assert issubclass(e, ms.SheetError)


def test_cells_sorted():
    s = sheet(B2=1, A1=2, A10=3, A2=4)
    natural = sorted(s.cells(), key=lambda r: (r[0], int(r[1:])))   # "sorted": text order or column / row order
    assert s.cells() in (sorted(s.cells()), natural)
    assert set(s.cells()) == {"A1", "A2", "A10", "B2"}


def test_to_csv():
    s = sheet(A1=1, B1="=A1*2", A2="x")
    rows = [r.split(",") for r in s.to_csv().strip().splitlines()]
    assert len(rows) == 2 and all(len(r) == 2 for r in rows)
    assert float(rows[0][0]) == 1.0 and float(rows[0][1]) == 2.0
    assert rows[1][0] == "x"


def test_from_csv():
    s = ms.Sheet.from_csv("1,2\n=A1+B1,hello\n")
    assert s.get("A1") == 1.0 and s.get("B1") == 2.0
    assert s.get("A2") == 3.0
    assert s.get("B2") == "hello"
