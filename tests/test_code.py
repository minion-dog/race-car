"""The text of the program (TC-COD): mistakes that Python does not report. Nothing is started here, the files are only read.

Run only this file:  python -m unittest discover -s tests -p test_code.py -v
"""

import ast
import unittest
from collections import defaultdict

from helpers import PROGRAM

# =====================================================================
# PUBLIC
# =====================================================================


class DefinedOnceTest(unittest.TestCase):
    """When a name is defined twice in one file, the second one wins and Python says nothing. That happened: BACK_S had two values."""

    def test_tc_cod_1_constants(self) -> None:
        """TC-COD-1: no constant gets a value twice in the same file."""
        for file in PROGRAM.glob("*.py"):
            with self.subTest(file.name):
                self.assertEqual({}, more_than_once(constants(ast.parse(file.read_text(encoding="utf-8")))))

    def test_tc_cod_2_functions(self) -> None:
        """TC-COD-2: no function and no class is defined twice in the same file, and no method twice in the same class."""
        for file in PROGRAM.glob("*.py"):
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for place in [tree] + [q for q in tree.body if isinstance(q, ast.ClassDef)]:
                with self.subTest(file.name, place=getattr(place, "name", "the file itself")):
                    self.assertEqual({}, more_than_once(functions(place)))


# =====================================================================
# HELPERS
# =====================================================================


def constants(tree: ast.Module) -> list[tuple[str, int]]:
    """Returns (name, line) for every name that gets a value at the top level of a file: A = 1 as well as A, B = 1, 2."""
    found = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        found += [(q.id, q.lineno) for target in targets for q in ast.walk(target) if isinstance(q, ast.Name) and isinstance(q.ctx, ast.Store)]
    return found


def functions(place: ast.Module | ast.ClassDef) -> list[tuple[str, int]]:
    """Returns (name, line) for every function and class that is defined directly in a file or directly in a class. A setter of a property belongs to its getter."""
    return [(q.name, q.lineno) for q in place.body if isinstance(q, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not any(isinstance(d, ast.Attribute) and d.attr in ("setter", "getter", "deleter") for d in q.decorator_list)]


def more_than_once(names: list[tuple[str, int]]) -> dict[str, list[int]]:
    """Returns the names that are in the list more than once, with their lines."""
    lines = defaultdict(list)
    for name, line in names:
        lines[name].append(line)
    return {name: q for name, q in lines.items() if len(q) > 1}


if __name__ == "__main__":
    unittest.main()
