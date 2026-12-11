import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('matcher',Path(__file__).parents[1]/'scripts/match_deeprtl.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class MatchingTest(unittest.TestCase):
    def test_whitespace_only(self):
        self.assertEqual(m.normalized('module a; assign x = y + z; endmodule'),
                         m.normalized('module\na;\nassign x=y+z;\nendmodule'))
    def test_preserve_semantics(self):
        for a,b in [('assign x=a+b;','assign x=a-b;'),
                    ('assign x=1;','assign x=2;'),
                    ('assign x="a b";','assign x="ab";'),
                    ('assign x=a++b;','assign x=a+ +b;'),
                    ('assign \\a.b = x;','assign a.b = x;')]:
            self.assertNotEqual(m.normalized(a),m.normalized(b))
        self.assertIsNone(m.normalized('`define X 1\nmodule a; endmodule'))
