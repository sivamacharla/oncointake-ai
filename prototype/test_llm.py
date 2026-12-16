import unittest
from rag import intake
from llm_demo import validate_order

class GuardTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate_order(intake("A"),'{"order":["stage","biomarkers"]}'),["stage","biomarkers"])
    def test_reject_unsupported(self):
        with self.assertRaises(ValueError): validate_order(intake("A"),'{"order":["stage","imaginary"]}')
    def test_reject_duplicate(self):
        with self.assertRaises(ValueError): validate_order(intake("A"),'{"order":["stage","stage"]}')
    def test_reject_nonlist(self):
        with self.assertRaises(ValueError): validate_order(intake("A"),'{"order":"stage"}')
