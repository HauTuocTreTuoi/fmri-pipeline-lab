import unittest
from lab.config import validate, DEFAULTS


class Validation(unittest.TestCase):
    def test_options(self):
        self.assertEqual(validate({}), DEFAULTS)
        self.assertEqual(validate(dict(cohort=226, repeats=200, shuffle=True, selection="benchmark"))["repeats"], 200)
        for case in [None, [], {"path": "/"}, {"seed": True}, {"cohort": 41},
                     {"distance": float("nan")}, {"repeats": 2}, {"selection": "other"},
                     dict(selection="within", shuffle=True, repeats=11),
                     dict(cohort=226, mode="paper"), {"folds": 4}, {"cost": 101}]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate(case)
