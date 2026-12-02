import unittest

from streamapd.benchmarks.dialogue_common import parse_judge


class JudgeParsingTest(unittest.TestCase):
    def test_explanation_before_final_verdict(self):
        raw = "The prediction misses the requested action.\n\n{'pred': 'no', 'score': 1}"
        self.assertEqual(parse_judge(raw), {'pred': 'no', 'score': 1})

    def test_multiline_json_verdict(self):
        raw = 'The answers match.\n{\n  "pred": "yes",\n  "score": 5\n}'
        self.assertEqual(parse_judge(raw), {'pred': 'yes', 'score': 5})

    def test_explanation_without_complete_verdict_is_rejected(self):
        for raw in ['The answer is no.', "Explanation.\n{'pred': 'no'", "Explanation.\n{'pred': 'no'}\nUnparsed text"]:
            with self.subTest(raw=raw), self.assertRaises((ValueError, SyntaxError)):
                parse_judge(raw)

    def test_existing_formats(self):
        for raw in ['{"pred": "yes", "score": 5}', "{'pred': 'yes', 'score': 5}", '```json\n{"pred": "yes", "score": 5}\n```']:
            with self.subTest(raw=raw):
                self.assertEqual(parse_judge(raw), {'pred': 'yes', 'score': 5})
