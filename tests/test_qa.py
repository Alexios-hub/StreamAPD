import unittest

from streamapd.benchmarks.qa import extract_choice, schedule, score_observations, summarize


class QAScoringTests(unittest.TestCase):
    def test_option_parser_does_not_take_article_as_answer(self):
        self.assertIsNone(extract_choice("A person is walking outside."))
        self.assertEqual(extract_choice("The answer is C."), "C")
        self.assertEqual(extract_choice("E"), "E")
        self.assertEqual(extract_choice("5"), "E")

    def test_first_response_cannot_be_repaired_later(self):
        case = dict(benchmark="proactive", task="trigger", time=10, target_time=20, target="goal")
        observations = [dict(time=12, decision="Response", valid=True, answer="goal"),
                        dict(time=20, decision="Response", valid=True, answer="goal")]
        self.assertFalse(score_observations(case, observations)["correct"])
        observations[0].update(answer="", valid=False)
        self.assertFalse(score_observations(case, observations)["correct"])
        self.assertEqual(score_observations(case, observations)["response_time"], 12)

    def test_proactive_schedule_and_boundary(self):
        case = dict(benchmark="proactive", task="trigger", time=10, target_time=20, target="goal")
        self.assertEqual(schedule(case), list(range(11, 25)))
        reply = dict(time=18, decision="Response", valid=True, answer="goal")
        self.assertTrue(score_observations(case, [reply])["correct"])
        reply["time"] = 17
        self.assertFalse(score_observations(case, [reply])["correct"])

    def test_ovo_is_macro_over_categories_and_tasks(self):
        rows = []
        for task in ("EPM", "ASI", "HLD", "OCR", "ACR", "ATR", "STU", "FPD", "OJR", "REC", "SSR", "CRR"):
            rows.append(dict(task=task, correct=task != "HLD", status="ok"))
        rows += [dict(task="HLD", correct=False, status="ok")] * 20
        summary = summarize(rows, "ovo")
        self.assertAlmostEqual(summary["Overall"], 100 * (2 / 3 + 1 + 1) / 3)
        self.assertEqual(summary["Backward*"], 100)
        self.assertEqual(summary["Overall*"], 100)
        self.assertFalse(summary["complete"])

    def test_odv_overall_uses_question_weighting(self):
        rows = [dict(task="a", correct=True, status="ok")] * 3 + [dict(task="b", correct=False, status="error")]
        self.assertEqual(summarize(rows, "odvbench")["Overall"], 75)
        self.assertEqual(summarize(rows, "odvbench")["failed"], 1)
        self.assertEqual(summarize(rows, "ovbench")["Overall"], 50)


if __name__ == "__main__":
    unittest.main()
