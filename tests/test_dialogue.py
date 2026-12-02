import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from streamapd.benchmarks import dialogue_common, omnimmi, phostream, vispeak


class DialogueTests(unittest.TestCase):
    def test_phostream_sparse_schedule_does_not_expose_reference(self):
        events = [dict(timestamp='00:02', question='Tell me when it starts.', type='forward'),
                  dict(timestamp='00:07', response='Target answer')]
        schedule = list(phostream.observation_schedule(events, 20))
        self.assertEqual([t for t, _ in schedule], [2, 3, 7, 8])
        self.assertEqual(schedule[2][1], [])

    def test_phostream_ignores_query_timestamp_but_not_later_early_answer(self):
        events = [dict(timestamp='00:02', question='Tell me when it starts.', type='forward'),
                  dict(timestamp='00:07', response='Start')]
        responses = [dict(time=2, response='Start'), dict(time=3, response='Not yet'),
                     dict(time=7, response='Start')]
        result = phostream.match_answers(events, responses)[0]
        self.assertEqual(result['category'], 'EarlyResponse')
        self.assertEqual(result['response_time'], 3)

    def test_phostream_response_is_not_reused(self):
        events = [dict(timestamp='00:02', question='First?', response='A', options=['A']),
                  dict(timestamp='00:02', question='Second?', response='A', options=['A'])]
        rows = phostream.match_answers(events, [dict(time=2, response='A')])
        self.assertEqual([r['value'] for r in rows], [1, 0])

    def test_omnimmi_uses_actual_previous_prediction(self):
        case = dict(task='md', annotation=dict(qa=[dict(question='Task?'),
                        dict(question='Next step of ##ANSWER##?')]))
        self.assertEqual(omnimmi.request_text(case, 1, ['making tea']), 'Next step of making tea?')

    def test_omnimmi_session_not_turn_average(self):
        class Judge:
            async def complete(self, messages):
                return "{'pred': 'yes', 'score': 5}"
        case = dict(task='sg', annotation=dict(qa=[dict(question='Q1', answer='A1'),
                                                  dict(question='Q2', answer='A2')]))
        result = asyncio.run(omnimmi.score_case(case, [dict(response='A1'), dict(response='')], Judge()))
        self.assertEqual(result['value'], 0)
        self.assertEqual(result['mean_turn_accuracy'], .5)

    def test_vispeak_interval_and_point_bounds(self):
        self.assertTrue(vispeak.in_time(5, 3))
        self.assertFalse(vispeak.in_time(2.9, 3))
        self.assertTrue(vispeak.in_time(8, [3, 6]))
        self.assertFalse(vispeak.in_time(8.1, [3, 6]))

    def test_vispeak_prior_dialogue_is_not_target_text(self):
        annotation = dict(gesture='wave', conversations=[{'from': 'human', 'value': 'Hi'},
            {'from': 'gpt', 'value': 'Hello'}, {'from': 'gpt', 'value': 'Target'}])
        prompt = vispeak.judge_prompt('Gesture_Understanding', 'Prediction', annotation)
        self.assertIn('From human: Hi', prompt)
        self.assertIn('[Reference Text]:Target', prompt)

    def test_incomplete_dialogue_run_leaves_overall_null(self):
        with TemporaryDirectory() as tmp:
            done = Path(tmp) / 'cases' / 'phostream_0' / 'result.json'
            dialogue_common.save_json(done, {
                'id': 'phostream:0',
                'task': 'session',
                'status': 'ok',
                'scores': [{'task': 'forward', 'value': 1.0, 'category': 'Correct'}],
            })
            args = SimpleNamespace(
                output=tmp, checkpoint='ckpt', model='m', judge_model='j',
                shard=0, num_shards=1, limit=None, score_only=True,
            )
            cases = [
                {'id': 'phostream:0', 'task': 'session'},
                {'id': 'phostream:1', 'task': 'session'},
            ]
            res = asyncio.run(dialogue_common.execute(
                args, 'phostream', cases, None, phostream.aggregate, requires_judge=False,
            ))
            self.assertFalse(res['complete'])
            self.assertIsNone(res['Overall'])
            self.assertEqual(res['partial_overall'], 100.0)


if __name__ == '__main__':
    unittest.main()
