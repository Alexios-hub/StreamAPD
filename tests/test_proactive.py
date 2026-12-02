import tempfile
import unittest
import json
from pathlib import Path

from PIL import Image

from streamapd.benchmarks._ipi_frames import select
from streamapd.benchmarks._ipi_input import make_messages
from streamapd.benchmarks._proactive import ipi_scoring_text, scoring_text
from streamapd.benchmarks._spot_tasks import TaskPrompts, _route_events_to_turns
from streamapd.benchmarks.spot import VENDOR_ROOT as SPOT_VENDOR_ROOT, advance_requests, load_official_scorer
from streamapd.benchmarks.ipibench import TASK_GROUPS, VENDOR_ROOT as IPI_VENDOR_ROOT, merge_task_results
from streamapd.conversation import SYSTEM_PROMPT


def output(decision='Response', answer='', valid=False, errors=None):
    return dict(decision=decision, answer=answer, raw_content=f'</{decision}>' + answer,
                valid=valid, errors=errors if errors is not None else ['empty_response'])


class ProactiveContractsTest(unittest.TestCase):
    def test_shard_merge_rejects_missing_and_duplicate_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / 'tasks' / 'test'
            destination.mkdir(parents=True)
            first = root / 'shards' / 'shard000' / 'tasks' / 'test' / 'result.json'
            second = root / 'shards' / 'shard001' / 'tasks' / 'test' / 'result.json'
            for path in (first, second):
                path.parent.mkdir(parents=True)
            first.write_text(json.dumps([{'id': 1, 'output': 'one'}]))
            second.write_text('[]')
            expected = [{'id': 1}, {'id': 2}]
            with self.assertRaisesRegex(ValueError, 'finish all shards'):
                merge_task_results(root, destination, 'test', expected)
            second.write_text(json.dumps([{'id': 1, 'output': 'duplicate'}]))
            with self.assertRaisesRegex(ValueError, 'duplicate result ID'):
                merge_task_results(root, destination, 'test', expected)
            second.write_text(json.dumps([{'id': 2, 'output': 'two'}]))
            merge_task_results(root, destination, 'test', expected)
            self.assertEqual([row['id'] for row in json.loads((destination / 'result.json').read_text())], [1, 2])

    def test_proactive_output_mapping(self):
        state = output()
        question = [{'role': 'user', 'content': 'When it happens, output <attention>.'}]
        self.assertEqual(ipi_scoring_text(state, question, 'Repeated_Proactiveness'), '<attention>')
        self.assertEqual(scoring_text(state, 'no'), 'no')

        valid_response = output('Response', 'now', True, [])
        self.assertEqual(scoring_text(valid_response, 'no'), 'now')
        self.assertEqual(ipi_scoring_text(valid_response, question, 'Proactive_Understanding'), '<attention> now')

    def test_malformed_outputs_map_to_silence_on_spot(self):
        state = output(answer='</Response>now', errors=['additional_state_token'])
        self.assertEqual(scoring_text(state, 'no'), 'no')
        silence = output('Silence', '', True, [])
        self.assertEqual(scoring_text(silence, 'no'), 'no')

    def test_prompt_arrival_and_expiry_do_not_expose_future_requests(self):
        pending = [dict(turn_id='Q1', ask_time=1., question='first'),
                   dict(turn_id='Q2', ask_time=20., question='later question')]
        active, questions, events = [], [], []
        helper = TaskPrompts()
        advance_requests(pending, active, questions, events, helper, 'sqa', 1.)
        self.assertNotIn('later question', questions[0]['text'])
        advance_requests(pending, active, questions, events, helper, 'sqa', 20.)
        self.assertEqual([q['turn_id'] for q in active], ['Q1', 'Q2'])
        _, expired = advance_requests(pending, active, questions, events, helper, 'sqa', 121.)
        self.assertEqual([q['turn_id'] for q in expired], ['Q1'])
        self.assertEqual([q['turn_id'] for q in active], ['Q2'])

    def test_tagged_responses_preserve_turn_assignment(self):
        events = [dict(time=1., type='question', value='first', turn_id='Q1'),
                  dict(time=2., type='question', value='second', turn_id='Q2'),
                  dict(time=3., type='response', value='start', turn_id='Q1')]
        turns = _route_events_to_turns(events, [dict(ask_time=1., question='first'), dict(ask_time=2., question='second')], 'StreamAPD')
        self.assertEqual(turns[0]['StreamAPD']['response'], ['start'])
        self.assertNotIn('StreamAPD', turns[1])

    def test_ipi_frame_selection_and_history_are_causal(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for second in range(20):
                Image.new('RGB', (8, 8), (second, 0, 0)).save(folder / f'{second}.png')
            frames, frame_times = select(folder, 18.5)
            self.assertLessEqual(max(frame_times), 18.5)
            self.assertEqual(frame_times[-1], 18.)
            self.assertLessEqual(len(frames), 16)
            question = 'Notify with <attention> or <silence>.'
            official = [dict(role='user', content=frames + [dict(type='text', text=question)])]
            history = [dict(time=17., frame_end=17., raw_content='</Silence>'),
                       dict(time=19., frame_end=19., raw_content='</Response>later')]
            rendered, obs_time, frame_end = make_messages(official, [dict(t=0., text=question)], history, SYSTEM_PROMPT)
            text = str(rendered)
            self.assertEqual(obs_time, 18.)
            self.assertEqual(frame_end, 18.)
            self.assertNotIn('later', text)
            self.assertNotIn(question, text)
            self.assertIn('Notify with </Response> or </Silence>.', text)

    def test_bundled_official_spot_and_ipibench_modules(self):
        scorer, judge_module = load_official_scorer(SPOT_VENDOR_ROOT)
        self.assertTrue(callable(scorer.score))
        self.assertTrue(callable(judge_module.build_prompt))
        for group, tasks in TASK_GROUPS.items():
            for task in tasks:
                self.assertTrue((IPI_VENDOR_ROOT / 'Src/Qwen3_VL_8B' / group / f'{task}.py').is_file())
                self.assertTrue((IPI_VENDOR_ROOT / 'Evaluate' / group / f'{task}.py').is_file())


if __name__ == '__main__':
    unittest.main()
