import unittest

from streamapd.conversation import build_messages
from streamapd.protocol import parse_output, state_token_ids


class Token:
    special = True


class Tokenizer:
    eos_token_id = 0
    unk_token_id = None
    added_tokens_decoder = {1: Token(), 2: Token()}
    vocab = {0: '<eos>', 1: '</Silence>', 2: '</Response>', 3: 'now', 4: '<attention>'}

    def encode(self, text, **kwargs):
        return [{v: k for k, v in self.vocab.items()}[text]]

    def decode(self, ids, **kwargs):
        return ''.join(self.vocab[i] for i in ids)


class ProtocolTest(unittest.TestCase):
    def test_empty_response_body_is_invalid(self):
        result = parse_output(Tokenizer(), [2, 0], '</Response><eos>')
        self.assertEqual(result['answer'], '')
        self.assertEqual(result['errors'], ['empty_response'])
        self.assertFalse(result['valid'])

    def test_extra_state_token_remains_in_body(self):
        result = parse_output(Tokenizer(), [2, 2, 3, 0], '</Response></Response>now<eos>')
        self.assertEqual(result['answer'], '</Response>now')
        self.assertEqual(result['errors'], ['additional_state_token'])
        self.assertEqual(result['decision'], 'Response')

    def test_silence_with_answer_is_invalid(self):
        result = parse_output(Tokenizer(), [1, 3, 0], '</Silence>now<eos>')
        self.assertEqual(result['errors'], ['non_response_body'])

    def test_valid_response_and_terminal_eos(self):
        result = parse_output(Tokenizer(), [2, 4, 0], '</Response><attention><eos>')
        self.assertTrue(result['valid'])
        self.assertEqual(result['raw_content'], '</Response><attention>')
        self.assertEqual(state_token_ids(Tokenizer()), {'Silence': 1, 'Response': 2})

    def test_partial_generation_stays_truncated(self):
        result = parse_output(Tokenizer(), [2, 3], '</Response>now', 'length')
        self.assertFalse(result['valid'])
        self.assertEqual(result['answer'], 'now')
        self.assertEqual(result['errors'], ['truncated'])


class ConversationTest(unittest.TestCase):
    def test_history_survives_visual_window(self):
        messages = build_messages(
            [{'time': 65., 'pts': 65, 'path': 'frame65.png'},
             {'time': 66., 'pts': 66, 'path': 'frame66.png'}], [65., 66.],
            [{'time': 1., 'text': 'Tell me whenever the phone rings.'},
             {'time': 66., 'text': 'Now watch the door instead.'}],
            [{'time': 2., 'raw_content': '</Response>The phone is ringing.'}])
        self.assertEqual(messages[2]['content'], '</Response>The phone is ringing.')
        self.assertEqual(messages[-2]['content'], '</Silence>')
        self.assertEqual(messages[-1]['content'][-1]['text'],
                         '\n<66.0 seconds> Now watch the door instead.\n')

    def test_same_timestamp_sequential_requests(self):
        messages = build_messages([{'time': 10., 'path': '10.png'}], [10.],
            [{'time': 10., 'text': 'What is the color?'},
             {'time': 10., 'text': 'Has it changed?'}],
            [{'time': 10., 'raw_content': '</Response>Red.'}], sequential_questions=True)
        self.assertEqual([m['role'] for m in messages], ['system', 'user', 'assistant', 'user'])
        self.assertIn('Has it changed?', messages[-1]['content'][0]['text'])

    def test_future_question_is_not_visible(self):
        with self.assertRaises(ValueError):
            build_messages([{'time': 1., 'path': '1.png'}], [1.],
                           [{'time': 2., 'text': 'Future question'}], [])


if __name__ == '__main__':
    unittest.main()
