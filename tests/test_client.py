import json
import unittest

import httpx
from PIL import Image

from streamapd.client import StreamAPDClient
from test_protocol import Tokenizer


class ClientTest(unittest.IsolatedAsyncioTestCase):
    async def test_transport_preserves_control_tokens_and_images(self):
        requests = []

        def handler(request):
            payload = json.loads(request.content)
            requests.append(payload)
            return httpx.Response(200, json={
                'choices': [{'token_ids': [2, 3, 0], 'finish_reason': 'stop',
                             'message': {'content': '</Response>now<eos>'}}],
                'usage': {'prompt_tokens': 23, 'completion_tokens': 3}})

        client = StreamAPDClient('unused', tokenizer=Tokenizer())
        await client.http.aclose()
        client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                        base_url='http://localhost/v1/')
        try:
            result = await client.generate([{'role': 'user', 'content': [
                {'type': 'text', 'text': '<1.0 seconds>'},
                {'type': 'image', 'image': Image.new('RGB', (8, 8)), 'time': 1.0}]}])
        finally:
            await client.close()
        self.assertEqual(result['answer'], 'now')
        self.assertFalse(requests[0]['skip_special_tokens'])
        self.assertFalse(requests[0]['chat_template_kwargs']['enable_thinking'])
        self.assertTrue(requests[0]['return_token_ids'])
        self.assertTrue(requests[0]['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,'))


if __name__ == '__main__':
    unittest.main()
