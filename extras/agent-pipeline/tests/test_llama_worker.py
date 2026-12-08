import unittest
from unittest.mock import patch

from emo_pipeline.demo.llama_worker import completion_request, normalize_response, LocalModel
from emo_pipeline.demo.model import validate_model_selection, Worker


class LlamaWorkerTests(unittest.TestCase):
    def test_public_baseline_does_not_claim_team_checkpoint_confirmation(self):
        config = {'model_source': 'public_baseline',
                  'checkpoint': 'allenai/OLMoE-1B-7B-0924-Instruct-GGUF',
                  'quantization': 'Q4_K_M', 'selection_basis': 'User approved public OLMoE'}
        validate_model_selection(config)
        with self.assertRaises(ValueError):
            validate_model_selection({**config, 'checkpoint': 'another-model'})
        with self.assertRaises(ValueError):
            validate_model_selection({'confirmed_by_training_team': False})

    def test_bos_context_and_fresh_cache(self):
        payload = completion_request([50279, 12], 32, 2048, 17)
        self.assertIs(payload['cache_prompt'], False)
        self.assertEqual(payload['temperature'], 0)
        self.assertEqual(payload['prompt'][0], 50279)
        for tokens in ([12], [50279, 12, 50279]):
            with self.assertRaisesRegex(ValueError, 'BOS'):
                completion_request(tokens, 32, 2048, 17)
        with self.assertRaisesRegex(ValueError, 'Context budget exceeded'):
            completion_request([50279] + [12] * 2000, 512, 2048, 17)

    def test_actual_counts_and_incomplete_outputs_preserved(self):
        raw = {'content': 'unfinished code', 'stop_type': 'limit', 'timings': {'predicted_n': 768}}
        result = normalize_response(raw, 'exact prompt', [50279, 1], 1.5)
        self.assertEqual(result['finish_reason'], 'length')
        self.assertEqual(result['text'], raw['content'])
        self.assertEqual(result['output_tokens'], 768)
        self.assertEqual(result['raw_response'], raw)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            normalize_response({**raw, 'truncated': True}, 'prompt', [50279], 1)
        with self.assertRaisesRegex(ValueError, 'stopping reason'):
            normalize_response({**raw, 'stop_type': 'unknown'}, 'prompt', [50279], 1)

    def test_checksum_rejected_before_launch(self):
        config = {'model_source': 'public_baseline',
                  'checkpoint': 'allenai/OLMoE-1B-7B-0924-Instruct-GGUF',
                  'quantization': 'Q4_K_M', 'selection_basis': 'approved',
                  'loading': {'binary': '/tmp/server', 'model_file': '/tmp/model', 'model_sha256': 'expected'},
                  'formatting': {'template_file': '/tmp/template'}}
        with patch('emo_pipeline.demo.llama_worker.digest', return_value='incorrect'), patch('subprocess.Popen') as launch:
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                LocalModel().load(config)
            launch.assert_not_called()

    def test_runtime_errors_propagate_without_fallback(self):
        worker = Worker.__new__(Worker)
        with patch.object(worker, 'request', side_effect=TimeoutError('generation timed out')):
            with self.assertRaises(TimeoutError):
                worker.generate('planner', 'prompt')


if __name__ == '__main__':
    unittest.main()
