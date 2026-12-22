import unittest

from score import norm_calls
from src.common import augment_train, messages, parse_calls, read_jsonl


class FormatTests(unittest.TestCase):
    def test_parser_preserves_argument_types(self):
        calls = parse_calls('[{"name":"f","arguments":{"s":"5","n":5,"b":true}}]')
        self.assertIsInstance(calls[0]['arguments']['s'], str)
        self.assertIsInstance(calls[0]['arguments']['n'], int)
        self.assertIs(calls[0]['arguments']['b'], True)
        self.assertNotEqual(norm_calls(calls), norm_calls([{'name': 'f', 'arguments': {'s': 5, 'n': 5, 'b': True}}]))

    def test_invalid_predictions_stay_invalid(self):
        for value in ('not json', '{}', '[1]', '[{"name":"f","arguments":"x"}]'):
            self.assertIsNone(parse_calls(value))
        self.assertEqual(parse_calls('[]'), [])

    def test_prompt_does_not_contain_target_answers(self):
        row = {'query': 'user request', 'tools': [], 'answers': [{'name': 'hidden_gold_function', 'arguments': {}}]}
        self.assertNotIn('hidden_gold_function', str(messages(row)))

    def test_no_tool_augmentation_is_traceable_to_train(self):
        source = read_jsonl('data/train.jsonl')
        combined, provenance = augment_train(source)
        originals = {row['id']: row for row in source}
        augmented = {row['id']: row for row in combined}
        self.assertEqual(len(provenance), 1250)
        self.assertEqual(len(augmented), len(source) + len(provenance))
        for item in provenance:
            old, new = originals[item['source_id']], augmented[item['id']]
            names = {call['name'] for call in old['answers']}
            self.assertEqual(new['query'], old['query'])
            self.assertEqual(new['answers'], [])
            self.assertTrue(new['tools'])
            self.assertEqual(new['tools'], [tool for tool in old['tools'] if tool['name'] not in names])
            self.assertFalse(names & {tool['name'] for tool in new['tools']})
            self.assertEqual(sorted(names), item['removed_functions'])


if __name__ == '__main__':
    unittest.main()
