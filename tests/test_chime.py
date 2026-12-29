import threading
import time
import unittest
from unittest.mock import patch, MagicMock
import pytest
from dreams_app.core.chime_classifier import chime_score_map
from dreams_app.core.sentiment import SentimentAnalyzer

class TestChimeAnalysis(unittest.TestCase):

    def setUp(self):
        # Create a fresh analyzer for each test to avoid cross-test contamination
        self.analyzer = SentimentAnalyzer()

    @patch('dreams_app.core.sentiment.pipeline')
    def test_get_chime_category_success(self, mock_pipeline):
        # Mock the pipeline return value
        mock_classifier = MagicMock()
        mock_classifier.return_value = [[
            {'label': 'Hope', 'score': 0.95},
            {'label': 'Connectedness', 'score': 0.02},
            {'label': 'Identity', 'score': 0.01},
            {'label': 'Meaning', 'score': 0.01},
            {'label': 'Empowerment', 'score': 0.01}
        ]]
        mock_pipeline.return_value = mock_classifier
        
        text = "I feel hopeful about the future."
        result = self.analyzer.analyze_chime(text)
        
        self.assertEqual(result['label'], 'Hope')
        self.assertEqual(result['score'], 0.95)
    
    @patch('dreams_app.core.sentiment.pipeline')
    def test_chime_result_keeps_the_full_score_distribution(self, mock_pipeline):
        mock_pipeline.return_value = MagicMock(return_value=[[
            {'label': 'Hope', 'score': 0.6},
            {'label': 'Connectedness', 'score': 0.3},
            {'label': 'Identity', 'score': 0.05},
            {'label': 'Meaning', 'score': 0.03},
            {'label': 'Empowerment', 'score': 0.02},
        ]])

        result = self.analyzer.analyze_chime("I feel hopeful and close to my family.")

        self.assertEqual(result['label'], 'Hope')
        self.assertEqual(result['score'], 0.6)
        self.assertEqual(result['scores'], {
            'Hope': 0.6, 'Connectedness': 0.3, 'Identity': 0.05,
            'Meaning': 0.03, 'Empowerment': 0.02,
        })

    @patch('dreams_app.core.sentiment.pipeline')
    def test_get_chime_category_empty(self, mock_pipeline):
        result = self.analyzer.analyze_chime("")
        self.assertEqual(result['label'], 'Uncategorized')
        self.assertEqual(result['score'], 0.0)

    @patch('dreams_app.core.sentiment.pipeline')
    def test_get_chime_category_model_fail(self, mock_pipeline):
        # Simulate import error or download fail
        mock_pipeline.side_effect = Exception("Model not found")
        
        result = self.analyzer.analyze_chime("some text")
        
        self.assertEqual(result['label'], 'Uncategorized')
        self.assertEqual(result['score'], 0.0)

    @patch('dreams_app.core.sentiment.pipeline')
    def test_chime_cuts_long_captions(self, mock_pipeline):
        self.analyzer.analyze_chime("I feel hopeful.")

        classifier = mock_pipeline.return_value
        self.assertTrue(classifier.call_args.kwargs['truncation'])

    def test_sentiment_cuts_long_captions(self):
        torch = pytest.importorskip("torch")
        tokenizer = MagicMock(return_value={})
        config = MagicMock(id2label={0: 'negative', 1: 'neutral', 2: 'positive'})
        model = MagicMock()
        model.return_value.logits = torch.tensor([[0.1, 0.2, 0.7]])

        with patch.object(self.analyzer, 'get_sentiment_models', return_value=(tokenizer, config, model)):
            self.analyzer.get_sentiment("I feel hopeful.")

        self.assertTrue(tokenizer.call_args.kwargs['truncation'])
        self.assertEqual(tokenizer.call_args.kwargs['max_length'], 512)

    def test_get_sentiment_models_loads_once_under_concurrency(self):
        fake_tokenizer = MagicMock(name="tokenizer")
        fake_config = MagicMock(name="config")
        fake_model = MagicMock(name="model")

        def slow_model_load(_name):
            time.sleep(0.02)
            return fake_model

        with patch('dreams_app.core.sentiment.AutoTokenizer') as mock_tok, \
             patch('dreams_app.core.sentiment.AutoConfig') as mock_cfg, \
             patch('dreams_app.core.sentiment.AutoModelForSequenceClassification') as mock_mod:
            mock_tok.from_pretrained.return_value = fake_tokenizer
            mock_cfg.from_pretrained.return_value = fake_config
            mock_mod.from_pretrained.side_effect = slow_model_load

            results = []
            barrier = threading.Barrier(4)

            def worker():
                barrier.wait()
                results.append(self.analyzer.get_sentiment_models("test-sentiment-model"))

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        self.assertEqual(mock_tok.from_pretrained.call_count, 1)
        self.assertEqual(mock_cfg.from_pretrained.call_count, 1)
        self.assertEqual(mock_mod.from_pretrained.call_count, 1)
        self.assertEqual(len(results), 4)
        for result in results:
            self.assertEqual(result, (fake_tokenizer, fake_config, fake_model))

    def test_get_sentiment_models_keeps_state_clean_on_load_failure(self):
        with patch('dreams_app.core.sentiment.AutoTokenizer') as mock_tok, \
             patch('dreams_app.core.sentiment.AutoConfig') as mock_cfg, \
             patch('dreams_app.core.sentiment.AutoModelForSequenceClassification') as mock_mod:
            mock_tok.from_pretrained.return_value = MagicMock()
            mock_cfg.from_pretrained.return_value = MagicMock()
            mock_mod.from_pretrained.side_effect = RuntimeError("download failed")

            with self.assertRaises(RuntimeError):
                self.analyzer.get_sentiment_models("broken-model")

        self.assertIsNone(self.analyzer._sentiment_model)
        self.assertIsNone(self.analyzer._sentiment_model_name)

class TestChimeScoreMap(unittest.TestCase):

    def test_flat_and_nested_outputs_give_the_same_map(self):
        flat = [{'label': 'Hope', 'score': 0.7}, {'label': 'Meaning', 'score': 0.3}]

        self.assertEqual(chime_score_map(flat), {'Hope': 0.7, 'Meaning': 0.3})
        self.assertEqual(chime_score_map([flat]), {'Hope': 0.7, 'Meaning': 0.3})

    def test_unknown_labels_and_bad_items_are_ignored(self):
        results = [
            {'label': 'Hope', 'score': 0.5},
            {'label': 'LABEL_7', 'score': 0.4},
            {'label': 'Identity', 'score': 'not a number'},
            {'label': 'Meaning'},
            'junk',
        ]

        self.assertEqual(chime_score_map(results), {'Hope': 0.5})

    def test_nothing_usable_gives_an_empty_map(self):
        self.assertEqual(chime_score_map([]), {})
        self.assertEqual(chime_score_map(None), {})
        self.assertEqual(chime_score_map([[]]), {})
