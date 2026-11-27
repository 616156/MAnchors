"""Custom feature matching regressions without optional models or datasets."""

from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
from anchorx.feature_mapping import (
    feature_similarity_matrix, get_image_mapping, get_word_mapping, match_features)


def original_text_scores(source, target):
    source = np.asarray(source)
    target = np.asarray(target)
    source_norms = np.linalg.norm(source, axis=1, keepdims=True)
    target_norms = np.linalg.norm(target, axis=1, keepdims=True)
    source_norms[source_norms == 0] = 1e-9
    target_norms[target_norms == 0] = 1e-9
    return np.dot(source / source_norms, (target / target_norms).T)


def original_topk(scores, top_n):
    indices = np.argsort(scores, axis=1)[:, -min(top_n, scores.shape[1]):][:, ::-1]
    return {index: row.tolist() for index, row in enumerate(indices)}


class FeatureMappingTests(unittest.TestCase):
    def test_custom_scores_use_source_rows_and_preserve_raw_batches(self):
        source = ["historical alpha", "historical beta"]
        target = [object(), object(), object()]
        scorer = mock.Mock(return_value=[[-3, -1, -2], [20, 4, 8]])
        result = match_features(source, target, top_n=2, similarity_fn=scorer,
                                source_ids=[7, 13], target_ids=[5, 8, 21])
        self.assertEqual(result, {7: [8, 21], 13: [5, 21]})
        scorer.assert_called_once()
        self.assertIs(scorer.call_args.args[0], source)
        self.assertIs(scorer.call_args.args[1], target)

    def test_default_cosine_and_tie_order_match_previous_text_implementation(self):
        source = np.array([[2, 0], [0, 0], [1, -2]], dtype=np.float32)
        target = np.array([[1, 0], [0, 3], [-1, 0], [1, 0]], dtype=np.float32)
        before_source, before_target = source.copy(), target.copy()
        expected = original_text_scores(source, target)
        actual = feature_similarity_matrix(source, target)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        self.assertEqual(actual.dtype, np.dtype(np.float64))
        self.assertEqual(match_features(source, target, top_n=3),
                         original_topk(expected, 3))
        np.testing.assert_array_equal(source, before_source)
        np.testing.assert_array_equal(target, before_target)

    def test_topk_is_limited_to_number_of_targets_and_ids_are_python_ints(self):
        result = match_features(
            ["one", "two", "three"], ["only"], top_n=99,
            similarity_fn=lambda source, target: [[1], [-2], [0]],
            source_ids=np.array([3, 8, 12]), target_ids=np.array([41]))
        self.assertEqual(result, {3: [41], 8: [41], 12: [41]})
        self.assertTrue(all(type(key) is int for key in result))
        self.assertTrue(all(type(row[0]) is int for row in result.values()))

    def test_empty_batches_do_not_call_callback(self):
        scorer = mock.Mock(side_effect=AssertionError("Unexpected scoring"))
        self.assertEqual(match_features([], ["a"], similarity_fn=scorer), {})
        self.assertEqual(
            match_features(["a", "b"], [], similarity_fn=scorer,
                           source_ids=[4, 9]), {4: [], 9: []})
        self.assertEqual(
            feature_similarity_matrix([], ["a"], similarity_fn=scorer).shape,
            (0, 1))
        self.assertEqual(
            feature_similarity_matrix(["a"], [], similarity_fn=scorer).shape,
            (1, 0))
        scorer.assert_not_called()

    def test_invalid_score_matrices_raise_clear_value_errors(self):
        invalid = [
            [[1, 2]],                  # one source row missing
            [[1, 2], [3, 4]],          # one target column missing
            [[1, 2, 3], [4]],          # ragged
            ["not a matrix", "bad"],
            [["a", "b", "c"], ["d", "e", "f"]],
            np.full((2, 3), np.nan),
            np.full((2, 3), np.inf),
            np.full((2, 3), -np.inf),
            np.ones((2, 3), dtype=complex),
            np.ones((2, 3, 1)),
        ]
        for scores in invalid:
            with self.subTest(scores=repr(scores)):
                with self.assertRaises(ValueError):
                    match_features(["a", "b"], ["x", "y", "z"],
                                   similarity_fn=lambda s, t: scores)

    def test_noncallable_callback_and_callback_exceptions_are_not_silenced(self):
        with self.assertRaises(TypeError):
            match_features([[1]], [[2]], similarity_fn=17)
        scorer = mock.Mock(side_effect=RuntimeError("custom scorer failed"))
        with self.assertRaisesRegex(RuntimeError, "custom scorer failed"):
            match_features([[1]], [[2]], similarity_fn=scorer)

    def test_invalid_default_embeddings_raise_value_errors(self):
        for source, target in [
            ([1, 2], [[1, 2]]),
            ([[1], [2, 3]], [[1]]),
            ([["word"]], [[1]]),
            ([[1, 2]], [[1, 2, 3]]),
            ([[np.nan]], [[1]]),
            ([[1]], [[np.inf]]),
            ([[1j]], [[1]]),
        ]:
            with self.subTest(source=source, target=target):
                with self.assertRaises(ValueError):
                    match_features(source, target)

    def test_invalid_topk_rejected_before_scoring(self):
        scorer = mock.Mock(return_value=[[1]])
        for top_n in (0, -1, 1.5, True, False, "1", None):
            with self.subTest(top_n=top_n):
                with self.assertRaises(ValueError):
                    match_features(["s"], ["t"], top_n=top_n,
                                   similarity_fn=scorer)
        scorer.assert_not_called()

    def test_invalid_ids_are_rejected(self):
        for options in [
            {"source_ids": [1]},
            {"target_ids": [1, 2]},
            {"source_ids": [1, 1]},
            {"source_ids": [1, True]},
            {"source_ids": [1, 2.5]},
            {"target_ids": ["label"]},
        ]:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    match_features([[1], [2]], [[1]], **options)


class TokenWithoutVector:
    def __init__(self, text):
        self.text = text

    @property
    def vector(self):
        raise AssertionError("Custom scorer must not require token vectors")


class TextMappingTests(unittest.TestCase):
    def test_custom_scoring_uses_memory_then_current_token_strings(self):
        tokenizer = mock.Mock(side_effect=lambda text: [
            TokenWithoutVector(word) for word in text.split()])
        scorer = mock.Mock(return_value=[[1, 9, 2], [8, 0, 4]])
        result = get_word_mapping(
            b"new alpha beta", b"old words", tokenizer,
            top_n=2, feature_similarity_fn=scorer)
        self.assertEqual(result, {0: [1, 2], 1: [0, 2]})
        scorer.assert_called_once_with(
            ["old", "words"], ["new", "alpha", "beta"])
        self.assertEqual(tokenizer.call_args_list,
                         [mock.call("new alpha beta"), mock.call("old words")])

    def test_default_cosine_and_topk(self):
        target = [[1, 0], [0, 1], [1, 1], [0, 0]]
        source = [[-1, 2], [3, 1]]
        tokenizer = lambda text: [
            types.SimpleNamespace(vector=np.asarray(vector))
            for vector in (target if text == "new" else source)]
        expected = original_topk(original_text_scores(source, target), 3)
        self.assertEqual(get_word_mapping("new", "old", tokenizer), expected)
        self.assertEqual(get_word_mapping(
            "new", "old", tokenizer, feature_similarity_fn=None), expected)

    def test_empty_tokens_skip_custom_scorer(self):
        tokenizer = lambda text: [TokenWithoutVector(word) for word in text.split()]
        scorer = mock.Mock(side_effect=AssertionError("Unexpected scoring"))
        self.assertEqual(get_word_mapping(
            "", "old words", tokenizer, feature_similarity_fn=scorer),
            {0: [], 1: []})
        self.assertEqual(get_word_mapping(
            "new", "", tokenizer, feature_similarity_fn=scorer), {})
        scorer.assert_not_called()


class ImageMappingTests(unittest.TestCase):
    def test_custom_scoring_receives_masked_crops_and_preserves_segment_ids(self):
        current = np.arange(1, 19).reshape(2, 3, 3)
        memory = np.arange(31, 49).reshape(2, 3, 3)
        current_seg = np.array([[2, 4, 9], [2, 9, 9]])
        memory_seg = np.array([[5, 8, 8], [5, 5, 8]])
        embedding = mock.Mock(side_effect=AssertionError(
            "Custom scorer must not load image embeddings"))
        scorer = mock.Mock(return_value=[[1, 4, 2], [7, 1, 3]])
        before_current, before_memory = current.copy(), memory.copy()
        result = get_image_mapping(
            current, memory,
            lambda img: current_seg if img is current else memory_seg,
            top_n=2, feature_similarity_fn=scorer, embedding_fn=embedding)
        self.assertEqual(result, {5: [4, 9], 8: [2, 9]})
        embedding.assert_not_called()
        scorer.assert_called_once()
        source_crops, target_crops = scorer.call_args.args
        self.assertEqual(len(source_crops), 2)
        self.assertEqual(len(target_crops), 3)
        expected_source = memory[:, :2].copy()
        expected_source[0, 1] = 0
        np.testing.assert_array_equal(source_crops[0], expected_source)
        np.testing.assert_array_equal(target_crops[0], current[:, :1])
        np.testing.assert_array_equal(target_crops[1], current[:1, 1:2])
        expected_target = current[:, 1:].copy()
        expected_target[0, 0] = 0
        np.testing.assert_array_equal(target_crops[2], expected_target)
        np.testing.assert_array_equal(current, before_current)
        np.testing.assert_array_equal(memory, before_memory)

    def test_default_image_cosine_and_topk(self):
        current = np.ones((1, 4, 3))
        memory = np.zeros((1, 2, 3))
        current_vectors = np.array([[1, 0], [0, 1], [-1, 2], [0, 0]])
        memory_vectors = np.array([[2, 1], [1, -2]])
        scores = np.array([
            [np.dot(target, source) / (
                np.linalg.norm(target) * np.linalg.norm(source) + 1e-8)
             for target in current_vectors]
            for source in memory_vectors])
        embedding = mock.Mock(side_effect=[current_vectors, memory_vectors])
        result = get_image_mapping(
            current, memory,
            lambda img: np.arange(img.shape[1]).reshape(1, -1),
            embedding_fn=embedding)
        self.assertEqual(result, original_topk(scores, 3))
        self.assertEqual(embedding.call_count, 2)

    def test_supplied_segment_maps_bypass_segmentation(self):
        current = np.ones((1, 2, 3))
        memory = np.zeros((1, 1, 3))
        segmentation = mock.Mock(side_effect=AssertionError("Unexpected segmentation"))
        self.assertEqual(get_image_mapping(
            current, memory, segmentation,
            current_segments=np.array([[7, 11]]), memory_segments=np.array([[42]]),
            feature_similarity_fn=lambda source, target: [[3, 8]]),
            {42: [11, 7]})
        segmentation.assert_not_called()

    def test_default_scoring_requires_embedding_callback(self):
        with self.assertRaisesRegex(TypeError, 'embedding_fn'):
            get_image_mapping(np.ones((1, 1, 3)), np.ones((1, 1, 3)),
                              lambda image: np.zeros((1, 1), dtype=int))

    def test_invalid_segment_maps_and_embedding_shapes_raise_value_errors(self):
        current = memory = np.ones((1, 2, 3))
        for segments in (np.zeros((2, 1), dtype=int), np.array([[0.0, 1.0]])):
            with self.subTest(segments=segments):
                with self.assertRaises(ValueError):
                    get_image_mapping(
                        current, memory, lambda image: segments,
                        feature_similarity_fn=lambda source, target: [[1]])
        embedding = mock.Mock(side_effect=[[[1, 0]], [[1, 0]]])
        with self.assertRaisesRegex(ValueError, 'one ID per feature'):
            get_image_mapping(
                current, memory, lambda image: np.array([[0, 1]]),
                embedding_fn=embedding)


if __name__ == "__main__":
    unittest.main()
