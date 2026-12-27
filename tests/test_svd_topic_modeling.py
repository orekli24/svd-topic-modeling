import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from svd_topic_modeling import (
    build_tfidf_matrix,
    eigen_decomposition_top_k,
    load_corpus,
    power_iteration,
    reconstruction_error,
    svd_from_scratch,
    tokenize,
)


ROOT = Path(__file__).resolve().parents[1]


class PreprocessingTests(unittest.TestCase):
    def test_tokenizer(self):
        self.assertEqual(tokenize("The MATRIX, and algorithms! 2026."), ["matrix", "algorithms"])

    def test_corpus_order_and_limit(self):
        docs, labels, filenames = load_corpus(ROOT / "examples/corpus", 2)
        self.assertEqual(len(docs), 6)
        self.assertEqual(labels, sorted(labels))
        self.assertEqual(filenames[0], "computing/01.txt")

    def test_tfidf_values_and_normalization(self):
        a, vocab = build_tfidf_matrix([["dog", "dog", "cat"], ["dog", "bird"]], min_df=1)
        self.assertEqual(vocab, ["bird", "cat", "dog"])
        self.assertEqual(a.shape, (3, 2))
        idf = np.log(3 / 2) + 1
        expected = np.array([[0, idf / 2], [idf / 3, 0], [2 / 3, 1 / 2]])
        expected /= np.linalg.norm(expected, axis=0)
        np.testing.assert_allclose(a, expected, atol=1e-12)

    def test_min_document_frequency(self):
        a, vocab = build_tfidf_matrix([["dog", "cat"], ["dog", "bird"]], min_df=2)
        self.assertEqual(vocab, ["dog"])
        np.testing.assert_allclose(a, [[1, 1]])


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[4., 1., 0.], [1., 2., 0.], [0., 0., 1.], [2., 0., 0.]])

    def test_power_method(self):
        b = np.diag([10., 4., 1.])
        lam, v = power_iteration(b)
        self.assertAlmostEqual(lam, 10., places=7)
        np.testing.assert_allclose(b @ v, lam * v, atol=1e-3)

    def test_top_k_eigenpairs(self):
        values, vectors = eigen_decomposition_top_k(self.a.T @ self.a, 3, verbose=False)
        reference = np.linalg.eigvalsh(self.a.T @ self.a)[::-1]
        np.testing.assert_allclose(values, reference, atol=1e-5)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-10)

    def test_svd_values_and_reconstruction(self):
        u, sigma, vt = svd_from_scratch(self.a, 3, verbose=False)
        reference = np.linalg.svd(self.a, compute_uv=False)
        np.testing.assert_allclose(sigma, reference, atol=1e-5)
        np.testing.assert_allclose(u @ np.diag(sigma) @ vt, self.a, atol=1e-8)
        np.testing.assert_allclose(u.T @ u, np.eye(3), atol=1e-4)
        np.testing.assert_allclose(vt @ vt.T, np.eye(3), atol=1e-10)

    def test_rank_error_decreases(self):
        u, sigma, vt = svd_from_scratch(self.a, 3, verbose=False)
        errors = [reconstruction_error(self.a, u, sigma, vt, rank) for rank in (1, 2, 3)]
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[2], 1e-8)


class CliTests(unittest.TestCase):
    def test_example_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([
                sys.executable, str(ROOT / "svd_topic_modeling.py"),
                "--data_path", str(ROOT / "examples/corpus"),
                "--output_path", tmp, "--max_docs", "3", "--k_svd", "3",
                "--validate"
            ], capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertIn("max |sigma_ours - sigma_numpy|", result.stdout)
            for file in ("tfidf_matrix.npy", "singular_value_decay.png", "reconstruction_errors.png",
                         "reconstruction_errors.txt", "document_embeddings_2D.png", "topic_terms/topic_1_terms.txt"):
                self.assertGreater((Path(tmp) / file).stat().st_size, 0)
            self.assertEqual(np.load(Path(tmp) / "tfidf_matrix.npy").shape[1], 9)

    def test_invalid_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([
                sys.executable, str(ROOT / "svd_topic_modeling.py"),
                "--data_path", str(ROOT / "examples/corpus"),
                "--output_path", tmp, "--k_svd", "1"
            ], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--k_svd must be at least 2", result.stderr)


if __name__ == "__main__":
    unittest.main()
