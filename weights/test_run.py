"""Checks against the released weights. Run with python test_run.py."""
import unittest
from unittest.mock import patch

import numpy as np

import run


class TestPrefill(unittest.TestCase):
    def test_attention_chunks(self):
        rng = np.random.default_rng(7)
        q, k, v = [rng.standard_normal(shape) for shape in ((7, 3), (10, 3), (10, 5))]
        for causal in (False, True):
            # Three cached keys, then seven new rows. Force a partial last chunk.
            ends = range(4, 11) if causal else [10] * len(q)
            expected = [run.softmax(row @ k[:end].T / np.sqrt(3)) @ v[:end] for row, end in zip(q, ends)]
            with patch.object(run, "MAX_SCORES", 30):
                np.testing.assert_allclose(run.attend(q, k, v, causal), expected, atol=1e-13)

    def test_parity(self):
        net = run.load("parity")
        io = net["cfg"]["io"]
        for bits in ("1", "0011101", "10" * 19):
            toks = run.prompt("parity", io, bits)
            with patch.object(run, "MAX_SCORES", 100):
                gen = run.generate(net, toks)
            self.assertEqual(run.answer("parity", io, gen), run.truth("parity", toks, io))

    def test_cached_decoding(self):
        for name, n in (("checker", 4), ("hanoi", 5)):
            net = run.load(name)
            io = net["cfg"]["io"]
            toks = run.prompt(name, io, str(n))
            with patch.object(run, "MAX_SCORES", 32):
                gen = run.generate(net, toks)
            valid, goal, moves, best = run.check(name, n, io, gen)
            self.assertTrue(valid and goal)
            self.assertEqual(moves, best)


class TestSizes(unittest.TestCase):
    def test_puzzle_sizes(self):
        for name, most in (("hanoi", 20), ("checker", 40)):
            io = run.load(name)["cfg"]["io"]
            for n in (1, most):
                self.assertTrue(run.prompt(name, io, str(n)))
            for n in (-1, 0, most + 1):
                with self.assertRaisesRegex(ValueError, f"from 1 to {most}, got {n}"):
                    run.prompt(name, io, str(n))

    def test_random_sizes(self):
        for name, least, most in (("maze", 5, 128), ("graph", 2, 64), ("parity", 1, 4095), ("chains", 0, 63)):
            cfg = run.load(name)["cfg"]
            for n in (least, most):
                self.assertLessEqual(len(run.prompt(name, cfg["io"], run.random_input(name, n))), cfg["max_tokens"])
            for n in (least - 1, most + 1):
                with self.assertRaisesRegex(ValueError, f"from {least} to {most}, got {n}"):
                    run.random_input(name, n)
        with self.assertRaisesRegex(ValueError, "not hanoi"):
            run.random_input("hanoi", 3)


if __name__ == "__main__":
    unittest.main()
