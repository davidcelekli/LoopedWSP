"""Checks of accounts.py against the released chains network. Run with python test_accounts.py."""
import contextlib
import io
import os
import random
import tempfile
import unittest
from unittest.mock import patch

import accounts


def tops(text, net=None):
    return accounts.top_parents(accounts.read(text.split("\n")), net)


class TestAccounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = accounts.run.load("chains")

    def test_top_parents(self):
        self.assertEqual(tops("Acme UK,Acme Europe\nAcme\nAcme Europe,Acme\nGlobex,\nGlobex Labs , Globex", self.net),
                         {"Acme UK": "Acme", "Acme": "Acme", "Acme Europe": "Acme", "Globex": "Globex",
                          "Globex Labs": "Globex"})

    def test_no_top_parent(self):
        text = "Branch,Sold Co\nDesk,Branch\nNorth,South\nSouth,North\nEast,North\nSelf,Self\nAcme"
        self.assertEqual(tops(text, self.net), {**dict.fromkeys(("Branch", "Desk", "North", "South", "East", "Self")),
                                                "Acme": "Acme"})
        few = "Acme UK,Acme Europe\nAcme Europe,Acme\nAcme\nBranch,Sold Co"     # an unset variable would read as Acme here
        self.assertEqual(tops(few, self.net), {**dict.fromkeys(("Acme UK", "Acme Europe", "Acme"), "Acme"), "Branch": None})
        parents = accounts.read(text.split("\n"))
        self.assertEqual(accounts.follow(parents, "Desk"), (None, "the parent Sold Co is not in the list"))
        self.assertEqual(accounts.follow(parents, "East"), (None, "its parents form a loop: North > South > North"))

    def test_longest_chain(self):
        n = accounts.MAX_ACCOUNTS
        for order in (range(n), reversed(range(n))):
            text = "\n".join(f"a{i},a{i + 1}" if i < n - 1 else f"a{i}" for i in order)
            self.assertEqual(set(tops(text, self.net).values()), {f"a{n - 1}"})

    def test_random_hierarchies(self):
        rng, none = random.Random(4), 0
        for _ in range(12):
            names = [f"c{i}" for i in range(rng.randint(2, 40))]
            parents = {a: rng.choice(["", "gone", *names, *names]) for a in names}
            want = {a: accounts.follow(parents, a)[0] for a in names}
            none += list(want.values()).count(None)
            self.assertEqual(accounts.top_parents(parents, self.net), want)
        self.assertGreater(none, 20)

    def test_input_errors(self):
        for text, why in (("a\na", "line 2: a is listed twice"), ("a,b,c", "line 1"), (",b", "line 1"), ("", "0 accounts"),
                          ("\n".join(f"a{i}" for i in range(64)), "64 accounts")):
            with self.assertRaisesRegex(ValueError, why):
                accounts.read(text.split("\n"))

    def test_command(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "accounts.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("Acme UK,Acme\nAcme\nBranch,Sold Co\n")
            for wrong in (False, True):
                out = io.StringIO()
                with patch.object(accounts.sys, "argv", ["accounts.py", path]), contextlib.redirect_stdout(out), \
                        patch.object(accounts, "top_parents", return_value={"Acme UK": "Acme", "Acme": "Acme", "Branch": None}
                                     if not wrong else {"Acme UK": "Branch", "Acme": "Acme", "Branch": None}):
                    accounts.main()
                self.assertIn(f"for {2 if wrong else 3} of 3 accounts", out.getvalue())
                self.assertIn("Branch: no top parent (the parent Sold Co is not in the list)", out.getvalue())


if __name__ == "__main__":
    unittest.main()
