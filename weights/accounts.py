"""Find the top parent of every account in a company hierarchy with the released `chains` network.

  python accounts.py accounts.csv          (one "account,parent" per line; no parent for a company of its own)

A chain of parents is a chain of assignments. With the accounts numbered from 1, a company of its own is "x5 = 5" and a
subsidiary is "x9 = x5 + 0", so "? x9" gives 5, its top parent. A parent that is not in the list is "x0 = 0", and parents
that form a loop never reach a number, which the network also answers with 0.
Each answer is checked by following the parents in Python, which also says why there is no top parent.
"""
import csv
import sys

import run

MAX_ACCOUNTS = 63       # the network's 64 variables, without 0


def read(lines):
    """{account: parent, or "" for none}, in the order of the file."""
    parents = {}
    for i, row in enumerate(csv.reader(lines), 1):
        row = [cell.strip() for cell in row]
        if not any(row):
            continue
        if len(row) > 2 or not row[0]:
            raise ValueError(f"line {i}: write account,parent")
        if row[0] in parents:
            raise ValueError(f"line {i}: {row[0]} is listed twice")
        parents[row[0]] = row[1] if len(row) == 2 else ""
    if not 0 < len(parents) <= MAX_ACCOUNTS:
        raise ValueError(f"{len(parents)} accounts; the network has room for 1 to {MAX_ACCOUNTS}")
    return parents


def top_parents(parents, net=None):
    """{account: its top parent, or None}, one question to the network for each account."""
    net = net or run.load("chains")
    io, names = net["cfg"]["io"], [None, *parents]
    number = {name: i for i, name in enumerate(names)}
    facts = [[0, io["lit"], 0]] + [[number[a], number.get(p, 0), 0] if p else [number[a], io["lit"], number[a]]
                                   for a, p in parents.items()]
    answers = (run.generate(net, facts + [[io["query"], number[a], 0]])[0] for a in parents)
    return {a: names[x] if x < len(names) else x for a, x in zip(parents, answers)}


def follow(parents, account):
    """(top parent, "") or (None, the reason), without the network."""
    seen = []
    while parents[account]:
        seen.append(account)
        account = parents[account]
        if account in seen:
            return None, "its parents form a loop: " + " > ".join([*seen[seen.index(account):], account])
        if account not in parents:
            return None, f"the parent {account} is not in the list"
    return account, ""


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
            parents = read(f)
    except (OSError, ValueError) as e:
        sys.exit(f"{sys.argv[1]}: {e}")
    tops, right = top_parents(parents), 0
    for account, top in tops.items():
        want, why = follow(parents, account)
        right += top == want
        print(f"{account}: {top or 'no top parent'}" + (f" ({why})" if why else ""))
    print(f"check: following the parents gives the same answer for {right} of {len(tops)} accounts")


if __name__ == "__main__":
    main()
