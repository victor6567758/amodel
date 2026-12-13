#!/usr/bin/env python3
"""Fail unless every acceptance criterion has at least one test and all its tests pass.

Used in two places: by the agent before it opens a PR, and by CI on every PR.
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ac-file", nargs="+", required=True, help=".ac/issue-N.json file(s)")
    parser.add_argument("--results", default="ac_results.json")
    parser.add_argument("--summary-json", help="optional path to write a machine-readable summary")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: {results_path} not found - did pytest run?")
        return 2
    results: dict[str, list[str]] = json.loads(results_path.read_text())

    total = passed = 0
    missing, failing = [], []
    for ac_file in args.ac_file:
        for ac in json.loads(Path(ac_file).read_text())["acceptance_criteria"]:
            total += 1
            outcomes = results.get(ac["id"], [])
            if not outcomes:
                missing.append(ac)
            elif any(o != "passed" for o in outcomes):
                failing.append(ac)
            else:
                passed += 1

    for ac in missing:
        print(f"MISSING  {ac['id']}: {ac['text']}  (no test is marked with it)")
    for ac in failing:
        print(f"FAILING  {ac['id']}: {ac['text']}")
    print(f"Acceptance criteria satisfied: {passed}/{total}")

    if args.summary_json:
        Path(args.summary_json).write_text(
            json.dumps({"total": total, "passed": passed,
                        "missing": [a["id"] for a in missing],
                        "failing": [a["id"] for a in failing]})
        )
    return 0 if passed == total and total > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
