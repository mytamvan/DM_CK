"""Kiểm thử FreeSpan bằng liệt kê độc lập và dữ liệu Online Retail."""

import random
import unittest
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from freespan import (
    build_f_list,
    load_item_map,
    load_spmf,
    mine_freespan,
    project_database,
    resolve_min_support,
    result_rows,
    support_count,
)

ROOT = Path(__file__).resolve().parents[1]


def database_from_rows(rows):
    return tuple(tuple(frozenset(group) for group in row) for row in rows)


def exhaustive_patterns(database, min_count, max_length=None):
    """Chọn một tập con từ mỗi hóa đơn rồi gộp mẫu theo SID."""
    counts = Counter()
    for sequence in database:
        choices = [
            [
                subset
                for length in range(len(event) + 1)
                for subset in combinations(sorted(event), length)
            ]
            for event in sequence
        ]
        patterns = {tuple(group for group in combination if group) for combination in product(*choices)}
        counts.update(
            pattern for pattern in patterns
            if pattern and (max_length is None or sum(map(len, pattern)) <= max_length)
        )
    return {pattern: count for pattern, count in counts.items() if count >= min_count}


class FreeSpanTests(unittest.TestCase):
    def test_min_support_count_and_ratio(self):
        self.assertEqual(resolve_min_support(44, 4334), 44)
        self.assertEqual(resolve_min_support(0.01, 4334), 44)
        self.assertEqual(resolve_min_support("1%", 4334), 44)
        self.assertEqual(resolve_min_support("5%", 4334), 217)
        self.assertEqual(resolve_min_support("100%", 4), 4)
        for invalid in (0, -1, True, 2.0, float("nan"), "0%", "101%", "five%"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    resolve_min_support(invalid, 4)
        with self.assertRaises(ValueError):
            resolve_min_support("5%", 0)

    def test_spmf_parser_and_errors(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sequences.txt"
            path.write_text("\ufeff# comment\r\n1 2 -1 3 -1 -2\r\n\r\n1 -1 -2\r\n", encoding="utf-8")
            expected = database_from_rows([[[1, 2], [3]], [[1]]])
            self.assertEqual(load_spmf(path), expected)
            for bad_line in ("1 -2", "1 -1 -1 -2", "1 1 -1 -2", "1 -1 -2 2 -1 -2", "X -1 -2"):
                with self.subTest(bad_line=bad_line):
                    path.write_text(f"# comment\n{bad_line}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "dòng 2"):
                        load_spmf(path)

    def test_f_list_and_projection(self):
        database = database_from_rows([
            [[1, 2], [3], [1], [3]],
            [[1], [2], [3]],
            [[2, 3]],
        ])
        self.assertEqual(build_f_list(database, 2), ((2, 3), (3, 3), (1, 2)))
        self.assertEqual(project_database(database, ((1, 2),)), (0,))
        self.assertEqual(project_database(database, ((1,), (2,))), (1,))
        self.assertEqual(project_database(database, ((1,), (3,)), (0, 0, 2)), (0,))
        self.assertEqual(support_count(database, ((3,),)), 3)
        self.assertEqual(support_count(database, ((1,), (3,))), 2)

    def test_same_itemset_and_ordered_repeated_events(self):
        database = database_from_rows([
            [[1, 2], [3], [1]],
            [[1, 2], [3], [1]],
            [[1], [2], [3], [1]],
        ])
        result = mine_freespan(database, 2)
        self.assertEqual(result.patterns[((1, 2),)], 2)
        self.assertNotIn(((1,), (2,)), result.patterns)
        self.assertEqual(result.patterns[((1,), (3,), (1,))], 3)
        self.assertEqual(result.patterns[((1, 2), (3,), (1,))], 2)
        self.assertEqual(result.patterns, exhaustive_patterns(database, 2))
        self.assertEqual(mine_freespan(database, 4).patterns, {})
        with self.assertRaises(ValueError):
            mine_freespan(database, 1, max_length=0)

    def test_original_paper_table_one(self):
        rows = [
            ["bd", "c", "b", "ac"],
            ["bf", "ce", "b", "fg"],
            ["ah", "bf", "a", "b", "f"],
            ["be", "ce", "d"],
            ["a", "bd", "b", "c", "b", "ade"],
        ]
        database = database_from_rows([[map(ord, event) for event in row] for row in rows])
        result = mine_freespan(database, 2)
        self.assertEqual(len(result.patterns), 53)
        self.assertEqual(result.patterns, exhaustive_patterns(database, 2))

    def test_random_databases_against_exhaustive_enumeration(self):
        rng = random.Random(2026)
        for trial in range(300):
            database = database_from_rows([
                [
                    [item for item in range(1, 5) if rng.random() < 0.45] or [rng.randrange(1, 5)]
                    for _ in range(rng.randrange(1, 5))
                ]
                for _ in range(rng.randrange(1, 7))
            ])
            min_count = rng.randrange(1, len(database) + 2)
            max_length = rng.choice((None, None, 1, 2, 3, 4, 5))
            with self.subTest(trial=trial, min_count=min_count, max_length=max_length):
                result = mine_freespan(database, min_count, max_length)
                self.assertEqual(result.patterns, exhaustive_patterns(database, min_count, max_length))

    def test_online_retail(self):
        database = load_spmf(ROOT / "Data" / "sequence_db.txt")
        item_map = load_item_map(ROOT / "Data" / "item_map.csv")
        self.assertEqual(len(database), 4334)
        self.assertEqual(sum(map(len, database)), 18402)
        self.assertEqual({item for seq in database for event in seq for item in event}, item_map.keys())

        result = mine_freespan(database, "5%")
        self.assertEqual(result.min_count, 217)
        self.assertEqual(result.f_list, build_f_list(database, 217))
        lengths = Counter(sum(map(len, pattern)) for pattern in result.patterns)
        self.assertEqual(lengths, {1: 264, 2: 47, 3: 2})

        # Đếm độc lập từng mẫu bằng phép so khớp itemset lần lượt trên dữ liệu gốc.
        for pattern, count in result.patterns.items():
            with self.subTest(pattern=pattern):
                self.assertEqual(count, support_count(database, pattern))
        top = next(iter(result_rows(result, item_map)))
        self.assertEqual(top["support_count"], 881)
        self.assertEqual(top["products"][0][0][0], "22423")


if __name__ == "__main__":
    unittest.main()
