from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path

Itemset = frozenset[int]
Sequence = tuple[Itemset, ...]
Database = tuple[Sequence, ...]
Pattern = tuple[tuple[int, ...], ...]
Projection = dict[int, tuple[int, ...]]
MinSupport = int | float | str


@dataclass(frozen=True)
class MiningResult:
    sequence_count: int
    min_count: int
    f_list: tuple[tuple[int, int], ...]
    patterns: dict[Pattern, int]


def load_spmf(path: str | Path) -> Database:
    """Đọc SPMF: ID dương, -1 kết thúc itemset, -2 kết thúc chuỗi."""
    database = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith(("#", "%", "@")):
                continue
            try:
                tokens = [int(token) for token in line.split()]
                if tokens[-2:] != [-1, -2]:
                    raise ValueError("chuỗi phải kết thúc bằng -1 -2")
                sequence = []
                itemset = set()
                for token in tokens[:-1]:
                    if token == -1 and itemset:
                        sequence.append(frozenset(itemset))
                        itemset.clear()
                    elif token <= 0 or token in itemset:
                        raise ValueError(f"ID hoặc dấu phân cách không hợp lệ ({token})")
                    else:
                        itemset.add(token)
                database.append(tuple(sequence))
            except ValueError as exc:
                raise ValueError(f"{path}, dòng {line_number}: {exc}") from exc
    return tuple(database)


def load_item_map(path: str | Path) -> dict[int, tuple[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"item_id", "StockCode", "Description"} <= set(rows.fieldnames or ()):
            raise ValueError("CSV cần các cột item_id, StockCode và Description")
        mapping = {}
        for row in rows:
            item_id = int(row["item_id"])
            if item_id <= 0 or item_id in mapping:
                raise ValueError(f"item_id không hợp lệ hoặc bị lặp: {item_id}")
            mapping[item_id] = (row["StockCode"], row["Description"])
    return mapping


def resolve_min_support(min_support: MinSupport, sequence_count: int) -> int:
    if type(sequence_count) is not int or sequence_count < 1:
        raise ValueError("Cơ sở dữ liệu phải có ít nhất một chuỗi")
    if type(min_support) is int:
        if min_support < 1:
            raise ValueError("Ngưỡng đếm phải là số nguyên dương")
        return min_support

    try:
        if isinstance(min_support, float):
            rate = Decimal(str(min_support))
        elif isinstance(min_support, str) and min_support.strip().endswith("%"):
            rate = Decimal(min_support.strip()[:-1]) / 100
        else:
            raise ValueError("Dùng số nguyên, tỷ lệ hoặc chuỗi phần trăm như '5%'")
    except InvalidOperation as exc:
        raise ValueError(f"Ngưỡng support không hợp lệ: {min_support!r}") from exc
    if not rate.is_finite() or not 0 < rate <= 1:
        raise ValueError("Tỷ lệ support phải lớn hơn 0 và không vượt quá 100%")
    return int((rate * sequence_count).to_integral_value(rounding=ROUND_CEILING))


def project_database(
    database: Database, pattern: Pattern, sids: Iterable[int] | None = None
) -> tuple[int, ...]:
    groups = tuple(map(frozenset, pattern))
    candidates = range(len(database)) if sids is None else dict.fromkeys(sids)
    matches = []
    for sid in candidates:
        events = iter(database[sid])
        if all(any(group <= event for event in events) for group in groups):
            matches.append(sid)
    return tuple(matches)


def support_count(database: Database, pattern: Pattern) -> int:
    """Đếm số chuỗi chứa mẫu, tối đa một lần trên mỗi SID."""
    return len(project_database(database, pattern))


def _sort_frequent(
    counts: Iterable[tuple[int, int]], min_count: int
) -> tuple[tuple[int, int], ...]:
    return tuple(
        sorted(
            ((item, count) for item, count in counts if count >= min_count),
            key=lambda entry: (-entry[1], entry[0]),
        )
    )


def build_f_list(database: Database, min_count: int) -> tuple[tuple[int, int], ...]:
    counts = Counter(item for sequence in database for item in set().union(*sequence))
    return _sort_frequent(counts.items(), min_count)


def _extension_windows(matches: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    lower = [0]
    for positions in matches:
        possible = positions & ~lower[-1]
        earliest = possible & -possible
        lower.append((earliest << 1) - 1)

    upper = [-1] * (len(matches) + 1)
    for index in reversed(range(len(matches))):
        possible = matches[index] & upper[index + 1]
        latest = 1 << (possible.bit_length() - 1)
        upper[index] = latest - 1

    between = tuple(~left & right for left, right in zip(lower, upper))
    within = tuple(
        positions & ~lower[index] & upper[index + 1]
        for index, positions in enumerate(matches)
    )
    return between, within


def mine_freespan(
    database: Database, min_support: MinSupport, max_length: int | None = None
) -> MiningResult:
    min_count = resolve_min_support(min_support, len(database))
    if max_length is not None and (type(max_length) is not int or max_length < 1):
        raise ValueError("max_length phải là số nguyên dương hoặc None")

    # Chỉ mục item -> SID -> các vị trí xuất hiện theo thứ tự hóa đơn.
    occurrences: dict[int, dict[int, int]] = defaultdict(dict)
    for sid, sequence in enumerate(database):
        for position, event in enumerate(sequence):
            bit = 1 << position
            for item in event:
                by_sid = occurrences[item]
                by_sid[sid] = by_sid.get(sid, 0) | bit

    f_list = _sort_frequent(
        ((item, len(by_sid)) for item, by_sid in occurrences.items()), min_count
    )
    frequent_items = tuple(item for item, _ in f_list)
    sid_masks = {item: sum(1 << sid for sid in occurrences[item]) for item in frequent_items}
    patterns: dict[Pattern, int] = {}

    def grow(pattern: Pattern, projection: Projection, rank: int, length: int) -> None:
        patterns[pattern] = len(projection)
        if max_length is not None and length >= max_length:
            return

        parent_sids = sum(1 << sid for sid in projection)
        possible_items = [
            item_rank
            for item_rank in range(rank + 1)
            if (parent_sids & sid_masks[frequent_items[item_rank]]).bit_count() >= min_count
        ]
        if not possible_items:
            return
        windows = {sid: _extension_windows(matches) for sid, matches in projection.items()}

        for item_rank in possible_items:
            item = frequent_items[item_rank]
            by_sid = occurrences[item]
            # Mẫu cha chuẩn xóa lần xuất hiện ngoài cùng bên phải của mục
            # có hạng nhỏ nhất. Chỉ thêm mục lặp sau lần xuất hiện cuối của nó.
            first_position = 0
            if item_rank == rank:
                first_position = 1 + max(i for i, group in enumerate(pattern) if item in group)

            new_events: list[Projection] = [{} for _ in range(len(pattern) + 1)]
            same_event: list[Projection] = [{} for _ in pattern]
            for sid, (between, within) in windows.items():
                positions = by_sid.get(sid, 0)
                if not positions:
                    continue
                matches = projection[sid]
                for pos in range(first_position, len(between)):
                    if positions & between[pos]:
                        new_events[pos][sid] = matches[:pos] + (positions,) + matches[pos:]
                for pos in range(first_position, len(within)):
                    if positions & within[pos]:
                        joint = positions & matches[pos]
                        same_event[pos][sid] = matches[:pos] + (joint,) + matches[pos + 1 :]

            for pos, child in enumerate(new_events):
                if len(child) >= min_count:
                    extension = pattern[:pos] + ((item,),) + pattern[pos:]
                    grow(extension, child, item_rank, length + 1)
            for pos, child in enumerate(same_event):
                if len(child) >= min_count:
                    group = tuple(sorted((*pattern[pos], item)))
                    extension = pattern[:pos] + (group,) + pattern[pos + 1 :]
                    grow(extension, child, item_rank, length + 1)

    for rank, item in enumerate(frequent_items):
        projection = {sid: (positions,) for sid, positions in occurrences[item].items()}
        grow(((item,),), projection, rank, 1)
    return MiningResult(len(database), min_count, f_list, patterns)


def result_rows(
    result: MiningResult, item_map: Mapping[int, tuple[str, str]] | None = None
) -> Iterable[dict]:
    ordered = sorted(
        result.patterns.items(),
        key=lambda entry: (-entry[1], sum(map(len, entry[0])), entry[0]),
    )
    for pattern, count in ordered:
        row = {
            "pattern": pattern,
            "length": sum(map(len, pattern)),
            "itemset_count": len(pattern),
            "support_count": count,
            "support": count / result.sequence_count,
        }
        if item_map is not None:
            row["products"] = tuple(
                tuple(item_map[item] for item in group) for group in pattern
            )
        yield row
