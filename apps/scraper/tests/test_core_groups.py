import csv

import pytest

from app.core.groups import UnionFind, cv_groups, edition_groups, normalize_developer
from tests.conftest import POC_DATA_DIR, requires_reference


@pytest.mark.parametrize(
    ("developers", "expected"),
    [
        (["FromSoftware, Inc."], "fromsoftware"),
        (["Psyonix LLC"], "psyonix"),
        (["Facepunch Studios"], "facepunch"),
        (["CREATIVE ASSEMBLY", "Feral Interactive"], "creative assembly"),
        (["Ubisoft Entertainment S.A."], "ubisoft"),
        (["Games Inc."], "app_42"),
        ([], "app_42"),
        ([""], "app_42"),
    ],
)
def test_normalize_developer(settings, developers, expected):
    stopwords = settings.groups.developer_stopwords
    assert normalize_developer(developers, 42, stopwords) == expected


@requires_reference
def test_normalize_developer_reproduces_poc_groups(settings):
    with (POC_DATA_DIR / "games_final.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    mismatches = [
        (row["appid"], row["developer"], row["group"])
        for row in rows
        if normalize_developer(
            [row["developer"]], int(row["appid"]), settings.groups.developer_stopwords
        )
        != row["group"]
    ]
    assert len(rows) == 606
    assert mismatches == []


def test_union_find_roots_are_the_smallest_member():
    uf = UnionFind([5, 3, 9, 1])
    uf.union(9, 3)
    uf.union(5, 9)
    assert uf.find(5) == 3
    assert uf.groups() == {3: [3, 5, 9], 1: [1]}


def test_edition_representative_has_most_ok_screenshots_then_lowest_appid():
    pairs = [(10, 20), (20, 30), (40, 50)]
    n_ok = {10: 4, 20: 5, 30: 5, 40: 5, 50: 5}

    assignments = edition_groups(pairs, n_ok)

    assert assignments[20].duplicate_of is None
    assert assignments[10].duplicate_of == 20
    assert assignments[30].duplicate_of == 20
    assert {a.edition_group for a in assignments.values()} == {20, 40}
    assert assignments[50].duplicate_of == 40


def test_cv_groups_merge_developers_of_duplicate_editions():
    dev_group = {1: "treyarch", 2: "infinity ward", 3: "treyarch", 4: "valve"}
    editions = edition_groups([(1, 2)], {1: 5, 2: 5})

    groups = cv_groups(dev_group, editions)

    assert groups == {1: "infinity ward", 2: "infinity ward", 3: "infinity ward", 4: "valve"}
