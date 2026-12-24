"""Apply checked adaptations to the repository's E8/E12 sources."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
STREAM = HERE.parent
OB4 = REPO / 'openbpu4'


def section(text, begin, end):
    i = text.index(begin)
    return text[i : text.index(end, i + len(begin))]


def edit(text, before, after, count=1):
    if text.count(before) != count:
        raise ValueError(f'expected {count} matches for {before!r}')
    return text.replace(before, after)
