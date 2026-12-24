"""Gate 2J (D-094) arm names. The schedules are Gate 2I's (``gate2i_policy``); this adds a kept-tile level suffix so that
the locked transition can run at the HumanEval levels: ``a4b:c2:r4@50`` = ``a4b:c2:r4`` with 50% of the optional tiles
skipped. ``fix@<skip>`` already carries its level."""
from __future__ import annotations

import dataclasses

from experiments import gate2i_policy as gp

_PARSE = gp.parse
ARMS = ("fix@95", "fix@50", "fix@35", "a4b:c2:r4", "a4b:c2:r6", "a4b:c2:r8", "a4b:c2:r4@50", "a4b:c2:r4@35", "a2:carry:r4",
        "a2:carry:r6", "a2:carry:r8", "a2:carry:r4@50")


def parse(name):
    if name not in ARMS:
        raise ValueError(f"{name!r} is outside the Gate 2J arm set")
    if name.startswith("fix@") or "@" not in name:
        return _PARSE(name)
    base, level = name.split("@")
    return dataclasses.replace(_PARSE(base), name=name, skip=int(level) / 100.)


def install():
    """Route the read-only Gate 2I runners through this parser."""
    gp.parse = parse
