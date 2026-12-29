import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fxutil
from fxutil.common import bunny, get_git_repo_path


def test_get_git_repo_path(tmpdir):
    repo_path = get_git_repo_path()
    assert repo_path is not None
    assert isinstance(repo_path, Path)

    os.chdir(tmpdir)
    with pytest.raises(ValueError, match="not part of a git repository"):
        get_git_repo_path()


def test_bunny():
    assert bunny(pd.Series([1, 1])) == 1
    assert bunny([1, 1]) == 1
    assert bunny((1, 1)) == 1
    assert bunny({1, 1}) == 1


def _backgrounds(table):
    """Read the final background color per cell from the rendered CSS."""
    css = table.set_uuid("example").to_html().partition("</style>")[0]
    colors = {}
    for selectors, rule in re.findall(r"([^{}]+)\{([^{}]+)\}", css):
        for color in re.findall(r"background-color:\s*([^;]+);", rule):
            for cell in re.findall(r"#T_example_(row\d+_col\d+)", selectors):
                colors[cell] = color
    return colors


def test_colored_table_uses_one_scale_for_all_numeric_cells():
    frame = pd.DataFrame({"label": ["a", "b"], "x": [0, 1], "y": [1, 2]})
    original = frame.copy()
    colors = _backgrounds(fxutil.colored_table(frame, cmap="gray"))

    assert colors == {
        "row0_col1": "#000000",
        "row0_col2": "#808080",
        "row1_col1": "#808080",
        "row1_col2": "#ffffff",
    }
    pd.testing.assert_frame_equal(frame, original)


def test_colored_table_leaves_missing_values_unshaded():
    frame = pd.DataFrame({"reading": pd.Series([0, None, 2], dtype="Int64")})
    colors = _backgrounds(fxutil.colored_table(frame))
    assert colors["row1_col0"] == "transparent"
    assert not _backgrounds(fxutil.colored_table(frame.iloc[[1]]))


def test_colored_table_displays_labels_and_text_literally():
    frame = pd.DataFrame({"<name>": ["a & b"]}, index=["<first>"])
    html = fxutil.colored_table(frame).to_html()
    assert "&lt;name&gt;" in html
    assert "&lt;first&gt;" in html
    assert "a &amp; b" in html
    assert "background-color" not in html


def test_colored_table_scales_only_finite_real_values():
    frame = pd.DataFrame(
        {"x": [1, 2, np.inf], "z": np.array([1j, 2j, 3j], dtype=np.complex64)}
    )
    colors = _backgrounds(fxutil.colored_table(frame, cmap="gray"))
    assert colors == {
        "row0_col0": "#000000",
        "row1_col0": "#ffffff",
        "row2_col0": "transparent",
    }
