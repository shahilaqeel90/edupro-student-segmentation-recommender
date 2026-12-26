"""Start the real Streamlit app headlessly and make sure no tab raises."""
import datetime as dt

import pytest

from config import BASE_DIR, PROCESSED_DIR

pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(not (PROCESSED_DIR / "student_segments.csv").exists(), reason="run the pipeline first")


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(BASE_DIR / "src" / "app.py"), default_timeout=180)


def test_app_starts_without_errors():
    at = _app().run()
    assert not at.exception
    assert len(at.tabs) == 7


def test_app_survives_an_impossible_filter_combination():
    at = _app().run()
    next(w for w in at.sidebar.multiselect if w.key == "f_cat").set_value(["Marketing"])
    next(w for w in at.sidebar.multiselect if w.key == "f_type").set_value(["Paid"])
    at.run()
    assert not at.exception


def test_app_handles_a_single_day():
    at = _app().run()
    at.sidebar.date_input[0].set_value((dt.date(2025, 6, 1), dt.date(2025, 6, 1)))
    at.run()
    assert not at.exception


def test_charts_have_readable_axis_titles():
    """No chart may show a raw column name such as 'CourseRating' or 'Total_Enrollments' as an axis title."""
    import re
    import eda

    sections, _ = eda.build_figures()
    bad = []
    for names in sections.values():
        for name, fig in names:
            for axis in list(fig.select_xaxes()) + list(fig.select_yaxes()):
                title = axis.title.text if axis.title and axis.title.text else ""
                if re.search(r"[a-z][A-Z]|_", title):
                    bad.append((name, title))
    assert not bad, bad
