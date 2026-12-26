import re

from streamlit.testing.v1 import AppTest


def test_page_opens_for_every_strategy():
    page = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not page.exception
    assert not re.search(r"\bnan\b", " ".join(text.value for text in page.markdown))  # no missing numbers in the text
    choice = page.selectbox[0]
    assert len(choice.options) == 7
    for name in choice.options:
        page.selectbox[0].select(name).run()
        assert not page.exception, name
