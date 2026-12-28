"""Opens every dashboard page and uses the tweet box."""

import io

import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app():
    return AppTest.from_file("../app.py", default_timeout=60).run()


@pytest.mark.parametrize("page", ["Results", "Try a tweet", "Analyze a file", "Brands", "About"])
def test_page_opens(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert app.title


def test_tweet_box(app):
    app.sidebar.radio[0].set_value("Try a tweet").run()
    app.text_area[0].set_value("Worst customer service ever, fix it").run()
    assert "Negative" in app.subheader[0].value
    app.text_area[0].set_value(" ").run()
    assert app.info and not app.exception


def test_file_upload(app):
    app.sidebar.radio[0].set_value("Analyze a file").run()
    data = io.BytesIO(b"id,text\n1,I love this game\n2,\n3,Worst update ever\n").getvalue()
    app.file_uploader[0].upload("tweets.csv", data, "text/csv").run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table["sentiment_prediction"].fillna("").tolist() == ["Positive", "", "Negative"]
