from streamlit.testing.v1 import AppTest


def test_policy_examples():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert len(app.selectbox[0].options) == 9
    for name, expected in [
        ("Minimum Order Value", "Rs. 100 minimum order"),
        ("Free Cancellation Window", "10 minutes"),
        ("Delivery Partner Minimum Age", "18 years old"),
    ]:
        app.selectbox[0].select(name).run()
        assert not app.exception
        assert app.subheader[0].value == expected
