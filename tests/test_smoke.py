import nvda


def test_package_imports_and_has_version():
    assert nvda.__version__ == "0.1.0"
