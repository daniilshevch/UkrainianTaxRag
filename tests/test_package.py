from importlib.metadata import version

import tax_rag


def test_package_is_installed():
    assert tax_rag.__doc__
    assert version("tax-rag") == "0.1.0"
