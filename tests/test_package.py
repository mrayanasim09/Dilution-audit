import dilution_audit


def test_version_is_set() -> None:
    assert isinstance(dilution_audit.__version__, str)
    assert dilution_audit.__version__
