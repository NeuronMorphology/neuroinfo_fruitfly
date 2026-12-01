"""nnssl_work_folder converters import cleanly. Needs env/nnssl.ext3 (nnssl, SimpleITK); skipped elsewhere."""
import pytest

pytest.importorskip("SimpleITK")
pytest.importorskip("nnssl")


@pytest.mark.parametrize("relpath", [
    "nnssl_work_folder/fisbe_to_nnssl.py",
    "nnssl_work_folder/mcfo20x_to_nnssl.py",
])
def test_converter_imports(load_script, relpath):
    module = load_script(relpath)
    assert callable(module.main)
    assert callable(module.convert_one)
