import pytest

from src.utils import save_object, load_object
from src.exception import CustomException


def test_save_and_load_object(tmp_path):

    file_path = tmp_path / "test_object.pkl"

    original_object = {
        "model": "XGBoost",
        "random_state": 42
    }

    save_object(str(file_path), original_object)

    assert file_path.exists()

    loaded_object = load_object(str(file_path))

    assert loaded_object == original_object


def test_load_missing_file(tmp_path):

    file_path = tmp_path / "missing.pkl"

    with pytest.raises(CustomException):
        load_object(str(file_path))