import pytest

yaml = pytest.importorskip("yaml")

from src.infer import run_vietocr as rv


@pytest.mark.parametrize("model", ["vgg_transformer", "vgg_seq2seq"])
def test_config_loads_from_repo_without_network(model):
    config = rv.load_config(model)
    assert len(config["vocab"]) == 229
    assert "ệ" in config["vocab"] and "Đ" in config["vocab"]
    assert config["cnn"]["hidden"] == 256
    assert "dataset" in config and "predictor" in config


def test_transformer_config_has_its_own_model_settings():
    assert rv.load_config("vgg_transformer")["seq_modeling"] == "transformer"
    assert rv.load_config("vgg_seq2seq")["seq_modeling"] == "seq2seq"
