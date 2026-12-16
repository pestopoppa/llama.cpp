"""CPU-only vocabulary export regressions; no checkpoint tensors are loaded."""
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conversion.base import TextModel
from conversion.qwen import DFlashModel
from conversion.qwen4exp import Qwen4ExpTextModel
import gguf

REAL_TOKENIZER = Path("/mnt/raid0/llm/models/Qwen/Qwen4-35B-A3B-meta")


def make_model(cls, target, tmp_path):
    model = object.__new__(cls)
    model.dir_model = target if cls is Qwen4ExpTextModel else tmp_path / "draft"
    model.target_model_dir = target
    model.hparams = {"dflash_config": {"mask_token_id": 2}}
    model.gguf_writer = Mock()
    return model


@pytest.mark.parametrize("cls", [Qwen4ExpTextModel, DFlashModel])
@pytest.mark.parametrize("compat", [False, True])
@pytest.mark.parametrize("ignore_merges,base,expected", [
    (True, "qwen35", "qwen4"), (False, "qwen35", "qwen35"), (True, "qwen2", "qwen2"),
])
def test_qwen4_vocab(tmp_path, monkeypatch, cls, compat, ignore_merges, base, expected):
    target = tmp_path / "target"
    tokdir = target / "tokenizer-compat" if compat else target
    tokdir.mkdir(parents=True)
    (target / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    (tokdir / "tokenizer.json").write_text(json.dumps({"model": {"ignore_merges": ignore_merges}}))
    monkeypatch.setattr(TextModel, "get_vocab_base_pre", lambda self, tok: base)
    seen = []

    def write(self):
        seen.append((self.dir_model, self.get_vocab_base_pre(None)))

    monkeypatch.setattr(TextModel, "_set_vocab_gpt2", write)
    model = make_model(cls, target, tmp_path)
    original = model.dir_model
    model.set_vocab()
    assert seen == [(tokdir, expected)]
    assert model.dir_model == original
    if cls is DFlashModel:
        model.gguf_writer.add_mask_token_id.assert_called_once_with(2)


@pytest.mark.parametrize("arch", [
    "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
])
def test_non_qwen4(tmp_path, monkeypatch, arch):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [arch]}))
    seen = []
    monkeypatch.setattr(TextModel, "_set_vocab_sentencepiece", lambda self: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(TextModel, "_set_vocab_gpt2", lambda self: seen.append(self.dir_model))
    model = make_model(DFlashModel, tmp_path, tmp_path)
    model.set_vocab()
    assert seen == [tmp_path]
    assert not model._target_is_qwen4


@pytest.mark.parametrize("cls", [Qwen4ExpTextModel, DFlashModel])
def test_restore_on_failure(tmp_path, monkeypatch, cls):
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    (compat / "tokenizer.json").write_text("{}")
    (tmp_path / "config.json").write_text('{"architectures":["Qwen4ExpForCausalLM"]}')
    def fail(self):
        raise RuntimeError("export failed")
    monkeypatch.setattr(TextModel, "_set_vocab_gpt2", fail)
    model = make_model(cls, tmp_path, tmp_path)
    original = model.dir_model
    with pytest.raises(RuntimeError, match="export failed"):
        model.set_vocab()
    assert model.dir_model == original


@pytest.mark.parametrize("cls", [Qwen4ExpTextModel, DFlashModel])
def test_real_tokenizer_gguf_export(tmp_path, cls):
    if not (REAL_TOKENIZER / "tokenizer-compat/tokenizer.json").is_file():
        pytest.skip("Local Qwen4-35B-A3B tokenizer unavailable")
    model = make_model(cls, REAL_TOKENIZER, tmp_path)
    output = tmp_path / "vocab.gguf"
    model.gguf_writer = gguf.GGUFWriter(output, gguf.MODEL_ARCH_NAMES[model.model_arch])
    model.set_vocab()
    model.gguf_writer.write_header_to_file()
    model.gguf_writer.write_kv_data_to_file()
    model.gguf_writer.write_tensors_to_file()
    model.gguf_writer.close()
    reader = gguf.GGUFReader(output)
    assert reader.get_field("tokenizer.ggml.pre").contents() == "qwen4"
    assert reader.get_field("tokenizer.ggml.model").contents() == "gpt2"
    assert len(reader.get_field("tokenizer.ggml.tokens").data) > 248000
    assert not reader.tensors
    if cls is DFlashModel:
        assert reader.get_field("tokenizer.ggml.mask_token_id").contents() == 2


@pytest.mark.parametrize("cls", [Qwen4ExpTextModel, DFlashModel])
def test_root_tokenizer_preferred(tmp_path, monkeypatch, cls):
    (tmp_path / "tokenizer.json").write_text("{}")
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    (compat / "tokenizer.json").write_text("{}")
    (tmp_path / "config.json").write_text('{"architectures":["Qwen4ForCausalLM"]}')
    seen = []
    monkeypatch.setattr(TextModel, "_set_vocab_gpt2", lambda self: seen.append(self.dir_model))
    model = make_model(cls, tmp_path, tmp_path)
    model.set_vocab()
    assert seen == [tmp_path]


@pytest.mark.parametrize("message,config", [
    ("unrelated load failure", {"tokenizer_class": "TokenizersBackend"}),
    ("Tokenizer class TokenizersBackend does not exist", {"tokenizer_class": "Other"}),
    ("Tokenizer class TokenizersBackend does not exist", {"tokenizer_class": "TokenizersBackend", "auto_map": {"AutoTokenizer": "custom"}}),
])
def test_backend_fallback_does_not_hide_errors(tmp_path, monkeypatch, message, config):
    import transformers
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    def fail(*args, **kwargs):
        raise ValueError(message)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fail)
    fallback = Mock()
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", fallback)
    model = make_model(Qwen4ExpTextModel, tmp_path, tmp_path)
    with pytest.raises(ValueError, match=message):
        model.set_vocab()
    fallback.assert_not_called()


def test_missing_target(tmp_path):
    model = make_model(DFlashModel, None, tmp_path)
    with pytest.raises(ValueError, match="target-model-dir"):
        model.set_vocab()
