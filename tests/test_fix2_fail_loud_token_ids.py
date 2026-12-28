"""
Milestone Test Suite — Fix #2: Fail-Loud Token ID Resolution (No Hardcoded Fallbacks, No Mocks)
Verifies against real V1/V2/V3 tokenizers, real ArisLM, real ArisInferenceEngine,
real WebTokenPipeline, and real ArisDataPipelineV2:
1. Real tokenizers resolve their exact canonical EOS/pad/im_end IDs without colliding with pad_id.
2. `WebTokenPipeline._resolve_eos_id()` fails loudly (KeyError) when no valid non-pad in-vocab EOS exists.
3. `ArisDataPipelineV2.__init__` fails loudly when `<|im_end|>` is missing, bool, negative, or out of vocab.
4. `ArisInferenceEngine.generate()` resolves defaults from `model.config` and fails loudly on
   missing/bool/negative/out-of-vocab `eos_id` or `pad_id`.
"""

from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from aris.configs.model_config import ArisConfig
from aris.data.pipeline_v2 import ArisDataPipelineV2
from aris.data.web_stream import WebTokenPipeline
from aris.inference.generation import ArisInferenceEngine
from aris.models.aris_lm import ArisLM
from aris.tokenizer.bpe_tokenizer import ArisTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent


def _write_dummy_web_shard(tmp_path: Path) -> Path:
    web_dir = tmp_path / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"text": ["A clean educational document about physics and astronomy. " * 3]}),
        web_dir / "shard.parquet",
    )
    return web_dir


@pytest.mark.parametrize(
    "filename,expected_eos",
    [
        ("aris_bpe_tokenizer.json", 3),
        ("aris_bpe_tokenizer_v2.json", 11),
        ("aris_bpe_tokenizer_v3.json", 13),
    ],
)
def test_real_tokenizers_resolve_exact_eos_id(tmp_path: Path, filename: str, expected_eos: int):
    _write_dummy_web_shard(tmp_path)
    tok = ArisTokenizer.load(BASE_DIR / "models" / filename)
    pipe = WebTokenPipeline(
        tokenizer=tok,
        max_seq_len=32,
        data_dir=tmp_path,
        decontaminate_13gram=False,
        max_epochs=1,
    )
    assert pipe.eos_id == expected_eos
    assert pipe.eos_id != tok.pad_id
    assert pipe.eos_id != tok.bos_id


def test_web_stream_fails_loudly_on_missing_or_invalid_eos(tmp_path: Path):
    _write_dummy_web_shard(tmp_path)

    class _NoEosTokenizer:
        vocab_size = 64
        pad_id = 0

        def get_optional_token_id(self, name: str):
            return None

    with pytest.raises(KeyError):
        WebTokenPipeline(tokenizer=_NoEosTokenizer(), max_seq_len=32, data_dir=tmp_path, decontaminate_13gram=False)

    class _PadCollideTokenizer:
        vocab_size = 64
        pad_id = 0

        def get_optional_token_id(self, name: str):
            return 0

    with pytest.raises(KeyError):
        WebTokenPipeline(tokenizer=_PadCollideTokenizer(), max_seq_len=32, data_dir=tmp_path, decontaminate_13gram=False)

    class _OutOfVocabTokenizer:
        vocab_size = 64
        pad_id = 0

        def get_optional_token_id(self, name: str):
            return 99999

    with pytest.raises(KeyError):
        WebTokenPipeline(tokenizer=_OutOfVocabTokenizer(), max_seq_len=32, data_dir=tmp_path, decontaminate_13gram=False)


def test_pipeline_v2_fails_loudly_on_invalid_im_end(tmp_path: Path):
    class _MissingImEnd:
        vocab_size = 64

        def get_token_id(self, token: str):
            raise KeyError(token)

    with pytest.raises(KeyError):
        ArisDataPipelineV2(tokenizer=_MissingImEnd(), max_seq_len=32, data_dir=tmp_path, strict_manifest=False)

    for bad_id in (True, False, -1, 64, 999):
        class _BadImEnd:
            vocab_size = 64

            def get_token_id(self, token: str, _v=bad_id):
                return _v

        with pytest.raises(ValueError):
            ArisDataPipelineV2(tokenizer=_BadImEnd(), max_seq_len=32, data_dir=tmp_path, strict_manifest=False)


def test_inference_generate_validates_eos_and_pad_against_real_model():
    cfg = ArisConfig(vocab_size=64, max_seq_len=16, embed_dim=32, num_layers=1, num_query_heads=2, num_kv_heads=1)
    model = ArisLM(cfg)
    x = torch.tensor([[2, 5, 6]], dtype=torch.long)

    # Default resolves from model.config cleanly
    out = ArisInferenceEngine.generate(model, x, max_new_tokens=2, temperature=0.0)
    assert out.shape[0] == 1 and out.shape[1] >= 4

    for bad in (True, False, -1, 64, 999999):
        with pytest.raises(ValueError):
            ArisInferenceEngine.generate(model, x, max_new_tokens=2, eos_id=bad)
        with pytest.raises(ValueError):
            ArisInferenceEngine.generate(model, x, max_new_tokens=2, pad_id=bad)
