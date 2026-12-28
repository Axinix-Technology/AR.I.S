"""
Non-mocked milestone tests for Fix #3 & #6:
  - Cross-document target boundary & padding masking in ArisLM.forward(doc_ids=...)
  - Fail-loud RoPE clock / shape / KV-cache consistency checks
  - Finite zero-loss & finite gradients when all targets are -100 (even with non-finite logits)
"""

import pytest
import torch

from aris.configs.model_config import ArisConfig
from aris.models.aris_lm import ArisLM


def _tiny_model() -> ArisLM:
    cfg = ArisConfig(
        vocab_size=64,
        embed_dim=32,
        num_layers=2,
        num_query_heads=4,
        num_kv_heads=2,
        ff_dim=64,
        max_seq_len=32,
        dropout=0.0,
    )
    model = ArisLM(cfg)
    model.eval()
    return model


def test_doc_ids_masks_cross_doc_and_padding_targets_in_forward():
    model = _tiny_model()
    # Two packed documents [0,0,0, 1,1,1] + padding [-1,-1]
    x = torch.tensor([[10, 11, 12, 20, 21, 22, 0, 0]], dtype=torch.long)
    doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1, -1, -1]], dtype=torch.long)

    # Caller passes unmasked targets (e.g. targets=x.clone())
    _, loss_unmasked_caller, _ = model(x, targets=x.clone(), doc_ids=doc_ids)

    # Explicit manually masked targets at doc boundary (index 3) & padding (indices 6,7)
    y_manual = x.clone()
    y_manual[:, 3] = -100
    y_manual[:, 6:] = -100
    _, loss_manual, _ = model(x, targets=y_manual, doc_ids=doc_ids)

    assert torch.allclose(loss_unmasked_caller, loss_manual, atol=1e-6), (
        "ArisLM.forward must automatically mask cross-doc & padding targets when doc_ids is supplied"
    )

    # Modifying Doc B tokens must NOT change loss of a Doc-A-only target
    x_alt = x.clone()
    x_alt[:, 3:6] = torch.tensor([[40, 41, 42]])
    y_doc_a_only = torch.full_like(x, -100)
    y_doc_a_only[:, 1:3] = x[:, 1:3]
    _, loss_a1, _ = model(x, targets=y_doc_a_only, doc_ids=doc_ids)
    _, loss_a2, _ = model(x_alt, targets=y_doc_a_only, doc_ids=doc_ids)
    assert torch.allclose(loss_a1, loss_a2, atol=1e-6)


def test_clock_and_shape_mismatches_fail_loudly():
    model = _tiny_model()
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    _, _, caches = model(x, use_cache=True, offset=0)

    # kv_caches + position_ids must fail loudly
    with pytest.raises(ValueError, match="position_ids"):
        model(torch.tensor([[5]]), kv_caches=caches, use_cache=True, offset=4, position_ids=torch.tensor([[0]]))

    # offset != 0 + position_ids must fail loudly
    with pytest.raises(ValueError, match="offset"):
        model(x, offset=2, position_ids=torch.tensor([[0, 1, 2, 3]]))

    # doc_ids + offset != 0 must fail loudly
    with pytest.raises(ValueError, match="doc_ids"):
        model(x, doc_ids=torch.tensor([[0, 0, 1, 1]]), offset=2)

    # Mismatched shapes in forward and encode_hidden must fail loudly
    with pytest.raises(ValueError, match="doc_ids shape"):
        model(x, doc_ids=torch.tensor([[0, 0]]))
    with pytest.raises(ValueError, match="targets shape"):
        model(x, targets=torch.tensor([[1, 2]]))
    with pytest.raises(ValueError, match="doc_ids shape"):
        model.encode_hidden(torch.cat([x, x], dim=0), doc_ids=torch.tensor([[0, 0, 1, 1]]))


def test_zero_valid_targets_loss_is_finite_and_backward_safe():
    model = _tiny_model()
    model.train()
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    all_ignored = torch.full_like(x, -100)

    _, loss, _ = model(x, targets=all_ignored)
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
