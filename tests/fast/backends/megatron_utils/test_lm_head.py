"""``--log-probs-backend fused_lm_head`` switches the output layer only when asked, and only on models with the hook."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from miles.backends.megatron_utils.lm_head import (
    LMHeadContext,
    check_model_takes_output_processor,
    hidden_states_output_processor,
    lm_head_forward_kwargs,
    restricted_answer_head_forward_kwargs,
)
from miles.backends.megatron_utils.lora.native.modules.linear import NativeMultiLoRAAdapter
from miles.backends.megatron_utils.lora.native.modules.lm_head import LoRAOutputHead


class _ModelWithHook(torch.nn.Module):
    def forward(self, input_ids, *, output_processor=None, output_processor_context=None):
        raise NotImplementedError


class _OutputLayer(torch.nn.Module):  # ColumnParallelLinear's call signature, on one rank
    sequence_parallel = False

    def __init__(self, hidden, vocab):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab, hidden))

    def forward(self, x, weight=None, runtime_gather_output=None):
        return x @ (self.weight if weight is None else weight).t(), None


class _ModelWithoutHook(torch.nn.Module):  # stands for HybridModel, whose forward has no output_processor
    def forward(self, input_ids):
        raise NotImplementedError


def _model(role):
    chunk = _ModelWithHook()
    chunk.role = role
    return [chunk]


@pytest.mark.parametrize(
    ("backend", "role"),
    [("fused", "actor"), ("torch", "actor"), ("fused_lm_head", "critic")],
    ids=["fused", "torch", "critic"],
)
def test_the_model_keeps_its_output_unless_fused_lm_head_on_the_actor(backend, role):
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend=backend), _model(role)) == ({}, None)


def test_other_backends_never_read_the_role():
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused"), [_ModelWithHook()]) == ({}, None)


def test_fused_lm_head_on_the_actor_passes_the_processor_and_its_context():
    kwargs, context = lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused_lm_head"), _model("actor"))
    assert kwargs["output_processor"] is hidden_states_output_processor
    assert kwargs["output_processor_context"] is context
    assert isinstance(context, LMHeadContext) and context.output_layer is None


@pytest.mark.parametrize("scale", [None, 0.5], ids=["megatron_without_mup", "mup"])
def test_project_scales_the_logits_as_the_model_would(scale):
    layer, context = _OutputLayer(hidden=8, vocab=16), LMHeadContext()
    hidden = hidden_states_output_processor(
        hidden_states=torch.randn(4, 1, 8),
        output_layer=layer,
        output_weight=None,
        context=context,
        **({} if scale is None else {"scale_logits": lambda logits: logits * scale}),
    )
    rows = hidden.squeeze(0)
    logits = rows @ layer.weight.t()
    torch.testing.assert_close(context.project(rows), logits if scale is None else logits * scale)


def test_a_model_with_the_hook_is_accepted():
    check_model_takes_output_processor([_ModelWithHook(), _ModelWithHook()])


def test_a_bridge_model_whose_instance_forward_is_wrapped_is_accepted():
    model = _ModelWithHook()
    model.forward = lambda *args, **kwargs: None  # miles' bridge-mode logits-only wrapper
    check_model_takes_output_processor([model])


def test_a_model_without_the_hook_is_rejected_before_the_forward():
    with pytest.raises(ValueError, match="_ModelWithoutHook does not"):
        check_model_takes_output_processor([_ModelWithHook(), _ModelWithoutHook()])


@pytest.mark.parametrize("tied", [False, True])
def test_restricted_answer_head_matches_dense_lora_loss_and_gradients(monkeypatch, tied):
    monkeypatch.setattr(
        "miles.backends.megatron_utils.lm_head.copy_to_tensor_model_parallel_region", lambda x, group: x
    )
    monkeypatch.setattr(
        "miles.backends.megatron_utils.lm_head.reduce_from_tensor_model_parallel_region", lambda x, group: x
    )
    torch.manual_seed(7)
    layer = _OutputLayer(hidden=8, vocab=16)
    layer.bias = None
    layer.tp_group = None
    lora_config = SimpleNamespace(rank=3, a_init_method="normal", dropout=0)
    adapter_context = SimpleNamespace(
        tp_rank=0,
        tp_size=1,
        sequence_parallel=False,
        lora=lora_config,
        transformer_config=SimpleNamespace(hidden_size=8),
    )
    head = LoRAOutputHead(
        hf_prefix="lm_head.",
        reference=layer.weight,
        context=adapter_context,
        vocab_local=16,
        mup_width_multiplier=2.0,
    )
    torch.nn.init.normal_(head.head_B)
    adapter = NativeMultiLoRAAdapter([head], adapter_context)
    adapter.lora_alphas_by_slot[0] = 6.0
    shared_weight = torch.nn.Parameter(torch.randn_like(layer.weight)) if tied else None
    weight = shared_weight if tied else layer.weight
    context = LMHeadContext(
        output_layer=layer,
        output_weight=shared_weight,
        output_adapter=adapter,
        scale_logits=lambda logits: logits * 0.5,
    )
    rows = torch.randn(4, 8, requires_grad=True)
    candidates = torch.tensor([1, 4, 9, 15])
    target = torch.softmax(torch.randn(4, 4), -1)
    projected = context.project_candidates(rows, candidates)
    dense = (F.linear(rows, weight) + 2.0 * F.linear(F.linear(rows / 2.0, head.head_A), head.head_B)) * 0.5
    torch.testing.assert_close(projected, dense[:, candidates])

    projected_loss = -(projected.float().log_softmax(-1) * target).sum()
    dense_loss = -(dense[:, candidates].float().log_softmax(-1) * target).sum()
    parameters = (rows, weight, head.head_A, head.head_B)
    projected_gradients = torch.autograd.grad(projected_loss, parameters, retain_graph=True)
    dense_gradients = torch.autograd.grad(dense_loss, parameters)
    torch.testing.assert_close(projected_loss, dense_loss)
    for projected_gradient, dense_gradient in zip(projected_gradients, dense_gradients, strict=True):
        torch.testing.assert_close(projected_gradient, dense_gradient)


def test_restricted_answer_head_requires_output_head_lora():
    args = SimpleNamespace(
        log_probs_backend="torch",
        qkv_format="thd",
        backend=SimpleNamespace(context_parallel_size=1, mtp_num_layers=None),
        multi_lora_n_adapters=1,
        megatron_to_hf_mode="raw",
    )
    with pytest.raises(ValueError, match="requires native LoRA on the output head"):
        restricted_answer_head_forward_kwargs(args, _model("actor"))
