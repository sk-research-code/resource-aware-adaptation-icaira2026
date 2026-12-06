"""
Freeze-strategy switching for the RT-DETRv4 fine-tuning depth pilot.

Model structure (engine/rtv4/rtv4.py): model.backbone / model.encoder
(HybridEncoder) / model.decoder (DFINETransformer). The decoder's actual
classification + bbox PREDICTION heads are named `dec_score_head` /
`dec_bbox_head` (per-layer ModuleLists) and `enc_score_head` / `enc_bbox_head`
(single heads on the encoder-output proposals) -- confirmed by reading
engine/rtv4/dfine_decoder.py. `query_pos_head` is decoder machinery (a query
positional-embedding MLP), NOT a prediction head, so it stays frozen under
the "heads" strategy per the research plan's Strategy A definition.

Only the two strategies needed for the scoped 4-run pilot are implemented:
"heads" and "full". "decoder_heads" is included as the one stretch strategy.
last_stage_onward / hybrid_detector are explicitly out of scope for this
pilot (see ICAIRA_2026_Scoped_Execution_Plan.md non-goals) and raise
NotImplementedError with a clear message rather than silently doing nothing.
"""

from typing import List

import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm

HEAD_PARAM_MARKERS = ("dec_score_head", "dec_bbox_head", "enc_score_head", "enc_bbox_head")

IMPLEMENTED_STRATEGIES = ("heads", "decoder_heads", "full")
STRETCH_NOT_IMPLEMENTED = ("last_stage_onward", "hybrid_detector")


def _is_head_param(name: str) -> bool:
    return any(marker in name for marker in HEAD_PARAM_MARKERS)


def _is_decoder_param(name: str) -> bool:
    return name.startswith("decoder.")


def _is_trainable_dtype(param) -> bool:
    """Some non-learned hyperparameters (e.g. decoder.reg_scale, D-FINE's
    fixed regression-scale constant) are registered as an int64
    nn.Parameter instead of a buffer -- an upstream quirk. requires_grad
    can only ever be True on floating point/complex tensors; skip anything
    else so it silently stays non-trainable regardless of strategy, rather
    than crashing apply_freeze_strategy('full', ...).
    """
    return param.is_floating_point() or param.is_complex()


def apply_freeze_strategy(model: nn.Module, strategy: str) -> None:
    """Set requires_grad on every parameter according to `strategy`.

    Mutates the model in place. Does not touch the optimizer -- callers must
    build the optimizer AFTER calling this, using only params with
    requires_grad=True (see build_trainable_param_groups below), otherwise
    "frozen" params with a stale entry in the optimizer would still get
    updated by momentum/weight-decay terms.
    """
    if strategy in STRETCH_NOT_IMPLEMENTED:
        raise NotImplementedError(
            f"Strategy '{strategy}' is out of scope for the ICAIRA pilot "
            f"(see ICAIRA_2026_Scoped_Execution_Plan.md non-goals). "
            f"Implemented strategies: {IMPLEMENTED_STRATEGIES}"
        )
    if strategy not in IMPLEMENTED_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {IMPLEMENTED_STRATEGIES}")

    for name, param in model.named_parameters():
        if not _is_trainable_dtype(param):
            param.requires_grad = False
            continue
        if strategy == "full":
            param.requires_grad = True
        elif strategy == "heads":
            param.requires_grad = _is_head_param(name)
        elif strategy == "decoder_heads":
            param.requires_grad = _is_decoder_param(name)

    # Frozen modules with BatchNorm-style running stats should not drift.
    # Put any frozen module containing normalization layers into eval mode
    # at freeze time; det_solver's train-loop calling model.train() again
    # would undo this, so this is re-applied via freeze_norm_eval_hook below
    # every epoch by the training script, not just once here.
    freeze_norm_eval_hook(model)


def freeze_norm_eval_hook(model: nn.Module) -> None:
    """Force frozen BatchNorm layers into eval() mode so their
    running_mean/running_var stop updating.

    IMPORTANT: this is intentionally SURGICAL -- it only touches
    nn.BatchNorm* layers (torch's _BatchNorm base), NOT every frozen
    module. An earlier, broader version evalled any module whose direct
    params were all frozen; that broke training because the D-FINE decoder
    transformer branches on self.training to choose its anchor-generation
    path (train = anchors sized to the actual multi-scale input; eval =
    anchors cached at eval_spatial_size=640). Evalling it mid multi-scale
    training produced 8400-vs-4725 anchor/feature size mismatches. Dropout
    and other train/eval-sensitive behavior in frozen subtrees is left
    alone for the same safety reason; the only thing we actually need to
    stop is BN running-stat drift.

    A BN layer is treated as frozen if it has no trainable affine params
    (weight/bias frozen or absent). Re-applied before every forward via
    install_frozen_eval_guard, because the stock solver calls model.train()
    each epoch which would otherwise flip these back to train mode.

    (In our effective config `HGNetv2.freeze_norm: False`, so the backbone uses
    plain nn.BatchNorm2d too -- it is NOT FrozenBatchNorm2d. That means this
    guard is what protects the backbone's BN running stats under the heads /
    decoder_heads strategies as well, not just the encoder/decoder. We keep
    freeze_norm=False on purpose so the 'full' strategy is free to adapt the
    backbone BN; the guard only evals BN whose affine params are frozen, so
    'full' leaves every BN in train mode.)
    """
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            affine_params = [p for p in module.parameters(recurse=False)]
            if not affine_params or all(not p.requires_grad for p in affine_params):
                module.eval()


def install_frozen_eval_guard(model: nn.Module):
    """Register a forward-pre-hook that re-forces all-frozen modules into
    eval() mode on every forward pass, defeating the per-epoch model.train()
    call in the stock solver loop. Returns the hook handle (call .remove()
    to uninstall). Safe/no-op for the 'full' strategy (no module is fully
    frozen). Uses .eval() (not a train() override) to avoid recursion.
    """
    def _guard(module, _args):
        freeze_norm_eval_hook(module)

    return model.register_forward_pre_hook(_guard)


def trainable_parameter_report(model: nn.Module, strategy: str) -> dict:
    """Machine-readable + human-readable report of what's trainable.

    This is the audit artifact required by the plan's Section 8 (module
    grouping and freezing deliverables): trainable module names, frozen
    module names, trainable/total parameter counts and percentage.
    """
    total_params = 0
    trainable_params = 0
    trainable_names = []
    frozen_names = []

    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if param.requires_grad:
            trainable_params += n
            trainable_names.append(name)
        else:
            frozen_names.append(name)

    return {
        "strategy": strategy,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_percent": round(100 * trainable_params / total_params, 4) if total_params else 0.0,
        "trainable_param_names": trainable_names,
        "frozen_param_names": frozen_names,
    }


def audit_frozen_gradients(model: nn.Module) -> List[str]:
    """After a backward() pass, return names of frozen params that
    unexpectedly received a gradient. Should be an empty list -- if not,
    the freeze strategy has a bug (e.g. a shared-weight module, or a param
    that got re-registered in the optimizer despite requires_grad=False).
    """
    offending = []
    for name, param in model.named_parameters():
        if not param.requires_grad and param.grad is not None and param.grad.abs().sum().item() > 0:
            offending.append(name)
    return offending
