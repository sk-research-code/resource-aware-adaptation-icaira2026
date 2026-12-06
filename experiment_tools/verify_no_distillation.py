"""
Runtime assertions that DINOv3-assisted distillation is genuinely disabled
for target-domain fine-tuning, per the research plan's risk mitigation for
"teacher remains active": add a runtime assertion, inspect the model graph,
search logs/config for distillation-related keys.

Call verify_no_distillation(cfg, model, criterion) once right after building
the model, before any training step. Raises AssertionError with a specific
message on any violation -- this MUST hard-fail, not warn, per the plan.
"""


def verify_no_distillation(cfg, model, criterion) -> None:
    # 1. No teacher_model configured/instantiated at all.
    teacher = getattr(cfg, "teacher_model", None)
    assert teacher is None, (
        "DINOv3 teacher_model is configured/instantiated -- distillation is "
        "NOT disabled. Remove the `teacher_model:` block from the config."
    )
    assert "teacher_model" not in cfg.yaml_cfg, (
        "A `teacher_model:` key exists in the resolved yaml config even "
        "though cfg.teacher_model is None -- inspect the config include "
        "chain for a stray teacher_model block."
    )

    # 2. No loss_distill anywhere in the criterion's weight_dict or losses list.
    weight_dict = getattr(criterion, "weight_dict", {}) or {}
    assert "loss_distill" not in weight_dict, (
        f"criterion.weight_dict contains 'loss_distill' (value="
        f"{weight_dict.get('loss_distill')}) -- distillation loss is still "
        f"wired into the criterion. Use a config built on the pure D-FINE "
        f"base, not the rtv4_*_coco.yml overlay."
    )
    losses = getattr(criterion, "losses", []) or []
    assert "distill" not in losses, (
        f"criterion.losses includes 'distill' ({losses}) -- the distillation "
        f"loss function will still be invoked even if its weight is 0."
    )

    # 3. Model has no submodule that looks like a teacher / distill adapter.
    suspicious = [
        name for name, _ in model.named_modules()
        if "teacher" in name.lower() or "dinov3" in name.lower() or "dinov2" in name.lower()
    ]
    assert not suspicious, (
        f"Model contains suspicious teacher/distillation submodules: {suspicious}"
    )

    print("[verify_no_distillation] OK: no teacher_model, no loss_distill in "
          "weight_dict/losses, no teacher/distill submodules in the model.")


def verify_no_distill_in_logged_losses(loss_dict: dict) -> None:
    """Call this on the dict returned by a single training step's loss
    computation (e.g. the output of criterion(...)) to confirm no
    'loss_distill' key is being logged/reported anywhere downstream, per the
    plan's "Log assertion that no distillation metric is emitted" deliverable.
    """
    assert "loss_distill" not in loss_dict, (
        f"A per-step loss dict contains 'loss_distill' -- distillation is "
        f"still active. Keys present: {list(loss_dict.keys())}"
    )
