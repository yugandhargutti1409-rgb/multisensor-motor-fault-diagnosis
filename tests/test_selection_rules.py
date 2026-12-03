"""Checkpoint-selection rules (masking ablation) and the optional scenario filter."""
import pytest

from motor_fault.config import fingerprint, load_config
from motor_fault.training.neural import selection_states

THREE = ["both", "vib_only", "cur_only"]


def test_default_rule_is_the_original_study_rule():
    # documented limitation: the two fusion models were selected on DIFFERENT objectives
    assert selection_states("fusion_masked", "default") == THREE
    assert selection_states("fusion_std", "default") == ["both"]
    assert selection_states("cnn_vib", "default") == ["both"]


@pytest.mark.parametrize("rule, states", [("all_states", THREE), ("clean_only", ["both"])])
def test_matched_rules_give_both_fusion_models_the_same_objective(rule, states):
    assert selection_states("fusion_std", rule) == selection_states("fusion_masked", rule) == states
    assert selection_states("cnn_cur", rule) == ["both"]


def test_unknown_rule_rejected():
    with pytest.raises(ValueError):
        selection_states("fusion_std", "best_on_test")


def test_full_config_fingerprint_unchanged_by_new_optional_keys():
    # the saved study's checkpoints/snapshot carry this fingerprint; new keys must stay opt-in
    assert fingerprint(load_config("configs/full.yaml")) == "0b9696ba18db6144"


def test_ablation_configs_share_the_studys_splits_and_budget():
    full = load_config("configs/full.yaml")
    for f, rule in (("configs/ablation_matched_selection.yaml", "all_states"),
                    ("configs/ablation_matched_selection_clean_only.yaml", "clean_only")):
        ab = load_config(f)
        assert ab["neural"]["checkpoint_selection"] == rule
        for k in ("seed", "dataset", "preprocessing", "splits"):
            assert fingerprint(ab[k]) == fingerprint(full[k])
        for k in ("max_epochs", "patience", "seeds", "lr_grid", "batch_size", "weight_decay"):
            assert ab["neural"][k] == full["neural"][k]
