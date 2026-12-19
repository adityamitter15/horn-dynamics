"""The study must choose on validation accuracy, and only the final stage may use the test set."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import study_smnist as study  # noqa: E402


def finish(folder, s, seed, val, test=None):
    out = folder / f"{study.settings_name(s)}_seed{seed}"
    out.mkdir(parents=True)
    (out / "settings.json").write_text(json.dumps(s))
    (out / "summary.json").write_text(json.dumps({"best_val_acc_mean": val, "test_acc_mean": test}))


def test_every_setting_has_its_own_name():
    names = [study.settings_name(s) for s in study.screen_settings()]
    assert len(names) == len(set(names)) == 32


def test_stages_pass_on_the_best_settings(tmp_path):
    settings = study.screen_settings()
    plain = next(s for s in settings if not s["learn"] and s["spread"] == 1)
    for i, s in enumerate(settings):
        finish(tmp_path / "screen", s, 1, 0.5 if s == plain else 0.9 + i / 1000 if s["learn"] else 0.4)
    chosen = study.confirm_settings(tmp_path)
    assert len(chosen) == 4 and all(s["learn"] for s in chosen[:3]) and chosen[3] == {**plain, "epochs": 20}

    for s, vals in zip(chosen, ((0.90, 0.92), (0.95, 0.93), (0.99, 0.80), (0.5, 0.5))):  # mean over seeds decides
        for seed, val in enumerate(vals):
            finish(tmp_path / "confirm", s, seed, val)
    final = study.final_settings(tmp_path, [43, 94], 30)
    assert final == [{**chosen[1], "nodes": n, "epochs": 30} for n in (43, 94)]


def test_only_the_final_stage_uses_the_test_set():
    s = study.screen_settings()[0]
    for stage in study.SEEDS:
        assert ("--skip-test" in study.command(s, 1, stage, "out", "data")) == (stage != "final")
    assert not set(study.SEEDS["final"]) & set(study.SEEDS["screen"] + study.SEEDS["confirm"])


def test_gated_models_go_through_the_same_stages(tmp_path):
    settings = study.screen_settings("lstm")
    assert len({study.settings_name(s) for s in settings}) == 6 and {s["nodes"] for s in settings} == {47}
    for i, s in enumerate(settings):
        finish(tmp_path / "screen", s, 1, 0.9 - i / 100 if s["long_memory"] else 0.3 + i / 100)
    chosen = study.confirm_settings(tmp_path)
    assert [s["long_memory"] for s in chosen] == [True, True, True, False] and chosen[3]["lr"] == 0.003
    horn = study.command(study.screen_settings()[0], 1, "screen", "out", "data")
    for s in settings[:2]:
        lstm = study.command(s, 1, "screen", "out", "data", "lstm")
        assert ("--long-memory" in lstm) == s["long_memory"]
        assert all(option in horn and option in lstm for option in study.COMMON + ["--skip-test"])
