"""Tests for the figure and table scripts, on made-up results with known answers."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_figures  # noqa: E402
import make_tables  # noqa: E402


def write_run(folder, val_acc, test_acc, n_hidden, params):
    """val_acc: one list of member accuracies per epoch."""
    folder.mkdir(parents=True)
    (folder / "log.jsonl").write_text("".join(
        json.dumps({"epoch": e, "val_acc": acc}) + "\n" for e, acc in enumerate(val_acc, 1)))
    (folder / "summary.json").write_text(json.dumps({"members": [{"test_acc": a} for a in test_acc]}))
    (folder / "config.json").write_text(json.dumps({"n_hidden": n_hidden, "params_per_model": params}))


def test_nothing_is_drawn_or_written_without_results(tmp_path):
    assert make_figures.main(["--results", str(tmp_path), "--out", str(tmp_path / "figures")]) == []
    assert make_tables.main(["--results", str(tmp_path)]) == 0
    assert not (tmp_path / "tables.md").exists()


def test_smnist_table_and_figure_use_every_seed(tmp_path):
    e3 = tmp_path / "e3"
    write_run(e3 / "horn43_k3_seed1", [[0.1, 0.2, 0.3], [0.5, 0.6, 0.7]], [0.8, 0.9, 1.0], 43, 2418)
    for seed, (first, second, test) in enumerate([(0.2, 0.3, 0.4), (0.2, 0.5, 0.4), (0.2, 0.4, 0.4)], 1):
        write_run(e3 / f"gru_seed{seed}", [[first], [second]], [test], 25, 2360)
        write_run(e3 / f"lstm_seed{seed}", [[first], [second]], [test], 22, 2430)

    assert make_figures.main(["--results", str(tmp_path), "--out", str(tmp_path / "figures")]) == ["smnist_curves"]
    title, body = make_tables.smnist(tmp_path)
    assert "3 seeds" in title
    assert "| HORN-43 | 2418 | 0.200 ± 0.100 | 0.600 ± 0.100 | 0.900 ± 0.100 |" in body
    assert "| GRU-25 | 2360 | 0.200 ± 0.000 | 0.400 ± 0.100 | 0.400 ± 0.000 |" in body


def test_two_gpu_table_gives_the_speed_up_of_the_last_epoch(tmp_path):
    for gpus, speed in ((1, 100.0), (2, 150.0)):
        folder = tmp_path / "e2" / "ddp" / f"k3_batch64_{gpus}gpu"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"ensemble": 3, "args": {"batch_size": 64}}))
        (folder / "log.jsonl").write_text('{"seqs_per_s": 1.0}\n' + json.dumps({"seqs_per_s": speed}) + "\n")
    assert "| 3 | 64 | 100 | 150 | 1.50x |" in make_tables.two_gpus(tmp_path)[1]


def test_mean_sd_of_one_value_has_no_spread():
    assert make_tables.mean_sd([0.5]) == "0.500 ± 0.000"
    with pytest.raises(make_figures.Missing):
        make_tables.two_gpus(Path("does/not/exist"))


def test_readme_tables_are_replaced_and_the_rest_is_kept(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- results:start -->\nold\n<!-- results:end -->\nbottom\n")
    make_tables.update_readme(readme, "new table")
    make_tables.update_readme(readme, "new table")  # running it twice changes nothing more
    assert readme.read_text() == "top\n<!-- results:start -->\n\nnew table\n<!-- results:end -->\nbottom\n"


def test_tuned_baselines_are_chosen_on_validation_not_on_test(tmp_path):
    for lr, val, test in ((0.001, 0.8, 0.5), (0.01, 0.6, 0.9)):  # the better test score must not win
        for seed in (1, 2):
            folder = tmp_path / "e3_tuned" / f"gru_lr{lr}_seed{seed}"
            write_run(folder, [[val], [val - 0.1]], [test], 25, 2360)
            (folder / "config.json").write_text(json.dumps({"args": {"model": "gru", "lr": lr}}))
    (tmp_path / "e3_tuned" / "lstm_lr0.01_seed1").mkdir()  # a run that has not finished is left out
    body = make_tables.smnist_tuned(tmp_path)[1]
    assert "| GRU | 0.001 | 2 | 0.800 ± 0.000 | 0.500 ± 0.000 | yes |" in body
    assert "| GRU | 0.01 | 2 | 0.600 ± 0.000 | 0.900 ± 0.000 |  |" in body
    assert "LSTM" not in body
