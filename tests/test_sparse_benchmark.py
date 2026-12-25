"""Offline checks. Tests with generated plots need the heads extra."""

import json
import math

import pytest
import torch

from benchmarks.sparse_heads.__main__ import main, parse_args
from benchmarks.sparse_heads.byte import ByteTask
from benchmarks.sparse_heads.data import binary_data, load_pool, split
from benchmarks.sparse_heads.experiment import BinaryTask, compare, grid
from benchmarks.sparse_heads.report import distribution, milestones
from engramer.heads import BytePredictor, LogisticHead


def options(*flags):
    return parse_args(["--smoke", "--device", "cpu", *flags])


def test_rule_pool_and_train_only_vocab(monkeypatch):
    args = options(
        "--documents",
        "4",
        "--train",
        "2",
        "--validation",
        "1",
        "--test",
        "1",
        "--max-words",
        "3",
    )
    rows = ["Has HAS! green", "has has green tail", "THEY... when", "alien", "singular"]
    monkeypatch.setattr(
        "benchmarks.sparse_heads.data.source", lambda _: ({"text": s} for s in rows)
    )
    pool, info = load_pool(args)
    assert info["rows_read"] == 5
    assert [label for _, label in pool] == [-1, 1, -1, -1]
    assert split(pool, args, 42) == split(pool, args, 42)
    assert len({r for part in split(pool, args, 42).values() for r in part}) == 4
    splits = {"train": pool[:2], "validation": pool[2:3], "test": pool[3:]}
    data, info = binary_data(splits, args)
    assert info["features"] == 4
    torch.testing.assert_close(data["train"][0][0], torch.tensor([0.5, -0.5, -0.5, 0.5]))
    torch.testing.assert_close(data["test"][0], torch.full((1, 4), -0.5))


def test_education_local_input_requires_real_scores(tmp_path):
    source = tmp_path / "rows.jsonl"
    args = parse_args(
        [
            "--task",
            "education",
            "--input",
            str(source),
            "--train",
            "1",
            "--test",
            "1",
            "--validation",
            "1",
            "--documents",
            "3",
        ]
    )
    rows = [{"text": str(i), "score": s} for i, s in enumerate([3.49, 3.5, 4.0])]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pool, _ = load_pool(args)
    assert [label for _, label in pool] == [-1, 1, 1]
    source.write_text('{"text":"missing"}\n')
    with pytest.raises(ValueError, match="score"):
        load_pool(args)


def test_search_never_scores_test_candidates(monkeypatch):
    args = options("--rates", "0.02", "0.1", "--decays", "0", "0.005", "--steps", "3")
    assert grid(args, "quadratic") == grid(args, "l2") == grid(args, "l1")
    pool, _ = load_pool(args)
    task = BinaryTask(split(pool, args, 0), args)
    calls = []
    evaluate = task.evaluate

    def track(head, part):
        calls.append(part)
        return evaluate(head, part)

    monkeypatch.setattr(task, "evaluate", track)
    result = compare(task, args, 0, "quadratic")
    assert calls[:4] == ["validation"] * 4
    assert calls.count("test") == 2
    assert result["curve"][-1]["validation"]["loss"] == min(
        trial["validation_loss"] for trial in result["trials"]
    )


def test_logged_milestones_and_missing_values():
    def measure(test, fit):
        curve = [
            {
                "step": i * 2,
                "train": {"accuracy": float(i >= fit)},
                "test": {"accuracy": a},
                "effective_features": 1,
            }
            for i, a in enumerate(test)
        ]
        return milestones(curve, 0.95, 4)

    result = measure([0.94, 0.99, 0.94, 0.95, 1.0], 1)
    assert result["sustained_step"] == 6
    assert result["delay"] == 4 and result["meets_min_delay"]
    assert measure([0.99, 0.99], 1)["delay"] == -2
    assert measure([0.99, 0.9], 0)["sustained_step"] is None
    assert measure([0.99, 0.99], 3)["delay"] is None
    assert distribution([1, None, 7])["median"] == 4
    assert distribution([None])["n"] == 0


@pytest.mark.parametrize("memory", [False, True])
def test_bytes_match_per_prefix_despite_collisions(memory):
    args = options("--task", "byte", "--dim", "1", "--order", "3")
    docs = [b"ab", b"ac", "猫".encode()]
    task = ByteTask({"train": [b"xab"], "validation": [b"ab"], "test": docs}, args)
    # The shorter test prefix "a" occurred inside "xa". No document boundary target.
    assert task.data["test"].y.tolist() == [98, 99, *docs[2][1:]]
    assert task.data["test"].unseen.tolist() == [False, True, True, True]
    assert task.evaluate(LogisticHead(1, "l2", classes=256, device="cpu"), "test")[
        "bpb"
    ] == pytest.approx(8)
    task.use_memory(memory)
    head = LogisticHead(1, classes=256, device="cpu")
    predictor = BytePredictor(head, args.order, task.memory)
    bits = [
        -predictor.next_logits(doc[:i]).log_softmax(0)[doc[i]].item() / math.log(2)
        for doc in docs
        for i in range(1, len(doc))
    ]
    metrics = task.evaluate(head, "test")
    assert metrics["bpb"] == pytest.approx(sum(bits) / len(bits))
    assert metrics["unseen_bpb"] == pytest.approx(sum(bits[1:]) / 3)
    assert task.evaluate(head, "validation")["unseen_accuracy"] is None


def test_byte_experiment_offline(tmp_path):
    main(
        [
            "--smoke",
            "--device",
            "cpu",
            "--task",
            "byte",
            "--steps",
            "2",
            "--generate",
            "4",
            "--no-plot",
            "--output-dir",
            str(tmp_path),
        ]
    )
    result = json.loads((tmp_path / "sparse_heads.json").read_text())
    assert result["splits"][0]["memory"]["nnz"] > 0
    assert result["data"]["source"] == "synthetic"
    assert len(result["runs"]) == 6
    for run in result["runs"]:
        assert run["curve"][-1]["test"]["bpb"] > 0
        assert len(bytes.fromhex(run["generation"]["hex"])) == 4


def test_cpu_plot_and_controls(tmp_path):
    pytest.importorskip("matplotlib")
    main(["--smoke", "--device", "cpu", "--output-dir", str(tmp_path)])
    result = json.loads((tmp_path / "sparse_heads.json").read_text())
    runs = {run["model"]: run for run in result["runs"]}
    assert runs["small_init"]["alpha"] == 0.1
    assert runs["no_decay"]["decay"] == 0
    assert runs["quadratic"]["lr"] == 0.025
    assert runs["l1"]["lr"] == runs["l2"]["lr"] == 0.4
    assert (tmp_path / "sparse_heads.png").read_bytes().startswith(b"\x89PNG")
