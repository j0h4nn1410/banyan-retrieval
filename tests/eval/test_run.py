import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from retrieval.encoders.base import EncoderOutput
from retrieval.encoders.dino import EncoderConfig
from retrieval.eval.evaluate import QueryMetrics, evaluate
from retrieval.eval.run import (
    PER_QUERY,
    RUN_JSON,
    Expected,
    MethodResult,
    chance_r_at_1,
    diff_runs,
    evaluate_methods,
    git_state,
    main,
    parse_args,
    per_query_arrays,
    pool_all,
    run_info,
    validity_checks,
)
from retrieval.features.extract import cache_key
from retrieval.features.store import FeatureStore, FeatureWriter
from retrieval.pooling import POOLERS

# Train and eval classes alternate, so eval rows are NOT contiguous: code that
# assumes a block of eval rows would pair features with the wrong labels.
# Train: classes 1, 2 x 3 images. Eval: classes 101-103 x 4 images.
LABELS = np.array(
    [1, 101, 2, 102, 103, 1, 101, 2, 102, 103, 1, 101, 2, 102, 103, 101, 102, 103],
    dtype=np.int64,
)
FAKE_EXPECTED = Expected(train_rows=6, eval_rows=12, r_min=3, r_max=3)
GRID, DIM = 2, 4
CACHE = "cache"


def _features(labels: np.ndarray) -> EncoderOutput:
    """One random direction per class plus small noise: retrieval is perfect."""
    g = torch.Generator().manual_seed(0)
    centres = {int(c): torch.randn(DIM, generator=g) for c in np.unique(labels)}
    base = torch.stack([centres[int(c)] for c in labels])
    n = len(labels)
    cls = base + 0.01 * torch.randn(n, DIM, generator=g)
    patches = base[:, None, None, :] + 0.01 * torch.randn(
        n, GRID, GRID, DIM, generator=g
    )
    return EncoderOutput(cls, patches)


def _fake_data_root(root: Path) -> Path:
    """CUB metadata files (no images) and a matching cache with the real key."""
    cub = root / "cub" / "CUB_200_2011"
    cub.mkdir(parents=True)
    ids = np.arange(1, len(LABELS) + 1, dtype=np.int64)
    (cub / "images.txt").write_text("".join(f"{i} img{i}.jpg\n" for i in ids))
    (cub / "image_class_labels.txt").write_text(
        "".join(f"{i} {c}\n" for i, c in zip(ids, LABELS, strict=True))
    )
    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    writer = FeatureWriter(root / CACHE, key, ids)
    writer.append(_features(LABELS))
    writer.close()
    return root


def _store(root: Path) -> FeatureStore:
    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    return FeatureStore(root / CACHE, key, np.arange(1, len(LABELS) + 1))


def _result(hit1: list[bool], r: list[int]) -> MethodResult:
    q = len(hit1)
    return MethodResult(
        dim=DIM,
        metrics=QueryMetrics(
            hit_at={1: np.array(hit1, dtype=np.bool_)},
            ap_at_r=np.zeros(q),
            r=np.array(r, dtype=np.int64),
            self_not_first=0,
        ),
    )


@pytest.mark.parametrize("chunk_size", [1, 4, 18, 100])
def test_pool_all_matches_one_read(tmp_path, chunk_size):
    store = _store(_fake_data_root(tmp_path))
    everything = store.read(np.arange(len(LABELS), dtype=np.int64))

    pooled = pool_all(store, POOLERS, chunk_size)

    assert set(pooled) == set(POOLERS)
    for name, pooler in POOLERS.items():
        torch.testing.assert_close(pooled[name], pooler(everything))


def test_pool_all_rejects_chunk_size_zero(tmp_path):
    store = _store(_fake_data_root(tmp_path))
    with pytest.raises(ValueError, match=r"chunk_size must be >= 1, got 0"):
        pool_all(store, POOLERS, 0)


def test_chance_r_at_1_hand_computed():
    # R = [2, 2, 2, 1, 1]; each query draws its rank 1 from 4 others.
    # mean(R / 4) = (8 / 5) / 4 = 0.4
    labels = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    assert chance_r_at_1(labels) == pytest.approx(0.4)


# Eval: 2 classes x 4 images -> R = 3. Chance = 3 / 7, floor = 6 / 7 = 0.857.
EVAL = np.array([5, 5, 5, 5, 6, 6, 6, 6], dtype=np.int64)
TRAIN = np.array([1, 1, 2, 2], dtype=np.int64)
CLEAN = Expected(train_rows=4, eval_rows=8, r_min=3, r_max=3)
ALL_HIT = [True] * 8
R3 = [3] * 8


def test_validity_checks_pass_on_clean_run():
    checks = validity_checks(TRAIN, EVAL, {"m": _result(ALL_HIT, R3)}, CLEAN)
    assert {name: c.status for name, c in checks.items()} == {
        "V2": "pass",
        "V3": "pass",
        "V4": "pass",
        "V5": "pass",
        "V6": "pass",
        "V7": "pass",
    }


@pytest.mark.parametrize(
    "case, failing",
    [
        ("class_overlap", "V2"),
        ("row_count", "V2"),
        ("r_out_of_range", "V6"),
        ("r_not_class_size", "V6"),
        ("below_chance_floor", "V7"),
    ],
)
def test_validity_checks_fail(case, failing):
    train, expected, hit1, r = TRAIN, CLEAN, ALL_HIT, R3
    if case == "class_overlap":
        train = np.array([1, 1, 2, 5], dtype=np.int64)
    elif case == "row_count":
        expected = Expected(train_rows=5, eval_rows=8, r_min=3, r_max=3)
    elif case == "r_out_of_range":
        expected = Expected(train_rows=4, eval_rows=8, r_min=1, r_max=2)
    elif case == "r_not_class_size":
        r = [3, 3, 3, 4, 3, 3, 3, 3]
    elif case == "below_chance_floor":
        # 6 of 8 hits = 0.75, not above the floor 0.857.
        hit1 = [True] * 6 + [False] * 2

    checks = validity_checks(train, EVAL, {"m": _result(hit1, r)}, expected)

    assert [name for name, c in checks.items() if c.status != "pass"] == [failing]


def test_evaluate_methods_fits_on_train_rows():
    # Train rows have a different mean and scale than eval rows, so fitting
    # the post-processing on any other rows would change the rankings.
    g = torch.Generator().manual_seed(0)
    x = torch.randn(18, 6, generator=g)
    train_idx = np.flatnonzero(LABELS <= 100)
    eval_idx = np.flatnonzero(LABELS > 100)
    x[train_idx] = x[train_idx] * 5 + 3
    eval_labels = LABELS[eval_idx]

    results = evaluate_methods({"m": x}, train_idx, eval_idx, eval_labels)

    want = evaluate(x[train_idx], x[eval_idx], eval_labels)
    got = results["m"].metrics
    assert results["m"].dim == 6
    np.testing.assert_array_equal(got.ap_at_r, want.ap_at_r)
    for k in want.hit_at:
        np.testing.assert_array_equal(got.hit_at[k], want.hit_at[k])


def _save(path: Path, results: dict[str, MethodResult]) -> Path:
    np.savez(path, **per_query_arrays(results))
    return path


def test_diff_runs_counts_differing_queries(tmp_path):
    a = {"m": _result(ALL_HIT, R3), "n": _result(ALL_HIT, R3)}
    # "m": hit@1 differs at queries 2 and 5, R at query 2. Union {2, 5} = 2
    # queries (not 3: query 2 counts once; not 1: R is not the only array).
    b = {
        "m": _result(
            [True, True, False, True, True, False, True, True], [3, 3, 4] + [3] * 5
        ),
        "n": _result(ALL_HIT, R3),
    }

    assert diff_runs(_save(tmp_path / "a.npz", a), _save(tmp_path / "a2.npz", a)) == {
        "m": 0,
        "n": 0,
    }
    assert diff_runs(_save(tmp_path / "a.npz", a), _save(tmp_path / "b.npz", b)) == {
        "m": 2,
        "n": 0,
    }


def test_diff_runs_rejects_different_arrays(tmp_path):
    a = _save(tmp_path / "a.npz", {"m": _result(ALL_HIT, R3)})
    b = _save(tmp_path / "b.npz", {"n": _result(ALL_HIT, R3)})
    with pytest.raises(ValueError, match=r"hold different arrays"):
        diff_runs(a, b)


def test_parse_args_defaults_and_rejects(tmp_path, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_DATA_ROOT", str(tmp_path))
    config = parse_args(["--out", "runs/x"])
    assert config.cache == tmp_path / "features" / "cub-dinov3-vits16-final_norm-256"
    assert config.methods == ("cls", "mean", "binomial", "cls_mean")

    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--methods", "mean", "mean"])
    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--chunk-size", "0"])


def _run(root: Path, out: str, *extra: str) -> dict:
    argv = ["--out", str(root / out), "--data-root", str(root)]
    argv += ["--cache", str(root / CACHE), "--chunk-size", "5", *extra]
    return main(argv, expected=FAKE_EXPECTED)


def test_main_withholds_table_until_rerun_matches(tmp_path, capsys):
    root = _fake_data_root(tmp_path)

    first = _run(root, "a")
    printed = capsys.readouterr().out

    assert {n: c["status"] for n, c in first["checks"].items()} == {
        "V1": "pass", "V2": "pass", "V3": "pass", "V4": "pass",
        "V5": "pass", "V6": "pass", "V7": "pass", "V8": "pending",
    }  # fmt: skip
    assert "table not printed" in printed
    assert "map_at_r" not in printed
    # Classes are well separated, so every method finds a same-class image
    # first; this fails if features and labels are paired by the wrong rows.
    assert {m: row["r_at_1"] for m, row in first["table"].items()} == {
        "cls": 100.0, "mean": 100.0, "binomial": 100.0, "cls_mean": 100.0,
    }  # fmt: skip
    assert first["table"]["cls_mean"]["dim"] == 2 * DIM
    assert json.loads((root / "a" / RUN_JSON).read_text())["checks"] == first["checks"]
    with np.load(root / "a" / PER_QUERY) as arrays:
        assert len(arrays.files) == 4 * 6  # 4 methods x (4 hit@k, AP@R, R)
        np.testing.assert_array_equal(arrays["mean.r"], np.full(12, 3))

    second = _run(root, "b", "--compare-with", str(root / "a"))
    printed = capsys.readouterr().out

    assert second["checks"]["V8"]["status"] == "pass"
    assert "table not printed" not in printed
    assert "map_at_r" in printed


def test_main_refuses_to_overwrite_a_finished_run(tmp_path):
    root = _fake_data_root(tmp_path)
    _run(root, "a")
    with pytest.raises(FileExistsError, match=r"a finished run already exists"):
        _run(root, "a")


def test_main_fails_rerun_check_when_a_query_differs(tmp_path, capsys):
    root = _fake_data_root(tmp_path)
    _run(root, "a")
    # Change one stored AP@R value of the first run, as a nondeterministic
    # result would.
    with np.load(root / "a" / PER_QUERY) as file:
        arrays = {key: file[key] for key in file.files}
    arrays["mean.ap_at_r"][0] = 0.5
    np.savez(root / "a" / PER_QUERY, **arrays)
    capsys.readouterr()

    second = _run(root, "b", "--compare-with", str(root / "a"))

    assert second["checks"]["V8"]["status"] == "fail"
    assert (
        "{'binomial': 0, 'cls': 0, 'cls_mean': 0, 'mean': 1}"
        in second["checks"]["V8"]["detail"]
    )
    assert "table not printed" in capsys.readouterr().out


# --- git_state ---------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A throwaway repo with one commit (tracked.txt) and a .gitignore."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init")
    # Local config only: the global git config is never read or changed.
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "commit.gpgsign", "false")
    (root / "tracked.txt").write_text("a\n")
    (root / ".gitignore").write_text("ignored.txt\n")
    _git(root, "add", "tracked.txt", ".gitignore")
    _git(root, "commit", "-m", "init")
    return root


def test_git_state_clean(repo):
    state = git_state(repo)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert state == {"git_commit": head, "git_dirty": False, "git_dirty_paths": []}
    assert len(head) == 40


def test_git_state_modified_tracked_file(repo):
    (repo / "tracked.txt").write_text("changed\n")
    state = git_state(repo)
    assert state["git_dirty"] is True
    assert state["git_dirty_paths"] == ["tracked.txt"]


def test_git_state_staged_new_file(repo):
    (repo / "staged.py").write_text("x = 1\n")
    _git(repo, "add", "staged.py")
    state = git_state(repo)
    assert state["git_dirty"] is True
    assert state["git_dirty_paths"] == ["staged.py"]


def test_git_state_untracked_file_is_dirty(repo):
    (repo / "new_module.py").write_text("x = 1\n")
    state = git_state(repo)
    assert state["git_dirty"] is True
    assert state["git_dirty_paths"] == ["new_module.py"]


def test_git_state_ignored_file_is_clean(repo):
    (repo / "ignored.txt").write_text("x\n")
    state = git_state(repo)
    assert state["git_dirty"] is False
    assert state["git_dirty_paths"] == []


def test_git_state_lists_at_most_20_paths(repo):
    for i in range(25):
        (repo / f"u{i:02d}.txt").write_text("x\n")
    state = git_state(repo)
    assert state["git_dirty"] is True
    assert len(state["git_dirty_paths"]) == 20


def test_git_state_not_a_repository(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    assert git_state(folder) == {
        "git_commit": None,
        "git_dirty": None,
        "git_dirty_paths": None,
    }


def test_git_state_git_missing(repo, monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert git_state(repo) == {
        "git_commit": None,
        "git_dirty": None,
        "git_dirty_paths": None,
    }


def test_run_info_keeps_git_keys():
    info = run_info()
    for key in ("git_commit", "git_dirty", "git_dirty_paths", "torch", "numpy"):
        assert key in info
