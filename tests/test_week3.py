"""Testes automatizados da Semana 3: benchmark_30.csv e sudoku/experiments.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sudoku.experiments import (
    board_to_str,
    count_cell_diffs,
    load_benchmark,
    pairwise_ltn_vs_lbm,
    run_empty_board_generation,
    run_one,
    str_to_board,
    summarize,
)
from sudoku.kb import build_kb, var_index


ROOT = Path(__file__).resolve().parent.parent


def test_benchmark_30_structure_and_sat_validity():
    bench_path = ROOT / "data" / "benchmark_30.csv"
    assert bench_path.exists(), "data/benchmark_30.csv deve existir"
    df = load_benchmark(bench_path)
    assert len(df) == 30
    assert list(df["difficulty"].value_counts().reindex(["easy", "medium", "hard"])) == [10, 10, 10]
    # Todos os 30 tabuleiros são distintos e bem-formados (4x4, valores 0..4)
    sigs = set()
    for b in df["board"]:
        assert len(b) == 4 and all(len(row) == 4 for row in b)
        assert all(0 <= v <= 4 for row in b for v in row)
        sigs.add(board_to_str(b))
    assert len(sigs) == 30


def test_load_benchmark_handles_headerless_and_headered(tmp_path):
    # Sem cabeçalho (padrão sample_boards.csv)
    df_sample = load_benchmark(ROOT / "data" / "sample_boards.csv")
    assert len(df_sample) == 6
    assert set(df_sample.columns) >= {"board", "difficulty", "n_clues"}
    assert df_sample.iloc[0]["difficulty"] == "easy"
    assert df_sample.iloc[0]["board"][0] == [1, 0, 0, 0]

    # Com cabeçalho opcional
    csv_with_header = tmp_path / "with_header.csv"
    csv_with_header.write_text(
        "c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15,difficulty\n"
        "1,0,0,0,0,0,4,0,0,3,0,0,0,0,0,2,easy\n",
        encoding="utf-8",
    )
    df_hdr = load_benchmark(csv_with_header)
    assert len(df_hdr) == 1
    assert df_hdr.iloc[0]["difficulty"] == "easy"
    assert df_hdr.iloc[0]["n_clues"] == 4


@pytest.mark.parametrize(
    "method",
    ["ltn", "lbm", "ltn+maxsat", "lbm+maxsat", "lbm+maxsat:random", "lbm+maxsat:greedy"],
)
def test_run_one_contract_and_validity(method):
    df = load_benchmark(ROOT / "data" / "sample_boards.csv")
    board = df.iloc[0]["board"]  # easy SAT
    res = run_one(board, method, timeout=60.0, seed=0)
    for key in ("method", "solved", "time", "n_viol"):
        assert key in res, f"Chave obrigatória ausente: {key}"
    assert res["method"] == method
    assert res["solved"] is True
    assert res["n_viol"] == 0
    assert res["time"] >= 0.0
    assert len(res["solution"]) == 16
    assert str_to_board(res["solution"])[0][0] == 1


def test_summarize_minimal_and_full_dataframes():
    # Minimal DataFrame (como poderia ser passado pelo _grader.py)
    df_min = pd.DataFrame(
        [
            {"method": "ltn", "difficulty": "easy", "solved": True, "time": 0.5, "n_viol": 0},
            {"method": "ltn", "difficulty": "easy", "solved": False, "time": 1.5, "n_viol": 4},
            {"method": "lbm", "difficulty": "hard", "solved": True, "time": 0.1, "n_viol": 0},
        ]
    )
    s = summarize(df_min)
    assert len(s) == 2
    row_ltn = s[(s["method"] == "ltn") & (s["difficulty"] == "easy")].iloc[0]
    assert row_ltn["solved_rate"] == pytest.approx(0.5)
    assert row_ltn["time_mean"] == pytest.approx(1.0)
    assert row_ltn["n_viol_mean"] == pytest.approx(2.0)


def test_pairwise_and_empty_gen_helpers():
    df_sample = load_benchmark(ROOT / "data" / "sample_boards.csv").iloc[[0, 2]].reset_index(drop=True)
    pw = pairwise_ltn_vs_lbm(df_sample, seeds=(0, 1))
    assert len(pw["df_pair"]) == 2
    # Board 0 (SAT único) ambos resolvem identicamente; Board 2 (UNSAT) ambos falham
    assert pw["agreement_matrix"]["both_solved"] == 1
    assert pw["agreement_matrix"]["both_failed"] == 1
    assert pw["df_pair"].iloc[0]["cells_diff"] == 0

    gen = run_empty_board_generation(n_samples=5, n_steps=20_000, seed_start=100)
    assert gen["n_valid"] == 5
    assert gen["n_unique"] >= 3
