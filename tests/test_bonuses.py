"""Testes automatizados dos Bônus da Prova Final (sudoku_9x9 e extra_strategies)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sudoku.experiments import load_benchmark
from sudoku.extra_strategies import (
    ac3_propagate,
    lbm_block_gibbs_solve,
    lbm_parallel_tempering_solve,
    solve_exact_partial_maxsat,
    solve_hybrid_ac3_lbm,
    solve_ltn_semantics,
)
from sudoku.logging_utils import is_valid_solution as is_valid_4x4
from sudoku_9x9.benchmark_9x9 import BOARD_EASY_45, BOARD_EASY_9X9, BOARD_UNSAT_9X9, verify_sat_9x9
from sudoku_9x9.kb import BASE_CLAUSE_COUNT, N_VARS, build_kb as build_kb_9x9, is_valid_solution as is_valid_9x9
from sudoku_9x9.lbm_solver import LogicalBoltzmannMachine9x9, board_to_state
from sudoku_9x9.ltn_solver import solve as solve_ltn_9x9
from sudoku_9x9.maxsat_repair import repair as repair_9x9, solve_exact_partial_maxsat_9x9


def test_bonus_9x9_kb_counts_and_sat():
    empty = [[0] * 9 for _ in range(9)]
    kb_empty = build_kb_9x9(empty)
    assert len(kb_empty) == BASE_CLAUSE_COUNT == 11_988
    assert N_VARS == 729

    n_clues = sum(1 for r in range(9) for c in range(9) if BOARD_EASY_9X9[r][c] != 0)
    kb_easy = build_kb_9x9(BOARD_EASY_9X9)
    assert len(kb_easy) == 11_988 + n_clues
    assert verify_sat_9x9(BOARD_EASY_9X9) is True
    assert verify_sat_9x9(BOARD_UNSAT_9X9) is False


def test_bonus_9x9_lbm_and_empty_generation():
    kb = build_kb_9x9(BOARD_EASY_9X9)
    lbm = LogicalBoltzmannMachine9x9(kb)
    res = lbm.solve(BOARD_EASY_9X9, mode="block_swap", n_restarts=5, n_steps=80_000, seed=0)
    assert res["converged"] is True
    assert res["energy"] == 0.0
    assert is_valid_9x9(res["board"], BOARD_EASY_9X9)

    # Verifica que energia do estado solução é exatamente 0.0 sobre todas as 11.988 cláusulas
    x_sol = board_to_state(res["board"])
    assert lbm.energy(x_sol) == 0.0
    assert lbm.n_violations(x_sol) == 0

    # Geração de Sudoku 9x9 válido a partir do tabuleiro vazio!
    empty = [[0] * 9 for _ in range(9)]
    lbm_e = LogicalBoltzmannMachine9x9(build_kb_9x9(empty))
    gen = lbm_e.solve(empty, mode="block_swap", n_restarts=3, n_steps=80_000, seed=42)
    assert gen["converged"] is True
    assert is_valid_9x9(gen["board"])


def test_bonus_9x9_ltn_and_maxsat_unsat():
    torch.set_num_threads(1)
    # LTN 9x9 resolve tabuleiro fácil de 45 pistas
    res_ltn = solve_ltn_9x9(BOARD_EASY_45, max_iter=1000, lr=5e-2, seed=0)
    assert res_ltn["converged"] is True
    assert is_valid_9x9(res_ltn["board"], BOARD_EASY_45)

    # Oráculo RC2 encontra exatamente 1 pista inconsistente em BOARD_UNSAT_9X9
    rc2 = solve_exact_partial_maxsat_9x9(BOARD_UNSAT_9X9)
    assert rc2["solved"] is True
    assert rc2["cost"] == 1
    assert is_valid_9x9(rc2["board"])

    # LBM + MaxSAT(degree) resolve BOARD_UNSAT_9X9 relaxando pista
    kb_u = build_kb_9x9(BOARD_UNSAT_9X9)
    call_i = 0

    def _lbm_fn(b):
        nonlocal call_i
        m = LogicalBoltzmannMachine9x9(build_kb_9x9(b))
        out = m.solve(b, mode="block_swap", n_restarts=3, n_steps=60_000, seed=call_i)
        call_i += 1
        return out["board"]

    rep = repair_9x9(BOARD_UNSAT_9X9, _lbm_fn, clauses=kb_u, heuristic="degree", max_iter=6, seed=0)
    assert rep["solved"] is True
    assert len(rep["relaxed_clues"]) >= 1
    assert is_valid_9x9(rep["board"])


def test_bonus_extra_strategies_4x4():
    torch.set_num_threads(1)
    bench = load_benchmark("data/sample_boards.csv")
    b_easy = bench.iloc[0]["board"]
    b_unsat = bench.iloc[2]["board"]
    b_multi = bench.iloc[5]["board"]

    # 1. LTN com semântica alternativa (OrLuk e Łukasiewicz)
    r_orluk = solve_ltn_semantics(b_easy, semantics="product_orluk", max_iter=500, seed=0)
    assert r_orluk["converged"] is True
    assert is_valid_4x4(r_orluk["board"], b_easy)

    # 2. Block-Gibbs por célula e Parallel Tempering na LBM
    r_gibbs = lbm_block_gibbs_solve(b_easy, seed=0)
    assert r_gibbs["converged"] is True
    assert is_valid_4x4(r_gibbs["board"], b_easy)

    r_pt = lbm_parallel_tempering_solve(b_easy, seed=0)
    assert r_pt["converged"] is True
    assert is_valid_4x4(r_pt["board"], b_easy)

    # 3. Oráculo exato RC2: 0 relaxamentos em SAT, exatamente 1 em UNSAT Board 2
    rc2_sat = solve_exact_partial_maxsat(b_easy)
    assert rc2_sat["min_relaxed"] == 0
    assert is_valid_4x4(rc2_sat["board"], b_easy)

    rc2_unsat = solve_exact_partial_maxsat(b_unsat)
    assert rc2_unsat["min_relaxed"] == 1
    assert is_valid_4x4(rc2_unsat["board"])

    # 4. Híbrido AC-3 + LBM + RC2
    red, consistent, deduced = ac3_propagate(b_easy)
    assert consistent is True and deduced == 12
    assert is_valid_4x4(red, b_easy)

    h_multi = solve_hybrid_ac3_lbm(b_multi, seed=0)
    assert h_multi["solved"] is True
    assert is_valid_4x4(h_multi["board"], b_multi)

    h_unsat = solve_hybrid_ac3_lbm(b_unsat, seed=0)
    assert h_unsat["solved"] is True
    assert h_unsat["consistent_input"] is False
    assert len(h_unsat["relaxed_clues"]) == 1
