"""Suíte de testes automatizados da Semana 2 (LBM + MaxSAT Repair).

Execução:
    python -m pytest -v tests/test_week2.py
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import pytest

from sudoku.kb import N, build_kb, var_index
from sudoku.lbm_solver import LogicalBoltzmannMachine, board_to_state, state_to_board
from sudoku.logging_utils import is_valid_solution
from sudoku.ltn_solver import solve as solve_ltn
from sudoku.maxsat_repair import (
    HEURISTICS,
    count_violations,
    heuristic_degree,
    heuristic_greedy,
    heuristic_random,
    repair,
    violated_clauses,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = ROOT / "data" / "sample_boards.csv"

VALID_FULL_BOARD = [
    [1, 2, 3, 4],
    [3, 4, 1, 2],
    [2, 1, 4, 3],
    [4, 3, 2, 1],
]


def _load_sample_boards():
    boards = []
    with SAMPLE_CSV.open() as f:
        for row in csv.reader(f):
            nums = list(map(int, row[:16]))
            board = [nums[i * 4 : (i + 1) * 4] for i in range(4)]
            boards.append((board, row[16]))
    return boards


# ===========================================================================
# 1. Testes da Logical Boltzmann Machine (sudoku/lbm_solver.py)
# ===========================================================================


def test_lbm_precompute_energy_and_violations_exact():
    kb = build_kb(VALID_FULL_BOARD)
    lbm = LogicalBoltzmannMachine(kb, lam=10.0)
    assert len(lbm._clause_idx) == 448 + 16

    x_valid = board_to_state(VALID_FULL_BOARD, noise=0.0)
    assert x_valid.shape == (64,)
    assert int(x_valid.sum()) == 16
    assert lbm.energy(x_valid) == 0.0
    assert lbm.n_violations(x_valid) == 0

    # Flipar um bit ativo quebra R1a, R2a, R3a, R4a e R5 => 5 cláusulas violadas
    x_bad = x_valid.copy()
    idx0 = var_index(1, 1, 1) - 1
    x_bad[idx0] = 0
    assert lbm.n_violations(x_bad) == 5
    assert lbm.energy(x_bad) == pytest.approx(50.0)

    # Avaliação contínua de clause_violation: phi_i = PROD (1 - val_x(l))
    x_half = np.full(64, 0.5, dtype=np.float64)
    # Cláusula 0 é R1a (tamanho 4): (1 - 0.5)^4 = 0.0625
    assert lbm.clause_violation(x_half, 0) == pytest.approx(0.0625)
    # Cláusula 1 é R1b (tamanho 2): (1 - 0.5)^2 = 0.25
    assert lbm.clause_violation(x_half, 1) == pytest.approx(0.25)


def test_lbm_incremental_delta_energy_matches_full_energy():
    """Garante que o cálculo incremental O(1) em sample() coincide exatamente com energy(x)."""
    board = _load_sample_boards()[2][0]  # UNSAT: força SA a rodar muitos passos sem zerar
    kb = build_kb(board)
    lbm = LogicalBoltzmannMachine(kb, lam=7.5)
    rng = np.random.default_rng(42)
    x_init = board_to_state(board, noise=0.25, rng=rng)

    best_x, best_energy, trace = lbm.sample(
        x_init, n_steps=2000, tau_init=10.0, tau_final=0.1, rng=rng, log_every=500
    )
    assert best_energy == pytest.approx(lbm.energy(best_x), abs=1e-12)
    assert lbm.n_violations(best_x) == round(best_energy / lbm.lam)
    assert len(trace) >= 2
    assert trace[0][0] == 0
    assert trace[0][1] == pytest.approx(lbm.energy(x_init), abs=1e-12)


def test_lbm_board_state_roundtrip_and_zero_cell():
    orig = [[1, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 1]]
    x = board_to_state(VALID_FULL_BOARD, noise=0.0)
    reconstructed = state_to_board(x, orig)
    assert reconstructed == VALID_FULL_BOARD

    # Se célula livre (1,2) ficar sem nenhum bit ativo, state_to_board preserva 0 (erro R1a visível)
    x_zero = x.copy()
    for k in range(1, 5):
        x_zero[var_index(1, 2, k) - 1] = 0
    b_zero = state_to_board(x_zero, orig)
    assert b_zero[0][1] == 0
    assert b_zero[0][0] == 1  # pista preservada


def test_lbm_solve_all_sample_boards_and_determinism():
    boards = _load_sample_boards()
    for idx in (0, 1, 3, 5):  # todos os 4 satisfatíveis
        b = boards[idx][0]
        lbm = LogicalBoltzmannMachine(build_kb(b), lam=10.0)
        res = lbm.solve(b, n_restarts=3, n_steps=20_000, seed=0)
        for key in ("x", "board", "energy", "n_viol", "trace"):
            assert key in res
        assert res["converged"] is True
        assert res["energy"] == 0.0
        assert res["n_viol"] == 0
        assert is_valid_solution(res["board"], b)

    # Determinismo com a mesma semente
    b0 = boards[0][0]
    r_a = LogicalBoltzmannMachine(build_kb(b0)).solve(b0, seed=7)
    r_b = LogicalBoltzmannMachine(build_kb(b0)).solve(b0, seed=7)
    assert r_a["board"] == r_b["board"]
    assert r_a["iters"] == r_b["iters"]

    # Tabuleiros UNSAT (2 e 4): nunca reportam converged=True
    for idx in (2, 4):
        b = boards[idx][0]
        res = LogicalBoltzmannMachine(build_kb(b)).solve(b, n_restarts=1, n_steps=5_000, seed=0)
        assert res["converged"] is False
        assert res["n_viol"] > 0
        assert res["energy"] > 0.0


def test_lbm_generative_from_empty_board():
    """Demonstra o caráter generativo da LBM: gera soluções válidas e diversas do vazio."""
    empty = [[0] * N for _ in range(N)]
    lbm = LogicalBoltzmannMachine(build_kb(empty), lam=10.0)
    generated = []
    for s in range(10):
        res = lbm.solve(empty, n_restarts=3, n_steps=20_000, seed=s)
        assert res["converged"] is True
        assert is_valid_solution(res["board"])
        generated.append(tuple(tuple(row) for row in res["board"]))
    unique_grids = set(generated)
    assert len(unique_grids) >= 6, f"Esperava diversidade generativa, obteve apenas {len(unique_grids)} únicas"


# ===========================================================================
# 2. Testes do MaxSAT Repair e das 3 Heurísticas (sudoku/maxsat_repair.py)
# ===========================================================================


def test_maxsat_heuristics_registry_and_behavior():
    assert set(HEURISTICS.keys()) == {"degree", "random", "greedy"}

    # Cria tabuleiro com conflito localizado em (1,2): valor 1 duplicado na linha 1, coluna 2 e bloco 1!
    bad = [row[:] for row in VALID_FULL_BOARD]
    bad[0][1] = 1  # (1,2) vira 1 -> conflita com (1,1)=1 na linha 1 e bloco 1, e (3,2)=1 na coluna 2!
    clauses = build_kb([[0] * N for _ in range(N)])
    viols = violated_clauses(bad, clauses)
    assert len(viols) > 0

    # degree: (1,2) aparece em conflito de linha, coluna E bloco -> maior grau
    deg_pick = heuristic_degree(bad, clauses, viols, k=1)
    assert deg_pick == [(1, 2)]

    # greedy: apesar de _eval_literal(0)==0, deve retornar célula válida e preferir a duplicada (1,2)
    greedy_pick = heuristic_greedy(bad, clauses, viols, k=1)
    assert greedy_pick == [(1, 2)]
    greedy_pick2 = heuristic_greedy(bad, clauses, viols, k=2)
    assert len(greedy_pick2) == 2 and len(set(greedy_pick2)) == 2

    # random: determinístico sob mesma semente e retorna somente células presentes em viols
    r1 = heuristic_random(bad, clauses, viols, k=2, rng=random.Random(123))
    r2 = heuristic_random(bad, clauses, viols, k=2, rng=random.Random(123))
    assert r1 == r2
    assert len(r1) == 2 and len(set(r1)) == 2
    r_np = heuristic_random(bad, clauses, viols, k=2, rng=np.random.default_rng(123))
    assert len(r_np) == 2


def test_maxsat_repair_zero_repairs_when_already_solved():
    b0 = _load_sample_boards()[0][0]
    res = repair(
        board=b0,
        solver_fn=lambda b: LogicalBoltzmannMachine(build_kb(b)).solve(b, seed=0),
        clauses=build_kb(b0),
        heuristic="degree",
        max_iter=5,
        verbose=False,
    )
    assert res["solved"] is True
    assert res["n_repairs"] == 0
    assert res["relaxed_clues"] == []
    assert len(res["history"]) == 1
    assert res["history"][0]["n_viol"] == 0
    assert is_valid_solution(res["board"], b0)


@pytest.mark.parametrize("heuristic", ["degree", "random", "greedy"])
@pytest.mark.parametrize("board_idx", [2, 4])
def test_maxsat_repair_unsat_boards_with_lbm(heuristic, board_idx):
    """Nos Boards 2 e 4 (UNSAT), todas as 3 heurísticas relaxam pista conflitante e convergem."""
    b_unsat = _load_sample_boards()[board_idx][0]
    res = repair(
        board=b_unsat,
        solver_fn=lambda b: LogicalBoltzmannMachine(build_kb(b)).solve(b, seed=0),
        clauses=build_kb(b_unsat),
        heuristic=heuristic,
        max_iter=10,
        seed=0,
        verbose=False,
    )
    assert res["solved"] is True
    assert res["n_repairs"] >= 1
    assert len(res["relaxed_clues"]) >= 1
    for entry in res["history"]:
        assert set(entry.keys()) >= {"iter", "n_viol", "reset_cells", "board"}

    # A solução final deve ser um Sudoku válido e preservar TODAS as pistas não relaxadas
    assert is_valid_solution(res["board"])
    relaxed = set(res["relaxed_clues"])
    for r in range(N):
        for c in range(N):
            if b_unsat[r][c] != 0 and (r + 1, c + 1) not in relaxed:
                assert res["board"][r][c] == b_unsat[r][c]


def test_maxsat_repair_escapes_local_minimum_preserving_all_clues():
    """Em tabuleiro consistente preso em mínimo local, MaxSAT repara SEM relaxar pistas R5."""
    orig = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    trapped_solution = [row[:] for row in VALID_FULL_BOARD]
    trapped_solution[0][1] = 1  # erro local em célula livre (1,2)

    def mock_trapped_solver(b):
        # Se receber o tabuleiro original esparso, cai no mínimo local;
        # se receber refinamento parcial com (1,2)==0 e as outras corretas, resolve!
        if b == orig:
            return {"board": [row[:] for row in trapped_solution]}
        sol = [row[:] for row in VALID_FULL_BOARD]
        return {"board": sol}

    res = repair(
        board=orig,
        solver_fn=mock_trapped_solver,
        clauses=build_kb(orig),
        heuristic="degree",
        max_iter=5,
        verbose=False,
    )
    assert res["solved"] is True
    assert res["n_repairs"] == 1
    assert res["relaxed_clues"] == []  # nenhuma pista original sacrificada!
    assert is_valid_solution(res["board"], orig)


def test_maxsat_repair_unsat_board2_with_ltn():
    """Integração real LTN + MaxSAT(degree) relaxando e resolvendo o Board 2 (UNSAT)."""
    b2 = _load_sample_boards()[2][0]
    res = repair(
        board=b2,
        solver_fn=lambda b: solve_ltn(b, max_iter=350, lr=3e-2, seed=0),
        clauses=build_kb(b2),
        heuristic="degree",
        max_iter=6,
        seed=0,
        verbose=False,
    )
    assert res["solved"] is True
    assert res["n_repairs"] >= 1
    assert len(res["relaxed_clues"]) >= 1
    assert is_valid_solution(res["board"])
