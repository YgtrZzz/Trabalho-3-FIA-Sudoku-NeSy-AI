"""Suíte de testes automatizados da Semana 1 (KB R1–R5, LTN e Logging).

Execução:
    pytest -v tests/test_week1.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import ltn
import pytest
import torch
from pysat.solvers import Minisat22

from sudoku.kb import (
    N,
    N_BLOCKS,
    block_cells,
    block_of,
    build_kb,
    clause_block_has_value,
    clause_block_unique,
    clause_cell_has_value,
    clause_cell_unique,
    clause_col_has_value,
    clause_col_unique,
    clause_prefilled,
    clause_row_has_value,
    clause_row_unique,
    var_index,
    write_cnf,
)
from sudoku.logging_utils import format_board, is_valid_solution, violations_by_rule
from sudoku.ltn_solver import (
    LTNSudoku,
    _make_predicates,
    _make_variables,
    compute_R1,
    compute_R2,
    compute_R3,
    compute_R4,
    extract_solution,
    ltn_loss,
    solve,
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


def _kb_to_dimacs(clauses):
    return [
        [var_index(r, c, k) if s == +1 else -var_index(r, c, k) for (r, c, k, s) in cl]
        for cl in clauses
    ]


def _encode_board_logits(board, high=12.0, low=-12.0) -> torch.Tensor:
    t = torch.full((N, N, N), low)
    for r in range(N):
        for c in range(N):
            k = board[r][c]
            if k > 0:
                t[r, c, k - 1] = high
    return t


# ===========================================================================
# 1. Testes da Base de Conhecimento (sudoku/kb.py)
# ===========================================================================


def test_kb_individual_rule_counts_and_bounds():
    assert len(clause_cell_has_value(1, 1)) == 4
    assert len(clause_cell_unique(1, 1)) == 6
    assert len(clause_row_has_value(2, 3)) == 4
    assert len(clause_row_unique(2, 3)) == 6
    assert len(clause_col_has_value(4, 2)) == 4
    assert len(clause_col_unique(4, 2)) == 6
    assert len(clause_block_has_value(3, 1)) == 4
    assert len(clause_block_unique(3, 1)) == 6

    empty = [[0] * N for _ in range(N)]
    kb = build_kb(empty)
    assert len(kb) == 448
    assert sum(1 for cl in kb if len(cl) == 4) == 64
    assert sum(1 for cl in kb if len(cl) == 2) == 384

    for cl in kb:
        for r, c, k, sign in cl:
            assert 1 <= r <= N
            assert 1 <= c <= N
            assert 1 <= k <= N
            assert sign in (+1, -1)


def test_var_index_bijection():
    seen = {var_index(r, c, k) for r in range(1, 5) for c in range(1, 5) for k in range(1, 5)}
    assert seen == set(range(1, 65))


def test_kb_prefilled_and_total_count():
    board = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    r5 = clause_prefilled(board)
    assert len(r5) == 4
    assert [(1, 1, 1, +1)] in r5
    assert [(2, 3, 4, +1)] in r5
    assert [(3, 2, 3, +1)] in r5
    assert [(4, 4, 2, +1)] in r5
    assert len(build_kb(board)) == 452


def test_kb_empty_board_has_exact_288_valid_sudoku_models():
    """Prova exaustiva via SAT (Minisat22) de corretude e completude de R1–R4."""
    empty = [[0] * N for _ in range(N)]
    kb = build_kb(empty)
    with Minisat22(bootstrap_with=_kb_to_dimacs(kb)) as solver:
        models = list(solver.enum_models())
    assert len(models) == 288

    for m in models:
        pos = {v for v in m if v > 0}
        grid = [[0] * N for _ in range(N)]
        for r in range(1, 5):
            for c in range(1, 5):
                ks = [k for k in range(1, 5) if var_index(r, c, k) in pos]
                assert len(ks) == 1
                grid[r - 1][c - 1] = ks[0]
        assert is_valid_solution(grid)


def test_write_cnf_and_sample_boards_cross_validation(tmp_path):
    """Valida todos os 6 tabuleiros de sample_boards.csv via DIMACS + Minisat22."""
    expected_models = [1, 1, 0, 1, 0, 2]
    boards = _load_sample_boards()
    assert len(boards) == 6

    for idx, ((board, _diff), exp_count) in enumerate(zip(boards, expected_models)):
        p = sum(1 for row in board for v in row if v != 0)
        kb = build_kb(board)
        assert len(kb) == 448 + p

        cnf_path = tmp_path / f"board_{idx}.cnf"
        write_cnf(kb, str(cnf_path))
        lines = cnf_path.read_text().strip().splitlines()
        assert lines[0] == f"p cnf 64 {448 + p}"
        assert len(lines) == 1 + 448 + p
        cnf = [[int(x) for x in line.split()[:-1]] for line in lines[1:]]
        with Minisat22(bootstrap_with=cnf) as solver:
            models = list(solver.enum_models())
        assert len(models) == exp_count


# ===========================================================================
# 2. Testes do Solucionador LTN (sudoku/ltn_solver.py)
# ===========================================================================


def test_ltn_x_block_matches_kb_block_cells():
    model = LTNSudoku()
    with torch.no_grad():
        model.x_tensor.copy_(torch.arange(64, dtype=torch.float32).reshape(4, 4, 4) / 64.0)

    for b in range(1, N_BLOCKS + 1):
        cells = block_cells(b)
        for idx, (r, c) in enumerate(cells):
            dr, dc = divmod(idx, 2)
            assert block_of(r, c) == b
            for k in range(N):
                v_cell = model.x(torch.tensor(r - 1), torch.tensor(c - 1), torch.tensor(k))
                v_blk = model.x_block(
                    torch.tensor(b - 1), torch.tensor(dr), torch.tensor(dc), torch.tensor(k)
                )
                assert torch.isclose(v_cell, v_blk)


def test_ltn_rules_discriminate_valid_vs_violated_boards():
    vars_map = _make_variables()
    v = vars_map

    def eval_rules(logits: torch.Tensor):
        m = LTNSudoku()
        with torch.no_grad():
            m.x_tensor.copy_(logits)
        x_fn, x_fn_block = _make_predicates(m)
        return {
            "R1": compute_R1(x_fn, v["r"], v["c"], v["k"], v["k1"], v["k2"]).value.item(),
            "R2": compute_R2(x_fn, v["r"], v["c"], v["k"], v["c1"], v["c2"]).value.item(),
            "R3": compute_R3(x_fn, v["r"], v["c"], v["k"], v["r1"], v["r2"]).value.item(),
            "R4": compute_R4(
                x_fn_block, v["b"], v["k"], v["dr"], v["dc"], v["dr1"], v["dc1"], v["dr2"], v["dc2"]
            ).value.item(),
        }

    valid_sats = eval_rules(_encode_board_logits(VALID_FULL_BOARD))
    for rule, val in valid_sats.items():
        assert val > 0.78, f"{rule} deveria ser alto em tabuleiro válido, obteve {val}"

    # Violação de R1: célula (0,0) com dois dígitos ativos (1 e 2)
    t_r1 = _encode_board_logits(VALID_FULL_BOARD)
    t_r1[0, 0, 1] = 12.0
    assert eval_rules(t_r1)["R1"] < valid_sats["R1"] - 0.05

    # Violação de R2: linha 0 com dígito 1 duplicado (trocando (0,1)=2 para 1)
    bad_row = [row[:] for row in VALID_FULL_BOARD]
    bad_row[0][1] = 1
    assert eval_rules(_encode_board_logits(bad_row))["R2"] < valid_sats["R2"] - 0.1

    # Violação de R3: coluna 0 com dígito 1 duplicado (trocando (1,0)=3 para 1)
    bad_col = [row[:] for row in VALID_FULL_BOARD]
    bad_col[1][0] = 1
    assert eval_rules(_encode_board_logits(bad_col))["R3"] < valid_sats["R3"] - 0.1

    # Violação de R4 (diagonal dentro do bloco 1, sem violar R2/R3? Basta duplicar no bloco)
    bad_blk = [
        [1, 2, 3, 4],
        [4, 1, 2, 3],  # bloco 1 tem dois '1' em (0,0) e (1,1)
        [2, 3, 4, 1],
        [3, 4, 1, 2],
    ]
    assert eval_rules(_encode_board_logits(bad_blk))["R4"] < valid_sats["R4"] - 0.1


def test_ltn_loss_and_gradients_finite():
    model = LTNSudoku()
    board = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    loss = ltn_loss(model, board, lambda_prefilled=10.0)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert model.x_tensor.grad is not None
    assert torch.all(torch.isfinite(model.x_tensor.grad))
    assert model.x_tensor.grad.abs().sum().item() > 0


def test_ltn_solve_converges_on_valid_sample_and_detects_unsat():
    boards = _load_sample_boards()

    # Board 0 (easy, satisfatível)
    res0 = solve(boards[0][0], max_iter=1500, lr=1e-2, seed=0)
    for key in ("board", "sat", "iters", "converged", "trace"):
        assert key in res0
    assert res0["converged"] is True
    assert is_valid_solution(res0["board"], boards[0][0])
    assert len(res0["trace"]) >= 2

    # Determinismo com a mesma semente
    res0_dup = solve(boards[0][0], max_iter=1500, lr=1e-2, seed=0)
    assert res0["board"] == res0_dup["board"]
    assert res0["iters"] == res0_dup["iters"]

    # Board 2 (medium, UNSAT): não pode reportar converged=True
    res2 = solve(boards[2][0], max_iter=300, lr=1e-2, seed=0)
    assert res2["converged"] is False
    assert res2["n_viol"] > 0


def test_extract_solution_preserves_prefilled():
    model = LTNSudoku()
    with torch.no_grad():
        model.x_tensor.fill_(-5.0)
        model.x_tensor[:, :, 3] = 5.0  # modelo quer colocar '4' em tudo
    board = [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0]]
    sol = extract_solution(model, board)
    assert sol[0][0] == 1
    assert sol[1][1] == 2
    assert sol[2][2] == 3
    assert sol[0][1] == 4


# ===========================================================================
# 3. Testes de Logging e Diagnóstico por Regra (sudoku/logging_utils.py)
# ===========================================================================


def test_logging_utils_format_and_rule_breakdown():
    txt = format_board(VALID_FULL_BOARD)
    assert "----+----" in txt
    assert "1 2 | 3 4" in txt

    v_ok = violations_by_rule(VALID_FULL_BOARD, original_board=[[0] * 4 for _ in range(4)])
    assert v_ok["total"] == 0

    # Duplicar valor na diagonal do bloco 1 (viola R4 e R2/R3 conforme o caso)
    bad = [
        [1, 2, 3, 4],
        [4, 1, 2, 3],
        [2, 3, 4, 1],
        [3, 4, 1, 2],
    ]
    v_bad = violations_by_rule(bad, original_board=[[0] * 4 for _ in range(4)])
    assert v_bad["R1"] == 0
    assert v_bad["R2"] == 0
    assert v_bad["R3"] == 0
    assert v_bad["R4"] > 0
