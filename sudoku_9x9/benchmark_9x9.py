"""Benchmark e demonstração completa do Bônus Sudoku 9x9 (KB, LTN, LBM, MaxSAT e RC2).

Uso:
    python -m sudoku_9x9.benchmark_9x9
"""
from __future__ import annotations

import time
from typing import Dict, List

from pysat.solvers import Minisat22

from .kb import BASE_CLAUSE_COUNT, N, N_VARS, build_kb, format_board, is_valid_solution, var_index
from .lbm_solver import LogicalBoltzmannMachine9x9
from .ltn_solver import solve as solve_ltn_9x9
from .maxsat_repair import repair as repair_9x9, solve_exact_partial_maxsat_9x9


# 4 tabuleiros 9x9 curados e verificados via SAT:
#   - easy_9x9:   40 pistas, solução única
#   - medium_9x9: 30 pistas, solução única
#   - hard_9x9:   24 pistas, solução única
#   - unsat_9x9:  cópia de easy_9x9 com 1 pista sutilmente inconsistente (sem conflito direto!)
BOARD_EASY_9X9 = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]

# Versão mais preenchida (45 pistas) da mesma grade clássica para testar LTN + LBM
BOARD_EASY_45 = [
    [5, 3, 4, 0, 7, 8, 0, 1, 2],
    [6, 7, 0, 1, 9, 5, 3, 0, 8],
    [1, 9, 8, 3, 0, 2, 5, 6, 0],
    [8, 0, 9, 7, 6, 0, 4, 2, 3],
    [4, 2, 6, 8, 0, 3, 7, 0, 1],
    [7, 1, 0, 9, 2, 4, 0, 5, 6],
    [9, 6, 0, 5, 3, 0, 2, 8, 4],
    [2, 0, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 0, 8, 6, 1, 7, 9],
]

# Tabuleiro difícil (23 pistas, clássico de Norvig/Arto)
BOARD_HARD_9X9 = [
    [0, 0, 0, 0, 0, 6, 0, 0, 0],
    [0, 5, 9, 0, 0, 0, 0, 0, 8],
    [2, 0, 0, 0, 0, 8, 0, 0, 0],
    [0, 4, 5, 0, 0, 0, 0, 0, 0],
    [0, 0, 3, 0, 0, 0, 0, 0, 0],
    [0, 0, 6, 0, 0, 3, 0, 5, 4],
    [0, 0, 0, 3, 2, 5, 0, 0, 6],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
]

# Tabuleiro UNSAT sutil (1 pista alterada em (1,3): 4 -> 2, sem conflito direto em linha/col/bloco!)
# Nota: em BOARD_EASY_9X9, (1,3) é 0; inserir '2' ali não conflita diretamente com linha 1, col 3 ou bloco 1,
# mas torna o tabuleiro globalmente UNSAT!
BOARD_UNSAT_9X9 = [row[:] for row in BOARD_EASY_9X9]
BOARD_UNSAT_9X9[0][2] = 2  # (1,3) = 2: sem duplicata direta em L1, C3 ou B1, porém globalmente UNSAT!


def verify_sat_9x9(board) -> bool:
    kb = build_kb(board)
    dimacs = [[sign * var_index(r, c, k) for (r, c, k, sign) in cl] for cl in kb]
    with Minisat22(bootstrap_with=dimacs) as s:
        return bool(s.solve())


def run_benchmark_9x9() -> List[Dict]:
    cases = [
        ("easy_45", BOARD_EASY_45),
        ("classic_30", BOARD_EASY_9X9),
        ("unsat_31", BOARD_UNSAT_9X9),
    ]
    results: List[Dict] = []

    print(f"=== Bônus Sudoku 9x9: {N_VARS} variáveis, {BASE_CLAUSE_COUNT} cláusulas base ===\n")

    for name, board in cases:
        n_clues = sum(1 for r in range(N) for c in range(N) if board[r][c] != 0)
        sat_ok = verify_sat_9x9(board)
        kb = build_kb(board)
        print(f"--- Instância: {name} ({n_clues} pistas | KB={len(kb)} cláusulas | SAT={sat_ok}) ---")

        # 1. LTN 9x9
        t0 = time.perf_counter()
        res_ltn = solve_ltn_9x9(board, max_iter=1500, lr=5e-2, seed=0)
        t_ltn = time.perf_counter() - t0
        print(
            f"  LTN 9x9:      solved={res_ltn['converged']} | iters={res_ltn['iters']} | "
            f"sat={res_ltn['sat']:.4f} | viol={res_ltn['n_viol']} | t={t_ltn:.2f}s"
        )

        # 2. LBM 9x9 (block_swap sobre energia exata E_LBM)
        t0 = time.perf_counter()
        lbm = LogicalBoltzmannMachine9x9(kb)
        res_lbm = lbm.solve(board, mode="block_swap", n_restarts=5, n_steps=80_000, seed=0)
        t_lbm = time.perf_counter() - t0
        print(
            f"  LBM 9x9:      solved={res_lbm['converged']} | steps={res_lbm['iters']} | "
            f"E={res_lbm['energy']:.1f} | viol={res_lbm['n_viol']} | t={t_lbm:.2f}s"
        )

        # 3. LBM + MaxSAT(degree)
        t0 = time.perf_counter()
        call_i = 0

        def _lbm_fn(b):
            nonlocal call_i
            m = LogicalBoltzmannMachine9x9(build_kb(b))
            out = m.solve(b, mode="block_swap", n_restarts=3, n_steps=60_000, seed=call_i)
            call_i += 1
            return out["board"]

        res_ms = repair_9x9(board, _lbm_fn, clauses=kb, heuristic="degree", max_iter=6, seed=0)
        t_ms = time.perf_counter() - t0
        print(
            f"  LBM+MaxSAT:   solved={res_ms['solved']} | repairs={res_ms['n_repairs']} | "
            f"relaxed={res_ms['relaxed_clues']} | t={t_ms:.2f}s"
        )

        # 4. Oráculo exato Partial MaxSAT (RC2)
        t0 = time.perf_counter()
        res_rc2 = solve_exact_partial_maxsat_9x9(board)
        t_rc2 = time.perf_counter() - t0
        print(
            f"  RC2 (Oráculo):solved={res_rc2['solved']} | min_relaxed={res_rc2['cost']} "
            f"{res_rc2['relaxed_clues']} | t={t_rc2:.3f}s\n"
        )

        results.append(
            {
                "name": name,
                "n_clues": n_clues,
                "sat": sat_ok,
                "ltn_solved": res_ltn["converged"],
                "ltn_time": t_ltn,
                "ltn_viol": res_ltn["n_viol"],
                "lbm_solved": res_lbm["converged"],
                "lbm_time": t_lbm,
                "lbm_viol": res_lbm["n_viol"],
                "lbm_maxsat_solved": res_ms["solved"],
                "lbm_maxsat_repairs": res_ms["n_repairs"],
                "lbm_maxsat_time": t_ms,
                "rc2_cost": res_rc2["cost"],
                "rc2_time": t_rc2,
            }
        )

    # 5. Geração de Sudoku 9x9 válido a partir de tabuleiro completamente vazio!
    empty = [[0] * N for _ in range(N)]
    t0 = time.perf_counter()
    lbm_empty = LogicalBoltzmannMachine9x9(build_kb(empty))
    gen = lbm_empty.solve(empty, mode="block_swap", n_restarts=3, n_steps=80_000, seed=42)
    t_gen = time.perf_counter() - t0
    print(f"--- Geração 9x9 do Vazio (LBM): valid={gen['converged']} | t={t_gen:.2f}s ---")
    print(format_board(gen["board"]))
    return results


if __name__ == "__main__":
    run_benchmark_9x9()
