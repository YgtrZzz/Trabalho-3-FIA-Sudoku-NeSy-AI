"""MaxSAT Repair para Sudoku 9x9 (3 heurísticas + oráculo exato Partial MaxSAT RC2)."""
from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from pysat.examples.rc2 import RC2
from pysat.formula import WCNF

from .kb import BASE_CLAUSE_COUNT, N, Clause, build_base_kb, build_kb, var_index


def _eval_literal(board: Sequence[Sequence[int]], lit) -> int:
    r, c, k, sign = lit
    cell = int(board[r - 1][c - 1])
    if cell == 0:
        return 0
    return int(cell == k) if sign == +1 else int(cell != k)


def clause_satisfied(board: Sequence[Sequence[int]], clause: Clause) -> bool:
    return any(_eval_literal(board, lit) for lit in clause)


def violated_clauses(board: Sequence[Sequence[int]], clauses: List[Clause]) -> List[int]:
    return [i for i, cl in enumerate(clauses) if not clause_satisfied(board, cl)]


def count_violations(board: Sequence[Sequence[int]], clauses: List[Clause]) -> int:
    return len(violated_clauses(board, clauses))


def _cells_of_clause(clause: Clause) -> Set[Tuple[int, int]]:
    return {(r, c) for (r, c, _, _) in clause}


def _candidate_degrees(
    clauses: List[Clause],
    violadas: List[int],
    allowed: Optional[Set[Tuple[int, int]]] = None,
) -> Counter:
    counts: Counter = Counter()
    for idx in violadas:
        for cell in _cells_of_clause(clauses[idx]):
            if allowed is None or cell in allowed:
                counts[cell] += 1
    return counts


def heuristic_degree(
    board, clauses: List[Clause], violadas: List[int], k: int = 1, allowed: Optional[Set[Tuple[int, int]]] = None
) -> List[Tuple[int, int]]:
    if not violadas or k <= 0:
        return []
    deg = _candidate_degrees(clauses, violadas, allowed=allowed)
    ranked = sorted(deg.items(), key=lambda kv: (-kv[1], kv[0]))
    return [cell for cell, _ in ranked[:k]]


def heuristic_random(
    board,
    clauses: List[Clause],
    violadas: List[int],
    k: int = 1,
    rng=None,
    allowed: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    if not violadas or k <= 0:
        return []
    cands = sorted(_candidate_degrees(clauses, violadas, allowed=allowed).keys())
    if not cands:
        return []
    take = min(k, len(cands))
    if rng is None:
        rng = random.Random()
    if hasattr(rng, "sample"):
        return list(rng.sample(cands, take))
    idxs = rng.choice(len(cands), size=take, replace=False)
    return [cands[int(i)] for i in idxs]


def heuristic_greedy(
    board, clauses: List[Clause], violadas: List[int], k: int = 1, allowed: Optional[Set[Tuple[int, int]]] = None
) -> List[Tuple[int, int]]:
    if not violadas or k <= 0:
        return []
    deg = _candidate_degrees(clauses, violadas, allowed=allowed)
    remaining = sorted(deg.keys())
    if not remaining:
        return []
    work_b = [list(row) for row in board]
    chosen: List[Tuple[int, int]] = []
    for _ in range(min(k, len(remaining))):
        best_cell = None
        best_score = None
        for cell in remaining:
            r, c = cell
            old = work_b[r - 1][c - 1]
            work_b[r - 1][c - 1] = 0
            v_after = count_violations(work_b, clauses)
            work_b[r - 1][c - 1] = old
            score = (v_after, -deg[cell], r, c)
            if best_score is None or score < best_score:
                best_score = score
                best_cell = cell
        assert best_cell is not None
        chosen.append(best_cell)
        work_b[best_cell[0] - 1][best_cell[1] - 1] = 0
        remaining.remove(best_cell)
    return chosen


HEURISTICS = {
    "degree": heuristic_degree,
    "random": heuristic_random,
    "greedy": heuristic_greedy,
}


def _active_kb(
    hard_clauses: List[Clause],
    original_board: Sequence[Sequence[int]],
    relaxed_clues: Set[Tuple[int, int]],
) -> List[Clause]:
    clauses = list(hard_clauses)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = int(original_board[r - 1][c - 1])
            if k != 0 and (r, c) not in relaxed_clues:
                clauses.append([(r, c, k, +1)])
    return clauses


def repair(
    board: Sequence[Sequence[int]],
    solver_fn: Callable,
    clauses: Optional[List[Clause]] = None,
    heuristic: str = "degree",
    max_iter: int = 10,
    k_reset: int = 1,
    seed: int = 0,
) -> Dict:
    """Laço MaxSAT Repair para Sudoku 9x9 (mesma arquitetura de 2 regimes do 4x4)."""
    if heuristic not in HEURISTICS:
        raise ValueError(f"Heurística desconhecida: {heuristic!r}")

    orig_board = [list(row) for row in board]
    hard_clauses = list(clauses[:BASE_CLAUSE_COUNT]) if clauses is not None else build_base_kb()
    orig_clues = {
        (r, c)
        for r in range(1, N + 1)
        for c in range(1, N + 1)
        if orig_board[r - 1][c - 1] != 0
    }
    relaxed_clues: Set[Tuple[int, int]] = set()
    base_board = [list(row) for row in orig_board]
    work_board = [list(row) for row in orig_board]
    active_clauses = _active_kb(hard_clauses, orig_board, relaxed_clues)

    rng = random.Random(seed)
    history: List[Dict] = []
    last_sol = [list(row) for row in orig_board]
    stalled = 0
    prev_viol: Optional[int] = None

    def _pick(s, viol_idx, allowed):
        if heuristic == "random":
            return heuristic_random(s, active_clauses, viol_idx, k=k_reset, rng=rng, allowed=allowed)
        if heuristic == "degree":
            return heuristic_degree(s, active_clauses, viol_idx, k=k_reset, allowed=allowed)
        return heuristic_greedy(s, active_clauses, viol_idx, k=k_reset, allowed=allowed)

    for it in range(max_iter):
        s = [list(row) for row in solver_fn(work_board)]
        last_sol = s
        viol_idx = violated_clauses(s, active_clauses)
        n_viol = len(viol_idx)

        if n_viol == 0:
            history.append({"iter": it, "n_viol": 0, "reset_cells": [], "board": s})
            return {
                "solved": True,
                "board": s,
                "n_repairs": it,
                "relaxed_clues": sorted(relaxed_clues),
                "history": history,
            }

        active_clues = orig_clues - relaxed_clues
        chosen = _pick(s, viol_idx, allowed=None)
        if not chosen:
            history.append({"iter": it, "n_viol": n_viol, "reset_cells": [], "board": s})
            break

        chosen_clues = [c for c in chosen if c in active_clues]
        if prev_viol is not None and n_viol >= prev_viol:
            stalled += 1
        else:
            stalled = 0
        prev_viol = n_viol

        if chosen_clues:
            for r, c in chosen_clues:
                relaxed_clues.add((r, c))
                base_board[r - 1][c - 1] = 0
            active_clauses = _active_kb(hard_clauses, orig_board, relaxed_clues)
            work_board = [list(row) for row in base_board]
            stalled = 0
            prev_viol = None
            reset_logged = chosen_clues
        elif stalled >= 1 and active_clues:
            # Em 9x9, quando o solver não melhora, relaxa a pista ativa mais incidente aos conflitos
            fb = _pick(s, viol_idx, allowed=active_clues)
            if not fb:
                fb = [sorted(active_clues)[0]]
            for r, c in fb:
                relaxed_clues.add((r, c))
                base_board[r - 1][c - 1] = 0
            active_clauses = _active_kb(hard_clauses, orig_board, relaxed_clues)
            work_board = [list(row) for row in base_board]
            stalled = 0
            prev_viol = None
            reset_logged = fb
        else:
            # Novo restart sobre base_board (em 9x9, fixar células erradas de s trava o espaço de blocos)
            work_board = [list(row) for row in base_board]
            reset_logged = chosen

        history.append({"iter": it, "n_viol": n_viol, "reset_cells": list(reset_logged), "board": s})

    return {
        "solved": False,
        "board": last_sol,
        "n_repairs": len(history),
        "relaxed_clues": sorted(relaxed_clues),
        "history": history,
    }


def solve_exact_partial_maxsat_9x9(board: Sequence[Sequence[int]]) -> Dict:
    """Oráculo exato Partial MaxSAT (RC2 / WCNF) para Sudoku 9x9.

    Codifica as 11.988 cláusulas R1–R4 como hard clauses e as p pistas R5 como
    soft clauses de peso 1, encontrando provadamente o menor subconjunto de pistas
    a relaxar para restaurar satisfatibilidade!
    """
    wcnf = WCNF()
    for cl in build_base_kb():
        wcnf.append([sign * var_index(r, c, k) for (r, c, k, sign) in cl])
    clues = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = int(board[r - 1][c - 1])
            if k != 0:
                clues.append((r, c, k))
                wcnf.append([var_index(r, c, k)], weight=1)

    with RC2(wcnf) as rc2:
        model = rc2.compute()
        cost = int(rc2.cost)

    sol = [[0] * N for _ in range(N)]
    for lit in model:
        if lit > 0:
            idx0 = lit - 1
            r = idx0 // (N * N)
            rem = idx0 % (N * N)
            c = rem // N
            k = (rem % N) + 1
            sol[r][c] = k

    relaxed = [(r, c) for (r, c, k) in clues if sol[r - 1][c - 1] != k]
    return {
        "solved": True,
        "board": sol,
        "cost": cost,
        "relaxed_clues": relaxed,
    }
