"""Laço de reparo inspirado em MaxSAT (raciocínio simbólico sobre a KB).

Uso:
    from .maxsat_repair import repair
    result = repair(
        board     = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]],
        solver_fn = lambda b: ltn_solve(b, max_iter=500),
        clauses   = build_kb(board),
        heuristic = 'degree',    # 'degree' | 'random' | 'greedy'
        max_iter  = 10,
    )
"""
from __future__ import annotations

import copy
import logging
import random
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .kb import Clause, N, build_kb
from .logging_utils import format_board, get_logger, violations_by_rule

logger = get_logger("sudoku.maxsat", level=logging.WARNING)


def _eval_literal(board, lit):
    r, c, k, sign = lit
    cell = board[r - 1][c - 1]
    if cell == 0:
        return 0
    is_true = (cell == k)
    return int(is_true) if sign == +1 else int(not is_true)


def clause_satisfied(board, clause) -> bool:
    return any(_eval_literal(board, lit) for lit in clause)


def count_violations(board, clauses) -> int:
    return sum(1 for cl in clauses if not clause_satisfied(board, cl))


def violated_clauses(board, clauses) -> List[int]:
    return [i for i, cl in enumerate(clauses)
            if not clause_satisfied(board, cl)]


def _cells_of_clause(clause):
    seen = set()
    cells = []
    for (r, c, _, _) in clause:
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return cells


def _candidate_degrees(
    clauses: Sequence[Clause],
    violadas: Sequence[int],
    allowed: Optional[Set[Tuple[int, int]]] = None,
) -> Counter:
    """Conta em quantas cláusulas violadas cada célula (r, c) aparece."""
    deg: Counter = Counter()
    for ci in violadas:
        for cell in _cells_of_clause(clauses[ci]):
            if allowed is None or cell in allowed:
                deg[cell] += 1
    return deg


# Heurísticas obrigatórias
def heuristic_degree(
    board,
    clauses,
    violadas,
    k: int = 1,
    allowed: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    """Reseta as k células que aparecem em mais cláusulas violadas (Morris, 1993; Dechter, 2003)."""
    if not violadas or k <= 0:
        return []
    deg = _candidate_degrees(clauses, violadas, allowed=allowed)
    if not deg:
        return []
    ranked = sorted(deg.keys(), key=lambda cell: (-deg[cell], cell[0], cell[1]))
    return ranked[:k]


def heuristic_random(
    board,
    clauses,
    violadas,
    k: int = 1,
    rng=None,
    allowed: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    """Escolhe k células aleatórias entre as presentes em cláusulas violadas (Selman et al., 1994)."""
    if not violadas or k <= 0:
        return []
    deg = _candidate_degrees(clauses, violadas, allowed=allowed)
    candidates = sorted(deg.keys())
    if not candidates:
        return []
    m = min(k, len(candidates))
    if rng is None:
        rng = random.Random()
    if isinstance(rng, np.random.Generator):
        idxs = rng.choice(len(candidates), size=m, replace=False)
        return [candidates[int(i)] for i in idxs]
    return rng.sample(candidates, m)


def heuristic_greedy(
    board,
    clauses,
    violadas,
    k: int = 1,
    allowed: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    """Para cada célula candidata, testa resetar e escolhe as k que produzem menor
    contagem resultante de violações (análoga a Cai & Lei, 2020).

    Nota técnica: como `_eval_literal` retorna 0 quando `cell == 0` (inclusive
    para literais negativos), `count_violations(b_tmp, clauses)` é sempre maior
    que `v_before`. Ainda assim, resetar uma célula em conflito (duplicada) gera
    estritamente menos violações resultantes do que resetar uma célula única ou
    uma pista R5; por isso ordenamos pelo menor `v_after` (sem inicializar o
    melhor valor com `v_before`).
    """
    if not violadas or k <= 0:
        return []
    deg = _candidate_degrees(clauses, violadas, allowed=allowed)
    remaining = sorted(deg.keys())
    if not remaining:
        return []

    work_b = [list(row) for row in board]
    chosen: List[Tuple[int, int]] = []

    for _ in range(min(k, len(remaining))):
        best_cell: Optional[Tuple[int, int]] = None
        best_score: Optional[Tuple[int, int, int, int]] = None
        for cell in remaining:
            r, c = cell
            old_val = work_b[r - 1][c - 1]
            work_b[r - 1][c - 1] = 0
            v_after = count_violations(work_b, clauses)
            work_b[r - 1][c - 1] = old_val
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


def _select_cells(
    heuristic: str,
    board,
    clauses: List[Clause],
    violadas: List[int],
    k: int,
    rng: random.Random,
    allowed: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int]]:
    if heuristic not in HEURISTICS:
        raise ValueError(f"Heurística desconhecida: {heuristic!r}. Use {list(HEURISTICS)}")
    if heuristic == "random":
        return heuristic_random(board, clauses, violadas, k=k, rng=rng, allowed=allowed)
    if heuristic == "degree":
        return heuristic_degree(board, clauses, violadas, k=k, allowed=allowed)
    return heuristic_greedy(board, clauses, violadas, k=k, allowed=allowed)


def _active_kb(
    hard_clauses: List[Clause],
    original_board: List[List[int]],
    relaxed_clues: Set[Tuple[int, int]],
) -> List[Clause]:
    """Reconstrói a KB ativa: hard clauses (R1–R4) + soft clauses (R5) ainda não relaxadas."""
    clauses = list(hard_clauses)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = original_board[r - 1][c - 1]
            if k != 0 and (r, c) not in relaxed_clues:
                clauses.append([(r, c, int(k), +1)])
    return clauses


# Laço principal de reparo MaxSAT
def repair(
    board,
    solver_fn: Callable,
    clauses: Optional[List[Clause]] = None,
    heuristic: str = "degree",
    max_iter: int = 10,
    k_reset: int = 1,
    seed: int = 0,
    verbose: bool = True,
) -> Dict:
    """Laço de reparo estilo MaxSAT sobre LTN ou LBM.

    Trata R1–R4 como *hard clauses* e as pistas R5 como *soft clauses*:
      - Se o solver converge na 1ª chamada (`n_viol == 0`), retorna com 0 reparos.
      - Se a heurística escolhe células livres em `work_board` (mínimo local em
        tabuleiro consistente), aplica refinamento parcial preservando células
        consistentes de `s` e liberando as células escolhidas (sem violar R5).
      - Se a heurística escolhe pistas fixas ou o refinamento parcial não elimina
        o conflito (ex.: tabuleiros inconsistentes UNSAT), relaxa pista(s) R5 em
        `base_board`, atualiza as *soft clauses* ativas e re-invoca o solver.

    Retorna dict com chaves obrigatórias: 'solved', 'board', 'n_repairs', 'history'
    (cada entrada de 'history' contém 'iter', 'n_viol', 'reset_cells', 'board').
    """
    if heuristic not in HEURISTICS:
        raise ValueError(f"Heurística desconhecida: {heuristic!r}. Use {list(HEURISTICS)}")

    prev_level = logger.level
    if verbose:
        logger.setLevel(logging.INFO)

    try:
        orig_board = [list(row) for row in board]
        if clauses is None:
            clauses = build_kb(orig_board)

        # Separa hard clauses (R1–R4: cláusulas não-unitárias) das pistas R5 originais
        hard_clauses = [cl for cl in clauses if len(cl) > 1]
        original_clues: Set[Tuple[int, int]] = {
            (r + 1, c + 1)
            for r in range(N)
            for c in range(N)
            if orig_board[r][c] != 0
        }
        relaxed_clues: Set[Tuple[int, int]] = set()
        active_clauses: List[Clause] = list(clauses)

        # base_board mantém apenas pistas R5 não-relaxadas; work_board é o tabuleiro
        # efetivamente entregue ao solver na iteração corrente.
        base_board = copy.deepcopy(orig_board)
        work_board = copy.deepcopy(orig_board)
        rng = random.Random(seed)

        history: List[Dict] = []
        best_board = copy.deepcopy(orig_board)
        best_n_viol = float("inf")
        stalled_partial_steps = 0
        prev_partial_viol: Optional[int] = None
        freed_non_clues: Set[Tuple[int, int]] = set()

        for it in range(max_iter):
            out = solver_fn(work_board)
            s = [list(row) for row in (out["board"] if isinstance(out, dict) else out)]

            viol_idx = violated_clauses(s, active_clauses)
            n_viol = len(viol_idx)

            if n_viol < best_n_viol:
                best_n_viol = n_viol
                best_board = copy.deepcopy(s)

            if n_viol == 0:
                history.append({
                    "iter": it,
                    "n_viol": 0,
                    "reset_cells": [],
                    "board": copy.deepcopy(s),
                })
                logger.info(
                    "MaxSAT(%s) convergiu na iter %d (reparos=%d, pistas_relaxadas=%s)",
                    heuristic, it, it, sorted(relaxed_clues),
                )
                return {
                    "solved": True,
                    "board": s,
                    "n_repairs": it,
                    "history": history,
                    "relaxed_clues": sorted(relaxed_clues),
                    "heuristic": heuristic,
                    "n_viol": 0,
                    "viol_by_rule": violations_by_rule(s, clauses=active_clauses),
                }

            active_clues = original_clues - relaxed_clues
            # Evita repetir células não-pista já liberadas durante refinamento parcial
            all_cells = {(r, c) for r in range(1, N + 1) for c in range(1, N + 1)}
            eligible_cells = all_cells - freed_non_clues
            chosen = _select_cells(
                heuristic, s, active_clauses, viol_idx, k_reset, rng,
                allowed=eligible_cells if eligible_cells else None,
            )
            if not chosen:
                chosen = _select_cells(heuristic, s, active_clauses, viol_idx, k_reset, rng)

            # Acompanha se o refinamento parcial está efetivamente reduzindo violações
            if prev_partial_viol is not None and n_viol >= prev_partial_viol:
                stalled_partial_steps += 1

            chosen_clues = [c for c in chosen if c in active_clues]

            if chosen_clues:
                reset_cells = chosen
                for r, c in chosen_clues:
                    base_board[r - 1][c - 1] = 0
                    relaxed_clues.add((r, c))
                active_clauses = _active_kb(hard_clauses, orig_board, relaxed_clues)
                work_board = copy.deepcopy(base_board)
                freed_non_clues.clear()
                stalled_partial_steps = 0
                prev_partial_viol = None
            elif stalled_partial_steps < 1 and len(freed_non_clues) < 4:
                # Tenta reparar a solução proposta `s` sem abrir mão das pistas R5 originais:
                # libera as células escolhidas pela heurística E quaisquer células não-pista
                # que participem das mesmas cláusulas violadas (evitando becos sem saída de 15 fixas).
                reset_cells = chosen
                freed_non_clues.update(chosen)
                chosen_set = set(chosen)
                conflict_neighbors: Set[Tuple[int, int]] = set()
                for ci in viol_idx:
                    cl_cells = _cells_of_clause(active_clauses[ci])
                    if any(cc in chosen_set for cc in cl_cells):
                        conflict_neighbors.update(cl_cells)
                work_board = copy.deepcopy(s)
                for r, c in freed_non_clues | conflict_neighbors:
                    if (r, c) not in active_clues:
                        work_board[r - 1][c - 1] = 0
                for r, c in active_clues:
                    work_board[r - 1][c - 1] = orig_board[r - 1][c - 1]
                prev_partial_viol = n_viol
            else:
                # Refinamento parcial estagnou (ex.: tabuleiro inconsistente UNSAT) ->
                # relaxa pista(s) R5 ativa(s) usando a mesma heurística.
                clue_picks = _select_cells(
                    heuristic, s, active_clauses, viol_idx, k_reset, rng, allowed=active_clues
                )
                if not clue_picks and active_clues:
                    ordered_clues = sorted(active_clues)
                    clue_picks = (
                        rng.sample(ordered_clues, min(k_reset, len(ordered_clues)))
                        if heuristic == "random"
                        else ordered_clues[:k_reset]
                    )
                reset_cells = clue_picks if clue_picks else chosen
                for r, c in clue_picks:
                    base_board[r - 1][c - 1] = 0
                    relaxed_clues.add((r, c))
                active_clauses = _active_kb(hard_clauses, orig_board, relaxed_clues)
                work_board = copy.deepcopy(base_board)
                freed_non_clues.clear()
                stalled_partial_steps = 0
                prev_partial_viol = None

            history.append({
                "iter": it,
                "n_viol": n_viol,
                "reset_cells": list(reset_cells),
                "board": copy.deepcopy(s),
            })
            logger.info(
                "MaxSAT(%s) iter=%d | n_viol=%d | reset=%s | relaxed_clues=%s",
                heuristic, it, n_viol, reset_cells, sorted(relaxed_clues),
            )

        return {
            "solved": False,
            "board": best_board,
            "n_repairs": max_iter,
            "history": history,
            "relaxed_clues": sorted(relaxed_clues),
            "heuristic": heuristic,
            "n_viol": int(best_n_viol),
            "viol_by_rule": violations_by_rule(best_board, clauses=active_clauses),
        }
    finally:
        logger.setLevel(prev_level)


if __name__ == "__main__":
    from .lbm_solver import LogicalBoltzmannMachine

    # Exemplo em tabuleiro inconsistente (Board 2 de sample_boards.csv — UNSAT)
    unsat_board = [[0, 0, 0, 1], [3, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0]]
    for h in ("degree", "random", "greedy"):
        res = repair(
            board=unsat_board,
            solver_fn=lambda b: LogicalBoltzmannMachine(build_kb(b)).solve(b, seed=0),
            clauses=build_kb(unsat_board),
            heuristic=h,
            max_iter=10,
            seed=0,
            verbose=False,
        )
        print(
            f"MaxSAT({h:6s}) on Board 2 (UNSAT): solved={res['solved']} "
            f"n_repairs={res['n_repairs']} relaxed_clues={res['relaxed_clues']}"
        )
        if res["solved"]:
            print(format_board(res["board"]))
