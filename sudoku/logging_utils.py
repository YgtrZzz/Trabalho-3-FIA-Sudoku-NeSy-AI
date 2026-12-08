"""Utilitários de logging estruturado, formatação de tabuleiros e auditoria de violações.

Usado ao longo do Trabalho 3 (LTN, LBM, MaxSAT e experimentos) para gerar
rastros (traces) reproduzíveis e diagnósticos por regra (R1–R5).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

from .kb import Clause, N, build_kb


def get_logger(name: str = "sudoku", level: int = logging.INFO) -> logging.Logger:
    """Configura e retorna um logger padronizado sem duplicar handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def format_board(board: Sequence[Sequence[int]]) -> str:
    """Formata um tabuleiro 4x4 com divisórias de blocos 2x2 para logs e relatório."""
    lines = []
    for r in range(N):
        if r == 2:
            lines.append("----+----")
        left = " ".join(str(board[r][c]) if board[r][c] != 0 else "." for c in (0, 1))
        right = " ".join(str(board[r][c]) if board[r][c] != 0 else "." for c in (2, 3))
        lines.append(f"{left} | {right}")
    return "\n".join(lines)


def _eval_lit(board: Sequence[Sequence[int]], lit: Tuple[int, int, int, int]) -> int:
    r, c, k, sign = lit
    cell = board[r - 1][c - 1]
    if cell == 0:
        return 0
    is_true = cell == k
    return int(is_true) if sign == +1 else int(not is_true)


def violations_by_rule(
    board: Sequence[Sequence[int]],
    clauses: Optional[List[Clause]] = None,
    original_board: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, int]:
    """Conta violações separadas por família de regras (R1, R2, R3, R4, R5) e total.

    Aproveita a ordenação canônica de `build_kb`:
      - índices   0..111: R1 (112 cláusulas de célula)
      - índices 112..223: R2 (112 cláusulas de linha)
      - índices 224..335: R3 (112 cláusulas de coluna)
      - índices 336..447: R4 (112 cláusulas de bloco 2x2)
      - índices 448..   : R5 (p cláusulas unitárias pré-preenchidas)
    """
    if clauses is None:
        ref = original_board if original_board is not None else board
        clauses = build_kb([list(row) for row in ref])

    counts = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    for idx, cl in enumerate(clauses):
        if not any(_eval_lit(board, lit) for lit in cl):
            if idx < 112:
                counts["R1"] += 1
            elif idx < 224:
                counts["R2"] += 1
            elif idx < 336:
                counts["R3"] += 1
            elif idx < 448:
                counts["R4"] += 1
            else:
                counts["R5"] += 1
    counts["total"] = sum(counts.values())
    return counts


def is_valid_solution(
    solution: Sequence[Sequence[int]],
    original_board: Optional[Sequence[Sequence[int]]] = None,
) -> bool:
    """Retorna True se `solution` é um Sudoku 4x4 válido (e respeita pistas de `original_board`)."""
    clauses = build_kb(
        [list(row) for row in original_board]
        if original_board is not None
        else [[0] * N for _ in range(N)]
    )
    return violations_by_rule(solution, clauses=clauses)["total"] == 0
