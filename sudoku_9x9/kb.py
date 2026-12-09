"""Base de Conhecimento Proposicional (CNF) para Sudoku 9x9.

Regras R1–R5 sobre 729 variáveis booleanas x_{r,c,k} (1-indexadas):
  - R1 (célula):   81 (tam 9) + 81 * C(9,2) = 81 + 2916 =  2.997 cláusulas
  - R2 (linha):    81 (tam 9) + 81 * C(9,2) = 81 + 2916 =  2.997 cláusulas
  - R3 (coluna):   81 (tam 9) + 81 * C(9,2) = 81 + 2916 =  2.997 cláusulas
  - R4 (bloco 3x3):81 (tam 9) + 81 * C(9,2) = 81 + 2916 =  2.997 cláusulas
  - Total R1–R4:   exatamente 11.988 cláusulas base (sem deduplicar R4b).
  - R5 (pistas):   p cláusulas unitárias [(r, c, k*, +1)].
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

N = 9
BLOCK = 3
N_VARS = N * N * N  # 729 variáveis booleanas
CLAUSES_PER_RULE = N * N + N * N * (N * (N - 1) // 2)  # 81 + 2916 = 2997
BASE_CLAUSE_COUNT = 4 * CLAUSES_PER_RULE  # 11.988

Literal = Tuple[int, int, int, int]  # (r, c, k, sign) com r,c,k in 1..9, sign in (+1, -1)
Clause = List[Literal]


def block_cells(b: int) -> List[Tuple[int, int]]:
    """Retorna as 9 células (r, c) 1-indexadas do bloco 3x3 b in 1..9."""
    br = ((b - 1) // BLOCK) * BLOCK + 1
    bc = ((b - 1) % BLOCK) * BLOCK + 1
    return [(r, c) for r in range(br, br + BLOCK) for c in range(bc, bc + BLOCK)]


def block_of(r: int, c: int) -> int:
    """Retorna o índice do bloco 3x3 (1..9) contendo a célula (r, c) 1-indexada."""
    return ((r - 1) // BLOCK) * BLOCK + ((c - 1) // BLOCK) + 1


def var_index(r: int, c: int, k: int) -> int:
    """Mapeia (r, c, k) in {1..9}^3 para índice DIMACS 1..729."""
    return (r - 1) * (N * N) + (c - 1) * N + k


def clause_cell_has_value() -> List[Clause]:
    return [[(r, c, k, +1) for k in range(1, N + 1)] for r in range(1, N + 1) for c in range(1, N + 1)]


def clause_cell_unique() -> List[Clause]:
    clauses: List[Clause] = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            for k1 in range(1, N + 1):
                for k2 in range(k1 + 1, N + 1):
                    clauses.append([(r, c, k1, -1), (r, c, k2, -1)])
    return clauses


def clause_row_has_value() -> List[Clause]:
    return [[(r, c, k, +1) for c in range(1, N + 1)] for r in range(1, N + 1) for k in range(1, N + 1)]


def clause_row_unique() -> List[Clause]:
    clauses: List[Clause] = []
    for r in range(1, N + 1):
        for k in range(1, N + 1):
            for c1 in range(1, N + 1):
                for c2 in range(c1 + 1, N + 1):
                    clauses.append([(r, c1, k, -1), (r, c2, k, -1)])
    return clauses


def clause_col_has_value() -> List[Clause]:
    return [[(r, c, k, +1) for r in range(1, N + 1)] for c in range(1, N + 1) for k in range(1, N + 1)]


def clause_col_unique() -> List[Clause]:
    clauses: List[Clause] = []
    for c in range(1, N + 1):
        for k in range(1, N + 1):
            for r1 in range(1, N + 1):
                for r2 in range(r1 + 1, N + 1):
                    clauses.append([(r1, c, k, -1), (r2, c, k, -1)])
    return clauses


def clause_block_has_value() -> List[Clause]:
    clauses: List[Clause] = []
    for b in range(1, N + 1):
        cells = block_cells(b)
        for k in range(1, N + 1):
            clauses.append([(r, c, k, +1) for (r, c) in cells])
    return clauses


def clause_block_unique() -> List[Clause]:
    clauses: List[Clause] = []
    for b in range(1, N + 1):
        cells = block_cells(b)
        for k in range(1, N + 1):
            for i in range(len(cells)):
                r1, c1 = cells[i]
                for j in range(i + 1, len(cells)):
                    r2, c2 = cells[j]
                    clauses.append([(r1, c1, k, -1), (r2, c2, k, -1)])
    return clauses


def clause_prefilled(board: Sequence[Sequence[int]]) -> List[Clause]:
    clauses: List[Clause] = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = int(board[r - 1][c - 1])
            if k != 0:
                clauses.append([(r, c, k, +1)])
    return clauses


# Cache das 11.988 cláusulas base (imutáveis) para evitar reconstrução repetida
_CACHED_BASE_KB: Optional[List[Clause]] = None


def build_base_kb() -> List[Clause]:
    """Retorna as 11.988 cláusulas base R1–R4 em ordem canônica (2.997 por regra)."""
    global _CACHED_BASE_KB
    if _CACHED_BASE_KB is None:
        _CACHED_BASE_KB = (
            clause_cell_has_value()
            + clause_cell_unique()
            + clause_row_has_value()
            + clause_row_unique()
            + clause_col_has_value()
            + clause_col_unique()
            + clause_block_has_value()
            + clause_block_unique()
        )
    return list(_CACHED_BASE_KB)


def build_kb(board: Sequence[Sequence[int]]) -> List[Clause]:
    """Retorna todas as 11.988 + p cláusulas do Sudoku 9x9."""
    return build_base_kb() + clause_prefilled(board)


def write_cnf(clauses: List[Clause], path: Path | str) -> None:
    """Exporta a KB 9x9 no formato padrão DIMACS CNF (729 variáveis)."""
    out = Path(path)
    with out.open("w", encoding="utf-8") as f:
        f.write(f"p cnf {N_VARS} {len(clauses)}\n")
        for cl in clauses:
            lits = " ".join(str(sign * var_index(r, c, k)) for (r, c, k, sign) in cl)
            f.write(f"{lits} 0\n")


def format_board(board: Sequence[Sequence[int]]) -> str:
    """Formata tabuleiro 9x9 com divisórias de blocos 3x3."""
    lines = []
    for r in range(N):
        if r in (3, 6):
            lines.append("------+-------+------")
        parts = []
        for g in (0, 3, 6):
            parts.append(" ".join(str(board[r][c]) if board[r][c] != 0 else "." for c in range(g, g + 3)))
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _eval_lit(board: Sequence[Sequence[int]], lit: Literal) -> int:
    r, c, k, sign = lit
    cell = int(board[r - 1][c - 1])
    if cell == 0:
        return 0
    is_true = cell == k
    return int(is_true) if sign == +1 else int(not is_true)


def violations_by_rule(
    board: Sequence[Sequence[int]],
    clauses: Optional[List[Clause]] = None,
    original_board: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, int]:
    """Conta violações em Sudoku 9x9 discriminadas por R1..R5."""
    if clauses is None:
        ref = original_board if original_board is not None else board
        clauses = build_kb(ref)

    c1 = CLAUSES_PER_RULE
    c2 = 2 * CLAUSES_PER_RULE
    c3 = 3 * CLAUSES_PER_RULE
    c4 = 4 * CLAUSES_PER_RULE
    counts = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    for idx, cl in enumerate(clauses):
        if not any(_eval_lit(board, lit) for lit in cl):
            if idx < c1:
                counts["R1"] += 1
            elif idx < c2:
                counts["R2"] += 1
            elif idx < c3:
                counts["R3"] += 1
            elif idx < c4:
                counts["R4"] += 1
            else:
                counts["R5"] += 1
    counts["total"] = sum(counts.values())
    return counts


def is_valid_solution(
    solution: Sequence[Sequence[int]],
    original_board: Optional[Sequence[Sequence[int]]] = None,
) -> bool:
    """Validação rápida O(N^2) de Sudoku 9x9 + consistência com pistas originais."""
    expected = set(range(1, N + 1))
    for r in range(N):
        if set(int(v) for v in solution[r]) != expected:
            return False
    for c in range(N):
        if {int(solution[r][c]) for r in range(N)} != expected:
            return False
    for b in range(1, N + 1):
        if {int(solution[r - 1][c - 1]) for (r, c) in block_cells(b)} != expected:
            return False
    if original_board is not None:
        for r in range(N):
            for c in range(N):
                if original_board[r][c] != 0 and int(solution[r][c]) != int(original_board[r][c]):
                    return False
    return True
