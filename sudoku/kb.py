"""Geração programática da KB do Sudoku 4x4."""
from __future__ import annotations
from itertools import combinations
from typing import List, Tuple

N = 4
BLOCK = 2
N_BLOCKS = 4
Literal = Tuple[int, int, int, int]
Clause  = List[Literal]


def block_cells(b: int) -> List[Tuple[int, int]]:
    """Retorna as 4 células do bloco b (1..4)."""
    r0 = ((b - 1) // BLOCK) * BLOCK
    c0 = ((b - 1) % BLOCK) * BLOCK
    return [(r0 + dr, c0 + dc) for dr in range(1, BLOCK + 1)
                                 for dc in range(1, BLOCK + 1)]


def block_of(r: int, c: int) -> int:
    """Bloco b (1..4) que contém a célula (r, c)."""
    return ((r - 1) // BLOCK) * BLOCK + ((c - 1) // BLOCK) + 1


# R1
def clause_cell_has_value(r: int, c: int) -> Clause:
    """R1a: x_{r,c,1} OR x_{r,c,2} OR x_{r,c,3} OR x_{r,c,4}."""
    return [(r, c, k, +1) for k in range(1, N + 1)]


def clause_cell_unique(r: int, c: int) -> List[Clause]:
    """R1b: C(4,2) = 6 cláusulas binárias NOT(x_{r,c,k1} AND x_{r,c,k2})."""
    return [
        [(r, c, k1, -1), (r, c, k2, -1)]
        for k1, k2 in combinations(range(1, N + 1), 2)
    ]


# R2
def clause_row_has_value(r: int, k: int) -> Clause:
    """R2a: x_{r,1,k} OR x_{r,2,k} OR x_{r,3,k} OR x_{r,4,k}."""
    return [(r, c, k, +1) for c in range(1, N + 1)]


def clause_row_unique(r: int, k: int) -> List[Clause]:
    """R2b: 6 cláusulas binárias sobre pares de colunas."""
    return [
        [(r, c1, k, -1), (r, c2, k, -1)]
        for c1, c2 in combinations(range(1, N + 1), 2)
    ]


# R3
def clause_col_has_value(c: int, k: int) -> Clause:
    """R3a: x_{1,c,k} OR x_{2,c,k} OR x_{3,c,k} OR x_{4,c,k}."""
    return [(r, c, k, +1) for r in range(1, N + 1)]


def clause_col_unique(c: int, k: int) -> List[Clause]:
    """R3b: 6 cláusulas binárias sobre pares de linhas."""
    return [
        [(r1, c, k, -1), (r2, c, k, -1)]
        for r1, r2 in combinations(range(1, N + 1), 2)
    ]


# R4
def clause_block_has_value(b: int, k: int) -> Clause:
    """R4a: OR_{(r,c) em block(b)} x_{r,c,k}."""
    return [(r, c, k, +1) for (r, c) in block_cells(b)]


def clause_block_unique(b: int, k: int) -> List[Clause]:
    """R4b: 6 cláusulas binárias para pares distintos do bloco."""
    return [
        [(r1, c1, k, -1), (r2, c2, k, -1)]
        for (r1, c1), (r2, c2) in combinations(block_cells(b), 2)
    ]


# R5
def clause_prefilled(board: List[List[int]]) -> List[Clause]:
    """R5: para cada (r,c) com board[r-1][c-1] = k != 0, emite [(r,c,k,+1)]."""
    clauses: List[Clause] = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = board[r - 1][c - 1]
            if k != 0:
                clauses.append([(r, c, int(k), +1)])
    return clauses


# KB completa
def build_kb(board: List[List[int]]) -> List[Clause]:
    """KB = R1 U R2 U R3 U R4 U R5. Contagem esperada: 448 + p."""
    clauses: List[Clause] = []
    # R1: cada célula tem exatamente um número (16 + 96 = 112)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            clauses.append(clause_cell_has_value(r, c))
            clauses.extend(clause_cell_unique(r, c))
    # R2: cada número aparece exatamente uma vez por linha (16 + 96 = 112)
    for r in range(1, N + 1):
        for k in range(1, N + 1):
            clauses.append(clause_row_has_value(r, k))
            clauses.extend(clause_row_unique(r, k))
    # R3: cada número aparece exatamente uma vez por coluna (16 + 96 = 112)
    for c in range(1, N + 1):
        for k in range(1, N + 1):
            clauses.append(clause_col_has_value(c, k))
            clauses.extend(clause_col_unique(c, k))
    # R4: cada número aparece exatamente uma vez por bloco 2x2 (16 + 96 = 112)
    for b in range(1, N_BLOCKS + 1):
        for k in range(1, N + 1):
            clauses.append(clause_block_has_value(b, k))
            clauses.extend(clause_block_unique(b, k))
    # R5: pistas pré-preenchidas (p cláusulas unitárias)
    clauses.extend(clause_prefilled(board))
    return clauses


# DIMACS
def var_index(r: int, c: int, k: int) -> int:
    """(r,c,k) 1-indexado -> inteiro 1..64 para DIMACS."""
    return (r - 1) * (N * N) + (c - 1) * N + k

def write_cnf(clauses: List[Clause], path: str) -> None:
    """Exporta a KB para o formato DIMACS CNF.

    Formato de cada linha do arquivo:
        <lit1> <lit2> ... <litn> 0
    onde lit > 0 codifica x_{r,c,k} e lit < 0 codifica NOT x_{r,c,k}.

    Uso típico (validação cruzada com SAT solver externo):
        from sudoku.kb import build_kb, write_cnf
        kb = build_kb(board)
        write_cnf(kb, "sudoku.cnf")
        # depois: minisat sudoku.cnf resultado.txt

    Compatível com Minisat, Glucose, CryptoMiniSat e pySAT.
    """
    n_vars = N * N * N
    with open(path, "w") as f:
        f.write(f"p cnf {n_vars} {len(clauses)}\n")
        for cl in clauses:
            lits = []
            for (r, c, k, sign) in cl:
                idx = var_index(r, c, k)
                lits.append(idx if sign == +1 else -idx)
            f.write(" ".join(map(str, lits)) + " 0\n")


if __name__ == "__main__":
    sample = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    kb_empty = build_kb([[0] * N for _ in range(N)])
    kb_sample = build_kb(sample)
    print(f"KB base (R1-R4): {len(kb_empty)} cláusulas (esperado: 448)")
    print(f"KB exemplo (4 pistas): {len(kb_sample)} cláusulas (esperado: 452)")
