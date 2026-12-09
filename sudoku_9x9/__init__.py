"""Bônus da Prova Final (+10): Sudoku 9x9 com LTN, LBM, MaxSAT Repair e validação SAT.

Escala a arquitetura Neuro-Simbólica do Sudoku 4x4 (64 variáveis, 448 cláusulas)
para o Sudoku 9x9 completo:
  - 729 variáveis proposicionais x_{r,c,k} (r, c, k in 1..9)
  - 11.988 cláusulas base R1–R4 (+ p cláusulas unitárias R5)
"""
from .kb import N, BLOCK, N_VARS, build_kb, var_index, write_cnf, format_board, violations_by_rule, is_valid_solution

__all__ = [
    "N",
    "BLOCK",
    "N_VARS",
    "build_kb",
    "var_index",
    "write_cnf",
    "format_board",
    "violations_by_rule",
    "is_valid_solution",
]
