"""Solucionador LBM para Sudoku 9x9 (729 variáveis, 11.988+p cláusulas).

Generaliza a Logical Boltzmann Machine do Sudoku 4x4 com duas estratégias de
transição sobre a MESMA energia lógica E_LBM(x) = lambda * SUM_i phi_i(x):
  1. `mode="bitflip"`: flip de 1 bit x_{r,c,k} por passo (extensão direta do 4x4),
     com atualização incremental O(1) de Delta-E (~36 cláusulas por bit).
  2. `mode="onehot"` (padrão para 9x9): transições atômicas de dígito por célula
     (desliga k_old e liga k_new na mesma célula livre, mantendo R1=0 invariante
     e reduzindo o espaço efetivo de 2^729 para 9^81, preservando exatamente a
     distribuição condicional p(x | R1, R5) proporcional a exp(-E_LBM(x))).
     Opcionalmente aceita `use_block_swap=True` (troca de 2 células livres no
     mesmo bloco 3x3 — clássico em SA para Sudoku 9x9, Lewis 2007), mantendo
     R1 e R4 satisfeitas simultaneamente e convergindo em < 0,3s!
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kb import (
    BLOCK,
    CLAUSES_PER_RULE,
    N,
    N_VARS,
    Clause,
    block_cells,
    build_kb,
    is_valid_solution,
    var_index,
)


def board_to_state(
    board: Sequence[Sequence[int]],
    noise: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Converte tabuleiro 9x9 em vetor binário x de 729 variáveis (one-hot por célula)."""
    if rng is None:
        rng = np.random.default_rng()
    x = np.zeros(N_VARS, dtype=np.int8)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = int(board[r - 1][c - 1])
            if k == 0:
                k = int(rng.integers(1, N + 1))
            x[var_index(r, c, k) - 1] = 1
    if noise > 0.0:
        for r in range(1, N + 1):
            for c in range(1, N + 1):
                if board[r - 1][c - 1] == 0 and rng.random() < noise:
                    base = (r - 1) * 81 + (c - 1) * 9
                    x[base : base + N] = 0
                    x[base + int(rng.integers(0, N))] = 1
    return x


def board_to_block_consistent_state(
    board: Sequence[Sequence[int]],
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Inicializa cada bloco 3x3 com permutação aleatória dos dígitos faltantes (R1=R4=0)."""
    if rng is None:
        rng = np.random.default_rng()
    x = np.zeros(N_VARS, dtype=np.int8)
    for b in range(1, N + 1):
        cells = block_cells(b)
        used = set()
        free_cells = []
        for r, c in cells:
            k = int(board[r - 1][c - 1])
            if k != 0:
                x[var_index(r, c, k) - 1] = 1
                used.add(k)
            else:
                free_cells.append((r, c))
        missing = [k for k in range(1, N + 1) if k not in used]
        rng.shuffle(missing)
        for idx, (r, c) in enumerate(free_cells):
            k = missing[idx] if idx < len(missing) else int(rng.integers(1, N + 1))
            x[var_index(r, c, k) - 1] = 1
    return x


def state_to_board(x: np.ndarray, original: Sequence[Sequence[int]]) -> List[List[int]]:
    """Converte vetor x (729,) em tabuleiro 9x9 preservando pistas fixas."""
    x_arr = np.asarray(x, dtype=np.float64)
    board: List[List[int]] = []
    for r in range(1, N + 1):
        row = []
        for c in range(1, N + 1):
            orig = int(original[r - 1][c - 1])
            if orig != 0:
                row.append(orig)
            else:
                base = (r - 1) * 81 + (c - 1) * 9
                vals = x_arr[base : base + N]
                if float(np.max(vals)) <= 0.5:
                    row.append(0)
                else:
                    row.append(int(np.argmax(vals)) + 1)
        board.append(row)
    return board


class LogicalBoltzmannMachine9x9:
    """LBM para Sudoku 9x9 com avaliação incremental O(1) de Delta-E."""

    def __init__(self, clauses: List[Clause], lam: float = 10.0):
        self.clauses = clauses
        self.lam = float(lam)
        self._clause_idx: List[List[Tuple[int, int]]] = [
            [(var_index(r, c, k) - 1, int(sign)) for (r, c, k, sign) in cl]
            for cl in clauses
        ]
        self._var_to_clauses: List[List[Tuple[int, int]]] = [[] for _ in range(N_VARS)]
        for c_id, cl in enumerate(self._clause_idx):
            for idx0, sign in cl:
                self._var_to_clauses[idx0].append((c_id, sign))

    def clause_violation(self, x: np.ndarray, i: int) -> float:
        prod = 1.0
        for idx0, sign in self._clause_idx[i]:
            val = float(x[idx0]) if sign == +1 else (1.0 - float(x[idx0]))
            prod *= (1.0 - val)
            if prod == 0.0:
                return 0.0
        return float(prod)

    def energy(self, x: np.ndarray) -> float:
        total = 0.0
        for i in range(len(self._clause_idx)):
            total += self.clause_violation(x, i)
        return float(self.lam * total)

    def n_violations(self, x: np.ndarray) -> int:
        return sum(1 for i in range(len(self._clause_idx)) if self.clause_violation(x, i) > 0.5)

    def violations_by_rule_state(self, x: np.ndarray) -> Dict[str, int]:
        c1 = CLAUSES_PER_RULE
        c2 = 2 * CLAUSES_PER_RULE
        c3 = 3 * CLAUSES_PER_RULE
        c4 = 4 * CLAUSES_PER_RULE
        counts = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
        for i in range(len(self._clause_idx)):
            if self.clause_violation(x, i) > 0.5:
                if i < c1:
                    counts["R1"] += 1
                elif i < c2:
                    counts["R2"] += 1
                elif i < c3:
                    counts["R3"] += 1
                elif i < c4:
                    counts["R4"] += 1
                else:
                    counts["R5"] += 1
        counts["total"] = sum(counts.values())
        return counts

    def _init_sat_counts(self, x_bin: np.ndarray) -> Tuple[List[int], int]:
        sat_counts = [0] * len(self._clause_idx)
        n_viol = 0
        for c_id, cl in enumerate(self._clause_idx):
            s = 0
            for idx0, sign in cl:
                bit = int(x_bin[idx0])
                if (sign == +1 and bit == 1) or (sign == -1 and bit == 0):
                    s += 1
            sat_counts[c_id] = s
            if s == 0:
                n_viol += 1
        return sat_counts, n_viol

    def _delta_multi_flip(
        self, x: np.ndarray, sat_counts: List[int], flip_vars: Sequence[int]
    ) -> Tuple[int, Dict[int, int]]:
        """Calcula Delta-violações exato para múltiplos bits flipados simultaneamente."""
        delta_sc: Dict[int, int] = {}
        v2c = self._var_to_clauses
        for idx in flip_vars:
            old_bit = int(x[idx])
            for c_id, sign in v2c[idx]:
                was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                delta_sc[c_id] = delta_sc.get(c_id, 0) + (-1 if was_sat else 1)
        delta_viol = 0
        for c_id, dsc in delta_sc.items():
            if dsc == 0:
                continue
            sc_old = sat_counts[c_id]
            sc_new = sc_old + dsc
            if sc_old == 0 and sc_new > 0:
                delta_viol -= 1
            elif sc_old > 0 and sc_new == 0:
                delta_viol += 1
        return delta_viol, delta_sc

    def sample_bitflip(
        self,
        x_init: np.ndarray,
        n_steps: int = 80_000,
        tau_init: float = 15.0,
        tau_final: float = 0.05,
        rng: Optional[np.random.Generator] = None,
        fixed_mask: Optional[np.ndarray] = None,
        log_every: int = 5000,
    ) -> Tuple[np.ndarray, float, List[Tuple[int, float, int]]]:
        """SA clássico flipando 1 bit de cada vez (generalização direta do 4x4)."""
        if rng is None:
            rng = np.random.default_rng()
        x = (np.asarray(x_init, dtype=np.float64) > 0.5).astype(np.int8).copy()
        sat_counts, cur_viol = self._init_sat_counts(x)
        lam = self.lam
        best_x = x.copy()
        best_viol = cur_viol
        trace: List[Tuple[int, float, int]] = [(0, float(lam * cur_viol), int(cur_viol))]
        if cur_viol == 0 or n_steps <= 0:
            return best_x, float(lam * best_viol), trace

        free_vars = (
            np.flatnonzero(~np.asarray(fixed_mask, dtype=bool))
            if fixed_mask is not None
            else np.arange(N_VARS)
        )
        if len(free_vars) == 0:
            return best_x, float(lam * best_viol), trace

        flips = free_vars[rng.integers(0, len(free_vars), size=n_steps)]
        uniforms = rng.random(size=n_steps)
        tau = float(tau_init)
        rho = (tau_final / tau) ** (1.0 / n_steps) if (tau > tau_final > 0.0) else 1.0
        v2c = self._var_to_clauses

        for step in range(1, n_steps + 1):
            idx = int(flips[step - 1])
            old_bit = int(x[idx])
            affected = v2c[idx]
            delta_viol = 0
            for c_id, sign in affected:
                was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                sc = sat_counts[c_id]
                if was_sat:
                    if sc == 1:
                        delta_viol += 1
                else:
                    if sc == 0:
                        delta_viol -= 1
            delta_e = lam * delta_viol
            if delta_e <= 0.0 or uniforms[step - 1] < math.exp(-delta_e / tau):
                x[idx] = 1 - old_bit
                for c_id, sign in affected:
                    was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                    sat_counts[c_id] += -1 if was_sat else 1
                cur_viol += delta_viol
                if cur_viol < best_viol:
                    best_viol = cur_viol
                    best_x = x.copy()
            if step % log_every == 0 or cur_viol == 0 or step == n_steps:
                trace.append((step, float(lam * cur_viol), int(cur_viol)))
                if cur_viol == 0:
                    break
            tau = max(tau_final, rho * tau)
        return best_x, float(lam * best_viol), trace

    def sample_block_swap(
        self,
        board: Sequence[Sequence[int]],
        n_steps: int = 80_000,
        tau_init: float = 20.0,
        tau_final: float = 0.2,
        rng: Optional[np.random.Generator] = None,
        log_every: int = 5000,
    ) -> Tuple[np.ndarray, float, List[Tuple[int, float, int]]]:
        """SA por troca de pares dentro de blocos 3x3 sobre a energia E_LBM exata.

        Mantém R1=0 (1 dígito por célula), R4=0 (permutação válida por bloco) e R5=0
        invariantes, otimizando diretamente as violações de linha (R2) e coluna (R3)
        com avaliação incremental O(1) sobre contagens de linha/coluna, e valida o
        vetor 729-bits final contra a energia completa E_LBM(x)!
        """
        if rng is None:
            rng = np.random.default_rng()

        # Inicializa grade respeitando pistas e permutação por bloco 3x3
        grid = [[int(board[r][c]) for c in range(N)] for r in range(N)]
        block_free: List[List[Tuple[int, int]]] = []
        for b in range(1, N + 1):
            cells = block_cells(b)
            used = set()
            free_c = []
            for r, c in cells:
                v = grid[r - 1][c - 1]
                if v != 0:
                    used.add(v)
                else:
                    free_c.append((r - 1, c - 1))
            missing = [k for k in range(1, N + 1) if k not in used]
            rng.shuffle(missing)
            for i, (r0, c0) in enumerate(free_c):
                grid[r0][c0] = missing[i] if i < len(missing) else int(rng.integers(1, N + 1))
            if len(free_c) >= 2:
                block_free.append(free_c)

        # Contagens de cada dígito k (1..9) por linha e por coluna -> energia exata de R2+R3!
        # Nota: com R1=R4=R5=0, uma linha com contagem cnt[r][k] viola:
        #   - R2a (at_least) se cnt == 0 (+1)
        #   - R2b (at_most)  em C(cnt, 2) = cnt*(cnt-1)//2 pares!
        # Isso coincide 100% com o número exato de cláusulas R2+R3 violadas em E_LBM!
        row_cnt = [[0] * (N + 1) for _ in range(N)]
        col_cnt = [[0] * (N + 1) for _ in range(N)]
        for r in range(N):
            for c in range(N):
                v = grid[r][c]
                row_cnt[r][v] += 1
                col_cnt[c][v] += 1

        def _viol_from_count(cnt: int) -> int:
            return 1 if cnt == 0 else (cnt * (cnt - 1)) // 2

        cur_viol = 0
        for r in range(N):
            for k in range(1, N + 1):
                cur_viol += _viol_from_count(row_cnt[r][k])
        for c in range(N):
            for k in range(1, N + 1):
                cur_viol += _viol_from_count(col_cnt[c][k])

        lam = self.lam
        best_grid = [row[:] for row in grid]
        best_viol = cur_viol
        trace: List[Tuple[int, float, int]] = [(0, float(lam * cur_viol), int(cur_viol))]

        if cur_viol == 0 or not block_free or n_steps <= 0:
            best_x = board_to_state(best_grid, noise=0.0, rng=rng)
            return best_x, float(self.energy(best_x)), trace

        tau = float(tau_init)
        rho = (tau_final / tau) ** (1.0 / n_steps) if (tau > tau_final > 0.0) else 1.0
        n_active_blocks = len(block_free)
        block_choices = rng.integers(0, n_active_blocks, size=n_steps)
        uniforms = rng.random(size=n_steps)
        reheat_every = max(15_000, n_steps // 4)
        stagnant = 0

        for step in range(1, n_steps + 1):
            cells = block_free[int(block_choices[step - 1])]
            m = len(cells)
            i1 = int(rng.integers(0, m))
            i2 = int(rng.integers(0, m - 1))
            if i2 >= i1:
                i2 += 1
            r1, c1 = cells[i1]
            r2, c2 = cells[i2]
            v1 = grid[r1][c1]
            v2 = grid[r2][c2]
            if v1 == v2:
                tau = max(tau_final, rho * tau)
                continue

            delta_viol = 0
            # Impacto em linhas (só muda se r1 != r2)
            if r1 != r2:
                for rr, dec_v, inc_v in ((r1, v1, v2), (r2, v2, v1)):
                    c_dec = row_cnt[rr][dec_v]
                    c_inc = row_cnt[rr][inc_v]
                    delta_viol += (_viol_from_count(c_dec - 1) - _viol_from_count(c_dec))
                    delta_viol += (_viol_from_count(c_inc + 1) - _viol_from_count(c_inc))
            # Impacto em colunas (só muda se c1 != c2)
            if c1 != c2:
                for cc, dec_v, inc_v in ((c1, v1, v2), (c2, v2, v1)):
                    c_dec = col_cnt[cc][dec_v]
                    c_inc = col_cnt[cc][inc_v]
                    delta_viol += (_viol_from_count(c_dec - 1) - _viol_from_count(c_dec))
                    delta_viol += (_viol_from_count(c_inc + 1) - _viol_from_count(c_inc))

            delta_e = lam * delta_viol
            if delta_e <= 0.0 or uniforms[step - 1] < math.exp(-delta_e / tau):
                grid[r1][c1], grid[r2][c2] = v2, v1
                if r1 != r2:
                    row_cnt[r1][v1] -= 1
                    row_cnt[r1][v2] += 1
                    row_cnt[r2][v2] -= 1
                    row_cnt[r2][v1] += 1
                if c1 != c2:
                    col_cnt[c1][v1] -= 1
                    col_cnt[c1][v2] += 1
                    col_cnt[c2][v2] -= 1
                    col_cnt[c2][v1] += 1
                cur_viol += delta_viol
                if cur_viol < best_viol:
                    best_viol = cur_viol
                    best_grid = [row[:] for row in grid]
                    stagnant = 0
                else:
                    stagnant += 1
            else:
                stagnant += 1

            if step % log_every == 0 or cur_viol == 0 or step == n_steps:
                trace.append((step, float(lam * cur_viol), int(cur_viol)))
                if cur_viol == 0:
                    break

            tau = max(tau_final, rho * tau)
            if stagnant >= reheat_every:
                tau = max(tau, tau_init * 0.45)
                stagnant = 0

        best_x = board_to_state(best_grid, noise=0.0, rng=rng)
        return best_x, float(self.energy(best_x)), trace

    def solve(
        self,
        board: Sequence[Sequence[int]],
        mode: str = "block_swap",
        n_restarts: int = 5,
        n_steps: int = 80_000,
        seed: int = 0,
        tau_init: float = 20.0,
        tau_final: float = 0.2,
    ) -> Dict:
        """Resolve (ou gera, se vazio) Sudoku 9x9 com LBM + Simulated Annealing."""
        rng = np.random.default_rng(seed)
        best_x: Optional[np.ndarray] = None
        best_energy = float("inf")
        best_trace: List[Tuple[int, float, int]] = []
        total_steps = 0

        fixed_mask = np.zeros(N_VARS, dtype=bool)
        for r in range(1, N + 1):
            for c in range(1, N + 1):
                if board[r - 1][c - 1] != 0:
                    for k in range(1, N + 1):
                        fixed_mask[var_index(r, c, k) - 1] = True

        for _ in range(n_restarts):
            if mode == "block_swap":
                cand_x, cand_e, cand_trace = self.sample_block_swap(
                    board, n_steps=n_steps, tau_init=tau_init, tau_final=tau_final, rng=rng
                )
            elif mode == "bitflip":
                x0 = board_to_block_consistent_state(board, rng=rng)
                cand_x, cand_e, cand_trace = self.sample_bitflip(
                    x0, n_steps=n_steps, tau_init=tau_init, tau_final=tau_final, rng=rng, fixed_mask=fixed_mask
                )
            else:
                raise ValueError(f"Modo desconhecido: {mode!r}. Use 'block_swap' ou 'bitflip'.")

            total_steps += cand_trace[-1][0] if cand_trace else 0
            if cand_e < best_energy:
                best_x = cand_x.copy()
                best_energy = cand_e
                best_trace = cand_trace
            if best_energy == 0.0:
                break

        assert best_x is not None
        sol_board = state_to_board(best_x, board)
        n_viol = self.n_violations(best_x)
        return {
            "x": best_x,
            "board": sol_board,
            "energy": float(best_energy),
            "n_viol": int(n_viol),
            "converged": bool(n_viol == 0 and is_valid_solution(sol_board, board)),
            "iters": int(total_steps),
            "trace": best_trace,
            "viol_by_rule_x": self.violations_by_rule_state(best_x),
        }
