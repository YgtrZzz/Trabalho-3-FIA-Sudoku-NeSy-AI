"""Solucionador LBM para Sudoku 4x4 (raciocínio generativo por amostragem).

Implementa a Logical Boltzmann Machine (Tran, Mota & d'Avila Garcez, 2026):
  - Cada cláusula C_i da KB vira um termo de penalidade:
        phi_i(x) = PROD_{l in C_i} (1 - val_x(l)) >= 0
  - Energia estendida:
        E_LBM(x) = lambda * SUM_i phi_i(x)
  - Distribuição generativa:
        p(x) proportional to exp(-E_LBM(x))
  - Inferência / geração por Simulated Annealing (Metropolis-Hastings) com
    avaliação incremental O(1) de Delta-E (~16 cláusulas afetadas por bit).
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .kb import Clause, N, build_kb, var_index
from .logging_utils import format_board, get_logger, violations_by_rule

logger = get_logger("sudoku.lbm", level=logging.WARNING)

N_VARS = N * N * N  # 64 variáveis booleanas


class LogicalBoltzmannMachine:
    """Logical Boltzmann Machine (LBM) sobre uma KB proposicional em CNF."""

    def __init__(self, clauses: List[Clause], lam: float = 10.0):
        self.clauses = clauses
        self.lam = float(lam)
        self._clause_idx: List[List[Tuple[int, int]]] = self._precompute()
        # Índice invertido variável (0..63) -> lista de (clause_id, sign) para Delta-E O(1)
        self._var_to_clauses: List[List[Tuple[int, int]]] = [[] for _ in range(N_VARS)]
        for c_id, cl in enumerate(self._clause_idx):
            for idx0, sign in cl:
                self._var_to_clauses[idx0].append((c_id, sign))

    def _precompute(self) -> List[List[Tuple[int, int]]]:
        """Para cada cláusula, gera lista de pares (idx0, sign) com idx0 em 0..63."""
        precomputed: List[List[Tuple[int, int]]] = []
        for cl in self.clauses:
            precomputed.append([(var_index(r, c, k) - 1, int(sign)) for (r, c, k, sign) in cl])
        return precomputed

    def clause_violation(self, x: np.ndarray, i: int) -> float:
        """phi_i(x) = PROD_{l in C_i} (1 - val_x(l)).

        Para literal positivo (sign=+1): val = x[v]       => (1 - val) = 1 - x[v].
        Para literal negativo (sign=-1): val = 1 - x[v]   => (1 - val) = x[v].
        """
        prod = 1.0
        for idx0, sign in self._clause_idx[i]:
            val = float(x[idx0]) if sign == +1 else (1.0 - float(x[idx0]))
            prod *= (1.0 - val)
            if prod == 0.0:
                return 0.0
        return float(prod)

    def energy(self, x: np.ndarray) -> float:
        """E_LBM(x) = lambda * SUM_i phi_i(x)."""
        total = 0.0
        for i in range(len(self._clause_idx)):
            total += self.clause_violation(x, i)
        return float(self.lam * total)

    def n_violations(self, x: np.ndarray) -> int:
        """Número de cláusulas violadas (phi_i(x) > 0.5)."""
        count = 0
        for i in range(len(self._clause_idx)):
            if self.clause_violation(x, i) > 0.5:
                count += 1
        return count

    def violations_by_rule_state(self, x: np.ndarray) -> Dict[str, int]:
        """Discrimina violações diretamente no vetor binário bruto x (64 bits) por R1–R5.

        Crucial para comparar padrões de erro LTN vs LBM, já que em x uma célula
        pode violar R1 (0 bits ou >=2 bits ativos), diferente do tabuleiro pós-argmax.
        """
        counts = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
        for idx in range(len(self._clause_idx)):
            if self.clause_violation(x, idx) > 0.5:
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

    def _init_sat_counts(self, x_bin: np.ndarray) -> Tuple[List[int], int]:
        """Inicializa a contagem de literais satisfeitos por cláusula para Delta-E O(1)."""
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

    def sample(
        self,
        x_init: np.ndarray,
        n_steps: int = 20_000,
        tau_init: float = 5.0,
        tau_final: float = 0.05,
        rng: Optional[np.random.Generator] = None,
        log_every: int = 1000,
        fixed_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, List[Tuple[int, float, int]]]:
        """Simulated Annealing com Metropolis-Hastings e atualização incremental O(1).

        Parâmetro opcional `fixed_mask` (bool de tamanho 64): quando fornecido,
        mantém fixadas (clamped) as unidades visíveis observadas (pistas R5),
        amostrando da distribuição condicional p(x_livres | x_pistas) da LBM.
        Retorna (best_x, best_energy, trace), onde trace é lista de (step, energy, n_viol).
        """
        if rng is None:
            rng = np.random.default_rng()

        x = (np.asarray(x_init, dtype=np.float64) > 0.5).astype(np.int8).copy()
        sat_counts, cur_viol = self._init_sat_counts(x)
        lam = self.lam
        cur_energy = lam * cur_viol

        best_x = x.copy()
        best_viol = cur_viol
        best_energy = cur_energy

        trace: List[Tuple[int, float, int]] = [(0, float(cur_energy), int(cur_viol))]
        if cur_viol == 0 or n_steps <= 0:
            return best_x, float(best_energy), trace

        if fixed_mask is not None:
            free_vars = np.flatnonzero(~np.asarray(fixed_mask, dtype=bool))
            if len(free_vars) == 0:
                return best_x, float(best_energy), trace
            flip_indices = free_vars[rng.integers(0, len(free_vars), size=n_steps)]
        else:
            flip_indices = rng.integers(0, N_VARS, size=n_steps)

        tau = float(tau_init)
        tau_min = float(tau_final)
        rho = (tau_min / tau) ** (1.0 / n_steps) if (tau > tau_min > 0.0) else 1.0

        var_to_clauses = self._var_to_clauses
        uniforms = rng.random(size=n_steps)

        for step in range(1, n_steps + 1):
            idx = int(flip_indices[step - 1])
            old_bit = int(x[idx])
            affected = var_to_clauses[idx]

            # Calcula Delta-violações apenas nas ~16 cláusulas incidentes à variável idx
            delta_viol = 0
            # Trata de forma segura mesmo o caso degenerado de variável repetida numa cláusula
            if len(affected) <= 20:
                for c_id, sign in affected:
                    was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                    sc = sat_counts[c_id]
                    if was_sat:
                        if sc == 1:
                            delta_viol += 1
                    else:
                        if sc == 0:
                            delta_viol -= 1
            else:
                delta_map: Dict[int, int] = {}
                for c_id, sign in affected:
                    was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                    delta_map[c_id] = delta_map.get(c_id, 0) + (-1 if was_sat else 1)
                for c_id, dsc in delta_map.items():
                    sc_old = sat_counts[c_id]
                    sc_new = sc_old + dsc
                    if sc_old == 0 and sc_new > 0:
                        delta_viol -= 1
                    elif sc_old > 0 and sc_new == 0:
                        delta_viol += 1

            delta_e = lam * delta_viol
            if delta_e <= 0.0 or uniforms[step - 1] < math.exp(-delta_e / tau):
                x[idx] = 1 - old_bit
                for c_id, sign in affected:
                    was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                    sat_counts[c_id] += -1 if was_sat else 1
                cur_viol += delta_viol
                cur_energy = lam * cur_viol

                if cur_viol < best_viol:
                    best_viol = cur_viol
                    best_energy = cur_energy
                    best_x = x.copy()

            if step % log_every == 0 or cur_viol == 0 or step == n_steps:
                trace.append((step, float(cur_energy), int(cur_viol)))
                if cur_viol == 0:
                    break

            tau = max(tau_min, rho * tau)

        return best_x, float(best_energy), trace

    def solve(
        self,
        board: List[List[int]],
        n_restarts: int = 3,
        n_steps: int = 20_000,
        seed: int = 0,
        tau_init: float = 15.0,
        tau_final: float = 0.05,
        noise: float = 0.1,
        clamp_clues: bool = True,
        verbose: bool = False,
    ) -> dict:
        """Resolve (ou gera, se `board` for vazio) Sudoku 4x4 via múltiplos restarts de SA.

        Quando `clamp_clues=True` (padrão), as células pré-preenchidas (R5) são
        mantidas fixadas como unidades visíveis observadas — realizando inferência
        condicional p(x_livres | x_pistas). Em tabuleiro vazio, todas as 64 variáveis
        ficam livres, realizando amostragem generativa incondicional p(x).

        Retorna dict com chaves obrigatórias:
          - 'x': melhor vetor binário (64,) encontrado
          - 'board': tabuleiro 4x4 extraído (preservando pistas fixas)
          - 'energy': energia E_LBM(best_x)
          - 'n_viol': número de cláusulas violadas em best_x
          - 'trace': lista de (step, energy, n_viol) do melhor restart
        Além de chaves diagnósticas: 'converged', 'iters', 'restarts_used',
        'viol_by_rule_x', 'viol_by_rule_board'.
        """
        prev_level = logger.level
        if verbose:
            logger.setLevel(logging.INFO)

        try:
            rng = np.random.default_rng(seed)
            best_x: Optional[np.ndarray] = None
            best_energy = float("inf")
            best_trace: List[Tuple[int, float, int]] = []
            total_steps = 0
            restarts_used = 0

            fixed_mask: Optional[np.ndarray] = None
            if clamp_clues:
                fixed_mask = np.zeros(N_VARS, dtype=bool)
                for r in range(1, N + 1):
                    for c in range(1, N + 1):
                        if board[r - 1][c - 1] != 0:
                            for k in range(1, N + 1):
                                fixed_mask[var_index(r, c, k) - 1] = True

            logger.info(
                "Iniciando LBM (seed=%d, restarts=%d, steps=%d, lam=%g, tau=%.2f->%.3f, clamp=%s)",
                seed, n_restarts, n_steps, self.lam, tau_init, tau_final, clamp_clues,
            )

            for restart in range(1, n_restarts + 1):
                restarts_used = restart
                x_init = board_to_state(board, noise=noise, rng=rng)
                if clamp_clues:
                    # Garante pistas observadas sem ruído nas unidades fixadas
                    for r in range(1, N + 1):
                        for c in range(1, N + 1):
                            val = board[r - 1][c - 1]
                            if val != 0:
                                for k in range(1, N + 1):
                                    x_init[var_index(r, c, k) - 1] = 1 if k == val else 0

                cand_x, cand_energy, cand_trace = self.sample(
                    x_init,
                    n_steps=n_steps,
                    tau_init=tau_init,
                    tau_final=tau_final,
                    rng=rng,
                    fixed_mask=fixed_mask,
                )
                steps_here = cand_trace[-1][0] if cand_trace else 0
                total_steps += steps_here
                logger.info(
                    "restart=%d/%d | steps=%d | energy=%.1f | n_viol=%d",
                    restart, n_restarts, steps_here, cand_energy, self.n_violations(cand_x),
                )

                if cand_energy < best_energy:
                    best_energy = cand_energy
                    best_x = cand_x
                    best_trace = cand_trace

                if best_energy == 0.0:
                    break

            assert best_x is not None
            n_viol_x = self.n_violations(best_x)
            sol_board = state_to_board(best_x, board)
            viol_x = self.violations_by_rule_state(best_x)
            viol_b = violations_by_rule(sol_board, clauses=self.clauses)
            converged = (n_viol_x == 0) and (viol_b["total"] == 0)

            if verbose:
                logger.info(
                    "LBM finalizado: converged=%s | energy=%.1f | n_viol_x=%d | n_viol_board=%d\n%s",
                    converged, best_energy, n_viol_x, viol_b["total"], format_board(sol_board),
                )

            return {
                "x": best_x,
                "board": sol_board,
                "energy": float(best_energy),
                "n_viol": int(n_viol_x),
                "trace": best_trace,
                "converged": converged,
                "iters": int(total_steps),
                "restarts_used": int(restarts_used),
                "viol_by_rule_x": viol_x,
                "viol_by_rule_board": viol_b,
            }
        finally:
            logger.setLevel(prev_level)


def board_to_state(
    board: List[List[int]],
    noise: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Converte tabuleiro 4x4 -> vetor binário x (64,) com ruído Bernoulli opcional."""
    x = np.zeros(N_VARS, dtype=np.int8)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = board[r - 1][c - 1]
            if k != 0:
                x[var_index(r, c, int(k)) - 1] = 1
    if noise > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        flips = rng.random(N_VARS) < noise
        x = np.bitwise_xor(x, flips.astype(np.int8))
    return x


def state_to_board(x: np.ndarray, original: List[List[int]]) -> List[List[int]]:
    """Converte vetor binário x (64,) -> tabuleiro 4x4 preservando pistas de `original`.

    Se uma célula livre não tiver nenhum bit ativo em x (violação de R1a),
    mantém 0 para preservar visibilidade do erro; se tiver >=1 bits ativos,
    escolhe o primeiro dígito ativo (argmax).
    """
    arr = np.asarray(x, dtype=np.float64).reshape(N, N, N)
    board: List[List[int]] = []
    for r in range(N):
        row: List[int] = []
        for c in range(N):
            if original[r][c] != 0:
                row.append(int(original[r][c]))
            else:
                cell_bits = arr[r, c]
                if np.max(cell_bits) > 0.5:
                    row.append(int(np.argmax(cell_bits)) + 1)
                else:
                    row.append(0)
        board.append(row)
    return board


if __name__ == "__main__":
    sample = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    lbm = LogicalBoltzmannMachine(build_kb(sample))
    res = lbm.solve(sample, n_restarts=3, n_steps=20_000, seed=0, verbose=True)
    print(
        f"Converged={res['converged']} | energy={res['energy']:.1f} | "
        f"n_viol={res['n_viol']} | steps={res['iters']}"
    )
    print(format_board(res["board"]))
