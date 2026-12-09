"""Bônus da Prova Final (+10): Estratégias Extras de Raciocínio Neuro-Simbólico.

Estende os 3 pilares do Trabalho 3 sobre a mesma KB do Sudoku 4x4:
  1. Diferenciação (LTN): comparação de semânticas fuzzy alternativas em LTNtorch
     (`product_probsum`, `product_orluk`, `lukasiewicz`, `product_pmean`).
  2. Amostragem Generativa (LBM):
       - Block-Gibbs por célula: amostra a condicional exata p(k | x_{-(r,c)}) prop exp(-E/tau).
       - Parallel Tempering (Replica Exchange MCMC): R cadeias em temperaturas geométricas
         com troca de estados pelo critério de Metropolis.
  3. Simbólico Exato & Híbrido NeSy:
       - Oráculo Partial MaxSAT exato via RC2 (WCNF: R1–R4 hard, R5 soft peso 1).
       - Híbrido AC-3 / Propagação Simbólica (naked + hidden singles) -> LTN ou LBM.

Uso:
    python -m sudoku.extra_strategies
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import ltn
import numpy as np
import torch
from pysat.examples.rc2 import RC2
from pysat.formula import WCNF

from .kb import N, block_cells, block_of, build_kb, var_index
from .lbm_solver import LogicalBoltzmannMachine, N_VARS, board_to_state, state_to_board
from .logging_utils import format_board, is_valid_solution, violations_by_rule
from .ltn_solver import (
    AggregProbSum,
    LTNSudoku,
    _make_predicates,
    _make_variables,
    eq,
    extract_solution,
    prefilled_loss,
)


# ===========================================================================
# 1. ESTRATÉGIA EXTRA 1 — LTN com semânticas fuzzy alternativas (t-normas)
# ===========================================================================

class AggregOrLuk(ltn.fuzzy_ops.AggregationOperator):
    """Agregador existencial por soma limitada de Łukasiewicz: min(1, SUM_i x_i).

    Propriedade: avalia [1, 0, 0, 0] exatamente como 1.0 (sem penalizar one-hot),
    sendo o dual n-ário exato de `AndLuk` na Lógica de Łukasiewicz.
    """

    def __call__(self, xs, dim=None, keepdim=False, mask=None):
        if mask is not None:
            ltn.fuzzy_ops.check_mask(mask, xs)
            xs = torch.where(~mask, torch.zeros_like(xs), xs)
        s = xs.sum() if dim is None else xs.sum(dim=dim, keepdim=keepdim)
        return torch.clamp(s, 0.0, 1.0)


def _build_ltn_operators(semantics: str):
    """Constrói conectivos e quantificadores LTNtorch para a semântica escolhida."""
    Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
    Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2, stable=True), quantifier="f")
    SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2, stable=True))

    if semantics == "product_probsum":
        And = ltn.Connective(ltn.fuzzy_ops.AndProd(stable=True))
        Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach(stable=True))
        Exists = ltn.Quantifier(AggregProbSum(stable=True), quantifier="e")
    elif semantics == "product_orluk":
        And = ltn.Connective(ltn.fuzzy_ops.AndProd(stable=True))
        Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach(stable=True))
        Exists = ltn.Quantifier(AggregOrLuk(), quantifier="e")
    elif semantics == "lukasiewicz":
        And = ltn.Connective(ltn.fuzzy_ops.AndLuk())
        Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesLuk())
        Exists = ltn.Quantifier(AggregOrLuk(), quantifier="e")
    elif semantics == "product_pmean":
        And = ltn.Connective(ltn.fuzzy_ops.AndProd(stable=True))
        Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach(stable=True))
        Exists = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=2, stable=True), quantifier="e")
    else:
        raise ValueError(
            f"Semântica desconhecida: {semantics!r}. "
            "Use 'product_probsum', 'product_orluk', 'lukasiewicz' ou 'product_pmean'."
        )
    return Not, And, Implies, Forall, Exists, SatAgg


def solve_ltn_semantics(
    board: Sequence[Sequence[int]],
    semantics: str = "product_orluk",
    max_iter: int = 1200,
    lr: float = 1e-2,
    lambda_prefilled: float = 10.0,
    seed: int = 0,
    init_std: float = 0.1,
    check_every: int = 25,
) -> Dict:
    """Resolve Sudoku 4x4 com LTNtorch usando a semântica fuzzy especificada."""
    Not, And, Implies, Forall, Exists, SatAgg = _build_ltn_operators(semantics)
    torch.manual_seed(seed)
    model = LTNSudoku()
    if init_std > 0.0:
        with torch.no_grad():
            model.x_tensor.normal_(mean=0.0, std=init_std)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x_fn, x_fn_block = _make_predicates(model)
    v = _make_variables()
    kb = build_kb([list(r) for r in board])

    converged = False
    iters_run = 0
    sat_val = 0.0
    best_board = extract_solution(model, board)

    for step in range(1, max_iter + 1):
        opt.zero_grad()
        R1 = Forall(
            [v["r"], v["c"]],
            And(
                Exists(v["k"], x_fn(v["r"], v["c"], v["k"])),
                Forall(
                    [v["k1"], v["k2"]],
                    Implies(Not(eq(v["k1"], v["k2"])), Not(And(x_fn(v["r"], v["c"], v["k1"]), x_fn(v["r"], v["c"], v["k2"])))),
                ),
            ),
        )
        R2 = Forall(
            [v["r"], v["k"]],
            And(
                Exists(v["c"], x_fn(v["r"], v["c"], v["k"])),
                Forall(
                    [v["c1"], v["c2"]],
                    Implies(Not(eq(v["c1"], v["c2"])), Not(And(x_fn(v["r"], v["c1"], v["k"]), x_fn(v["r"], v["c2"], v["k"])))),
                ),
            ),
        )
        R3 = Forall(
            [v["c"], v["k"]],
            And(
                Exists(v["r"], x_fn(v["r"], v["c"], v["k"])),
                Forall(
                    [v["r1"], v["r2"]],
                    Implies(Not(eq(v["r1"], v["r2"])), Not(And(x_fn(v["r1"], v["c"], v["k"]), x_fn(v["r2"], v["c"], v["k"])))),
                ),
            ),
        )
        R4 = Forall(
            [v["b"], v["k"]],
            And(
                Exists([v["dr"], v["dc"]], x_fn_block(v["b"], v["dr"], v["dc"], v["k"])),
                Forall(
                    [v["dr1"], v["dc1"], v["dr2"], v["dc2"]],
                    Implies(
                        Not(And(eq(v["dr1"], v["dr2"]), eq(v["dc1"], v["dc2"]))),
                        Not(And(x_fn_block(v["b"], v["dr1"], v["dc1"], v["k"]), x_fn_block(v["b"], v["dr2"], v["dc2"], v["k"]))),
                    ),
                ),
            ),
        )
        sat = SatAgg(R1, R2, R3, R4)
        loss = (1.0 - sat) + lambda_prefilled * prefilled_loss(model.x_tensor, board)
        loss.backward()
        opt.step()

        sat_val = float(sat.item())
        iters_run = step
        if step % check_every == 0 or step == max_iter:
            cand = extract_solution(model, board)
            if violations_by_rule(cand, clauses=kb)["total"] == 0:
                converged = True
                best_board = cand
                break
            best_board = cand

    v_info = violations_by_rule(best_board, clauses=kb)
    return {
        "strategy": f"ltn:{semantics}",
        "board": best_board,
        "sat": sat_val,
        "iters": iters_run,
        "converged": bool(converged and v_info["total"] == 0),
        "n_viol": int(v_info["total"]),
    }


# ===========================================================================
# 2. ESTRATÉGIA EXTRA 2 — Block-Gibbs por Célula e Parallel Tempering (LBM)
# ===========================================================================

def lbm_block_gibbs_solve(
    board: Sequence[Sequence[int]],
    n_sweeps: int = 300,
    tau_init: float = 12.0,
    tau_final: float = 0.2,
    lam: float = 10.0,
    seed: int = 0,
) -> Dict:
    """Amostragem Block-Gibbs por célula sobre a energia exata E_LBM(x).

    Em vez de flipar 1 bit isolado (Metropolis-Hastings), atualiza cada célula
    livre (r, c) amostrando diretamente da distribuição condicional exata sobre
    os 4 valores possíveis k in {1..4}:
        p(k | x_{-(r,c)}) proportional to exp(-E_LBM(x^{(r,c)=k}) / tau)
    Usa avaliação incremental apenas sobre as cláusulas incidentes à célula,
    mantendo R1=0 por construção e acelerando drasticamente a mistura da cadeia.
    """
    orig = [list(row) for row in board]
    kb = build_kb(orig)
    lbm = LogicalBoltzmannMachine(kb, lam=lam)
    rng = np.random.default_rng(seed)

    grid = [[orig[r][c] if orig[r][c] != 0 else int(rng.integers(1, N + 1)) for c in range(N)] for r in range(N)]
    free_cells = [(r, c) for r in range(N) for c in range(N) if orig[r][c] == 0]
    x = board_to_state(grid, noise=0.0, rng=rng)
    sat_counts, cur_viol = lbm._init_sat_counts(x)
    best_x = x.copy()
    best_viol = cur_viol

    if best_viol == 0 or not free_cells:
        sol = state_to_board(best_x, orig)
        return {
            "strategy": "lbm:block_gibbs",
            "board": sol,
            "x": best_x,
            "energy": float(lam * best_viol),
            "n_viol": int(best_viol),
            "iters": 0,
            "converged": bool(best_viol == 0),
        }

    v2c = lbm._var_to_clauses
    tau = float(tau_init)
    rho = (tau_final / tau) ** (1.0 / max(1, n_sweeps))
    sweeps_run = 0

    for sweep in range(1, n_sweeps + 1):
        sweeps_run = sweep
        order = rng.permutation(len(free_cells))
        for idx in order:
            r, c = free_cells[int(idx)]
            base = r * 16 + c * 4
            # Identifica dígito ativo atual k_old na célula (r, c)
            old_k0 = int(np.argmax(x[base : base + N]))
            old_var = base + old_k0

            # Remove contribuição de old_var (temporariamente desliga)
            x[old_var] = 0
            for c_id, sign in v2c[old_var]:
                if sign == +1:
                    sat_counts[c_id] -= 1
                    if sat_counts[c_id] == 0:
                        cur_viol += 1
                else:
                    if sat_counts[c_id] == 0:
                        cur_viol -= 1
                    sat_counts[c_id] += 1

            # Calcula delta-violações exato para ligar cada candidato k0 in 0..3
            cand_viols = np.empty(N, dtype=np.int64)
            for k0 in range(N):
                v_idx = base + k0
                dv = 0
                for c_id, sign in v2c[v_idx]:
                    sc = sat_counts[c_id]
                    if sign == +1:
                        if sc == 0:
                            dv -= 1
                    else:
                        if sc == 1:
                            dv += 1
                cand_viols[k0] = cur_viol + dv

            energies = lam * cand_viols.astype(np.float64)
            logits = -(energies - float(np.min(energies))) / tau
            probs = np.exp(np.clip(logits, -500.0, 0.0))
            probs /= probs.sum()
            chosen_k0 = int(rng.choice(N, p=probs))
            new_var = base + chosen_k0

            # Aplica o dígito escolhido incrementalmente
            x[new_var] = 1
            for c_id, sign in v2c[new_var]:
                if sign == +1:
                    if sat_counts[c_id] == 0:
                        cur_viol -= 1
                    sat_counts[c_id] += 1
                else:
                    sat_counts[c_id] -= 1
                    if sat_counts[c_id] == 0:
                        cur_viol += 1

            if cur_viol < best_viol:
                best_viol = cur_viol
                best_x = x.copy()
                if best_viol == 0:
                    break
        if best_viol == 0:
            break
        tau = max(tau_final, rho * tau)

    sol = state_to_board(best_x, orig)
    return {
        "strategy": "lbm:block_gibbs",
        "board": sol,
        "x": best_x,
        "energy": float(lbm.energy(best_x)),
        "n_viol": int(best_viol),
        "iters": sweeps_run * len(free_cells),
        "converged": bool(best_viol == 0 and is_valid_solution(sol, orig)),
    }


def lbm_parallel_tempering_solve(
    board: Sequence[Sequence[int]],
    temperatures: Sequence[float] = (0.3, 1.2, 2.2, 3.3, 4.8, 7.0, 10.5, 15.0),
    n_rounds: int = 300,
    steps_per_round: int = 50,
    lam: float = 10.0,
    seed: int = 0,
) -> Dict:
    """Parallel Tempering (Replica Exchange MCMC) exato sobre a LBM.

    Mantém R cadeias de Markov simultâneas (estado corrente `x_r` + `sat_counts_r`)
    a temperaturas geométricas T_1 < ... < T_R calibradas para lambda=10.
    A cada rodada, cada réplica executa `steps_per_round` passos Metropolis-Hastings
    O(1) preservando o balanço detalhado e propõe trocas entre réplicas adjacentes
    (i, i+1) aceitas com probabilidade:
        alpha = min(1, exp((E_i - E_{i+1}) * (1/T_i - 1/T_{i+1})))
    """
    orig = [list(row) for row in board]
    kb = build_kb(orig)
    lbm = LogicalBoltzmannMachine(kb, lam=lam)
    rng = np.random.default_rng(seed)

    fixed_mask = np.zeros(N_VARS, dtype=bool)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            if orig[r - 1][c - 1] != 0:
                for k in range(1, N + 1):
                    fixed_mask[var_index(r, c, k) - 1] = True
    free_vars = np.flatnonzero(~fixed_mask)

    R = len(temperatures)
    replicas = [board_to_state(orig, noise=0.1, rng=rng) for _ in range(R)]
    sat_list = []
    viols = []
    for x in replicas:
        sc, nv = lbm._init_sat_counts(x)
        sat_list.append(sc)
        viols.append(nv)

    best_idx = int(np.argmin(viols))
    best_x = replicas[best_idx].copy()
    best_viol = int(viols[best_idx])
    total_steps = 0
    swaps_accepted = 0
    v2c = lbm._var_to_clauses

    for rd in range(n_rounds):
        if best_viol == 0 or len(free_vars) == 0:
            break
        for i, tau in enumerate(temperatures):
            x = replicas[i]
            sat_counts = sat_list[i]
            cur_v = viols[i]
            flips = free_vars[rng.integers(0, len(free_vars), size=steps_per_round)]
            uniforms = rng.random(size=steps_per_round)
            inv_tau = 1.0 / float(tau)
            for s_idx in range(steps_per_round):
                idx = int(flips[s_idx])
                old_bit = int(x[idx])
                affected = v2c[idx]
                dv = 0
                for c_id, sign in affected:
                    was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                    sc = sat_counts[c_id]
                    if was_sat:
                        if sc == 1:
                            dv += 1
                    else:
                        if sc == 0:
                            dv -= 1
                de = lam * dv
                if de <= 0.0 or uniforms[s_idx] < math.exp(-de * inv_tau):
                    x[idx] = 1 - old_bit
                    for c_id, sign in affected:
                        was_sat = (old_bit == 1) if sign == +1 else (old_bit == 0)
                        sat_counts[c_id] += -1 if was_sat else 1
                    cur_v += dv
                    if cur_v < best_viol:
                        best_viol = cur_v
                        best_x = x.copy()
                        if best_viol == 0:
                            total_steps += s_idx + 1
                            break
            else:
                total_steps += steps_per_round
            viols[i] = cur_v
            if best_viol == 0:
                break
        if best_viol == 0:
            break

        # Trocas de réplicas adjacentes (pares alternados par/ímpar)
        start = rd % 2
        for i in range(start, R - 1, 2):
            ei = lam * viols[i]
            ej = lam * viols[i + 1]
            beta_i = 1.0 / float(temperatures[i])
            beta_j = 1.0 / float(temperatures[i + 1])
            log_alpha = (ei - ej) * (beta_i - beta_j)
            if log_alpha >= 0.0 or rng.random() < math.exp(max(-500.0, log_alpha)):
                replicas[i], replicas[i + 1] = replicas[i + 1], replicas[i]
                sat_list[i], sat_list[i + 1] = sat_list[i + 1], sat_list[i]
                viols[i], viols[i + 1] = viols[i + 1], viols[i]
                swaps_accepted += 1

    sol = state_to_board(best_x, orig)
    return {
        "strategy": "lbm:parallel_tempering",
        "board": sol,
        "x": best_x,
        "energy": float(lbm.energy(best_x)),
        "n_viol": int(lbm.n_violations(best_x)),
        "iters": int(total_steps),
        "swaps_accepted": int(swaps_accepted),
        "converged": bool(best_viol == 0 and is_valid_solution(sol, orig)),
    }


# ===========================================================================
# 3. ESTRATÉGIA EXTRA 3 — Oráculo Exato RC2 (Partial MaxSAT) & Híbrido AC-3
# ===========================================================================

def solve_exact_partial_maxsat(board: Sequence[Sequence[int]]) -> Dict:
    """Resolve Partial MaxSAT exato via RC2 (WCNF) sobre a KB 4x4.

    Codifica:
      - Hard clauses (448): R1–R4 (leis imutáveis do Sudoku 4x4).
      - Soft clauses (p, peso=1): pistas R5 do tabuleiro de entrada.

    Garante matematicamente o número mínimo de pistas relaxadas (MCS mínimo),
    servindo como oráculo de referência para avaliar `degree`, `random` e `greedy`.
    """
    orig = [list(row) for row in board]
    base_kb = build_kb([[0] * N for _ in range(N)])
    wcnf = WCNF()
    for cl in base_kb:
        wcnf.append([sign * var_index(r, c, k) for (r, c, k, sign) in cl])

    clues = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = int(orig[r - 1][c - 1])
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
            r = idx0 // 16
            rem = idx0 % 16
            c = rem // 4
            k = (rem % 4) + 1
            sol[r][c] = k

    relaxed = [(r, c) for (r, c, k) in clues if sol[r - 1][c - 1] != k]
    return {
        "strategy": "exact:rc2_maxsat",
        "solved": True,
        "board": sol,
        "min_relaxed": cost,
        "relaxed_clues": relaxed,
        "n_viol": 0,
    }


def ac3_propagate(board: Sequence[Sequence[int]]) -> Tuple[List[List[int]], bool, int]:
    """Propagação simbólica exata (consistência de arco AC-3 + naked/hidden singles).

    Retorna `(reduced_board, consistent, cells_deduced)`:
      - `consistent=False` detecta imediatamente contradições dedutíveis sem busca!
      - `cells_deduced` conta quantas células vazias foram preenchidas logicamente.
    """
    b = [list(row) for row in board]
    domains: Dict[Tuple[int, int], Set[int]] = {}
    for r in range(N):
        for c in range(N):
            if b[r][c] != 0:
                domains[(r, c)] = {int(b[r][c])}
            else:
                domains[(r, c)] = {1, 2, 3, 4}

    # Unidades (linhas, colunas e blocos 2x2) em 0-indexado
    units: List[List[Tuple[int, int]]] = []
    for r in range(N):
        units.append([(r, c) for c in range(N)])
    for c in range(N):
        units.append([(r, c) for r in range(N)])
    for blk in range(1, N + 1):
        units.append([(r - 1, c - 1) for (r, c) in block_cells(blk)])

    peers: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {
        (r, c): set() for r in range(N) for c in range(N)
    }
    for u in units:
        for cell in u:
            peers[cell].update(other for other in u if other != cell)

    changed = True
    while changed:
        changed = False
        # 1. Eliminação de arcos (singleton -> remove valor dos vizinhos)
        for cell, dom in domains.items():
            if len(dom) == 0:
                return b, False, 0
            if len(dom) == 1:
                val = next(iter(dom))
                for p in peers[cell]:
                    if val in domains[p]:
                        domains[p].remove(val)
                        changed = True
                        if len(domains[p]) == 0:
                            return b, False, 0
        # 2. Hidden singles em cada unidade (linha, coluna, bloco)
        for u in units:
            for val in (1, 2, 3, 4):
                places = [cell for cell in u if val in domains[cell]]
                if len(places) == 0:
                    return b, False, 0
                if len(places) == 1 and len(domains[places[0]]) > 1:
                    domains[places[0]] = {val}
                    changed = True

    deduced = 0
    for r in range(N):
        for c in range(N):
            if b[r][c] == 0 and len(domains[(r, c)]) == 1:
                b[r][c] = next(iter(domains[(r, c)]))
                deduced += 1
    return b, True, deduced


def solve_hybrid_ac3_lbm(board: Sequence[Sequence[int]], seed: int = 0) -> Dict:
    """Híbrido NeSy: Propagação simbólica AC-3 -> LBM condicional nas células restantes."""
    orig = [list(row) for row in board]
    reduced, consistent, deduced = ac3_propagate(orig)
    if not consistent:
        # Contradição detectada simbolicamente em < 0.1 ms; aciona oráculo RC2 para reparo ótimo!
        rc2 = solve_exact_partial_maxsat(orig)
        return {
            "strategy": "hybrid:ac3+lbm+rc2",
            "solved": True,
            "consistent_input": False,
            "cells_deduced_ac3": 0,
            "lbm_steps": 0,
            "relaxed_clues": rc2["relaxed_clues"],
            "board": rc2["board"],
        }

    if all(reduced[r][c] != 0 for r in range(N) for c in range(N)):
        return {
            "strategy": "hybrid:ac3+lbm+rc2",
            "solved": is_valid_solution(reduced, orig),
            "consistent_input": True,
            "cells_deduced_ac3": deduced,
            "lbm_steps": 0,
            "relaxed_clues": [],
            "board": reduced,
        }

    lbm = LogicalBoltzmannMachine(build_kb(reduced))
    res = lbm.solve(reduced, n_restarts=2, n_steps=10_000, seed=seed)
    return {
        "strategy": "hybrid:ac3+lbm+rc2",
        "solved": bool(res["converged"]),
        "consistent_input": True,
        "cells_deduced_ac3": deduced,
        "lbm_steps": int(res["iters"]),
        "relaxed_clues": [],
        "board": res["board"],
    }


def run_extra_strategies_benchmark(bench_path: str = "data/benchmark_30.csv", seed: int = 0) -> Dict:
    """Avalia todas as estratégias extras sobre os 30 tabuleiros do benchmark."""
    from .experiments import load_benchmark

    bench = load_benchmark(bench_path)
    n_boards = len(bench)

    # 1. Block-Gibbs, Parallel Tempering, RC2 e Híbrido AC-3 nos 30 tabuleiros
    summary = {}
    for name, fn in [
        ("lbm:block_gibbs", lambda b: lbm_block_gibbs_solve(b, seed=seed)),
        ("lbm:parallel_tempering", lambda b: lbm_parallel_tempering_solve(b, seed=seed)),
        ("exact:rc2_maxsat", lambda b: solve_exact_partial_maxsat(b)),
        ("hybrid:ac3+lbm+rc2", lambda b: solve_hybrid_ac3_lbm(b, seed=seed)),
    ]:
        solved = 0
        total_t = 0.0
        extra_metric = 0
        for _, row in bench.iterrows():
            t0 = time.perf_counter()
            r = fn(row["board"])
            total_t += time.perf_counter() - t0
            ok = r.get("converged", r.get("solved", False))
            if ok:
                solved += 1
            extra_metric += int(r.get("min_relaxed", len(r.get("relaxed_clues", []))))
        summary[name] = {
            "solved": solved,
            "total": n_boards,
            "mean_time_ms": (total_t / n_boards) * 1000.0,
            "total_relaxed": extra_metric,
        }

    # 2. Ablação de semânticas fuzzy no LTN em 6 instâncias representativas (2 easy, 2 med, 2 hard SAT)
    sample_idxs = [0, 1, 11, 12, 20, 24] if n_boards >= 25 else list(range(min(4, n_boards)))
    ltn_ablation = {}
    for sem in ("product_pmean", "product_probsum", "product_orluk", "lukasiewicz"):
        ok_cnt = 0
        iters_sum = 0
        t0 = time.perf_counter()
        for idx in sample_idxs:
            r = solve_ltn_semantics(bench.iloc[idx]["board"], semantics=sem, max_iter=600, seed=seed)
            if r["converged"]:
                ok_cnt += 1
            iters_sum += r["iters"]
        ltn_ablation[sem] = {
            "solved": ok_cnt,
            "total": len(sample_idxs),
            "mean_iters": iters_sum / len(sample_idxs),
            "total_time_s": time.perf_counter() - t0,
        }

    return {"benchmark_30": summary, "ltn_semantics_ablation": ltn_ablation}


if __name__ == "__main__":
    import json

    torch.set_num_threads(1)
    out = run_extra_strategies_benchmark()
    print(json.dumps(out, indent=2, ensure_ascii=False))
