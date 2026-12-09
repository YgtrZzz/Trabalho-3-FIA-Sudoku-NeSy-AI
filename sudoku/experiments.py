"""Experimentos e protocolo comparativo do Trabalho 3 (LTN, LBM e MaxSAT).

Uso padrão (compatível com o enunciado e o avaliador):
    python -m sudoku.experiments --benchmark data/sample_boards.csv --out out.csv

Uso para executar o protocolo experimental completo (30 tabuleiros, comparação
par a par LTN x LBM em 3 sementes, 3 heurísticas MaxSAT, geração a partir do
vazio e traces completos):
    python -m sudoku.experiments --benchmark data/benchmark_30.csv \
        --out data/results_benchmark_30.csv --full-protocol-dir data/protocol
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .kb import N, build_kb
from .lbm_solver import LogicalBoltzmannMachine
from .logging_utils import format_board, get_logger, is_valid_solution, violations_by_rule
from .ltn_solver import solve as solve_ltn
from .maxsat_repair import HEURISTICS, _active_kb, count_violations, repair

logger = get_logger("sudoku.experiments", level=logging.WARNING)

DIFFICULTY_ORDER = ["easy", "medium", "hard"]


def board_to_str(board: Sequence[Sequence[int]]) -> str:
    """Serializa tabuleiro 4x4 em string compacta de 16 dígitos."""
    return "".join(str(int(board[r][c])) for r in range(N) for c in range(N))


def str_to_board(s: str) -> List[List[int]]:
    """Reconstrói tabuleiro 4x4 a partir de string compacta de 16 dígitos."""
    digits = [int(ch) for ch in s.strip()]
    if len(digits) != N * N:
        raise ValueError(f"Esperados {N * N} dígitos, obtidos {len(digits)}: {s!r}")
    return [digits[r * N : (r + 1) * N] for r in range(N)]


def count_cell_diffs(board_a: Sequence[Sequence[int]], board_b: Sequence[Sequence[int]]) -> int:
    """Conta em quantas das 16 células dois tabuleiros 4x4 diferem."""
    return sum(
        1
        for r in range(N)
        for c in range(N)
        if int(board_a[r][c]) != int(board_b[r][c])
    )


def load_benchmark(path: Path | str) -> pd.DataFrame:
    """Lê CSV de benchmark (16 inteiros + rótulo de dificuldade, com ou sem cabeçalho).

    Retorna DataFrame com colunas:
      - `board`: matriz 4x4 (list[list[int]])
      - `difficulty`: string ('easy'|'medium'|'hard'|...)
      - `n_clues`: quantidade de células pré-preenchidas (!= 0)
    """
    csv_path = Path(path)
    records: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) < N * N + 1:
                raise ValueError(
                    f"Linha {row_idx} de {csv_path} tem {len(row)} colunas (esperado >= {N * N + 1})."
                )
            # Detecta e ignora cabeçalho opcional na primeira linha
            if row_idx == 0:
                try:
                    int(row[0].strip())
                except ValueError:
                    continue
            vals = [int(x.strip()) for x in row[: N * N]]
            diff = row[N * N].strip()
            board = [vals[r * N : (r + 1) * N] for r in range(N)]
            n_clues = sum(1 for v in vals if v != 0)
            records.append({"board": board, "difficulty": diff, "n_clues": n_clues})
    return pd.DataFrame(records, columns=["board", "difficulty", "n_clues"])


def _parse_method(method: str) -> Tuple[str, Optional[str]]:
    """Interpreta nomes como 'ltn', 'lbm', 'ltn+maxsat', 'lbm+maxsat:greedy'."""
    m = method.strip().lower()
    if m in ("ltn", "lbm"):
        return m, None
    if m.startswith("ltn+maxsat"):
        if ":" in m:
            _, heur = m.split(":", 1)
        else:
            heur = "degree"
        if heur not in HEURISTICS:
            raise ValueError(f"Heurística desconhecida em {method!r}: {heur!r}")
        return "ltn+maxsat", heur
    if m.startswith("lbm+maxsat"):
        if ":" in m:
            _, heur = m.split(":", 1)
        else:
            heur = "degree"
        if heur not in HEURISTICS:
            raise ValueError(f"Heurística desconhecida em {method!r}: {heur!r}")
        return "lbm+maxsat", heur
    raise ValueError(
        f"Método desconhecido: {method!r}. "
        "Use 'ltn', 'lbm', 'ltn+maxsat[:heur]' ou 'lbm+maxsat[:heur]'."
    )


def run_one(
    board: Sequence[Sequence[int]],
    method: str,
    timeout: float = 120.0,
    seed: int = 0,
    ltn_max_iter: int = 2000,
    lbm_restarts: int = 3,
    lbm_steps: int = 20_000,
    maxsat_iter: int = 10,
) -> Dict[str, Any]:
    """Executa um método ('ltn'|'lbm'|'ltn+maxsat[:heur]'|'lbm+maxsat[:heur]') num tabuleiro.

    Retorna dict contendo obrigatoriamente:
      - `method`, `solved`, `time`, `n_viol`
    E métricas diagnósticas adicionais:
      - `iters`, `n_repairs`, `n_relaxed`, `heuristic`, `seed`,
        `r1_viol`..`r5_viol`, `r1_viol_x`..`r5_viol_x` (para LBM), `solution`.
    """
    base_method, heuristic = _parse_method(method)
    orig_board = [list(row) for row in board]
    kb = build_kb(orig_board)
    t0 = time.perf_counter()

    iters = 0
    n_repairs = 0
    n_relaxed = 0
    raw_rule_viol = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}

    if base_method == "ltn":
        res = solve_ltn(orig_board, max_iter=ltn_max_iter, seed=seed, verbose=False)
        sol_board = res["board"]
        iters = int(res["iters"])
        by_rule = violations_by_rule(sol_board, clauses=kb)
        n_viol = int(by_rule["total"])
        solved = bool(n_viol == 0 and is_valid_solution(sol_board, orig_board))
        raw_rule_viol = {k: int(by_rule[k]) for k in ("R1", "R2", "R3", "R4", "R5")}

    elif base_method == "lbm":
        lbm = LogicalBoltzmannMachine(kb)
        res = lbm.solve(
            orig_board,
            n_restarts=lbm_restarts,
            n_steps=lbm_steps,
            seed=seed,
            verbose=False,
        )
        sol_board = res["board"]
        iters = int(res.get("iters", res["trace"][-1][0] if res["trace"] else 0))
        by_rule = violations_by_rule(sol_board, clauses=kb)
        n_viol = int(by_rule["total"])
        solved = bool(n_viol == 0 and is_valid_solution(sol_board, orig_board))
        raw_x_viol = res.get("viol_by_rule_x") or lbm.violations_by_rule_state(res["x"])
        raw_rule_viol = {k: int(raw_x_viol[k]) for k in ("R1", "R2", "R3", "R4", "R5")}

    elif base_method == "ltn+maxsat":
        assert heuristic is not None
        call_idx = 0
        total_iters = 0

        def _ltn_fn(b):
            nonlocal call_idx, total_iters
            if time.perf_counter() - t0 >= timeout:
                return [list(r) for r in b]
            out = solve_ltn(b, max_iter=ltn_max_iter, seed=seed + call_idx, verbose=False)
            call_idx += 1
            total_iters += int(out["iters"])
            return out["board"]

        rep = repair(
            orig_board,
            _ltn_fn,
            clauses=kb,
            heuristic=heuristic,
            max_iter=maxsat_iter,
            k_reset=1,
            seed=seed,
            verbose=False,
        )
        sol_board = rep["board"]
        iters = total_iters
        n_repairs = int(rep["n_repairs"])
        relaxed = set(rep.get("relaxed_clues", []))
        n_relaxed = len(relaxed)
        active_kb = _active_kb(kb[:448], orig_board, relaxed)
        by_rule = violations_by_rule(sol_board, clauses=active_kb)
        n_viol = int(by_rule["total"])
        solved = bool(rep["solved"] and n_viol == 0)
        raw_rule_viol = {k: int(by_rule[k]) for k in ("R1", "R2", "R3", "R4", "R5")}

    else:  # lbm+maxsat
        assert heuristic is not None
        call_idx = 0
        total_iters = 0

        def _lbm_fn(b):
            nonlocal call_idx, total_iters
            if time.perf_counter() - t0 >= timeout:
                return [list(r) for r in b]
            lbm_local = LogicalBoltzmannMachine(build_kb(b))
            out = lbm_local.solve(
                b,
                n_restarts=lbm_restarts,
                n_steps=lbm_steps,
                seed=seed + call_idx,
                verbose=False,
            )
            call_idx += 1
            total_iters += int(out.get("iters", 0))
            return out["board"]

        rep = repair(
            orig_board,
            _lbm_fn,
            clauses=kb,
            heuristic=heuristic,
            max_iter=maxsat_iter,
            k_reset=1,
            seed=seed,
            verbose=False,
        )
        sol_board = rep["board"]
        iters = total_iters
        n_repairs = int(rep["n_repairs"])
        relaxed = set(rep.get("relaxed_clues", []))
        n_relaxed = len(relaxed)
        active_kb = _active_kb(kb[:448], orig_board, relaxed)
        by_rule = violations_by_rule(sol_board, clauses=active_kb)
        n_viol = int(by_rule["total"])
        solved = bool(rep["solved"] and n_viol == 0)
        raw_rule_viol = {k: int(by_rule[k]) for k in ("R1", "R2", "R3", "R4", "R5")}

    elapsed = time.perf_counter() - t0
    return {
        "method": method,
        "heuristic": heuristic or "",
        "seed": int(seed),
        "solved": bool(solved),
        "time": float(elapsed),
        "iters": int(iters),
        "n_viol": int(n_viol),
        "n_repairs": int(n_repairs),
        "n_relaxed": int(n_relaxed),
        "r1_viol": int(by_rule["R1"]),
        "r2_viol": int(by_rule["R2"]),
        "r3_viol": int(by_rule["R3"]),
        "r4_viol": int(by_rule["R4"]),
        "r5_viol": int(by_rule["R5"]),
        "r1_viol_x": int(raw_rule_viol["R1"]),
        "r2_viol_x": int(raw_rule_viol["R2"]),
        "r3_viol_x": int(raw_rule_viol["R3"]),
        "r4_viol_x": int(raw_rule_viol["R4"]),
        "r5_viol_x": int(raw_rule_viol["R5"]),
        "solution": board_to_str(sol_board),
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa resultados por (method, difficulty) e calcula métricas agregadas.

    Funciona tanto com DataFrames completos produzidos por `run_one` quanto com
    DataFrames mínimos contendo apenas `method`, `difficulty`, `solved`, `time`, `n_viol`.
    """
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["solved_num"] = work["solved"].astype(float)

    agg_spec: Dict[str, Tuple[str, str]] = {
        "n_boards": ("solved_num", "count"),
        "solved_count": ("solved_num", "sum"),
        "solved_rate": ("solved_num", "mean"),
        "time_mean": ("time", "mean"),
        "n_viol_mean": ("n_viol", "mean"),
    }
    if "iters" in work.columns:
        agg_spec["iters_mean"] = ("iters", "mean")
    if "n_repairs" in work.columns:
        agg_spec["n_repairs_mean"] = ("n_repairs", "mean")
    if "n_relaxed" in work.columns:
        agg_spec["n_relaxed_mean"] = ("n_relaxed", "mean")

    grouped = work.groupby(["method", "difficulty"], as_index=False, sort=False).agg(**agg_spec)
    grouped["solved_count"] = grouped["solved_count"].astype(int)

    # Ordena dificuldades na ordem natural easy -> medium -> hard quando presentes
    diff_rank = {d: i for i, d in enumerate(DIFFICULTY_ORDER)}
    grouped["_diff_order"] = grouped["difficulty"].map(lambda d: diff_rank.get(str(d), 99))
    grouped = grouped.sort_values(["method", "_diff_order", "difficulty"]).drop(columns=["_diff_order"])
    return grouped.reset_index(drop=True)


def pairwise_ltn_vs_lbm(
    bench: pd.DataFrame,
    seeds: Sequence[int] = (0, 1, 2),
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Executa a comparação direta par a par LTN x LBM exigida na Seção 3.1 de ANALISE.md.

    Para cada tabuleiro e cada semente em `seeds`, roda LTN e LBM com a MESMA semente
    e calcula:
      1. Tabela `board_idx × cells_diff` (na primeira semente) e taxa de soluções idênticas.
      2. Tempo médio por dificuldade (`easy`, `medium`, `hard`).
      3. Estabilidade em 3 sementes: variância de tempo, variância de violações residuais
         e quantos tabuleiros mudam de solução entre sementes.
      4. Matriz de concordância 2x2 (ambos resolvem, só LTN, só LBM, ambos falham).
      5. Padrão de erro por regra (R1, R2, R3, R4, R5) nos casos de falha (tabuleiro e estado x).
    """
    all_rows: List[Dict[str, Any]] = []
    for seed in seeds:
        for idx, row in bench.iterrows():
            for method in ("ltn", "lbm"):
                r = run_one(row["board"], method, timeout=timeout, seed=int(seed))
                r["board_idx"] = int(idx)
                r["difficulty"] = str(row["difficulty"])
                r["n_clues"] = int(row["n_clues"])
                all_rows.append(r)

    df_all = pd.DataFrame(all_rows)
    seed0 = int(seeds[0])
    df0 = df_all[df_all["seed"] == seed0]
    ltn0 = df0[df0["method"] == "ltn"].set_index("board_idx")
    lbm0 = df0[df0["method"] == "lbm"].set_index("board_idx")

    # 1. Comparação par a par na semente principal (board x células diferentes)
    pair_rows: List[Dict[str, Any]] = []
    agree = {"both_solved": 0, "ltn_only": 0, "lbm_only": 0, "both_failed": 0}
    for idx in bench.index:
        rl = ltn0.loc[idx]
        rb = lbm0.loc[idx]
        sol_l = str_to_board(str(rl["solution"]))
        sol_b = str_to_board(str(rb["solution"]))
        diffs = count_cell_diffs(sol_l, sol_b)
        sl = bool(rl["solved"])
        sb = bool(rb["solved"])
        if sl and sb:
            agree["both_solved"] += 1
        elif sl and not sb:
            agree["ltn_only"] += 1
        elif (not sl) and sb:
            agree["lbm_only"] += 1
        else:
            agree["both_failed"] += 1

        pair_rows.append(
            {
                "board_idx": int(idx),
                "difficulty": str(rl["difficulty"]),
                "ltn_solved": sl,
                "lbm_solved": sb,
                "cells_diff": int(diffs),
                "identical": bool(diffs == 0),
                "ltn_time": float(rl["time"]),
                "lbm_time": float(rb["time"]),
                "faster": "lbm" if float(rb["time"]) < float(rl["time"]) else "ltn",
                "ltn_viol": int(rl["n_viol"]),
                "lbm_viol": int(rb["n_viol"]),
            }
        )
    df_pair = pd.DataFrame(pair_rows)

    # 2. Tempo médio por dificuldade (semente principal e média geral das sementes)
    speed_by_diff = (
        df_all.groupby(["difficulty", "method"], as_index=False)
        .agg(time_mean=("time", "mean"), time_std=("time", "std"), solved_rate=("solved", "mean"))
    )

    # 3. Estabilidade em 3 sementes
    stability: Dict[str, Any] = {}
    for method in ("ltn", "lbm"):
        sub = df_all[df_all["method"] == method]
        per_board_unique = sub.groupby("board_idx")["solution"].nunique()
        per_board_time_var = sub.groupby("board_idx")["time"].var(ddof=0)
        per_board_viol_var = sub.groupby("board_idx")["n_viol"].var(ddof=0)
        stability[method] = {
            "boards_with_varying_solution": int((per_board_unique > 1).sum()),
            "boards_total": int(len(per_board_unique)),
            "mean_within_board_time_var": float(per_board_time_var.mean()),
            "overall_time_var": float(sub["time"].var(ddof=0)),
            "mean_within_board_viol_var": float(per_board_viol_var.mean()),
            "overall_viol_var": float(sub["n_viol"].var(ddof=0)),
            "solved_per_seed": {
                int(s): int(sub[sub["seed"] == s]["solved"].sum()) for s in seeds
            },
        }

    # 4. Padrão de erro por regra (R1..R5) nas execuções que falharam (todas as sementes e seed0)
    error_pattern: Dict[str, Any] = {}
    for method in ("ltn", "lbm"):
        failed_all = df_all[(df_all["method"] == method) & (~df_all["solved"])]
        failed_s0 = df0[(df0["method"] == method) & (~df0["solved"])]
        error_pattern[method] = {
            "n_failed_seed0": int(len(failed_s0)),
            "n_failed_all_seeds": int(len(failed_all)),
            "board_rules_sum_seed0": {
                r: int(failed_s0[f"{r.lower()}_viol"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
            "state_x_rules_sum_seed0": {
                r: int(failed_s0[f"{r.lower()}_viol_x"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
            "board_rules_sum_all_seeds": {
                r: int(failed_all[f"{r.lower()}_viol"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
            "state_x_rules_sum_all_seeds": {
                r: int(failed_all[f"{r.lower()}_viol_x"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
        }

    return {
        "df_all": df_all,
        "df_pair": df_pair,
        "agreement_matrix": agree,
        "speed_by_diff": speed_by_diff,
        "stability": stability,
        "error_pattern": error_pattern,
    }


def compare_maxsat_heuristics(
    bench: pd.DataFrame,
    solvers: Sequence[str] = ("lbm", "ltn"),
    heuristics: Sequence[str] = ("degree", "random", "greedy"),
    seed: int = 0,
    timeout: float = 120.0,
) -> pd.DataFrame:
    """Compara degree vs random vs greedy em todos os tabuleiros (Tabela 2.4)."""
    rows: List[Dict[str, Any]] = []
    for solver in solvers:
        for heur in heuristics:
            method_name = f"{solver}+maxsat:{heur}"
            for idx, row in bench.iterrows():
                r = run_one(row["board"], method_name, timeout=timeout, seed=seed)
                r["solver"] = solver
                r["board_idx"] = int(idx)
                r["difficulty"] = str(row["difficulty"])
                rows.append(r)
    return pd.DataFrame(rows)


def run_empty_board_generation(
    n_samples: int = 20,
    n_steps: int = 20_000,
    seed_start: int = 0,
) -> Dict[str, Any]:
    """Experimento generativo da LBM a partir de tabuleiro 4x4 completamente vazio (Q10)."""
    empty = [[0] * N for _ in range(N)]
    kb = build_kb(empty)
    lbm = LogicalBoltzmannMachine(kb)

    valid_boards: List[str] = []
    times: List[float] = []
    steps_list: List[int] = []
    t_total0 = time.perf_counter()

    for s in range(seed_start, seed_start + n_samples):
        t0 = time.perf_counter()
        res = lbm.solve(empty, n_restarts=1, n_steps=n_steps, seed=s, verbose=False)
        times.append(time.perf_counter() - t0)
        steps_list.append(int(res["iters"]))
        if res["n_viol"] == 0 and is_valid_solution(res["board"], empty):
            valid_boards.append(board_to_str(res["board"]))

    total_time = time.perf_counter() - t_total0
    unique_boards = sorted(set(valid_boards))
    return {
        "n_samples": int(n_samples),
        "n_valid": int(len(valid_boards)),
        "n_unique": int(len(unique_boards)),
        "total_time": float(total_time),
        "mean_time": float(np.mean(times)) if times else 0.0,
        "mean_steps": float(np.mean(steps_list)) if steps_list else 0.0,
        "sample_boards": unique_boards[:5],
    }


def capture_resolution_traces(
    bench: pd.DataFrame,
    cases: Optional[Sequence[Tuple[int, str, str]]] = None,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Captura traces completos (inicial, solver trace, MaxSAT history, solução final) para §4.

    Cada elemento de `cases` é `(board_idx, solver_name, heuristic)`.
    Se None, seleciona automaticamente 4 casos ilustrativos (LBM+MaxSAT em 2 UNSAT,
    LTN+MaxSAT em 1 UNSAT e 1 caso SAT comparando LTN e LBM).
    """
    if cases is None:
        # Procura boards interessantes no benchmark (funciona para benchmark_30 e sample_boards)
        if len(bench) >= 30:
            cases = [
                (10, "lbm", "degree"),   # Medium UNSAT (Board 2 de sample_boards)
                (27, "lbm", "greedy"),   # Hard UNSAT (Board 4 de sample_boards - mostra 2 reparos no greedy!)
                (10, "ltn", "degree"),   # Medium UNSAT com LTN + MaxSAT(degree)
                (20, "ltn", "degree"),   # Hard minimal 4-pistas SAT (0 reparos, trace de convergência LTN)
            ]
        else:
            cases = [
                (2, "lbm", "degree"),
                (4, "lbm", "greedy"),
                (2, "ltn", "degree"),
            ]

    traces_out: List[Dict[str, Any]] = []
    for board_idx, solver_name, heuristic in cases:
        if board_idx >= len(bench):
            continue
        row = bench.iloc[board_idx]
        orig_board = [list(r) for r in row["board"]]
        kb = build_kb(orig_board)
        solver_traces: List[Dict[str, Any]] = []
        call_idx = 0

        if solver_name == "ltn":
            def _solver_fn(b):
                nonlocal call_idx
                out = solve_ltn(b, max_iter=2000, seed=seed + call_idx, verbose=False)
                # Amostra até 12 pontos do trace de saturação para leitura didática
                tr = out["trace"]
                step_stride = max(1, len(tr) // 10)
                compact = tr[::step_stride]
                if tr and compact[-1] != tr[-1]:
                    compact.append(tr[-1])
                solver_traces.append(
                    {
                        "call": call_idx,
                        "iters": int(out["iters"]),
                        "final_sat": float(out["sat"]),
                        "converged": bool(out["converged"]),
                        "trace_sample": [(int(i), round(float(s), 4), round(float(l), 4)) for (i, s, l) in compact],
                    }
                )
                call_idx += 1
                return out["board"]
        else:
            def _solver_fn(b):
                nonlocal call_idx
                lbm_local = LogicalBoltzmannMachine(build_kb(b))
                out = lbm_local.solve(b, n_restarts=3, n_steps=20_000, seed=seed + call_idx, verbose=False)
                tr = out["trace"]
                step_stride = max(1, len(tr) // 10)
                compact = tr[::step_stride]
                if tr and compact[-1] != tr[-1]:
                    compact.append(tr[-1])
                solver_traces.append(
                    {
                        "call": call_idx,
                        "iters": int(out["iters"]),
                        "final_energy": float(out["energy"]),
                        "final_n_viol_x": int(out["n_viol"]),
                        "viol_by_rule_x": out["viol_by_rule_x"],
                        "trace_sample": [(int(st), round(float(en), 2), int(nv)) for (st, en, nv) in compact],
                    }
                )
                call_idx += 1
                return out["board"]

        t0 = time.perf_counter()
        rep = repair(
            orig_board,
            _solver_fn,
            clauses=kb,
            heuristic=heuristic,
            max_iter=10,
            k_reset=1,
            seed=seed,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0
        traces_out.append(
            {
                "board_idx": int(board_idx),
                "difficulty": str(row["difficulty"]),
                "solver": solver_name,
                "heuristic": heuristic,
                "initial_board": orig_board,
                "initial_board_str": format_board(orig_board),
                "solved": bool(rep["solved"]),
                "n_repairs": int(rep["n_repairs"]),
                "relaxed_clues": [list(c) for c in rep.get("relaxed_clues", [])],
                "time": float(elapsed),
                "final_board": rep["board"],
                "final_board_str": format_board(rep["board"]),
                "solver_traces": solver_traces,
                "maxsat_history": [
                    {
                        "iter": int(h["iter"]),
                        "n_viol": int(h["n_viol"]),
                        "reset_cells": [list(c) for c in h["reset_cells"]],
                        "board_str": board_to_str(h["board"]),
                    }
                    for h in rep["history"]
                ],
            }
        )
    return traces_out


def _worker_run_one(task: Tuple[int, str, int, List[List[int]], str, float, int]) -> Dict[str, Any]:
    """Worker isolado para execução paralela com 1 thread PyTorch por processo."""
    torch.set_num_threads(1)
    idx, diff, n_clues, board, method, timeout, seed = task
    r = run_one(board, method, timeout=timeout, seed=seed)
    r["board_idx"] = int(idx)
    r["difficulty"] = str(diff)
    r["n_clues"] = int(n_clues)
    return r


def _worker_maxsat_from_initial(
    task: Tuple[int, str, List[List[int]], str, str, float, int, Dict[str, Any]]
) -> Dict[str, Any]:
    """Executa MaxSAT reaproveitando o resultado determinístico da chamada 0 (board original, seed)."""
    torch.set_num_threads(1)
    idx, diff, orig_board, solver_name, heuristic, timeout, seed, init_res = task
    method_label = f"{solver_name}+maxsat:{heuristic}"
    kb = build_kb(orig_board)

    # Se o solver já resolveu na chamada 0, o MaxSAT termina em 0 reparos com tempo/solução exatos
    if bool(init_res["solved"]):
        out = dict(init_res)
        out["method"] = method_label
        out["solver"] = solver_name
        out["heuristic"] = heuristic
        out["n_repairs"] = 0
        out["n_relaxed"] = 0
        out["board_idx"] = int(idx)
        out["difficulty"] = str(diff)
        return out

    init_board_sol = str_to_board(str(init_res["solution"]))
    init_time = float(init_res["time"])
    init_iters = int(init_res["iters"])
    orig_sig = board_to_str(orig_board)

    t0 = time.perf_counter()
    call_idx = 0
    extra_iters = 0

    def _solver_fn(b):
        nonlocal call_idx, extra_iters
        if call_idx == 0 and board_to_str(b) == orig_sig:
            call_idx += 1
            return [list(r) for r in init_board_sol]
        if time.perf_counter() - t0 + init_time >= timeout:
            return [list(r) for r in b]
        if solver_name == "ltn":
            res = solve_ltn(b, max_iter=2000, seed=seed + call_idx, verbose=False)
            extra_iters += int(res["iters"])
        else:
            lbm_local = LogicalBoltzmannMachine(build_kb(b))
            res = lbm_local.solve(b, n_restarts=3, n_steps=20_000, seed=seed + call_idx, verbose=False)
            extra_iters += int(res.get("iters", 0))
        call_idx += 1
        return res["board"]

    rep = repair(
        orig_board,
        _solver_fn,
        clauses=kb,
        heuristic=heuristic,
        max_iter=10,
        k_reset=1,
        seed=seed,
        verbose=False,
    )
    elapsed_repair = time.perf_counter() - t0
    sol_board = rep["board"]
    relaxed = set(rep.get("relaxed_clues", []))
    active_kb = _active_kb(kb[:448], orig_board, relaxed)
    by_rule = violations_by_rule(sol_board, clauses=active_kb)
    n_viol = int(by_rule["total"])
    solved = bool(rep["solved"] and n_viol == 0)

    return {
        "method": method_label,
        "solver": solver_name,
        "heuristic": heuristic,
        "seed": int(seed),
        "solved": solved,
        "time": float(init_time + elapsed_repair),
        "iters": int(init_iters + extra_iters),
        "n_viol": n_viol,
        "n_repairs": int(rep["n_repairs"]),
        "n_relaxed": len(relaxed),
        "r1_viol": int(by_rule["R1"]),
        "r2_viol": int(by_rule["R2"]),
        "r3_viol": int(by_rule["R3"]),
        "r4_viol": int(by_rule["R4"]),
        "r5_viol": int(by_rule["R5"]),
        "r1_viol_x": int(by_rule["R1"]),
        "r2_viol_x": int(by_rule["R2"]),
        "r3_viol_x": int(by_rule["R3"]),
        "r4_viol_x": int(by_rule["R4"]),
        "r5_viol_x": int(by_rule["R5"]),
        "solution": board_to_str(sol_board),
        "board_idx": int(idx),
        "difficulty": str(diff),
    }


def _aggregate_pairwise_from_df(
    bench: pd.DataFrame, df_all: pd.DataFrame, seeds: Sequence[int]
) -> Dict[str, Any]:
    """Calcula todas as métricas par a par LTN x LBM a partir do DataFrame de 3 sementes."""
    seed0 = int(seeds[0])
    df0 = df_all[df_all["seed"] == seed0]
    ltn0 = df0[df0["method"] == "ltn"].set_index("board_idx")
    lbm0 = df0[df0["method"] == "lbm"].set_index("board_idx")

    pair_rows: List[Dict[str, Any]] = []
    agree = {"both_solved": 0, "ltn_only": 0, "lbm_only": 0, "both_failed": 0}
    for idx in bench.index:
        rl = ltn0.loc[idx]
        rb = lbm0.loc[idx]
        sol_l = str_to_board(str(rl["solution"]))
        sol_b = str_to_board(str(rb["solution"]))
        diffs = count_cell_diffs(sol_l, sol_b)
        sl = bool(rl["solved"])
        sb = bool(rb["solved"])
        if sl and sb:
            agree["both_solved"] += 1
        elif sl and not sb:
            agree["ltn_only"] += 1
        elif (not sl) and sb:
            agree["lbm_only"] += 1
        else:
            agree["both_failed"] += 1

        pair_rows.append(
            {
                "board_idx": int(idx),
                "difficulty": str(rl["difficulty"]),
                "ltn_solved": sl,
                "lbm_solved": sb,
                "cells_diff": int(diffs),
                "identical": bool(diffs == 0),
                "ltn_time": float(rl["time"]),
                "lbm_time": float(rb["time"]),
                "faster": "lbm" if float(rb["time"]) < float(rl["time"]) else "ltn",
                "ltn_viol": int(rl["n_viol"]),
                "lbm_viol": int(rb["n_viol"]),
            }
        )
    df_pair = pd.DataFrame(pair_rows)

    speed_by_diff = (
        df_all.groupby(["difficulty", "method"], as_index=False)
        .agg(time_mean=("time", "mean"), time_std=("time", "std"), solved_rate=("solved", "mean"))
    )

    stability: Dict[str, Any] = {}
    for method in ("ltn", "lbm"):
        sub = df_all[df_all["method"] == method]
        per_board_unique = sub.groupby("board_idx")["solution"].nunique()
        per_board_time_var = sub.groupby("board_idx")["time"].var(ddof=0)
        per_board_viol_var = sub.groupby("board_idx")["n_viol"].var(ddof=0)
        stability[method] = {
            "boards_with_varying_solution": int((per_board_unique > 1).sum()),
            "boards_total": int(len(per_board_unique)),
            "mean_within_board_time_var": float(per_board_time_var.mean()),
            "overall_time_var": float(sub["time"].var(ddof=0)),
            "mean_within_board_viol_var": float(per_board_viol_var.mean()),
            "overall_viol_var": float(sub["n_viol"].var(ddof=0)),
            "solved_per_seed": {
                int(s): int(sub[sub["seed"] == s]["solved"].sum()) for s in seeds
            },
        }

    error_pattern: Dict[str, Any] = {}
    for method in ("ltn", "lbm"):
        failed_all = df_all[(df_all["method"] == method) & (~df_all["solved"])]
        failed_s0 = df0[(df0["method"] == method) & (~df0["solved"])]
        error_pattern[method] = {
            "n_failed_seed0": int(len(failed_s0)),
            "n_failed_all_seeds": int(len(failed_all)),
            "board_rules_sum_seed0": {
                r: int(failed_s0[f"{r.lower()}_viol"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
            "state_x_rules_sum_seed0": {
                r: int(failed_s0[f"{r.lower()}_viol_x"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
            "board_rules_sum_all_seeds": {
                r: int(failed_all[f"{r.lower()}_viol"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
            "state_x_rules_sum_all_seeds": {
                r: int(failed_all[f"{r.lower()}_viol_x"].sum()) for r in ("R1", "R2", "R3", "R4", "R5")
            },
        }

    return {
        "df_all": df_all,
        "df_pair": df_pair,
        "agreement_matrix": agree,
        "speed_by_diff": speed_by_diff,
        "stability": stability,
        "error_pattern": error_pattern,
    }


def run_full_protocol(
    bench_path: Path,
    out_csv: Path,
    protocol_dir: Path,
    timeout: float = 120.0,
    seed: int = 0,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Roda todo o protocolo experimental da Semana 3 em paralelo sem recomputações redundantes."""
    protocol_dir.mkdir(parents=True, exist_ok=True)
    bench = load_benchmark(bench_path)
    n_workers = max_workers or min(4, os.cpu_count() or 1)
    seeds = (seed, seed + 1, seed + 2)

    t_start = time.perf_counter()
    print(f"[Protocolo] {len(bench)} tabuleiros | workers={n_workers} | seeds={seeds}", flush=True)

    # 1. Rodar LTN e LBM nas 3 sementes em paralelo (zero duplicação com df_main!)
    pw_tasks = [
        (int(idx), str(row["difficulty"]), int(row["n_clues"]), row["board"], m, timeout, int(s))
        for s in seeds
        for idx, row in bench.iterrows()
        for m in ("ltn", "lbm")
    ]
    pw_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for done_i, res in enumerate(pool.map(_worker_run_one, pw_tasks), start=1):
            pw_rows.append(res)
            if done_i % 30 == 0 or done_i == len(pw_tasks):
                print(
                    f"  [1/4] LTN/LBM 3 sementes: {done_i}/{len(pw_tasks)} ({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    df_all = pd.DataFrame(pw_rows).sort_values(["seed", "board_idx", "method"]).reset_index(drop=True)
    pw = _aggregate_pairwise_from_df(bench, df_all, seeds=seeds)
    pw["df_all"].to_csv(protocol_dir / "pairwise_3seeds.csv", index=False)
    pw["df_pair"].to_csv(protocol_dir / "pairwise_seed0_cells_diff.csv", index=False)
    pw["speed_by_diff"].to_csv(protocol_dir / "pairwise_speed_by_diff.csv", index=False)

    # Indexa resultados de seed0 para reaproveitar na chamada 0 do MaxSAT
    df_s0 = df_all[df_all["seed"] == seed]
    init_lookup: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for rec in df_s0.to_dict(orient="records"):
        init_lookup[(int(rec["board_idx"]), str(rec["method"]))] = rec

    # 2. Rodar todas as 3 heurísticas MaxSAT (degree, random, greedy) para LBM e LTN em paralelo
    heur_tasks = [
        (
            int(idx),
            str(row["difficulty"]),
            row["board"],
            solver_name,
            heur,
            timeout,
            seed,
            init_lookup[(int(idx), solver_name)],
        )
        for solver_name in ("lbm", "ltn")
        for heur in ("degree", "random", "greedy")
        for idx, row in bench.iterrows()
    ]
    heur_rows: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for done_i, res in enumerate(pool.map(_worker_maxsat_from_initial, heur_tasks), start=1):
            heur_rows.append(res)
            if done_i % 30 == 0 or done_i == len(heur_tasks):
                print(
                    f"  [2/4] MaxSAT 3 heurísticas: {done_i}/{len(heur_tasks)} ({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    df_heur = pd.DataFrame(heur_rows).sort_values(["solver", "heuristic", "board_idx"]).reset_index(drop=True)
    df_heur.to_csv(protocol_dir / "heuristics_comparison.csv", index=False)

    # Monta df_main (4 métodos oficiais na semente principal: ltn, lbm, ltn+maxsat, lbm+maxsat [degree])
    main_rows: List[Dict[str, Any]] = []
    for idx in range(len(bench)):
        main_rows.append(dict(init_lookup[(idx, "ltn")]))
        main_rows.append(dict(init_lookup[(idx, "lbm")]))
    for rec in df_heur[df_heur["heuristic"] == "degree"].to_dict(orient="records"):
        r_copy = dict(rec)
        r_copy["method"] = f"{rec['solver']}+maxsat"
        main_rows.append(r_copy)

    df_main = pd.DataFrame(main_rows).sort_values(["board_idx", "method"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_main.to_csv(out_csv, index=False)
    df_summary = summarize(df_main)
    df_summary.to_csv(protocol_dir / "summary_main.csv", index=False)

    # 3. Geração a partir do vazio no LBM (Q10)
    print(f"  [3/4] Geração a partir do vazio (LBM, 20 amostras)...", flush=True)
    empty_gen = run_empty_board_generation(n_samples=20, n_steps=20_000, seed_start=0)

    # 4. Traces completos (>= 3 casos) para Seção 4 de ANALISE.md
    print(f"  [4/4] Capturando 4 traces completos de resolução...", flush=True)
    torch.set_num_threads(1)
    traces = capture_resolution_traces(bench, seed=seed)

    report_json = {
        "benchmark": str(bench_path),
        "n_boards": int(len(bench)),
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "agreement_matrix": pw["agreement_matrix"],
        "stability": pw["stability"],
        "error_pattern": pw["error_pattern"],
        "empty_generation": empty_gen,
        "traces": traces,
    }
    (protocol_dir / "protocol_report.json").write_text(
        json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Protocolo] Concluído em {time.perf_counter() - t_start:.1f}s!", flush=True)
    return {
        "df_main": df_main,
        "df_summary": df_summary,
        "pairwise": pw,
        "df_heur": df_heur,
        "empty_gen": empty_gen,
        "traces": traces,
    }


def main():
    ap = argparse.ArgumentParser(description="Executa experimentos do Trabalho 3 (Sudoku 4x4 NeSy AI).")
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["ltn", "lbm", "ltn+maxsat", "lbm+maxsat"],
    )
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--full-protocol-dir",
        type=Path,
        default=None,
        help="Se informado, executa também comparação par a par (3 sementes), 3 heurísticas, vazio e traces.",
    )
    args = ap.parse_args()

    if args.full_protocol_dir is not None:
        res = run_full_protocol(
            args.benchmark,
            args.out,
            args.full_protocol_dir,
            timeout=args.timeout,
            seed=args.seed,
        )
        print("\n=== Resumo Principal ===")
        print(res["df_summary"].to_string(index=False))
        print("\n=== Matriz de Concordância (seed=0) ===")
        print(json.dumps(res["pairwise"]["agreement_matrix"], indent=2))
        print("\n=== Estabilidade (3 sementes) ===")
        print(json.dumps(res["pairwise"]["stability"], indent=2))
        print("\n=== Geração a partir do vazio (LBM) ===")
        print(json.dumps(res["empty_gen"], indent=2))
        return

    bench = load_benchmark(args.benchmark)
    rows = []
    for i, row in bench.iterrows():
        for m in args.methods:
            r = run_one(row["board"], m, timeout=args.timeout, seed=args.seed)
            r["difficulty"] = row["difficulty"]
            r["board_idx"] = int(i)
            rows.append(r)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("\n=== Resumo ===")
    print(summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()
