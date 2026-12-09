"""Solucionador LTN vetorizado para Sudoku 9x9 (Product Real Logic estável).

Implementa exatamente a mesma semântica da Product Real Logic usada em
`sudoku/ltn_solver.py` (Badreddine et al., 2022) — `pi_1`, `AggregProbSum`
para Exists, `AggregPMeanError(p=2)` para Forall/SatAgg, `AndProd` e
`ImpliesReichenbach` — vetorizada diretamente sobre tensores PyTorch (9, 9, 9)
para escalar de 64 para 729 variáveis com alto desempenho em CPU.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from .kb import BLOCK, N, build_kb, is_valid_solution, violations_by_rule

EPS = 1e-4


def _pi_0(x: torch.Tensor) -> torch.Tensor:
    return (1.0 - EPS) * x + EPS


def _pi_1(x: torch.Tensor) -> torch.Tensor:
    return (1.0 - EPS) * x


def _and_prod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _pi_0(a) * _pi_0(b)


def _aggreg_prob_sum(xs: torch.Tensor, dim: int) -> torch.Tensor:
    """Dual n-ário exato de AndProd: 1 - PROD_i (1 - pi_1(x_i))."""
    return torch.clamp(1.0 - torch.prod(1.0 - _pi_1(xs), dim=dim), 0.0, 1.0)


def _aggreg_pmean_error(xs: torch.Tensor, dim=None, p: float = 2.0) -> torch.Tensor:
    """AggregPMeanError estável da LTNtorch: 1 - (mean((1 - pi_1(x))^p))^(1/p)."""
    err = (1.0 - _pi_1(xs)).pow(p)
    mean_err = err.mean() if dim is None else err.mean(dim=dim)
    return torch.clamp(1.0 - mean_err.pow(1.0 / p), 0.0, 1.0)


def _exactly_one_group(probs: torch.Tensor, group_dim: int, p: float = 2.0) -> torch.Tensor:
    """Avalia Forall_grupo (Exists_i x_i  AND  Forall_{i!=j} Not(x_i AND x_j)).

    `probs` tem shape (G, M), onde G = 81 grupos e M = 9 elementos por grupo.
    """
    # Move dimensão de elementos para o último eixo -> (81, 9)
    if group_dim != -1 and group_dim != probs.ndim - 1:
        probs = probs.movedim(group_dim, -1)
    g_probs = probs.reshape(-1, N)  # (81, 9)

    at_least = _aggreg_prob_sum(g_probs, dim=-1)  # (81,)

    # Todos os pares (i, j) com i != j -> Reichenbach(neq -> Not(AndProd(x_i, x_j)))
    # Como neq = 1 em i != j e 0 em i == j, ImpliesReichenbach(1, u) = u e ImpliesReichenbach(0, u) = 1.
    p_i = g_probs.unsqueeze(2)  # (81, 9, 1)
    p_j = g_probs.unsqueeze(1)  # (81, 1, 9)
    not_both = 1.0 - _and_prod(p_i, p_j)  # (81, 9, 9)
    eye = torch.eye(N, dtype=torch.bool, device=probs.device).unsqueeze(0)
    impl = torch.where(eye, torch.ones_like(not_both), not_both)
    at_most = _aggreg_pmean_error(impl.reshape(-1, N * N), dim=-1, p=p)  # (81,)

    both_ok = _and_prod(at_least, at_most)  # (81,)
    return _aggreg_pmean_error(both_ok, dim=0, p=p)


class LTNSudoku9x9(torch.nn.Module):
    """Predicado diferenciável x(r, c, k) sobre tensor (9, 9, 9) = 729 variáveis."""

    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def probs(self) -> torch.Tensor:
        return torch.sigmoid(self.x_tensor)


def compute_rules_9x9(model: LTNSudoku9x9) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computa R1, R2, R3, R4 e SatAgg em Product Real Logic para Sudoku 9x9."""
    p = model.probs()  # (9, 9, 9): (r, c, k)
    r1 = _exactly_one_group(p, group_dim=2)  # por (r, c), sobre k
    r2 = _exactly_one_group(p, group_dim=1)  # por (r, k), sobre c
    r3 = _exactly_one_group(p, group_dim=0)  # por (c, k), sobre r
    # Blocos 3x3: (3, 3, 3, 3, 9) -> (9 blocos, 9 células, 9 dígitos)
    pb = p.reshape(BLOCK, BLOCK, BLOCK, BLOCK, N).permute(0, 2, 1, 3, 4).reshape(N, N, N)
    r4 = _exactly_one_group(pb, group_dim=1)  # por (b, k), sobre 9 células do bloco

    sat = _aggreg_pmean_error(torch.stack([r1, r2, r3, r4]), dim=0, p=2.0)
    rule_sats = {
        "R1": float(r1.item()),
        "R2": float(r2.item()),
        "R3": float(r3.item()),
        "R4": float(r4.item()),
    }
    return sat, rule_sats


def prefilled_loss_9x9(x_tensor: torch.Tensor, board: Sequence[Sequence[int]]) -> torch.Tensor:
    mask_pos = torch.zeros(N, N, N, device=x_tensor.device)
    mask_neg = torch.zeros(N, N, N, device=x_tensor.device)
    for r in range(N):
        for c in range(N):
            k = int(board[r][c])
            if k > 0:
                mask_pos[r, c, k - 1] = 1.0
                mask_neg[r, c, :] = 1.0
                mask_neg[r, c, k - 1] = 0.0
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask_pos).pow(2).sum() + (probs * mask_neg).pow(2).sum()


def extract_solution_9x9(model: LTNSudoku9x9, board: Sequence[Sequence[int]]) -> List[List[int]]:
    with torch.no_grad():
        preds = torch.argmax(model.probs(), dim=-1).cpu().tolist()
    sol: List[List[int]] = []
    for r in range(N):
        row = []
        for c in range(N):
            if board[r][c] != 0:
                row.append(int(board[r][c]))
            else:
                row.append(int(preds[r][c]) + 1)
        sol.append(row)
    return sol


def solve(
    board: Sequence[Sequence[int]],
    max_iter: int = 2000,
    lr: float = 5e-2,
    lambda_prefilled: float = 2.0,
    seed: int = 0,
    init_std: float = 0.15,
    check_every: int = 25,
    log_every: int = 200,
) -> Dict:
    """Treina LTNSudoku9x9 via Adam e retorna solução, satisfação, iterações e trace."""
    torch.manual_seed(seed)
    model = LTNSudoku9x9()
    if init_std > 0.0:
        with torch.no_grad():
            model.x_tensor.normal_(mean=0.0, std=init_std)
            # Inicializa pistas observadas já com viés positivo para acelerar convergência
            for r in range(N):
                for c in range(N):
                    k = int(board[r][c])
                    if k > 0:
                        model.x_tensor[r, c, :] = -3.0
                        model.x_tensor[r, c, k - 1] = 3.0

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace: List[Tuple[int, float, float]] = []
    converged = False
    iters_run = 0
    sat_val = 0.0
    loss_val = 0.0
    rule_sats: Dict[str, float] = {}
    best_board = extract_solution_9x9(model, board)

    for step in range(1, max_iter + 1):
        opt.zero_grad()
        sat, rule_sats = compute_rules_9x9(model)
        p_loss = prefilled_loss_9x9(model.x_tensor, board)
        loss = (1.0 - sat) + lambda_prefilled * p_loss
        loss.backward()
        opt.step()

        sat_val = float(sat.item())
        loss_val = float(loss.item())
        iters_run = step

        if step == 1 or step % log_every == 0 or step == max_iter:
            trace.append((step, sat_val, loss_val))

        if step % check_every == 0 or step == max_iter:
            cand = extract_solution_9x9(model, board)
            if is_valid_solution(cand, board):
                converged = True
                best_board = cand
                if not trace or trace[-1][0] != step:
                    trace.append((step, sat_val, loss_val))
                break
            best_board = cand

    kb = build_kb(board)
    final_viol = violations_by_rule(best_board, clauses=kb)
    return {
        "board": best_board,
        "sat": sat_val,
        "iters": iters_run,
        "converged": bool(converged and final_viol["total"] == 0),
        "n_viol": int(final_viol["total"]),
        "viol_by_rule": final_viol,
        "rule_sats": rule_sats,
        "trace": trace,
    }
