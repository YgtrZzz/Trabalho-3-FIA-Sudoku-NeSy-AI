"""Solucionador LTN para Sudoku 4x4 (raciocínio por diferenciação).

Implementa a tradução das regras R1–R4 em Real Logic usando LTNtorch
(Product Real Logic estável — Badreddine et al., 2022), com agregador
existencial exato por soma probabilística (`AggregProbSum`), otimização via
Adam e logging estruturado do rastro de satisfação.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import ltn
import torch

from .kb import N, build_kb
from .logging_utils import format_board, get_logger, violations_by_rule

logger = get_logger("sudoku.ltn", level=logging.WARNING)


class AggregProbSum(ltn.fuzzy_ops.AggregationOperator):
    """Agregador existencial por soma probabilística (t-conorma n-ária do Produto).

    Calcula:
        A_PS(x_1, ..., x_n) = 1 - PROD_i (1 - pi_1(x_i))

    Justificativa teórica e empírica:
    Em vetores one-hot válidos como [1, 0, 0, 0] (exatamente um dígito por célula),
    o agregador padrão `AggregPMean(p=2)` avalia (1/4)^(1/2) = 0.50 e cresce para
    0.707 em [1, 1, 0, 0], gerando gradiente que compete com `at_most` e incentiva
    múltiplos dígitos ativos. Já `AggregProbSum` é o dual n-ário exato de `AndProd`
    na Product Real Logic: atinge ~1.0 em vetores one-hot sem recompensar duplicatas.
    """

    def __init__(self, stable: bool = True):
        self.stable = stable

    def __repr__(self) -> str:
        return f"AggregProbSum(stable={self.stable})"

    def __call__(self, xs, dim=None, keepdim=False, mask=None, stable=None):
        stable = self.stable if stable is None else stable
        if stable:
            xs = ltn.fuzzy_ops.pi_1(xs)
        if mask is not None:
            ltn.fuzzy_ops.check_mask(mask, xs)
            xs = torch.where(~mask, torch.zeros_like(xs), xs)
        one_minus = 1.0 - xs
        if dim is None:
            out = 1.0 - torch.prod(one_minus)
        elif isinstance(dim, int):
            out = 1.0 - torch.prod(one_minus, dim=dim, keepdim=keepdim)
        else:
            prod = one_minus
            for d in sorted(dim, reverse=True):
                prod = torch.prod(prod, dim=d, keepdim=keepdim)
            out = 1.0 - prod
        return torch.clamp(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Operadores fuzzy da LTNtorch (Product Real Logic estável)
# ---------------------------------------------------------------------------
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
And = ltn.Connective(ltn.fuzzy_ops.AndProd(stable=True))
Or = ltn.Connective(ltn.fuzzy_ops.OrProbSum(stable=True))
Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach(stable=True))
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2, stable=True), quantifier="f")
Exists = ltn.Quantifier(AggregProbSum(stable=True), quantifier="e")
SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2, stable=True))


def _eq_func(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_flat = a.reshape(a.shape[0], -1)
    b_flat = b.reshape(b.shape[0], -1)
    return torch.all(torch.eq(a_flat, b_flat), dim=1).float()


eq = ltn.Predicate(func=_eq_func)


class LTNSudoku(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def x(self, r, c, k):
        return torch.sigmoid(self.x_tensor[r.long(), c.long(), k.long()])

    def x_block(self, b, dr, dc, k):
        xb = (self.x_tensor
              .reshape(2, 2, 2, 2, N)
              .permute(0, 2, 1, 3, 4)
              .reshape(4, 2, 2, N))
        return torch.sigmoid(xb[b.long(), dr.long(), dc.long(), k.long()])


def _make_variables() -> Dict[str, ltn.Variable]:
    """Cria variáveis LTN de índice para domínios 0..3 e 0..1."""
    idx4 = torch.arange(N, dtype=torch.long)
    idx2 = torch.arange(2, dtype=torch.long)
    return {
        "r": ltn.Variable("r", idx4, add_batch_dim=False),
        "c": ltn.Variable("c", idx4, add_batch_dim=False),
        "k": ltn.Variable("k", idx4, add_batch_dim=False),
        "k1": ltn.Variable("k1", idx4, add_batch_dim=False),
        "k2": ltn.Variable("k2", idx4, add_batch_dim=False),
        "c1": ltn.Variable("c1", idx4, add_batch_dim=False),
        "c2": ltn.Variable("c2", idx4, add_batch_dim=False),
        "r1": ltn.Variable("r1", idx4, add_batch_dim=False),
        "r2": ltn.Variable("r2", idx4, add_batch_dim=False),
        "b": ltn.Variable("b", idx4, add_batch_dim=False),
        "dr": ltn.Variable("dr", idx2, add_batch_dim=False),
        "dc": ltn.Variable("dc", idx2, add_batch_dim=False),
        "dr1": ltn.Variable("dr1", idx2, add_batch_dim=False),
        "dc1": ltn.Variable("dc1", idx2, add_batch_dim=False),
        "dr2": ltn.Variable("dr2", idx2, add_batch_dim=False),
        "dc2": ltn.Variable("dc2", idx2, add_batch_dim=False),
    }


def _make_predicates(model: LTNSudoku) -> Tuple[ltn.Predicate, ltn.Predicate]:
    """Envolve model.x e model.x_block em ltn.Predicate via lambda.

    Nota: LTNtorch exige `isinstance(func, types.LambdaType)` e rejeita
    métodos ligados (`MethodType`), exigindo o wrapper lambda.
    """
    x_fn = ltn.Predicate(func=lambda r, c, k: model.x(r, c, k))
    x_fn_block = ltn.Predicate(func=lambda b, dr, dc, k: model.x_block(b, dr, dc, k))
    return x_fn, x_fn_block


def compute_R1(x_fn, r, c, k, k1, k2) -> ltn.LTNObject:
    """R1: cada célula tem exatamente um número."""
    at_least = Exists(k, x_fn(r, c, k))
    neq = Not(eq(k1, k2))
    both = And(x_fn(r, c, k1), x_fn(r, c, k2))
    at_most = Forall([k1, k2], Implies(neq, Not(both)))
    return Forall([r, c], And(at_least, at_most))


def compute_R2(x_fn, r, c, k, c1, c2) -> ltn.LTNObject:
    """R2: cada número aparece exatamente uma vez por linha."""
    at_least = Exists(c, x_fn(r, c, k))
    neq = Not(eq(c1, c2))
    both = And(x_fn(r, c1, k), x_fn(r, c2, k))
    at_most = Forall([c1, c2], Implies(neq, Not(both)))
    return Forall([r, k], And(at_least, at_most))


def compute_R3(x_fn, r, c, k, r1, r2) -> ltn.LTNObject:
    """R3: cada número aparece exatamente uma vez por coluna."""
    at_least = Exists(r, x_fn(r, c, k))
    neq = Not(eq(r1, r2))
    both = And(x_fn(r1, c, k), x_fn(r2, c, k))
    at_most = Forall([r1, r2], Implies(neq, Not(both)))
    return Forall([c, k], And(at_least, at_most))


def compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2) -> ltn.LTNObject:
    """R4: cada número aparece exatamente uma vez por bloco 2x2."""
    at_least = Exists([dr, dc], x_fn_block(b, dr, dc, k))
    same_cell = And(eq(dr1, dr2), eq(dc1, dc2))
    neq = Not(same_cell)
    both = And(x_fn_block(b, dr1, dc1, k), x_fn_block(b, dr2, dc2, k))
    at_most = Forall([dr1, dc1, dr2, dc2], Implies(neq, Not(both)))
    return Forall([b, k], And(at_least, at_most))


def prefilled_loss(x_tensor, board):
    mask = torch.zeros(N, N, N, device=x_tensor.device)
    for r in range(N):
        for c in range(N):
            k = board[r][c]
            if k > 0:
                mask[r, c, k - 1] = 1.0
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask).pow(2).sum()


def _compute_sat_and_loss(
    model: LTNSudoku,
    board: List[List[int]],
    lambda_prefilled: float = 10.0,
    x_fn: Optional[ltn.Predicate] = None,
    x_fn_block: Optional[ltn.Predicate] = None,
    vars_map: Optional[Dict[str, ltn.Variable]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    if x_fn is None or x_fn_block is None:
        x_fn, x_fn_block = _make_predicates(model)
    if vars_map is None:
        vars_map = _make_variables()

    v = vars_map
    R1 = compute_R1(x_fn, v["r"], v["c"], v["k"], v["k1"], v["k2"])
    R2 = compute_R2(x_fn, v["r"], v["c"], v["k"], v["c1"], v["c2"])
    R3 = compute_R3(x_fn, v["r"], v["c"], v["k"], v["r1"], v["r2"])
    R4 = compute_R4(
        x_fn_block,
        v["b"],
        v["k"],
        v["dr"],
        v["dc"],
        v["dr1"],
        v["dc1"],
        v["dr2"],
        v["dc2"],
    )
    sat = SatAgg(R1, R2, R3, R4)
    p_loss = prefilled_loss(model.x_tensor, board)
    loss = (1.0 - sat) + lambda_prefilled * p_loss
    rule_sats = {
        "R1": float(R1.value.item()),
        "R2": float(R2.value.item()),
        "R3": float(R3.value.item()),
        "R4": float(R4.value.item()),
    }
    return sat, loss, rule_sats


def ltn_loss(model, board, lambda_prefilled=10.0):
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * prefilled_loss."""
    _, loss, _ = _compute_sat_and_loss(model, board, lambda_prefilled=lambda_prefilled)
    return loss


def extract_solution(model, board) -> List[List[int]]:
    """argmax_k sigmoid(x_tensor[r,c,k]) + 1; preserva células pré-preenchidas."""
    with torch.no_grad():
        probs = torch.sigmoid(model.x_tensor)
        preds = torch.argmax(probs, dim=-1).cpu().tolist()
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
    board,
    max_iter: int = 2000,
    lr: float = 1e-2,
    lambda_prefilled: float = 10.0,
    seed: int = 0,
    log_every: int = 100,
    check_every: int = 25,
    init_std: float = 0.1,
    verbose: bool = False,
) -> dict:
    """Loop de treino com Adam e logging estruturado.

    Retorna dict com chaves obrigatórias:
      - 'board': solução extraída (4x4)
      - 'sat': satisfação agregada final SatAgg(R1..R4)
      - 'iters': número de iterações executadas até convergir (ou max_iter)
      - 'converged': True se a solução extraída tiver 0 violações na KB (R1–R5)
      - 'trace': lista de tuplas (iter, sat, loss) ao longo do treino
    Além das chaves diagnósticas 'n_viol', 'viol_by_rule' e 'rule_sats'.
    """
    prev_level = logger.level
    if verbose:
        logger.setLevel(logging.INFO)

    try:
        torch.manual_seed(seed)
        model = LTNSudoku()
        # Pequena perturbação semeada para quebrar simetria de gradientes em x_tensor=0
        if init_std > 0.0:
            with torch.no_grad():
                model.x_tensor.normal_(mean=0.0, std=init_std)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        x_fn, x_fn_block = _make_predicates(model)
        vars_map = _make_variables()
        kb = build_kb(board)

        trace: List[Tuple[int, float, float]] = []
        converged = False
        iters_run = 0
        sat_val = 0.0
        loss_val = 0.0
        rule_sats: Dict[str, float] = {}
        best_board = extract_solution(model, board)
        best_viol = violations_by_rule(best_board, clauses=kb)

        logger.info(
            "Iniciando LTN (seed=%d, max_iter=%d, lr=%g, lambda=%g)",
            seed, max_iter, lr, lambda_prefilled,
        )

        for step in range(1, max_iter + 1):
            optimizer.zero_grad()
            sat, loss, rule_sats = _compute_sat_and_loss(
                model,
                board,
                lambda_prefilled=lambda_prefilled,
                x_fn=x_fn,
                x_fn_block=x_fn_block,
                vars_map=vars_map,
            )
            loss.backward()
            optimizer.step()

            sat_val = float(sat.item())
            loss_val = float(loss.item())
            iters_run = step

            if step == 1 or step % log_every == 0 or step == max_iter:
                trace.append((step, sat_val, loss_val))
                logger.info(
                    "iter=%4d | sat=%.4f | loss=%.4f | R1=%.3f R2=%.3f R3=%.3f R4=%.3f",
                    step, sat_val, loss_val,
                    rule_sats["R1"], rule_sats["R2"], rule_sats["R3"], rule_sats["R4"],
                )

            if step % check_every == 0 or step == max_iter:
                cand = extract_solution(model, board)
                v_info = violations_by_rule(cand, clauses=kb)
                if v_info["total"] < best_viol["total"]:
                    best_board = cand
                    best_viol = v_info
                if v_info["total"] == 0:
                    converged = True
                    best_board = cand
                    best_viol = v_info
                    if not trace or trace[-1][0] != step:
                        trace.append((step, sat_val, loss_val))
                    logger.info(
                        "LTN convergiu na iter %d (sat=%.4f, loss=%.4f, viol=0)",
                        step, sat_val, loss_val,
                    )
                    break

        final_board = best_board if converged else extract_solution(model, board)
        final_viol = violations_by_rule(final_board, clauses=kb)

        if verbose:
            logger.info(
                "Tabuleiro final (viol=%d):\n%s",
                final_viol["total"], format_board(final_board),
            )

        return {
            "board": final_board,
            "sat": sat_val,
            "iters": iters_run,
            "converged": converged,
            "trace": trace,
            "n_viol": final_viol["total"],
            "viol_by_rule": final_viol,
            "rule_sats": rule_sats,
        }
    finally:
        logger.setLevel(prev_level)


if __name__ == "__main__":
    sample = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    res = solve(sample, max_iter=2000, lr=1e-2, seed=0, verbose=True)
    print(
        f"Converged={res['converged']} | iters={res['iters']} | "
        f"sat={res['sat']:.4f} | viol={res['n_viol']}"
    )
    print(format_board(res["board"]))
