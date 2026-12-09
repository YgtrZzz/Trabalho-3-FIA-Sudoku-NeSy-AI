# Bônus da Prova Final (+10) — Sudoku 9×9 Neuro-Simbólico (`sudoku_9x9/`)

Esta pasta contém a extensão completa do Trabalho 3 de **Sudoku 4×4** (64 variáveis, 448 cláusulas base) para **Sudoku 9×9** (**729 variáveis booleanas**, **11.988 cláusulas base R1–R4** + $p$ cláusulas unitárias R5), preservando o mesmo rigor formal e arquitetural.

## Arquitetura dos Módulos

| Arquivo | Descrição |
| :--- | :--- |
| `kb.py` | Codificação CNF 1-indexada ($x_{r,c,k} \in \{1..729\}$), `build_kb()` com exatamente `11.988 + p` cláusulas (2.997 por regra R1–R4), `write_cnf()` (DIMACS), `violations_by_rule()` e `is_valid_solution()`. |
| `ltn_solver.py` | **LTN 9×9** (`LTNSudoku9x9`): tradução vetorizada em PyTorch da mesma *Product Real Logic* estável (`AggregProbSum` para $\exists$, `AggregPMeanError(p=2)` para $\forall$/`SatAgg`, `AndProd`, `ImpliesReichenbach`) sobre tensores $(9, 9, 9)$. |
| `lbm_solver.py` | **LBM 9×9** (`LogicalBoltzmannMachine9x9`): energia exata $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$ sobre todas as `11.988 + p` cláusulas com modo `bitflip` incremental $O(1)$ (~36 cláusulas/bit) e modo `block_swap` (trocas intra-bloco 3×3 preservando R1=R4=R5=0 com avaliação exata de R2+R3 e reaquecimento adaptativo) + **geração de Sudoku 9×9 a partir do tabuleiro vazio**. |
| `maxsat_repair.py` | **MaxSAT Repair 9×9** com as 3 heurísticas (`degree`, `random`, `greedy`), laço `repair()` em dois regimes e **oráculo exato Partial MaxSAT (`RC2` / WCNF)** provando o conjunto mínimo de pistas a relaxar. |
| `benchmark_9x9.py` | Script CLI de demonstração e benchmark em instâncias 9×9 validadas via `Minisat22` (`easy_45`, `classic_30`, `unsat_31` e geração a partir do vazio). |

## Como Reproduzir

```bash
python -m sudoku_9x9.benchmark_9x9
python -m pytest -v tests/test_bonuses.py
```
