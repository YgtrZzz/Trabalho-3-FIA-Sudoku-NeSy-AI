# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT

**Disciplina:** Fundamentos de Inteligência Artificial (IA Neuro-Simbólica)  
**Professor:** Edjard Mota — ICOMP/UFAM (`edjard@icomp.ufam.edu.br`)  
**Equipe:** Ygor Gutierrz Pereira, André Silveira Cavalcanti, Sofia Cavalcante Braga, Tiago Gil de Brito da Encarnação  
**Repositório:** https://github.com/YgtrZzz/Trabalho-3-FIA-Sudoku-NeSy-AI

---

## Visão Geral

Implementação completa e análise experimental comparativa de **três mecanismos de raciocínio Neuro-Simbólico (NeSy AI)** sobre a mesma Base de Conhecimento (KB) proposicional do **Sudoku 4×4** (64 variáveis booleanas, 448 cláusulas base R1–R4 + $p$ unitárias R5), acompanhada dos **três bônus da Prova Final**:

1. **LTN (`sudoku/ltn_solver.py`)** — raciocínio por *diferenciação* em *Product Real Logic* (`LTNtorch 1.0.2`) com agregador existencial exato `AggregProbSum`.
2. **LBM (`sudoku/lbm_solver.py`)** — raciocínio *generativo* por *amostragem* (energia lógica $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$ + *Simulated Annealing* com avaliação incremental $O(1)$ de $\Delta E$ e *clamping* condicional).
3. **MaxSAT Repair (`sudoku/maxsat_repair.py`)** — raciocínio *simbólico* sobre *hard/soft clauses* com as **3 heurísticas obrigatórias** (`degree`, `random`, `greedy`) em arquitetura de dois regimes (mínimo local vs. tabuleiro inconsistente UNSAT).
4. **Bônus 1 (+10 PF) — `sudoku_9x9/`:** escala completa para Sudoku 9×9 (729 variáveis, 11.988 cláusulas base, LTN vetorizado, LBM $O(1)$ + geração 9×9 do vazio, MaxSAT 3 heurísticas + oráculo exato `RC2`).
5. **Bônus 2 (+10 PF) — `sudoku/extra_strategies.py`:** semânticas fuzzy alternativas no LTN (`product_orluk`, `lukasiewicz`, `product_pmean`), *Block-Gibbs* por célula, *Parallel Tempering* (Replica Exchange MCMC), oráculo exato Partial MaxSAT (`RC2` / WCNF) e híbrido NeSy `AC-3 + LBM + RC2`.
6. **Bônus 3 (+5 PF) — `relatorio.pdf` e `paper/`:** relatório técnico no formato SBC ($\le 6$ páginas) em Português e Inglês, acompanhado dos códigos-fonte LaTeX auto-contidos (`relatorio_pt.tex`, `relatorio_en.tex`).

---

## Estrutura do Repositório

```text
Trabalho-3-FIA-Sudoku-NeSy-AI/
├── README.md                        ← instruções de reprodução e tabela de resultados
├── relatorio.pdf                    ← Bônus 3 (+5 PF): relatório técnico SBC em PT (<= 6 páginas)
├── paper/                           ← versões completas do relatório (PDF + código LaTeX)
│   ├── relatorio_pt.pdf             ← relatório técnico SBC em Português (PDF)
│   ├── relatorio_en.pdf             ← relatório técnico SBC em Inglês (PDF)
│   ├── relatorio_pt.tex             ← código-fonte LaTeX (Português, com Figura 1 em TikZ)
│   └── relatorio_en.tex             ← código-fonte LaTeX (Inglês, com Figura 1 em TikZ)
├── ENUNCIADO.tex / ENUNCIADO.pdf    ← enunciado oficial da disciplina
├── requirements.txt
├── data/
│   ├── sample_boards.csv            ← 6 tabuleiros originais do template (intacto)
│   ├── benchmark_30.csv             ← 30 tabuleiros validados via Minisat22 (10 easy/med/hard)
│   ├── results_benchmark_30.csv     ← resultados completos dos 4 métodos base (seed=0)
│   └── protocol/                    ← tabelas par a par (3 sementes), heurísticas, traces e bônus
├── docs/
│   ├── ANALISE.md                   ← análise crítica completa (>= 1200 palavras, 4 integrantes)
│   ├── teoria.md
│   └── neurosymbolic_resumo.md
├── sudoku/
│   ├── kb.py                        ← KB proposicional R1–R5 (448 + p cláusulas) + DIMACS CNF
│   ├── ltn_solver.py                ← LTN (LTNtorch 1.0.2 + AggregProbSum)
│   ├── lbm_solver.py                ← LBM (energia exata + SA incremental O(1) + clamping)
│   ├── maxsat_repair.py             ← MaxSAT Repair (degree, random, greedy)
│   ├── experiments.py               ← CLI de experimentos + protocolo completo par a par
│   ├── extra_strategies.py          ← Bônus 2 (+10 PF): estratégias extras de raciocínio
│   └── logging_utils.py             ← logging estruturado e auditoria por regra R1–R5
├── sudoku_9x9/                      ← Bônus 1 (+10 PF): extensão completa para Sudoku 9×9
│   ├── kb.py, ltn_solver.py, lbm_solver.py, maxsat_repair.py, benchmark_9x9.py, README.md
└── tests/
    ├── test_week1.py                ← 11 testes (KB, 288 modelos Minisat22, LTN)
    ├── test_week2.py                ← 15 testes (LBM O(1), geração vazio, MaxSAT 3 heurísticas)
    ├── test_week3.py                ← 10 testes (benchmark_30, experiments.py, pairwise)
    └── test_bonuses.py              ← 4 testes (Sudoku 9×9 completo + estratégias extras)
```

---

## Instalação e Reprodução

Requer Python 3.10+ (testado em Python 3.14.3, `torch`, `LTNtorch 1.0.2`, `numpy`, `pandas`, `python-sat`, `pytest`).

> **Nota sobre `LTNtorch`:** o pacote `ltn>=2.0` do PyPI corresponde à versão antiga em TensorFlow. Para PyTorch, instale **`LTNtorch`** (importado como `import ltn`):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
# (instala torch, LTNtorch, numpy, scipy, pandas, python-sat e pytest)
```

### Comandos de Reprodução

```bash
# 1. Suíte completa de testes automatizados (40 testes: Semanas 1–3 + Bônus 1–2)
python -m pytest -v

# 2. Smoke tests individuais dos módulos
python -m sudoku.kb
python -m sudoku.ltn_solver
python -m sudoku.lbm_solver
python -m sudoku.maxsat_repair

# 3. Experimentos padrão em sample_boards.csv (6 tabuleiros)
python -m sudoku.experiments \
    --benchmark data/sample_boards.csv \
    --out results_sample.csv \
    --methods ltn lbm ltn+maxsat lbm+maxsat \
    --timeout 120 --seed 0

# 4. Protocolo experimental completo nos 30 tabuleiros (tabelas 2.1–2.4, par a par 3 sementes, vazio e traces)
python -m sudoku.experiments \
    --benchmark data/benchmark_30.csv \
    --out data/results_benchmark_30.csv \
    --full-protocol-dir data/protocol \
    --timeout 120 --seed 0

# 5. Bônus 1 (Sudoku 9×9) e Bônus 2 (Estratégias Extras de Raciocínio)
python -m sudoku_9x9.benchmark_9x9
python -m sudoku.extra_strategies
```

---

## Tabela de Resultados Obtidos (`data/benchmark_30.csv`, 30 tabuleiros, `seed=0`)

### Principais Métodos (10 Fáceis, 10 Médios [9 SAT + 1 UNSAT], 10 Difíceis [7 SAT + 3 UNSAT])

| Método | Fácil (10) | Médio (10) | Difícil (10) | Total (30) | Tempo Médio (s) | Violações Residuais | Reparos Médios |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LTN** | 9 / 10 (12,38s) | 5 / 10 (37,77s) | 5 / 10 (37,53s) | **19 / 30 (63,3%)** | 29,23 | 3,00 | 0,00 |
| **LBM** | **10 / 10 (0,013s)** | 9 / 10 (0,074s) | 7 / 10 (0,209s) | **26 / 30 (86,7% — 100% SAT)** | **0,099** | 0,60 | 0,00 |
| **LTN + MaxSAT(`degree`)** | 9 / 10 (19,77s) | 6 / 10 (66,70s) | 6 / 10 (63,88s) | **21 / 30 (70,0%)** | 50,12 | 2,33 | 3,07 |
| **LBM + MaxSAT(`degree`)** | **10 / 10 (0,013s)** | **10 / 10 (0,087s)** | **10 / 10 (0,277s)** | **30 / 30 (100,0%)** | **0,126** | **0,00** | **0,20** |

### Heurísticas MaxSAT (com LBM nos 30 tabuleiros)

| Heurística | Resolvidos | Nº médio de reparos *(nos 4 UNSAT)* | Pistas relaxadas *(ótimo RC2 = 1,00)* | Tempo médio (s) |
| :--- | :---: | :---: | :---: | :---: |
| **`degree`** | **30 / 30** | **0,20** *(1,50)* | 0,17 *(1,25)* | **0,126** |
| `random` | 30 / 30 | 0,23 *(1,75)* | 0,17 *(1,25)* | 0,144 |
| `greedy` | 30 / 30 | 0,30 *(2,25)* | 0,17 *(1,25)* | 0,172 |

### Destaques da Comparação Par a Par e Bônus da Prova Final

- **Matriz de Concordância LTN × LBM (`seed=0`):** `19` ambos resolvem (`18` idênticos + Board 24 multi-solução com **12 células distintas** ambas válidas), `0` só LTN, `7` só LBM, `4` ambos falham (os 4 UNSAT).
- **Padrão de Erro (90 runs / 3 sementes):** LTN zera **R1 (`0%`)** via `argmax` (erros em R2: 37%, R3: 32%, R4: 31%), enquanto a LBM expõe violações reais de **R1 (`15,2%` no vetor $\mathbf{x}$)** por amostragem discreta direta.
- **Geração a partir do vazio (LBM):** **17/20** válidos (`16` únicos) em `0,52s` com 1 restart (**20/20** válidos, `19` únicos com 3 restarts).
- **Bônus 1 (`sudoku_9x9/`):** LBM 9×9 resolveu `easy_45` em `0,05s`, `classic_30` (30 pistas) em `0,29s`, gerou Sudoku 9×9 válido do vazio em `0,26s` e LBM+MaxSAT corrigiu o 9×9 UNSAT em **1 reparo** (`relaxed=[(1,3)]`, igualando o oráculo `RC2`); LTN 9×9 resolveu `easy_45` em `3,74s` (25 iterações).
- **Bônus 2 (`extra_strategies.py`):** ablação fuzzy no LTN (`product_pmean`: 0/6 → `product_probsum`: 5/6 → `lukasiewicz`: 5/6 → **`product_orluk`: 6/6**); `Block-Gibbs` (`22/26` SAT, `106 ms`); `Parallel Tempering` (`8/26` SAT, `478 ms`); oráculo `RC2` (`30/30`, `2,23 ms`) e híbrido `AC-3 + LBM + RC2` (`30/30`, `3,32 ms`).
- **Bônus 3 (`relatorio.pdf` / `paper/`):** relatório técnico completo em formato SBC ($\le 6$ páginas) em [Português (PDF)](paper/relatorio_pt.pdf) e [Inglês (PDF)](paper/relatorio_en.pdf), com códigos-fonte LaTeX auto-contidos em [`paper/relatorio_pt.tex`](paper/relatorio_pt.tex) e [`paper/relatorio_en.tex`](paper/relatorio_en.tex).

Análise crítica completa e traces passo a passo disponíveis em [`docs/ANALISE.md`](docs/ANALISE.md).
