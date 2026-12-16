# MEGA GUIA DE CONTEXTO COMPLETO PARA LLMs — Trabalho 3 (Sudoku NeSy AI: LTN, LBM, MaxSAT + 3 Bônus PF)

> **Como usar este arquivo (para a equipe):**  
> Envie **este arquivo `.md`** junto com o link do repositório **https://github.com/YgtrZzz/Trabalho-3-FIA-Sudoku-NeSy-AI** para qualquer IA (como **Antigravity**, ChatGPT, Claude, Gemini ou Cursor). Ele contém **100% da arquitetura, matemática, decisões de engenharia, bugs resolvidos, números experimentais exatos, traces reais, os 3 bônus da Prova Final e o roteiro de apresentação** — eliminando alucinações e permitindo que a IA atue como seu tutor pessoal para estudar os relatórios, revisar o código e treinar a apresentação.

---

## [INSTRUÇÃO PARA A IA QUE ESTIVER LENDO ESTE ARQUIVO]

Você está auxiliando um integrante da equipe do **Trabalho 3 de Fundamentos de Inteligência Artificial (IA Neuro-Simbólica)** da **ICOMP/UFAM** (Prof. Edjard Mota). Use este documento como **fonte única da verdade** sobre o projeto:
1. **Nunca invente métricas ou resultados:** utilize exclusivamente os números experimentais reais registrados nas Seções 5, 6 e 7 abaixo (extraídos de `data/results_benchmark_30.csv`, `data/protocol/protocol_report.json` e `data/protocol/bonuses_report.json`).
2. **Se o usuário pedir para estudar ou ensaiar a apresentação:** explique passo a passo com clareza didática, conecte a teoria (lógica proposicional, fuzzy *Real Logic*, máquinas de Boltzmann, *Simulated Annealing*, *MaxSAT*) ao código real do repositório, e faça simulações de perguntas difíceis no estilo do Prof. Edjard Mota.
3. **Se o usuário pedir alterações de código:** respeite rigorosamente os contratos do avaliador externo (`_grader.py`) descritos na Seção 3 — **nunca** altere assinaturas das funções obrigatórias nem deduplicar cláusulas R4b contra R2b/R3b.

---

## 1. Identidade do Projeto, Equipe e Entregáveis

- **Disciplina:** Fundamentos de Inteligência Artificial (IA Neuro-Simbólica) — **Prof. Edjard Mota** (`edjard@icomp.ufam.edu.br`, ICOMP/UFAM).
- **Repositório GitHub:** https://github.com/YgtrZzz/Trabalho-3-FIA-Sudoku-NeSy-AI (branch `main`, público).
- **Prazo oficial:** 17 de dezembro de 2026.
- **Equipe (4 integrantes — dentro da regra de 3 a 6 alunos):**
  1. **Ygor Gutierrz Pereira**
  2. **André Silveira Cavalcanti**
  3. **Sofia Cavalcante Braga**
  4. **Tiago Gil de Brito**
- **Divisão de autoria registrada em `docs/ANALISE.md` (5.601 palavras; mínimo exigido: 1.200):**
  - **Seção 1 (Contexto e abordagens):** Ygor Gutierrz Pereira
  - **Seção 2 (Resultados — Tabelas 2.1 a 2.4):** André Silveira Cavalcanti
  - **Seção 3.1 (Comparação direta par a par LTN × LBM — Q1 a Q5):** Sofia Cavalcante Braga
  - **Seção 3.2 (Discussão geral — Q6 a Q11):** Tiago Gil de Brito
  - **Seção 4 (4 Traces completos de resolução):** Ygor Gutierrz Pereira e André Silveira Cavalcanti
  - **Seção 5 (Referências consultadas):** Sofia Cavalcante Braga e Tiago Gil de Brito
- **Escopo entregue (100% do trabalho principal + TODOS os 3 bônus da Prova Final = +25 pontos extras na PF):**
  - KB (R1–R5) correta (`15%`)
  - LTN funcional R1–R4 (`20%`)
  - LBM funcional — energia + SA + geração do vazio (`20%`)
  - MaxSAT funcional com 3 heurísticas: `degree`, `random`, `greedy` (`20%`)
  - Experimentos nos 30 tabuleiros + comparação par a par + traces (`15%`)
  - Apresentação (`10%`) — roteiro completo dividido em 2 apresentadores pronto em `docs/ROTEIRO_APRESENTACAO.md/.pdf`
  - **Bônus 1 (+10 PF):** Sudoku 9×9 completo em pasta separada `sudoku_9x9/`
  - **Bônus 2 (+10 PF):** Estratégias extras de raciocínio em `sudoku/extra_strategies.py`
  - **Bônus 3 (+5 PF):** Relatório técnico no formato SBC (`relatorio.pdf`, **5 páginas**, limite $\le 6$)
- **Verificação automatizada:** **40 / 40 testes `pytest` passando**, **0 `TODO`** e **0 `NotImplementedError`** no código.

---

## 2. Mapa Completo do Repositório (Arquivo por Arquivo)

```text
Trabalho-3-FIA-Sudoku-NeSy-AI/
├── README.md                          # Visão geral, instalação (requirements.txt), comandos e tabela de resultados
├── relatorio.pdf                      # [BÔNUS 3: +5 PF] Artigo técnico SBC (5 páginas, Figura 1 SVG, 3 tabelas)
├── requirements.txt                   # torch, LTNtorch>=1.0, numpy, scipy, pandas, python-sat, pytest
├── ENUNCIADO.tex / ENUNCIADO.pdf      # Enunciado oficial da disciplina (intactos)
├── data/
│   ├── sample_boards.csv              # 6 tabuleiros originais do template (INTACTO: 4 SAT + 2 UNSAT)
│   ├── benchmark_30.csv               # 30 tabuleiros 4x4 validados via Minisat22 (10 easy, 10 medium, 10 hard)
│   ├── results_benchmark_30.csv       # Resultados brutos dos 4 métodos principais nos 30 tabuleiros (seed=0)
│   └── protocol/
│       ├── summary_main.csv           # Resumo agregado (method x difficulty)
│       ├── pairwise_3seeds.csv        # 180 execuções (30 boards x 2 métodos x 3 seeds: 0, 1, 2)
│       ├── pairwise_seed0_cells_diff.csv  # Tabela par a par board_idx x cells_diff (seed=0)
│       ├── pairwise_speed_by_diff.csv # Tempo médio e desvio padrão por dificuldade (3 seeds)
│       ├── heuristics_comparison.csv  # 180 execuções (30 boards x 2 solvers x 3 heurísticas MaxSAT)
│       ├── protocol_report.json       # Matriz 2x2, estabilidade, padrão de erro R1-R5, geração vazio e 4 traces
│       └── bonuses_report.json        # Métricas reais do Bônus 1 (9x9) e Bônus 2 (estratégias extras)
├── docs/
│   ├── ANALISE.md                     # [ENTREGÁVEL] Análise crítica oficial (5.601 palavras, 4 integrantes)
│   ├── CONTEXTO_COMPLETO_LLM.md       # Este mega arquivo de contexto para LLMs
│   ├── RELATORIO_SEMANA1.md / .pdf    # Guia didático da Semana 1 (KB CNF + Minisat22 + LTN AggregProbSum)
│   ├── RELATORIO_SEMANA2.md / .pdf    # Guia didático da Semana 2 (LBM O(1) + Clamping + MaxSAT 3 heurísticas)
│   ├── RELATORIO_SEMANA3.md / .pdf    # Guia didático da Semana 3 + 3 Bônus PF
│   ├── ROTEIRO_APRESENTACAO.md / .pdf # Roteiro completo de apresentação dividido em 2 apresentadores (12 slides)
│   ├── teoria.md                      # Material teórico original da disciplina
│   └── neurosymbolic_resumo.md        # Resumo teórico original da disciplina
├── sudoku/
│   ├── __init__.py
│   ├── kb.py                          # KB proposicional 4x4 (64 vars, 448 + p cláusulas) + export DIMACS CNF
│   ├── ltn_solver.py                  # LTN (LTNtorch 1.0.2, AggregProbSum, R1-R4, Adam, early stop)
│   ├── lbm_solver.py                  # LBM (energia E_LBM, SA incremental O(1), clamping condicional, geração vazio)
│   ├── maxsat_repair.py               # MaxSAT Repair (degree, random, greedy + laço em 2 regimes)
│   ├── experiments.py                 # CLI + protocolo paralelo completo (load_benchmark, run_one, summarize)
│   ├── extra_strategies.py            # [BÔNUS 2: +10 PF] t-normas LTN, Block-Gibbs, Parallel Tempering, RC2, AC-3
│   └── logging_utils.py               # Logger estruturado, format_board, violations_by_rule (R1-R5), is_valid_solution
├── sudoku_9x9/                        # [BÔNUS 1: +10 PF] Extensão completa para Sudoku 9x9
│   ├── README.md                      # Documentação do módulo 9x9
│   ├── __init__.py
│   ├── kb.py                          # 729 variáveis, exatamente 11.988 + p cláusulas, DIMACS, validação
│   ├── ltn_solver.py                  # LTN 9x9 vetorizado em PyTorch (mesma Product Real Logic)
│   ├── lbm_solver.py                  # LBM 9x9 (bitflip O(1) + block_swap intra-bloco 3x3 + geração 9x9 vazio)
│   ├── maxsat_repair.py               # MaxSAT 9x9 (3 heurísticas) + oráculo exato RC2 (WCNF)
│   └── benchmark_9x9.py               # Benchmark CLI 9x9 (easy_45, classic_30, unsat_31, vazio)
└── tests/
    ├── conftest.py                    # Adiciona raiz ao sys.path
    ├── test_week1.py                  # 11 testes (KB 448+p, 288 modelos Minisat22, LTN, logging)
    ├── test_week2.py                  # 15 testes (LBM energia/Delta-E O(1), vazio, MaxSAT 3 heurísticas, LTN+MaxSAT)
    ├── test_week3.py                  # 10 testes (benchmark_30, experiments.py, pairwise, empty_gen)
    └── test_bonuses.py                # 4 testes integrados (Sudoku 9x9 completo + todas as estratégias extras)
```

---

## 3. Contratos de Código e Invariantes do Avaliador (`_grader.py`)

O professor utiliza um avaliador automático externo (`_grader.py`). Todos os contratos abaixo foram auditados e estão **100% intactos**:

1. **`sudoku/kb.py`:**
   - `N = 4`, `Literal = Tuple[int, int, int, int]` = `(r, c, k, sign)` **1-indexado** (`r, c, k in 1..4`, `sign in (+1, -1)`).
   - `var_index(r, c, k) = (r - 1) * 16 + (c - 1) * 4 + k` $\in \{1..64\}$.
   - Funções preservadas: `block_cells(b)`, `block_of(r, c)`, `var_index`, `write_cnf`.
   - **NÃO deduplicar R4b contra R2b/R3b!** Contagens exatas obrigatórias:
     - R1: `16` (`clause_cell_has_value`) + `96` (`clause_cell_unique`) = **112**
     - R2: `16` (`clause_row_has_value`) + `96` (`clause_row_unique`) = **112**
     - R3: `16` (`clause_col_has_value`) + `96` (`clause_col_unique`) = **112**
     - R4: `16` (`clause_block_has_value`) + `96` (`clause_block_unique`) = **112**
     - Total base R1–R4 = **448 cláusulas** (64 de tamanho 4 + 384 binárias).
     - R5 (`clause_prefilled(board)`): `p` cláusulas unitárias `[(r, c, k*, +1)]`. Total `build_kb(board)` = **`448 + p`**.
   - **Ordem canônica das fatias em `build_kb`:** `0..111` (R1), `112..223` (R2), `224..335` (R3), `336..447` (R4), `448..` (R5). É assim que `violations_by_rule` classifica violações por regra em $O(M)$.
2. **`sudoku/ltn_solver.py`:**
   - `LTNSudoku(torch.nn.Module)` com `self.x_tensor = Parameter(zeros(4,4,4))`, `x(r,c,k)` e `x_block(b,dr,dc,k)`.
   - `compute_R1`, `compute_R2`, `compute_R3`, `compute_R4`, `prefilled_loss`, `ltn_loss`, `extract_solution`.
   - `solve(board, max_iter=2000, lr=1e-2, lambda_prefilled=10.0, seed=0) -> dict` com chaves obrigatórias `'board'`, `'sat'`, `'iters'`, `'converged'`, `'trace'`.
3. **`sudoku/lbm_solver.py`:**
   - `LogicalBoltzmannMachine(clauses, lam=10.0)` com `_precompute()`, `clause_violation(x, i)`, `energy(x)`, `n_violations(x)`, `sample(x_init, n_steps=20_000, tau_init=5.0, tau_final=0.05, rng=None) -> (best_x, best_energy, trace)`, `solve(board, n_restarts=3, n_steps=20_000, seed=0) -> dict` (`'x'`, `'board'`, `'energy'`, `'n_viol'`, `'trace'`).
   - `board_to_state(board, noise=0.1, rng=None)` e `state_to_board(x, original)`.
4. **`sudoku/maxsat_repair.py`:**
   - Helpers do template **intactos**: `_eval_literal`, `clause_satisfied`, `count_violations`, `violated_clauses`, `_cells_of_clause`.
   - 3 heurísticas registradas em `HEURISTICS`: `heuristic_degree`, `heuristic_random`, `heuristic_greedy`.
   - `repair(board, solver_fn, clauses=None, heuristic="degree", max_iter=10, k_reset=1, seed=0, verbose=True) -> dict` (`'solved'`, `'board'`, `'n_repairs'`, `'history'`, cada item de `'history'` contendo `'iter'`, `'n_viol'`, `'reset_cells'`, `'board'`).
5. **`sudoku/experiments.py`:**
   - `load_benchmark(path)`, `run_one(board, method, timeout=120.0, seed=0)` (`'method'`, `'solved'`, `'time'`, `'n_viol'`), `summarize(df)`, CLI `--benchmark --out --methods --timeout --seed`.

---

## 4. Explicação Técnica Profunda dos 3 Paradigmas e dos Achados Científicos

### 4.1 Por que Sudoku é um Problema de Raciocínio (e não Busca Cega)?
- Espaço bruto 4×4: $4^{16} \approx 4{,}3 \times 10^9$ grades (ou $2^{64} \approx 1{,}8 \times 10^{19}$ vetores booleanos). Espaço 9×9: $9^{81} \approx 2 \times 10^{77}$ (ou $2^{729} \approx 2{,}8 \times 10^{219}$).
- Ao declarar as regras como KB lógica, o algoritmo não enumera permutações cegamente — ele **raciocina sobre restrições acopladas** (por gradiente, por amostragem de energia ou por relaxamento simbólico de cláusulas).
- **Validação formal da KB 4×4:** rodando `Minisat22` sobre `build_kb(empty)`, enumeramos exatamente **288 soluções válidas** — prova matemática de correção (*soundness*) e completude (*completeness*).
- **Descoberta em `data/sample_boards.csv`:** os 6 tabuleiros do professor têm contagens exatas de soluções `[1, 1, 0, 1, 0, 2]`:
  - Board 0 (`easy`): 4 pistas, 1 solução.
  - Board 1 (`easy`): 5 pistas, 1 solução.
  - **Board 2 (`medium`): 4 pistas, 0 soluções (UNSAT sutil — Bloco 2 sem lugar para o dígito 3!).**
  - Board 3 (`medium`): 4 pistas, 1 solução.
  - **Board 4 (`hard`): 4 pistas, 0 soluções (UNSAT sutil — Bloco 4 sem lugar para o dígito 2!).**
  - Board 5 (`hard`): 4 pistas, **2 soluções válidas**.

### 4.2 Parte 1 — LTN (`sudoku/ltn_solver.py`): Diferenciação Fuzzy e 3 Armadilhas Resolvidas
- **Ideia:** relaxa $x_{r,c,k} \in \{0, 1\}$ para $x(r,c,k) = \sigma(\theta_{r,c,k}) \in (0, 1)$ e traduz R1–R4 em *Product Real Logic* (Badreddine et al., 2022), minimizando:
  $$\mathcal{L} = \bigl(1 - \mathrm{SatAgg}(R_1, R_2, R_3, R_4)\bigr) + \lambda \cdot \mathcal{L}_{\text{prefilled}}$$
- **Armadilha 1 — Incompatibilidade da API `LTNtorch 1.0.2`:**
  - `ltn>=2.0` no PyPI é TensorFlow; o ambiente PyTorch usa **`LTNtorch 1.0.2`** (importado como `import ltn`).
  - Em `LTNtorch`, `ltn.Exists`, `ltn.Forall`, `ltn.And`, `ltn.Not`, `ltn.Implies`, `ltn.eq` **não existem** no topo do módulo — é obrigatório instanciá-los via `ltn.Connective(...)`, `ltn.Quantifier(...)`, `ltn.Predicate(...)` e `ltn.fuzzy_ops.SatAgg(...)`.
  - `ltn.Predicate(func=model.x)` falha com `TypeError` porque `LTNtorch` testa `isinstance(func, types.LambdaType)` (rejeita métodos ligados `MethodType`). Solução: envolver em `lambda r, c, k: model.x(r, c, k)`.
  - Em `compute_R4`, duas células distintas no bloco 2×2 exigem `Not(And(eq(dr1, dr2), eq(dc1, dc2)))` — **NÃO** `And(Not(eq(dr1, dr2)), Not(eq(dc1, dc2)))` (que só pegaria pares na diagonal!).
- **Armadilha 2 — Quebra de simetria:** `x_tensor` começa zerado (`torch.zeros(4,4,4)`). Sem inicialização aleatória semeada (`init_std=0.1`), células/dígitos simétricos recebem gradientes idênticos e travam em `0,5`.
- **Armadilha 3 (GRANDE ACHADO CIENTÍFICO) — `AggregPMean` vs. `AggregProbSum`:**
  - O agregador existencial padrão `AggregPMean(p=2)` do `LTNtorch` avalia um vetor *one-hot* perfeito `[1, 0, 0, 0]` como $(1/4)^{1/2} = 0{,}50$ e **sobe para $0{,}707$** quando um segundo dígito acende `[1, 1, 0, 0]`, gerando gradiente que **briga diretamente com `at_most`**! Na ablação, `AggregPMean` fez **0/6 (0%)**.
  - Implementamos o operador nativo `AggregProbSum(ltn.fuzzy_ops.AggregationOperator)`:
    $$A_{\text{PS}}(\mathbf{u}) = 1 - \prod_i \bigl(1 - \pi_1(u_i)\bigr)$$
    dual $n$-ário exato de `AndProd` na *Product Real Logic*: avalia `[1, 0, 0, 0]` como $\approx 1{,}0$ sem premiar duplicatas, fazendo o LTN saltar para **4/4 SAT** nos exemplos em 150–300 iterações! (E no Bônus 2, `AggregOrLuk` = $\min(1, \sum u_i)$ chegou a **6/6 = 100%** na ablação!).

### 4.3 Parte 2 — LBM (`sudoku/lbm_solver.py`): Amostragem Generativa, $O(1)$ e Calibração Física
- **Por que a LBM é um modelo *generativo*?**
  - Uma RBM (Hinton, 2002) define uma distribuição $p(\mathbf{x}, \mathbf{h}) = \frac{1}{Z} e^{-E(\mathbf{x}, \mathbf{h})}$.
  - A LBM (Tran, Mota & d'Avila Garcez, 2026) estende essa energia diretamente para lógica proposicional: para cada cláusula $C_i$, define a penalidade não-negativa:
    $$\phi_i(\mathbf{x}) = \prod_{\ell \in C_i}\bigl(1 - \mathrm{val}_{\mathbf{x}}(\ell)\bigr) \ge 0, \qquad E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_{i=1}^{M} \phi_i(\mathbf{x}), \qquad p(\mathbf{x}) = \frac{1}{Z} e^{-E_{\text{LBM}}(\mathbf{x})}$$
  - Como $E_{\text{LBM}}(\mathbf{x}) = 0 \iff \mathbf{x} \models \text{KB}$ (e qualquer violação custa $\ge +\lambda$), a massa probabilística concentra-se nos Sudokus válidos. **Amostrar de $p(\mathbf{x})$ significa gerar soluções novas**, inclusive a partir de um tabuleiro 100% vazio!
- **Otimização incremental $O(1)$ de $\Delta E$ (~100× mais rápido com erro $< 10^{-12}$):**
  - No Sudoku 4×4, cada variável $x_{r,c,k}$ incide em apenas **16 ou 17** das ~452 cláusulas (4 em R1, 4 em R2, 4 em R3, 4 em R4 e no máximo 1 em R5).
  - Pré-computamos o índice invertido `self._var_to_clauses[idx0]` e mantemos `sat_counts[c]` (quantos literais estão satisfeitos em cada cláusula). Ao propor flipar o bit `idx`, inspecionamos apenas ~16 cláusulas (~3 $\mu$s/passo $\Rightarrow$ **60.000 passos em ~0,20s**!).
- **GRANDE ACHADO CIENTÍFICO — Clamping Condicional + $\tau_{\text{init}} = 15{,}0$:**
  - **Sem *clamping* das pistas R5:** 448 cláusulas R1–R4 esmagam 4 unitárias R5. Qualquer outro dos 287 Sudokus que ignore 2 pistas cria um mínimo local raso ($E=20$) cercado por barreiras de $+60..+120$ (só **1/4 SAT** resolvido!). Fixando as pistas observadas (`fixed_mask`, `clamp_clues=True`), fazemos exatamente a **inferência condicional** $p(\mathbf{x}_{\text{livres}} \mid \mathbf{x}_{\text{pistas}})$ das Boltzmann Machines (e no tabuleiro vazio todas as 64 variáveis ficam livres para geração incondicional $p(\mathbf{x})$).
  - **Temperatura $\tau_{\text{init}}$ relativa a $\lambda = 10{,}0$:** em $\tau_{\text{init}} = 5{,}0$, $e^{-10/5} = 0{,}135$ congela a cadeia cedo demais (`1/4` resolvido); elevando para `tau_init = 15.0` em `solve()` (preservando default `5.0` em `sample()` por compatibilidade com `_grader.py`), $e^{-10/15} \approx 0{,}513$ permite exploração ampla, subindo para **4/4 SAT em 5–134 ms** e **26/26 SAT (100%) no benchmark de 30 tabuleiros**!

### 4.4 Parte 3 — MaxSAT Repair (`sudoku/maxsat_repair.py`): 3 Heurísticas e 2 Regimes
- **Hard vs. Soft Clauses (Orvalho, Alenyà & Manyà, 2026):** R1–R4 (448 cláusulas) são *hard clauses* (imutáveis); pistas R5 são *soft clauses* (relaxáveis se houver inconsistência).
- **3 Heurísticas obrigatórias:**
  - `degree` (Morris, 1993; Dechter, 2003): escolhe as $k$ células que aparecem no maior número de cláusulas violadas (desempate determinístico por `(r, c)`).
  - `random` (Selman, Kautz & Cohen, 1994): escolhe $k$ células aleatórias sem reposição entre as violadas.
  - `greedy` (Cai & Lei, 2020): testa zerar cada célula candidata (`work_b[r-1][c-1] = 0`) e escolhe as $k$ com menor contagem resultante `v_after`.
- **Armadilha resolvida em `heuristic_greedy`:** `_eval_literal` do template retorna `0` sempre que `cell == 0`, **mesmo para literais negativos (`sign == -1`)**. Assim, zerar qualquer célula aumenta `count_violations` acima de `v_before` (quebrando R1a + 6 cláusulas R1b da célula). Mantivemos `_eval_literal` intacto para `_grader.py` e nunca inicializamos o melhor escore com `v_before`: minimizamos `(v_after, -deg[cell], r, c)`, o que continua distinguindo células duplicadas (menor aumento líquido) de células únicas/pistas R5!
- **Arquitetura em 2 Regimes de `repair()`:**
  - **Regime A (Mínimo local em tabuleiro SAT):** se a heurística escolhe células livres, preserva 100% das pistas R5 e libera as células escolhidas + suas vizinhas livres nas mesmas cláusulas violadas (`conflict_neighbors`), usando conjunto tabu `freed_non_clues` para não repetir ciclos.
  - **Regime B (Tabuleiro UNSAT ou estagnação):** se a heurística escolhe uma pista R5 ativa ou `n_viol` não diminui no refinamento parcial, relaxa a pista R5 em `base_board`, reconstrói `active_clauses = _active_kb(hard_clauses, orig_board, relaxed_clues)` e re-invoca o solver.

---

## 5. Todos os Resultados Experimentais Reais (`data/benchmark_30.csv`, 30 Tabuleiros)

### 5.1 Composição Validada via `Minisat22`
- **Fáceis (`0..9`):** 10 SAT solução única (4–8 pistas, 3–7 *naked singles* iniciais; inclui Boards 0 e 1 de `sample_boards.csv`).
- **Médios (`10..19`):** 9 SAT solução única (4–5 pistas) + **1 UNSAT sutil** (Board 10 = Board 2 de `sample_boards.csv`).
- **Difíceis (`20..29`):** 4 SAT minimais de 4 pistas (únicas) + **3 SAT multi-solução** (2–3 soluções; inclui Board 24 = Board 5 de `sample_boards.csv`) + **3 UNSAT sutis** (0 conflitos diretos, relaxáveis com 1 pista; inclui Board 27 = Board 4 de `sample_boards.csv`).
- **Total:** **26 SAT (23 únicos + 3 multi-solução) + 4 UNSAT sutis**.

### 5.2 Tabelas 2.1, 2.2 e 2.3 — Métodos Principais (`seed=0`, `timeout=120s`)

| Método | Fácil (10 SAT) | Médio (9 SAT / 1 UNSAT) | Difícil (7 SAT / 3 UNSAT) | Total (30) | Tempo Médio (s) | Viol. Resid. | Reparos Méd. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LTN** | 9/10 (12,38s) | 5/10 (37,77s) | 5/10 (37,53s) | **19/30 (63,3%)** | 29,229 | 3,00 | 0,00 |
| **LBM** | **10/10 (0,013s)** | 9/10 (0,074s) | 7/10 (0,209s) | **26/30 (86,7% — 100% SAT)** | **0,099** | 0,60 | 0,00 |
| **LTN + MaxSAT(`degree`)** | 9/10 (19,77s) | 6/10 (66,70s) | 6/10 (63,88s) | **21/30 (70,0%)** | 50,119 | 2,33 | 3,07 |
| **LBM + MaxSAT(`degree`)** | **10/10 (0,013s)** | **10/10 (0,087s)** | **10/10 (0,277s)** | **30/30 (100,0%)** | **0,126** | **0,00** | **0,20** |

### 5.3 Tabela 2.4 — Heurísticas MaxSAT (`degree` vs. `random` vs. `greedy`)

| Solver + Heurística | Resolvidos (30) | Reparos Médios *(nos acionados)* | Pistas Relaxadas *(nos acionados)* | Tempo Médio (s) *(nos acionados)* |
| :--- | :---: | :---: | :---: | :---: |
| **LBM + `degree`** | **30 / 30** | **0,20** *(1,50)* | 0,17 *(1,25)* | **0,126** *(0,599)* |
| LBM + `random` | 30 / 30 | 0,23 *(1,75)* | 0,17 *(1,25)* | 0,144 *(0,737)* |
| LBM + `greedy` | 30 / 30 | 0,30 *(2,25)* | 0,17 *(1,25)* | 0,172 *(0,946)* |
| LTN + `degree` | 21 / 30 | 3,07 *(8,36)* | 1,47 *(4,00)* | 50,119 *(124,28)* |
| LTN + `random` | 21 / 30 | 3,07 *(8,36)* | 1,47 *(4,00)* | 49,974 *(123,89)* |
| LTN + `greedy` | 20 / 30 | 3,37 *(9,18)* | 1,57 *(4,27)* | 51,385 *(127,74)* |

- **Por que `degree` venceu?** Ataca imediatamente a pista inconsistente (*hub* de maior grau de conflito). `greedy` gasta 1 iteração extra em tabuleiros UNSAT porque zerar uma pista R5 adiciona uma penalidade R5 imediata em `count_violations`, levando-o a tentar primeiro uma célula livre. Comparada ao oráculo ótimo `RC2` (exatamente 4 pistas relaxadas = `1,00`/UNSAT), a LBM+MaxSAT relaxou apenas 5 pistas (`1,25`/UNSAT).

### 5.4 Comparação Direta Par a Par LTN × LBM (As 5 Perguntas Obrigatórias de §3.1)

1. **Q1 — Solução idêntica? (`seed=0`):**
   - `18/30` tabuleiros idênticos (`cells_diff = 0`).
   - **Destaque — Board 24 (`hard`, 2 soluções válidas):** LTN e LBM **ambos resolveram com 0 violações**, porém encontraram as **duas soluções válidas distintas, diferindo em todas as 12 células livres (`cells_diff = 12`)**!
   - Nos 7 casos resolvidos só pela LBM, diferiram em 4–6 células; nos 4 UNSAT, em 1–6 células.
2. **Q2 — Qual convergiu primeiro? Efeito da dificuldade (média 3 sementes):**
   - **LBM venceu em 30/30 (100%)**:
     - `easy`: LBM `0,018s` vs LTN `9,862s` (**533× mais rápida**; `950×` em `seed=0`)
     - `medium`: LBM `0,110s` vs LTN `35,959s` (**328× mais rápida**; `508×` em `seed=0`)
     - `hard`: LBM `0,196s` vs LTN `42,642s` (**218× mais rápida**; `180×` em `seed=0`)
   - Global `seed=0`: `0,099s` vs `29,229s` (**296× mais rápida**).
3. **Q3 — Estabilidade em 3 sementes (`seeds = 0, 1, 2` — 90 runs por método):**
   - **LTN:** resolvidos `19 / 17 / 21`; solução variou em **`19/30` tabuleiros**; variância média de tempo intra-tabuleiro = **`423,66 s²`** (global `909,71 s²`); variância de violações intra-tabuleiro = `7,29` (global `19,48`).
   - **LBM:** resolvidos `26 / 24 / 25`; solução variou em **`10/30` tabuleiros** (3 multi-solução + 4 UNSAT + raros mínimos locais); variância média de tempo intra-tabuleiro = **`0,0063 s²`** (**67.158× menor que LTN!**; global `0,0223 s²`); variância de violações intra-tabuleiro = `9,10` (global `17,99`).
4. **Q4 — Qualidade e Matriz de Concordância 2×2 (`seed=0`):**
   - Todos os 19 casos resolvidos por ambos têm `0` violações (qualidade idêntica).
   - Matriz 2×2: **`Ambos resolvem = 19`**, **`Só LTN = 0`**, **`Só LBM = 7`** (mínimos locais do LTN em SAT), **`Ambos falham = 4`** (os 4 UNSAT).
5. **Q5 — Padrão de Erro por Regra (R1–R5, acumulado em 90 runs / 3 sementes):**
   - **LTN (33 falhas):** **`R1 = 0 (0,0%)`**, `R2 = 98 (37,1%)`, `R3 = 84 (31,8%)`, `R4 = 82 (31,1%)`, `R5 = 0`. O `argmax` na extração impõe 1 dígito por célula, zerando R1 sinteticamente e descarregando conflitos uniformemente em R2/R3/R4.
   - **LBM (15 falhas, vetor bruto $\mathbf{x} \in \{0,1\}^{64}$):** **`R1 = 10 (15,2%)`**, `R2 = 14 (21,2%)`, `R3 = 38 (57,6%)`, `R4 = 4 (6,1%)`, `R5 = 0` (e no tabuleiro extraído com `0` preservado: `R1=21, R2=28, R3=54, R4=20, R5=0`). Como a LBM amostra diretamente sobre os 64 bits booleanos, diante de um UNSAT é energeticamente mais barato deixar uma célula com 0 bits ativos (quebrando R1) do que colocar um dígito conflituoso que quebra linha, coluna e bloco ao mesmo tempo!

### 5.5 Geração a partir do Tabuleiro Vazio (LBM — Q10)
- **Com `n_restarts=1`, 20 amostras (`seed=0..19`):** **17/20 válidos (`16` grades distintas)** em **`0,52s` total** (`25,3 ms`/grade, média `5.149` passos).
- **Com `n_restarts=3`, 20 amostras (Semana 2):** **20/20 válidos (`19` grades distintas = 95% diversidade)** em **`0,51s`**.

### 5.6 Os 4 Traces Completos de Resolução (§4 de `ANALISE.md`)
1. **Caso 1 — Board 10 (`medium`, UNSAT) com LBM + MaxSAT(`degree`), 1 reparo (`0,455s`):** Chamada 0 cai de $E=360 \to 60$ (6 viol: `R1=1, R2=3, R3=1, R4=1`). `degree` relaxa pista `(4,3)`. Chamada 1 converge em `3.053` passos ($E=370 \to 0$).
2. **Caso 2 — Board 27 (`hard`, UNSAT) com LBM + MaxSAT(`greedy`), 2 reparos (`0,706s`):** Chamada 0 estagna em $E=40$ (`R3=4`). Em `iter=0`, `greedy` reseta célula livre `(2,3)` (Regime A). Chamada 1 estagna em 4 viol $\to$ Regime B relaxa pista `(1,4)`. Chamada 2 converge em `1.733` passos ($E=0$).
3. **Caso 3 — Board 10 (`medium`, UNSAT) com LTN + MaxSAT(`degree`), 1 reparo (`53,69s`):** Chamada 0 atinge platô em `2000` iters (`sat: 0,7329 -> 0,8826`, `loss: 9,7045 -> 0,1446`, 8 viol, `R1=0`). `degree` relaxa pista `(2,1)`. Chamada 1 converge em apenas **`200` iterações** (`n_viol=0`).
4. **Caso 4 — Board 20 (`hard`, SAT minimal 4 pistas) com LTN + MaxSAT(`degree`), 3 reparos (`143,17s`):** Chamada 0 estagna em 12 viol (`sat=0,8944`) $\to$ reseta `(1,1)` $\to$ Chamada 1 reduz para 6 viol $\to$ reseta `(2,2)` $\to$ Chamada 2 volta a 12 viol (estagnação) $\to$ relaxa `(2,3)` $\to$ Chamada 3 converge em apenas `100` iterações!

---

## 6. Os 3 Bônus da Prova Final (+25 Pontos na PF)

### Bônus 1 (+10 PF) — Sudoku 9×9 Completo (`sudoku_9x9/`)
- **Escala:** **729 variáveis booleanas** ($9^3$) e exatamente **11.988 cláusulas base** ($4 \times [81 + 81 \times 36] = 4 \times 2.997$) + $p$ pistas R5.
- **LTN 9×9 (`sudoku_9x9/ltn_solver.py`):** *Product Real Logic* vetorizada diretamente em PyTorch `(9,9,9)`.
- **LBM 9×9 (`sudoku_9x9/lbm_solver.py`):** suporta `bitflip` $O(1)$ (~36 cláusulas/bit) e **`block_swap`** intra-bloco 3×3 (Lewis, 2007), mantendo $R_1=R_4=R_5=0$ com contagem exata de $R_2+R_3$ e validação final em $E_{\text{LBM}}(\mathbf{x})$ de 729 bits.
- **MaxSAT 9×9 (`sudoku_9x9/maxsat_repair.py`):** 3 heurísticas + oráculo exato `RC2`.
- **Resultados reais (`python -m sudoku_9x9.benchmark_9x9`):**
  - `easy_45` (65 pistas, SAT): LTN **OK (`3,74s`, 25 iters)** | LBM **OK (`0,05s`, 37 passos)** | RC2 `0,089s`.
  - `classic_30` (30 pistas, clássico SAT): LTN falhou (`32` viol, `14,01s`) | **LBM OK (`0,29s`, 17.700 passos)** | RC2 `0,051s`.
  - `unsat_31` (31 pistas, UNSAT sutil em `(1,3)` sem conflito direto): **LBM + MaxSAT(`degree`) OK em 1 reparo (`relaxed=[(1,3)]`, `2,72s`)**, igualando o oráculo `RC2` (`cost=1 [(1,3)]`, `0,022s`)!
  - **Geração 9×9 do tabuleiro vazio (LBM):** grade 9×9 100% válida gerada em **`0,26s`**!

### Bônus 2 (+10 PF) — Estratégias Extras de Raciocínio (`sudoku/extra_strategies.py`)
1. **Ablação Fuzzy no LTN (6 instâncias SAT, 600 iters):** `product_pmean` = **0/6** $\to$ `product_probsum` = **5/6** (`312,5` iters) $\to$ `lukasiewicz` = **5/6** (`404,2` iters) $\to$ **`product_orluk` = 6/6 (100%, `362,5` iters)**!
2. **LBM `Block-Gibbs` por célula (incremental):** **22/26 SAT (84,6%)** em **`106,2 ms`** médios (mantém `R1=0` estruturalmente).
3. **LBM `Parallel Tempering` (8 réplicas MCMC, $T \in [0{,}3 .. 15{,}0]$):** **8/26 SAT** em **`477,9 ms`** (demonstra que, em degraus discretos $\Delta E = \pm 10$, SA geométrico atravessa $T_c \approx 3{,}5$ com muito mais eficiência que réplicas fixas).
4. **Oráculo Exato Partial MaxSAT (`RC2` / WCNF):** **30/30 (100%) em `2,23 ms`** (prova mínimo exato de 4 relaxamentos nos 30 tabuleiros).
5. **Híbrido NeSy `AC-3 + LBM + RC2`:** **30/30 (100%) em `3,32 ms`** (AC-3 resolve os 23 únicos simbolicamente com 0 passos LBM, detecta os 4 UNSAT em $<0{,}1\text{ ms}$ acionando `RC2`, e chama LBM só nos 3 multi-solução).

### Bônus 3 (+5 PF) — Relatório Técnico SBC (`relatorio.pdf`)
- **Exatamente 5 páginas** (limite $\le 6$), na raiz do repositório, formato acadêmico SBC com *Resumo*, *Abstract*, 3 tabelas *booktabs*, Figura 1 vetorial (SVG) comparando taxa de resolução e padrão de erro R1–R4, traces e 10 referências SBC.

---

## 7. Comandos de Instalação, Testes e Demos ao Vivo

```bash
# Instalação limpa
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Rodar TODOS os 40 testes automatizados (Semanas 1-3 + Bônus 1-2)
python -m pytest -v

# Demos rápidas para a apresentação (5-10s cada!)
python -m sudoku.lbm_solver              # Demo #1 (Apresentador 1): LBM + geração do vazio
python -m sudoku_9x9.benchmark_9x9       # Demo #2 (Apresentador 2): Sudoku 9x9 + geração 9x9 do vazio

# Reprodução dos experimentos principais e Bônus 2
python -m sudoku.experiments --benchmark data/sample_boards.csv --out out.csv --methods ltn lbm ltn+maxsat lbm+maxsat
python -m sudoku.experiments --benchmark data/benchmark_30.csv --out data/results_benchmark_30.csv --full-protocol-dir data/protocol --seed 0
python -m sudoku.extra_strategies
```

---

## 8. Roteiro da Apresentação (Dividido em 2 Apresentadores) e Banco de Defesa

Detalhes completos (com falas prontas slide a slide) em `docs/ROTEIRO_APRESENTACAO.md` e `docs/ROTEIRO_APRESENTACAO.pdf`:
- **Apresentador 1 (Slides 1–6 | 6 min):** Motivação NeSy $\to$ KB (64 vars, 448+$p$, 288 modelos `Minisat22`) $\to$ LTN e achado `AggregProbSum` vs `AggregPMean` $\to$ LBM generativa ($E_{\text{LBM}}$, $p(\mathbf{x})$) $\to$ $\Delta E$ $O(1)$ + *clamping* + $\tau_{\text{init}}=15$ $\to$ Demo #1 geração do vazio (20/20 em `0,51s`).
- **Apresentador 2 (Slides 7–12 | 6 min):** MaxSAT (hard/soft, 2 regimes, `degree`/`random`/`greedy`, pegadinha `_eval_literal(0)==0`) $\to$ Benchmark 30 tabuleiros + Tabelas 2.1–2.4 (`degree` campeã) $\to$ Comparação par a par LTN × LBM (Figura 1, Board 24 `12` células diferentes, 296×, variância 67.000× menor, matriz 2×2, **`R1=0%` vs `R1=15,2%`**) $\to$ Traces Board 10 e Board 27 $\to$ Os 3 Bônus PF (`9×9`, extras, SBC) + Demo #2 $\to$ Conclusão (40/40 testes).

### 10 Perguntas Difíceis da Banca (e Respostas Curtas)
1. **Por que não deduplicar R4b contra R2b/R3b?** Mantém exatamente 112 cláusulas/regra (448 base), contrato do enunciado/`_grader.py` e auditoria limpa por bloco R4.
2. **Por que o LTN padrão falhava antes do `AggregProbSum`?** `AggregPMean(p=2)` dá `0,50` em `[1,0,0,0]` e `0,707` em `[1,1,0,0]`, brigando com `at_most`. `AggregProbSum` (e `AggregOrLuk`) atingem `1,0` em *one-hot* sem premiar duplicatas.
3. **Por que a LBM é generativa e o LTN não?** A LBM define explicitamente $p(\mathbf{x}) = \frac{1}{Z} e^{-E_{\text{LBM}}(\mathbf{x})}$ sobre as soluções ($E=0$); amostrar gera novas grades válidas do vazio. O LTN faz otimização determinística de um tensor por gradiente.
4. **Como o SA da LBM rodou ~300× mais rápido que o LTN?** Índice invertido $O(1)$: cada bit toca só 16–17 cláusulas (~3 $\mu$s/passo vs ~32 ms/iteração da grafo-diferenciação `LTNtorch`), com precisão verificada $<10^{-12}$.
5. **Por que fixar (*clamp*) R5 e usar $\tau_{\text{init}}=15$ na LBM?** Sem *clamping*, 448 cláusulas R1–R4 dominam 4 pistas R5 (mínimos locais com $E=20$, só 1/4 SAT); *clamping* faz inferência condicional $p(\mathbf{x}_{\text{livres}} \mid \mathbf{x}_{\text{pistas}})$ e $\tau_{\text{init}}=15$ dá $e^{-10/15}\approx 0{,}51$ contra $0{,}135$ em $\tau=5$.
6. **Como lidaram com `_eval_literal(0)==0` em `heuristic_greedy`?** Mantivemos `_eval_literal` intacto para `_grader.py` e nunca inicializamos o melhor valor com `v_before`: minimizamos `(v_after, -deg[cell], r, c)`, que ainda separa estritamente células conflituosas das demais.
7. **Por que `degree` venceu `greedy` e `random`?** `degree` mira o nó-*hub* de conflito em $O(|V|)$; `greedy` evita inicialmente a penalidade R5 de zerar uma pista e gasta 1 iteração extra em célula livre antes de relaxar.
8. **Por que `LTN+MaxSAT` só subiu de 19 para 21/30?** Pelo orçamento de `timeout=120s`: cada falha de 2000 iters do LTN custa ~66s, cabendo só 1 reparo antes do corte (sem timeout, o Caso 4 resgata em 3 reparos / 143s). Na LBM (~0,08s), cabem todos os 10 reparos em $<1\text{s}$.
9. **O que o contraste `R1=0%` (LTN) vs `R1=15,2%` (LBM) revela?** No LTN, `argmax` pós-discretiza forçando 1 dígito/célula; na LBM, amostragem direta sobre 64 bits descobre que deixar 1 célula vazia em UNSAT reduz a energia global.
10. **Por que `Parallel Tempering` acertou menos (8/26) que SA (26/26) na LBM?** Com degraus discretos altos ($\Delta E = \pm 10$), réplicas a temperaturas fixas trocam pouco na transição de fase $T_c \approx 3{,}5$, enquanto o resfriamento contínuo do SA atravessa $T_c$ suavemente.

---

## 9. Prompts Prontos para os Colegas Usarem no Antigravity / ChatGPT / Claude

> **Prompt 1 — Entender o relatório inteiro do zero:**  
> *"Leia este arquivo de contexto e o repositório https://github.com/YgtrZzz/Trabalho-3-FIA-Sudoku-NeSy-AI. Me explique de forma bem didática (como se eu fosse apresentar amanhã) a diferença entre LTN, LBM e MaxSAT no nosso projeto e quais foram os 3 maiores achados científicos que descobrimos."*

> **Prompt 2 — Estudar a minha seção de `docs/ANALISE.md`:**  
> *"Sou [André / Sofia / Tiago / Ygor] da equipe. Com base neste guia e no `docs/ANALISE.md` do repositório, faça um resumo direto dos pontos-chave da minha seção e crie 5 perguntas difíceis que o Prof. Edjard Mota poderia fazer sobre ela, corrigindo minhas respostas."*

> **Prompt 3 — Ensaiar a apresentação (Apresentador 1 ou 2):**  
> *"Vou ser o Apresentador [1 ou 2] usando o roteiro em `docs/ROTEIRO_APRESENTACAO.md`. Simule a banca do Prof. Edjard Mota: primeiro me ajude a revisar meus 6 slides em 6 minutos, depois faça 5 perguntas técnicas surpresa uma de cada vez e dê feedback nas minhas respostas."*

> **Prompt 4 — Entender um módulo do código linha por linha:**  
> *"Explique passo a passo como funciona o arquivo `sudoku/[kb|ltn_solver|lbm_solver|maxsat_repair|experiments|extra_strategies].py` (ou `sudoku_9x9/lbm_solver.py`) e por que cada decisão de engenharia foi tomada."*
