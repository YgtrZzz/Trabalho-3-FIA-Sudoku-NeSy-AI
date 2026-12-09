# Guia Didático Completo — Semana 2 (LBM, Amostragem Generativa e MaxSAT Repair)

> **Disciplina:** Fundamentos de Inteligência Artificial (IA Neuro-Simbólica) — **Prof. Edjard Mota** (ICOMP/UFAM)  
> **Projeto:** Trabalho 3 — *Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT*  
> **Repositório:** https://github.com/YgtrZzz/Trabalho-3-FIA-Sudoku-NeSy-AI  
> **Equipe:** Ygor Gutierrz Pereira, André Silveira Cavalcanti, Sofia Cavalcante Braga, Tiago Gil de Brito, Gilson Martins Almeida  
> **Objetivo deste documento:** explicar de forma clara, intuitiva e rigorosa **tudo o que foi construído na Semana 2** — a *Logical Boltzmann Machine* (LBM) com Simulated Annealing incremental $O(1)$, o experimento generativo a partir do vazio e o laço simbólico de reparo *MaxSAT* com **todas as 3 heurísticas obrigatórias** (`degree`, `random`, `greedy`) — além dos achados científicos, decisões de engenharia e guia de defesa para a apresentação.

---

## 1. Visão Geral: Onde a Semana 2 se Encaixa no Trabalho

Na Semana 1 construímos a **Base de Conhecimento CNF** (`448 + p` cláusulas, provada via `Minisat22` com exatamente 288 modelos) e o primeiro paradigma de raciocínio (**LTN — diferenciação**). Na **Semana 2**, completamos os outros **dois paradigmas de raciocínio** do ciclo NeSy AI — adiantando inclusive **todas as 3 heurísticas do MaxSAT** (originalmente previstas para fechar na Semana 3):

```mermaid
flowchart LR
    KB["KB CNF (448 + p clausulas) - S1 OK"] --> LTN["Parte 1: LTN (Diferenciacao) - S1 OK"]
    KB --> LBM["Parte 2: LBM (Amostragem / SA O(1)) - S2 OK"]
    LBM --> GEN["Geracao do Vazio: 20/20 validos (19 unicos)"]
    LTN --> MS["Parte 3: MaxSAT Repair (degree, random, greedy) - S2 OK"]
    LBM --> MS
    MS --> EXP["Semana 3: Benchmark 30 boards + ANALISE.md + 3 Bonus PF"]
```

### Inventário de Entregas da Semana 2

| Módulo / Arquivo | Papel na Semana 2 | Verificação |
| :--- | :--- | :--- |
| [lbm_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py) | Implementa `LogicalBoltzmannMachine`, energia $E_{\text{LBM}}$, SA com $\Delta E$ incremental $O(1)$, clamping condicional e `board_to_state`/`state_to_board` | **4/4 SAT resolvidos (5–134 ms)** + **20/20 gerados do vazio (19 únicos)** |
| [maxsat_repair.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py) | Implementa `heuristic_degree`, `heuristic_random`, `heuristic_greedy` e o laço `repair()` em dois regimes (mínimo local + UNSAT) | **Boards 2 e 4 UNSAT resolvidos** com LBM e LTN |
| [test_week2.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week2.py) | 15 testes automatizados (energia exata, prova numérica do $\Delta E$, geração do vazio, 3 heurísticas, UNSAT e escape de mínimo local) | **15/15 passando** (**26/26 total** com Semana 1) |
| [GEMINI.md](file:///c:/Users/ygorg/3_trabalho_FIA/GEMINI.md) | Atualizado com URL do repositório e achados da Semana 2 | Memória ativa atualizada |

---

## 2. Módulo 1 — Logical Boltzmann Machines ([lbm_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py))

### 2.1 Por que a LBM é um Modelo Generativo?
Para entender a **Logical Boltzmann Machine (LBM)** (Tran, Mota & d'Avila Garcez, 2026), partimos de sua ancestral direta: a **Restricted Boltzmann Machine (RBM)** (Hinton, 2002).

Uma RBM é um modelo **baseado em energia** que define uma distribuição de probabilidade sobre configurações binárias $\mathbf{x}$ (e unidades ocultas $\mathbf{h}$):

$$p(\mathbf{x}, \mathbf{h}) = \frac{1}{Z} e^{-E(\mathbf{x}, \mathbf{h})}$$

onde $Z = \sum_{\mathbf{x}, \mathbf{h}} e^{-E(\mathbf{x}, \mathbf{h})}$ é a função de partição. **Estados de menor energia recebem maior probabilidade.** Quando amostramos dessa distribuição, a máquina *gera* dados compatíveis com a estrutura aprendida — por isso RBMs são modelos **generativos**.

A **LBM** estende essa ideia para **lógica proposicional**: em vez de apenas aprender pesos de correlação em dados, traduzimos diretamente cada cláusula $C_i$ da KB em um termo de penalidade de energia não-negativo $\phi_i(\mathbf{x}) \ge 0$:

$$\phi_i(\mathbf{x}) = \prod_{\ell \in C_i} \bigl(1 - \mathrm{val}_{\mathbf{x}}(\ell)\bigr), \qquad E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_{i=1}^{M} \phi_i(\mathbf{x})$$

onde, para um literal $\ell = (v, s)$ sobre a variável $x_v \in \{0, 1\}$ (ou $[0, 1]$):
- se $s = +1$ (literal positivo $x_v$): $\mathrm{val}_{\mathbf{x}}(\ell) = x_v \implies 1 - \mathrm{val}_{\mathbf{x}}(\ell) = 1 - x_v$;
- se $s = -1$ (literal negativo $\neg x_v$): $\mathrm{val}_{\mathbf{x}}(\ell) = 1 - x_v \implies 1 - \mathrm{val}_{\mathbf{x}}(\ell) = x_v$.

**Propriedade fundamental (equivalência entre SAT e mínimo global de energia):**
- Se **pelo menos um** literal $\ell \in C_i$ for verdadeiro ($\mathrm{val}_{\mathbf{x}}(\ell) = 1$), então o fator $(1 - 1) = 0$ zera todo o produto $\implies \phi_i(\mathbf{x}) = 0$.
- Se **todos** os literais de $C_i$ forem falsos ($\mathrm{val}_{\mathbf{x}}(\ell) = 0$), então $\phi_i(\mathbf{x}) = \prod 1 = 1$, somando $+\lambda$ à energia.
- Logo, **$E_{\text{LBM}}(\mathbf{x}) = 0 \iff \mathbf{x}$ satisfaz todas as cláusulas da KB!**

A distribuição de Boltzmann induzida pela lógica é:

$$p(\mathbf{x}) = \frac{1}{Z} e^{-E_{\text{LBM}}(\mathbf{x})}$$

Como $E_{\text{LBM}}(\mathbf{x}) = 0$ apenas nos Sudokus válidos (e $E_{\text{LBM}}(\mathbf{x}) \ge \lambda$ em qualquer configuração inválida), a distribuição concentra sua massa de probabilidade exatamente sobre o conjunto de soluções da KB. **Amostrar dessa distribuição significa gerar soluções válidas** — inclusive partindo de um tabuleiro completamente vazio!

### 2.2 Exemplo Numérico Concreto da Função de Energia
Considere $\lambda = 10{,}0$ e um tabuleiro 4×4 válido convertido para vetor binário $\mathbf{x} \in \{0, 1\}^{64}$ via [`board_to_state`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py#L335-L352) com `noise=0.0`:
- Todas as $448 + 16 = 464$ cláusulas têm $\phi_i(\mathbf{x}) = 0 \implies E_{\text{LBM}}(\mathbf{x}) = \mathbf{0{,}0}$ e `n_violations = 0`.
- Se fliparmos **apenas um único bit ativo** (desligando $x_{1,1,1}$ de `1` para `0`), deixamos a célula $(1,1)$ vazia e violamos exatamente 5 cláusulas (`R1a`, `R2a`, `R3a`, `R4a` e `R5`) $\implies$ `n_violations = 5` e $E_{\text{LBM}}(\mathbf{x}) = 10 \times 5 = \mathbf{50{,}0}$.
- A fórmula [`clause_violation`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py#L49-L61) funciona também para entradas contínuas: para $\mathbf{x} = (0{,}5, \dots, 0{,}5)$, uma cláusula de tamanho 4 (`R1a`) tem $\phi_i = (1 - 0{,}5)^4 = 0{,}0625$ e uma binária (`R1b`) tem $\phi_i = (1 - 0{,}5)^2 = 0{,}25$ (ambos verificados em [`test_lbm_precompute_energy_and_violations_exact`](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week2.py#L55-L78)).

### 2.3 Inferência por Simulated Annealing (Metropolis-Hastings) e Otimização Incremental $O(1)$

Para encontrar estados de energia mínima $E_{\text{LBM}}(\mathbf{x}) = 0$ no espaço discreto $\{0, 1\}^{64}$ ($2^{64} \approx 1{,}8 \times 10^{19}$ configurações!), usamos **Simulated Annealing (SA)** em [`sample`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py#L115-L215):

```mermaid
flowchart TD
    INIT["Estado inicial x (64 bits) + sat_counts[c] + tau = tau_init"] --> PICK["Sorteia 1 bit livre i"]
    PICK --> DE["Calcula Delta-E O(1) apenas nas ~16 clausulas incidentes a i"]
    DE --> CHK{"Delta-E <= 0 ou rand < exp(-Delta-E / tau)?"}
    CHK -->|Sim| ACC["Aceita flip: x[i] = 1 - x[i], atualiza sat_counts e cur_viol"]
    CHK -->|Nao| REJ["Mantem estado atual x"]
    ACC --> BEST["Se cur_viol < best_viol: atualiza best_x"]
    BEST --> DONE{"cur_viol == 0?"}
    DONE -->|Sim| END["Parada antecipada: solucao exata E = 0!"]
    DONE -->|Nao| COOL["Resfriamento geometrico: tau = max(tau_final, rho * tau)"]
    REJ --> COOL
    COOL --> PICK
```

#### Como conseguimos aceleração de ~100× com exatidão matemática?
Uma implementação ingênua que chamasse `energy(x')` percorrendo todas as ~452 cláusulas a cada passo faria $60.000 \times 452 \approx 27$ milhões de avaliações de cláusula por tabuleiro (vários segundos em Python puro).

Observamos que, no Sudoku 4×4, **cada variável $x_{r,c,k}$ aparece em apenas 16 ou 17 cláusulas** (4 em R1, 4 em R2, 4 em R3, 4 em R4 e no máximo 1 em R5). Portanto:
1. No construtor [`__init__`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py#L32-L40), pré-computamos o **índice invertido** `self._var_to_clauses[idx0]`, mapeando cada variável `0..63` à pequena lista de pares `(clause_id, sign)` em que ela ocorre.
2. Mantemos um vetor `sat_counts[c]` contando quantos literais estão atualmente satisfeitos em cada cláusula `c`. Uma cláusula está violada **se e somente se** `sat_counts[c] == 0`.
3. Ao propor o flip de um bit `idx`, percorremos apenas as ~16 cláusulas incidentes:
   - Se um literal era verdadeiro e passa a falso, `sat_counts[c]` cai em 1 — se era `1`, a cláusula passa a violada (`delta_viol += 1`).
   - Se era falso e passa a verdadeiro, `sat_counts[c]` sobe em 1 — se era `0`, a cláusula deixa de ser violada (`delta_viol -= 1`).
4. Assim, $\Delta E = \lambda \cdot \Delta_{\text{viol}}$ é obtido em tempo **$O(1)$** (cerca de 3 microssegundos por passo: **60.000 passos em ~0,20s!**), e o teste [`test_lbm_incremental_delta_energy_matches_full_energy`](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week2.py#L81-L96) comprova que a energia incremental coincide com `energy(x)` completo até precisão $< 10^{-12}$.

### 2.4 O Grande Achado Científico da Semana 2: Clamping Condicional e Escala de Temperatura

Assim como o `AggregProbSum` na Semana 1, a calibração experimental da LBM revelou **dois fenômenos físicos/probabilísticos decisivos** na paisagem de energia do Sudoku:

1. **Problema 1 — Sem fixar (*clamp*) as pistas observadas R5:**
   Na KB, existem **448 cláusulas** para R1–R4 contra apenas **4 cláusulas unitárias** para R5 (todas com o mesmo peso $\lambda = 10$). Se permitirmos que o SA flipe livremente os bits das células pré-preenchidas, qualquer um dos outros 287 Sudokus válidos que concorde com 2 pistas e discorde das outras 2 tem energia $E = 20{,}0$ (`R1=R2=R3=R4=0, R5=2`) — um **mínimo local profundo** cercado por uma barreira de energia de $+60$ a $+120$ (pois alterar uma pista dentro de um Sudoku completo quebra linha, coluna, bloco e célula simultaneamente!). Resultado empírico sem *clamping*: apenas **1/4** dos tabuleiros SAT de `sample_boards.csv` era resolvido!
   - **Solução fundamentada na teoria de Boltzmann Machines:** em uma RBM/LBM, resolver um tabuleiro com pistas $T$ equivale a realizar **inferência condicional** $p(\mathbf{x}_{\text{livres}} \mid \mathbf{x}_{\text{pistas}})$, onde as unidades visíveis observadas ficam **fixadas (*clamped*)** via `fixed_mask` ([`solve`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py#L257-L290)). Já em tabuleiro vazio, `fixed_mask` fica toda `False` e todas as 64 unidades ficam livres, realizando **geração incondicional** $p(\mathbf{x})$!

2. **Problema 2 — Escala de temperatura $\tau_{\text{init}}$ relativa a $\lambda = 10{,}0$:**
   Com `lam = 10.0` e `tau_init = 5.0`, uma única violação adicional custa $\Delta E = +10{,}0$, o que produz probabilidade de aceitação $e^{-10/5} = e^{-2} \approx 0{,}135$ já no passo 0 — e abaixo de $\tau = 1{,}0$ (após apenas 35% dos passos do resfriamento geométrico), $e^{-10/1} = 4{,}5 \times 10^{-5}$, congelando a cadeia cedo demais!
   - **Solução:** elevando `tau_init = 15.0` em `solve()` (mantendo `tau_init=5.0` na assinatura padrão de `sample()` por compatibilidade com `_grader.py`), temos $e^{-10/15} \approx 0{,}513$ no início, permitindo exploração ampla antes do resfriamento suave até `tau_final = 0.05`.

#### Comparação Empírica em [sample_boards.csv](file:///c:/Users/ygorg/3_trabalho_FIA/data/sample_boards.csv) (`lam=10.0`, `n_restarts=3`, `n_steps=20_000`, `seed=0`)

| Configuração da LBM | B0 (`easy`) | B1 (`easy`) | B3 (`med`) | B5 (`hard`) | SAT Resolvidos | B2 / B4 (UNSAT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Sem clamping (`tau=5..25`) | Falha (`R5=2..3`) | Falha (`R5=2..3`) | OK (`tau=5`) / Falha | Falha (`R5=2..3`) | **0–1 / 4** | Ignora R5 (`R1..R4=0`) |
| Clamping + `tau_init=5.0` | **OK** (41 ms) | Falha (`R3=4`) | Falha (`R1..R4=1`) | Falha (`R2=4`) | **1 / 4** | Viola R1–R4 |
| **Clamping + `tau_init=15.0` (adotado)** | **OK (4,9 ms)** | **OK (8,6 ms)** | **OK (134,1 ms)** | **OK (7,1 ms)** | **4 / 4 (100%)** | **B2: `R1:1, R2:3, R3:1, R4:1`** / B4: `R3:4` |

> [!IMPORTANT]
> **Contraste crucial para a Seção 3.1 Q5 do `ANALISE.md` (Padrão de Erro LTN × LBM):**
> No Board 2 (UNSAT), a função [`violations_by_rule_state`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py#L78-L98) sobre o vetor binário bruto `x` da LBM registrou **`R1: 1, R2: 3, R3: 1, R4: 1, R5: 0`** — comprovando experimentalmente que, diferente do LTN (onde `argmax` zera R1 no tabuleiro final), a LBM pode deixar uma célula com 0 bits ativos (violando **R1**) para reduzir o número global de conflitos de linha/coluna/bloco! Em [`state_to_board`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py#L355-L376), preservamos `0` quando uma célula livre não tem bit ativo, mantendo esse erro visível na avaliação.

### 2.5 Prova Prática de Generatividade: Amostrando a partir do Tabuleiro Vazio
Rodamos a LBM em um **tabuleiro 4×4 completamente vazio** (0 pistas, apenas as 448 cláusulas R1–R4) com 20 sementes independentes (`seed = 0..19`):
- **Resultado:** **20 / 20 Sudokus 4×4 válidos gerados** em **0,51 segundos no total**, com **19 grades distintas (95% de diversidade)**!
- Exemplos reais gerados do zero pela LBM:

```text
Amostra #1:            Amostra #2:            Amostra #3:
2 1 | 4 3              1 4 | 2 3              2 3 | 1 4
3 4 | 1 2              2 3 | 1 4              1 4 | 3 2
----+----              ----+----              ----+----
1 3 | 2 4              3 1 | 4 2              4 1 | 2 3
4 2 | 3 1              4 2 | 3 1              3 2 | 4 1
```

Isso responde concretamente ao **Objetivo 6** e à **Questão 10 da Seção 3.2 do `ANALISE.md`**: sem nenhuma entrada parcial ou exemplo de treino, a LBM gera soluções autênticas e diversas apenas amostrando da distribuição $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})}$.

---

## 3. Módulo 2 — MaxSAT Repair e as 3 Heurísticas ([maxsat_repair.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py))

### 3.1 Motivação Simbólica: *Hard Clauses* vs. *Soft Clauses*
O **MaxSAT (Maximum Satisfiability)** é a versão de otimização do SAT: quando uma atribuição (ou um tabuleiro inteiro) não consegue satisfazer todas as cláusulas simultaneamente, buscamos satisfazer o maior número possível de cláusulas respeitando as restrições obrigatórias.

No nosso domínio (inspirado em Orvalho, Alenyà & Manyà, 2026):
- **R1–R4 (448 cláusulas)** são ***hard clauses*** (as leis imutáveis do Sudoku).
- **R5 ($p$ pistas iniciais)** são ***soft clauses*** (se o tabuleiro for inconsistente, algumas pistas precisam ser relaxadas para restaurar a satisfatibilidade).

### 3.2 As 3 Heurísticas Obrigatórias e sua Fundamentação na Literatura

Implementamos as três heurísticas em [maxsat_repair.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py#L76-L169), registradas no dicionário `HEURISTICS`:

| Heurística | Função | Fundamento na Literatura | Como escolhe as $k$ células |
| :--- | :--- | :--- | :--- |
| **`degree`** | [`heuristic_degree`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py#L76-L90) | Grau de restrição em CSP / *Breakout Method* (Morris, 1993; Dechter, 2003) | Conta em quantas cláusulas violadas cada célula $(r, c)$ participa e escolhe as $k$ de maior grau (desempate determinístico por $(r, c)$). |
| **`random`** | [`heuristic_random`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py#L93-L114) | *Random Walk* / estratégias de ruído em SLS (Selman, Kautz & Cohen, 1994) | Coleta o conjunto ordenado de células envolvidas nas cláusulas violadas e sorteia $k$ distintas sem reposição (suportando `random.Random` e `np.random.Generator`). |
| **`greedy`** | [`heuristic_greedy`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py#L117-L162) | Seleção gulosa por redução de violações em *SATLike* (Cai & Lei, 2020) | Para cada célula candidata, testa resetar `work_b[r-1][c-1] = 0`, mede `count_violations(work_b, clauses)` e escolhe sequencialmente as $k$ células com menor contagem resultante. |

> [!WARNING]
> **Armadilha técnica superada em `heuristic_greedy` (`_eval_literal` com `cell == 0`):**
> A função auxiliar `_eval_literal` fornecida pelo template ([maxsat_repair.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py#L29-L35)) retorna `0` sempre que `cell == 0` — **inclusive para literais negativos (`sign == -1`)**. Consequentemente, ao testar `work_b[r-1][c-1] = 0`, `count_violations(work_b, clauses)` é **sempre maior** que `v_before` (pois R1a e as 6 cláusulas R1b da célula passam a contar como violadas).
> - **Erro que evitamos:** se tivéssemos inicializado `best_v = v_before`, nenhum candidato melhoraria `best_v` e `heuristic_greedy` retornaria lista vazia!
> - **Por que funciona mesmo mantendo `_eval_literal` intacto:** resetar uma célula **em conflito (duplicada)** preserva `R2a`/`R3a`/`R4a` via sua duplicata e não acrescenta novas violações em `R2b`/`R3b`/`R4b` que já estavam violadas, gerando **estritamente menos violações resultantes** do que resetar uma célula única ou uma pista R5. Inicializando `best_score = None` e minimizando `(v_after, -deg[cell], r, c)`, `heuristic_greedy` identifica com precisão a célula conflituosa!

### 3.3 Arquitetura em Dois Regimes do Laço [`repair()`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py#L206-L390)

Um detalhe crítico revelado pelos nossos experimentos é que o laço MaxSAT precisa funcionar corretamente em **dois cenários estruturalmente opostos**:

```mermaid
flowchart TD
    S["Iteracao it: s = solver_fn(work_board)"] --> V["viol_idx = violated_clauses(s, active_clauses)"]
    V --> Z{"n_viol == 0?"}
    Z -->|Sim| OK["FIM: solved=True, n_repairs=it"]
    Z -->|Nao| H["Heuristica escolhe celulas C (excluindo tabu freed_non_clues)"]
    H --> CL{"C contem pista R5 ativa?"}
    CL -->|Sim| REL["Regime UNSAT: relaxa pista em base_board + atualiza active_clauses"]
    CL -->|Nao| ST{"Refinamento parcial estagnou?"}
    ST -->|Nao| PAR["Regime Minimo Local: mantem celulas consistentes de s, libera C + vizinhas de conflito (preserva R5!)"]
    ST -->|Sim| REL2["Fallback UNSAT: mesma heuristica escolhe pista R5 ativa para relaxar + atualiza active_clauses"]
    REL --> S
    PAR --> S
    REL2 --> S
```

1. **Regime A — Mínimo local em tabuleiro consistente (preserva 100% das pistas R5):**
   Quando o solver falha em células vazias (não-pistas), não queremos destruir pistas válidas do quebra-cabeça! Liberamos as células escolhidas `chosen` **junto com as células não-pista vizinhas nas mesmas cláusulas violadas** (`conflict_neighbors`), mantendo fixo o "esqueleto consistente" de `s` e **todas as pistas R5 originais**. Também mantemos um conjunto tabu `freed_non_clues` para jamais desperdiçar iterações escolhendo a mesma célula repetidamente.
   - *Por que incluir `conflict_neighbors`?* Em nosso diagnóstico com LTN no Board 2, travar 15 células de `s` e liberar apenas 1 célula criava becos sem saída matemáticos onde nenhuma escolha válida cabia na única vaga livre; liberar a vizinhança de conflito permitiu resolver o conflito sem travamentos!
2. **Regime B — Tabuleiro inconsistente / UNSAT (Boards 2 e 4):**
   Se a heurística escolhe diretamente uma pista R5 ativa — ou se o refinamento parcial não reduz `n_viol` (indicando impossibilidade lógica das pistas!) — relaxamos a pista escolhida em `base_board`, adicionamos a `relaxed_clues` e reconstruímos `active_clauses = _active_kb(hard_clauses, orig_board, relaxed_clues)` (removendo apenas aquela *soft clause* R5). Assim, na iteração seguinte, o tabuleiro relaxado torna-se satisfatível e o solver converge com `n_viol == 0`!

### 3.4 Resultados Experimentais e Rastros Reais do MaxSAT

Executando `LBM + MaxSAT` nos dois tabuleiros **UNSAT** de [sample_boards.csv](file:///c:/Users/ygorg/3_trabalho_FIA/data/sample_boards.csv) (`seed=0`, `max_iter=10`):

| Tabuleiro (UNSAT) | Heurística | Resolvido? | Reparos | Pista Relaxada | Rastro `(iter, n_viol, reset_cells)` | Tempo |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Board 2** (`medium`) | `degree` | **Sim** | **1** | `[(4, 3)]` | `(0, 6, [(4,3)])` $\to$ `(1, 0, [])` | 250,0 ms |
| **Board 2** (`medium`) | `random` | **Sim** | **1** | `[(4, 3)]` | `(0, 6, [(4,3)])` $\to$ `(1, 0, [])` | 211,3 ms |
| **Board 2** (`medium`) | `greedy` | **Sim** | **1** | `[(4, 3)]` | `(0, 6, [(4,3)])` $\to$ `(1, 0, [])` | 219,6 ms |
| **Board 4** (`hard`) | `degree` | **Sim** | **1** | `[(1, 4)]` | `(0, 4, [(1,4)])` $\to$ `(1, 0, [])` | 203,2 ms |
| **Board 4** (`hard`) | `random` | **Sim** | **1** | `[(4, 3)]` | `(0, 4, [(4,3)])` $\to$ `(1, 0, [])` | 277,7 ms |
| **Board 4** (`hard`) | `greedy` | **Sim** | **2** | `[(1, 4)]` | `(0, 4, [(2,3)])` $\to$ `(1, 4, [(1,4)])` $\to$ `(2, 0, [])` | 437,5 ms |

**Exemplo de reparo completo no Board 2 (`medium`, UNSAT) — 1 único reparo:**
```text
Entrada UNSAT (4 pistas):          Solução após relaxar pista (4,3)=3 -> 1:
. . | . 1                          2 4 | 3 1
3 . | . .                          3 1 | 2 4
----+----                          ----+----
. 2 | . .                          1 2 | 4 3
. . | 3 .   <- pista (4,3)         4 3 | 1 2   (3 pistas preservadas, viol = 0!)
```
Observe no **Board 4** como as três heurísticas já revelam comportamentos distintos: `degree` mira imediatamente na pista `(1,4)=2` (que bloqueava o dígito `2` na coluna 4 e no Bloco 4) e resolve em 1 reparo; `random` relaxa a pista `(4,3)=4` (também desbloqueando o Bloco 4) em 1 reparo; e `greedy` tenta primeiro reparar a célula livre `(2,3)` (preferindo não tocar em pistas R5), detecta estagnação (`n_viol` continua `4`) e então relaxa `(1,4)` resolvendo no passo 2!

Além disso, validamos também a integração real **`LTN + MaxSAT(degree)`** no Board 2 (UNSAT), confirmando convergência completa com relaxamento de pista e solução final válida!

---

## 4. Suíte de Testes Automatizados ([test_week2.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week2.py))

Criamos **15 testes novos** na Semana 2; combinados com os 11 da Semana 1, temos **26/26 testes passando** (`python -m pytest -v tests/test_week1.py tests/test_week2.py` em 51,46s):

1. `test_lbm_precompute_energy_and_violations_exact`: valida $E = 0$ em tabuleiro válido, $E = 50$ ao desligar 1 bit ativo (5 cláusulas quebradas) e avaliação contínua ($\phi_i = 0{,}0625$ e $0{,}25$ em $x=0{,}5$).
2. `test_lbm_incremental_delta_energy_matches_full_energy`: prova numérica ($<10^{-12}$) entre $\Delta E$ incremental $O(1)$ e `energy(x)` completo.
3. `test_lbm_board_state_roundtrip_and_zero_cell`: valida ida e volta `board_to_state` $\leftrightarrow$ `state_to_board` e preservação de `0` quando falta bit ativo (R1a).
4. `test_lbm_solve_all_sample_boards_and_determinism`: confirma 4/4 SAT resolvidos, determinismo por `seed` e ausência de falso positivo nos Boards 2 e 4 (UNSAT).
5. `test_lbm_generative_from_empty_board`: confirma geração de 10/10 Sudokus válidos a partir do vazio com alta diversidade ($\ge 6$ grades únicas).
6. `test_maxsat_heuristics_registry_and_behavior`: testa `HEURISTICS`, `degree`, `greedy` (incluindo o comportamento de `_eval_literal(0)==0`) e `random` (`random.Random` e `np.random.Generator`).
7. `test_maxsat_repair_zero_repairs_when_already_solved`: garante 0 reparos e `relaxed_clues=[]` quando o solver já acerta de primeira.
8. `test_maxsat_repair_unsat_boards_with_lbm[2|4 × degree|random|greedy]` (**6 testes parametrizados, casos 8 a 13**): valida que todas as 3 heurísticas resolvem ambos os tabuleiros UNSAT preservando todas as pistas não relaxadas e registrando `history` completo.
9. `test_maxsat_repair_escapes_local_minimum_preserving_all_clues` (**teste 14**): garante que em mínimos locais de tabuleiros consistentes o MaxSAT repara **sem relaxar nenhuma pista R5**.
10. `test_maxsat_repair_unsat_board2_with_ltn` (**teste 15**): teste ponta a ponta de `LTN + MaxSAT(degree)` no Board 2 (UNSAT).

**Comandos para reproduzir toda a Semana 2:**
```bash
python -m sudoku.lbm_solver
python -m sudoku.maxsat_repair
python -m pytest -v tests/test_week1.py tests/test_week2.py
```

---

## 5. Guia de Defesa para a Apresentação (Perguntas Prováveis da Semana 2)

1. **"Por que dizemos que a LBM é um modelo *generativo*, diferentemente do LTN?"**
   - Porque a LBM define uma distribuição de probabilidade explícita $p(\mathbf{x}) = \frac{1}{Z} e^{-E_{\text{LBM}}(\mathbf{x})}$ cuja massa se concentra nos estados que satisfazem a KB ($E = 0$). Amostrar via Metropolis-Hastings/SA *gera* novas instâncias válidas da distribuição — como demonstramos gerando 20/20 Sudokus válidos (19 únicos) a partir de um tabuleiro totalmente vazio. Já o LTN realiza otimização determinística de um único tensor de parâmetros por gradiente.
2. **"Por que o Simulated Annealing da LBM rodou centenas de vezes mais rápido que o LTN?"**
   - Porque implementamos atualização **incremental $O(1)$ de $\Delta E$** via índice invertido: cada bit $x_{r,c,k}$ incide em apenas 16–17 das 452 cláusulas, mantendo `sat_counts` atualizado em ~3 microssegundos por passo (60.000 passos em ~0,20s) com exatidão matemática verificada até $10^{-12}$.
3. **"Por que foi necessário fixar (*clamp*) as pistas R5 e ajustar `tau_init=15.0` na LBM?"**
   - Sem fixar as pistas observadas, 448 cláusulas R1–R4 dominam 4 unitárias R5: qualquer Sudoku válido alternativo que viole 2 pistas gera um mínimo local raso em energia ($E=20$) mas cercado por uma barreira de $+60..+120$. Fixar as pistas realiza exatamente a **inferência condicional** $p(\mathbf{x}_{\text{livres}} \mid \mathbf{x}_{\text{pistas}})$ das Boltzmann Machines, e `tau_init=15.0` adequa a escala térmica a $\lambda=10$ ($e^{-10/15} \approx 0{,}51$ vs. $e^{-10/5} \approx 0{,}135$), elevando a taxa nos tabuleiros SAT de 1/4 para **4/4**.
4. **"Qual a diferença no padrão de erro entre LTN e LBM quando ambos falham?"**
   - No LTN, `argmax` na extração impõe exatamente um valor por célula (`R1 = 0` sempre), concentrando falhas em R2/R3/R4. Na LBM, o estado é um vetor binário de 64 bits onde uma célula pode ficar vazia ou com 2 bits ativos — e de fato observamos `R1 = 1` no Board 2 (UNSAT), revelando a diferença entre otimização contínua pós-discretizada e amostragem discreta direta sobre variáveis proposicionais.
5. **"Como vocês lidaram com `_eval_literal` retornando `0` para `cell == 0` em `heuristic_greedy`?"**
   - Mantivemos `_eval_literal` intacto para preservar compatibilidade com `_grader.py`. Como resetar qualquer célula eleva `count_violations` acima de `v_before`, nunca inicializamos o critério guloso com `v_before`: ordenamos os candidatos pelo menor `v_after` resultante, o que ainda distingue estritamente células duplicadas/conflituosas (menor aumento líquido) de células únicas ou pistas R5.
6. **"Como `repair()` evita destruir pistas válidas em tabuleiros consistentes mas ainda consegue resolver tabuleiros inconsistentes (UNSAT)?"**
   - Operando em dois regimes: quando o conflito ocorre em células livres, primeiro tenta refinamento parcial preservando todas as pistas R5 originais e liberando as células escolhidas + vizinhas de conflito; apenas quando a heurística seleciona diretamente uma pista R5 ou o refinamento estagna (caso UNSAT como Boards 2 e 4), o laço relaxa a pista R5 e remove sua *soft clause* de `active_clauses`.

---

## 6. Ponte para a Semana 3 e Bônus da Prova Final

Com os 3 motores de raciocínio implementados e 26/26 testes passando, a **Semana 3** agora foca em:
1. **Benchmark validado (`data/benchmark_30.csv`):** gerar e validar via `Minisat22` 30 tabuleiros (10 fáceis, 10 médios, 10 difíceis).
2. **Protocolo experimental completo ([experiments.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/experiments.py)):** rodar todas as tabelas 2.1–2.4, a **comparação direta par a par LTN × LBM** (mesma semente, tabela de células diferentes, 3 sementes com variâncias, matriz de concordância 2×2, erros por regra R1–R4), o teste generativo do vazio e capturar $\ge 3$ **traces completos**.
3. **Documentação final:** preencher [ANALISE.md](file:///c:/Users/ygorg/3_trabalho_FIA/docs/ANALISE.md) ($\ge 1200$ palavras com divisão por integrante) e atualizar [README.md](file:///c:/Users/ygorg/3_trabalho_FIA/README.md).
4. **Os 3 Bônus da Prova Final:** `sudoku_9x9/` (+10), estratégias extras de raciocínio (+10) e `relatorio.pdf` SBC $\le 6$ páginas (+5).
