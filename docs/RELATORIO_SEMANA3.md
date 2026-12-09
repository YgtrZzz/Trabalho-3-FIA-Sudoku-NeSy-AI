# Guia Didático Completo — Semana 3 e Bônus da Prova Final (Experimentos Par a Par, Sudoku 9×9, Estratégias Extras e Relatório SBC)

> **Disciplina:** Fundamentos de Inteligência Artificial (IA Neuro-Simbólica) — **Prof. Edjard Mota** (ICOMP/UFAM)  
> **Projeto:** Trabalho 3 — *Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT*  
> **Repositório:** https://github.com/YgtrZzz/Trabalho-3-FIA-Sudoku-NeSy-AI  
> **Equipe:** Ygor Gutierrz Pereira, André Silveira Cavalcanti, Sofia Cavalcante Braga, Tiago Gil de Brito, Gilson Martins Almeida  
> **Objetivo deste documento:** explicar de forma clara, intuitiva e rigorosa **tudo o que foi construído na Semana 3 e nos 3 Bônus da Prova Final** — o benchmark validado de 30 tabuleiros, o protocolo experimental paralelo e a comparação par a par LTN × LBM, o preenchimento completo de `ANALISE.md` e `README.md`, a escalabilidade para Sudoku 9×9 (`sudoku_9x9/`), as estratégias extras de raciocínio (`extra_strategies.py`) e o relatório acadêmico SBC (`relatorio.pdf`).

---

## 1. Visão Geral: Fechando o Ciclo Completo do Trabalho 3

Na **Semana 1** construímos a KB proposicional (`448 + p` cláusulas, provada com 288 modelos via `Minisat22`) e o **LTN** (`AggregProbSum`). Na **Semana 2** completamos a **LBM** (SA incremental $O(1)$, *clamping* condicional, geração a partir do vazio) e o **MaxSAT Repair** com todas as 3 heurísticas (`degree`, `random`, `greedy`). Na **Semana 3**, fechamos a avaliação científica completa e entregamos **todos os 3 bônus da Prova Final (+25 pontos extras na PF)**:

```mermaid
flowchart LR
    S12["Semanas 1 e 2: KB + LTN + LBM + MaxSAT (26 testes)"] --> B30["Benchmark 30 Tabuleiros (Minisat22)"]
    B30 --> EXP["experiments.py: 3 Sementes + Par a Par + 3 Heuristicas + Traces"]
    EXP --> DOCS["ANALISE.md (5595 palavras) + README.md"]
    DOCS --> BON1["Bonus 1 (+10 PF): sudoku_9x9/ (729 vars, 11988 clausulas)"]
    DOCS --> BON2["Bonus 2 (+10 PF): extra_strategies.py (t-normas, Gibbs, PT, RC2, AC-3)"]
    DOCS --> BON3["Bonus 3 (+5 PF): relatorio.pdf SBC (5 paginas)"]
```

### Inventário de Entregas da Semana 3 + Bônus

| Arquivo / Pasta | Papel na Entrega Final | Verificação |
| :--- | :--- | :--- |
| [benchmark_30.csv](file:///c:/Users/ygorg/3_trabalho_FIA/data/benchmark_30.csv) | 30 tabuleiros 4×4 (10 easy, 10 medium, 10 hard) | Validado via `Minisat22` (26 SAT + 4 UNSAT sutis) |
| [experiments.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/experiments.py) | `load_benchmark`, `run_one`, `summarize`, protocolo paralelo em 4 workers | 10/10 testes em [test_week3.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week3.py) |
| [ANALISE.md](file:///c:/Users/ygorg/3_trabalho_FIA/docs/ANALISE.md) | Análise crítica completa com autoria dos 5 integrantes e 4 traces | **5.595 palavras** (exigido $\ge 1200$) |
| [README.md](file:///c:/Users/ygorg/3_trabalho_FIA/README.md) | Instruções de instalação (`LTNtorch`), reprodução e tabela de resultados | Atualizado e validado |
| [sudoku_9x9/](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku_9x9/) | **Bônus 1 (+10 PF):** KB, LTN vetorizado, LBM `block_swap`, MaxSAT + RC2 | 3/3 testes 9×9 passando + geração 9×9 em `0,26s` |
| [extra_strategies.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/extra_strategies.py) | **Bônus 2 (+10 PF):** t-normas LTN, Block-Gibbs, Parallel Tempering, RC2, AC-3 | Testado em [test_bonuses.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_bonuses.py) (**40/40 total**) |
| [relatorio.pdf](file:///c:/Users/ygorg/3_trabalho_FIA/relatorio.pdf) | **Bônus 3 (+5 PF):** artigo técnico no padrão SBC com Figura 1 SVG | **5 páginas** ($\le 6$), revisado visualmente |

---

## 2. Desenho Científico do Benchmark de 30 Tabuleiros (`data/benchmark_30.csv`)

O `data/sample_boards.csv` fornecido pelo template continha apenas **6 tabuleiros** (4 SAT + 2 UNSAT sutis), mas o protocolo exige **3 dificuldades × 10 instâncias = 30 tabuleiros**. Em vez de gerar 30 grades aleatórias triviais — o que deixaria o MaxSAT ocioso (`0` reparos) e impediria observar padrões de erro em R1–R4 — projetamos uma taxonomia controlada, 100% transparente e **provada formalmente via `Minisat22`**, preservando as 6 instâncias originais do professor dentro das respectivas dificuldades:

| Dificuldade | Qtd. | Composição Formal (`Minisat22`) | Papel Experimental |
| :--- | :---: | :--- | :--- |
| **Fácil (`0..9`)** | 10 | 10 SAT com solução única (4–8 pistas, 3–7 *naked singles* iniciais) | Testa convergência rápida e *baseline* de velocidade |
| **Médio (`10..19`)** | 10 | 9 SAT solução única (4–5 pistas, 1–2 *naked singles*) + **1 UNSAT sutil** (Board 10) | Testa dificuldade intermediária e 1º caso UNSAT |
| **Difícil (`20..29`)** | 10 | 4 SAT minimais de 4 pistas (únicas) + **3 SAT multi-solução** (2–3 sols) + **3 UNSAT sutis** | Testa mínimos locais, divergência de soluções válidas (Q1) e heurísticas MaxSAT (Tabela 2.4) |

> [!NOTE]
> **Por que incluir 4 UNSAT sutis (0 conflitos diretos entre pistas, todos relaxáveis em exatamente 1 pista)?** Porque o próprio `sample_boards.csv` do professor inclui 2 UNSAT sutis (33% do conjunto) exatamente para exercitar o conceito de *hard clauses* (R1–R4) vs. *soft clauses* (R5) do MaxSAT! Além disso, incluir 3 tabuleiros multi-solução permitiu observar na prática o fenômeno do **Board 24**, onde LTN e LBM encontraram **duas soluções 100% válidas diferentes em todas as 12 células livres**!

---

## 3. Motor Experimental (`sudoku/experiments.py`) e Resultados Principais

### 3.1 Engenharia de Execução Paralela sem Duplicação

No `LTNtorch`, cada iteração sobre os quantificadores aninhados consome ~32 ms em CPU (2000 iterações $\approx 66\text{ s}$ em tabuleiros que não convergem). Uma execução ingênua sequencial que rodasse os 4 métodos base, depois as 3 sementes par a par e depois as 3 heurísticas MaxSAT duplicaria dezenas de chamadas determinísticas de `seed=0` e levaria mais de 1 hora.

Para acelerar sem perder **nenhum bit de exatidão**:
1. Usamos `concurrent.futures.ProcessPoolExecutor(max_workers=4)` com `torch.set_num_threads(1)` por processo (eliminando contenção OpenMP em tensores pequenos $4\times 4$, o que já acelera o LTN em 31% por core!).
2. Reaproveitamos a chamada determinística #0 de `seed=0` (já medida na rodada par a par) como ponto de partida das 3 heurísticas MaxSAT, somando exatamente seu tempo e iterações reais.
3. Assim, **todo o protocolo** (180 runs par a par + 180 runs MaxSAT + 20 gerações do vazio + 4 traces completos) rodou em `1384,1s` (~23 min) produzindo resultados 100% reproduzíveis em `data/protocol/`.

### 3.2 Síntese dos Resultados nos 30 Tabuleiros (`seed=0`, `timeout=120s`)

| Método | Fácil (10) | Médio (10) | Difícil (10) | Total (30) | Tempo Médio | Viol. Resid. | Reparos Méd. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LTN** | 9/10 (12,38s) | 5/10 (37,77s) | 5/10 (37,53s) | 19/30 (63,3%) | 29,23 s | 3,00 | 0,00 |
| **LBM** | **10/10 (0,013s)** | 9/10 (0,074s) | 7/10 (0,209s) | 26/30 (86,7% — **100% SAT**) | **0,099 s** | 0,60 | 0,00 |
| **LTN + MaxSAT(`degree`)** | 9/10 (19,77s) | 6/10 (66,70s) | 6/10 (63,88s) | 21/30 (70,0%) | 50,12 s | 2,33 | 3,07 |
| **LBM + MaxSAT(`degree`)** | **10/10 (0,013s)** | **10/10 (0,087s)** | **10/10 (0,277s)** | **30/30 (100,0%)** | **0,126 s** | **0,00** | **0,20** |

### 3.3 Os 5 Grandes Achados da Comparação Par a Par LTN × LBM (§3.1)

1. **Solução idêntica (Q1):** `18/30` tabuleiros idênticos (`cells_diff = 0`). No **Board 24 (`hard`, 2 soluções)**, ambos zeraram violações, mas produziram soluções válidas opostas (**`cells_diff = 12`** — todas as 12 células livres diferentes!).
2. **Velocidade por dificuldade (Q2):** A LBM venceu **30/30 (100%)**, sendo **533× mais rápida no fácil** (`0,018s` vs `9,86s`), **328× no médio** (`0,110s` vs `35,96s`) e **218× no difícil** (`0,196s` vs `42,64s`, média em 3 sementes).
3. **Estabilidade em 3 sementes (`0, 1, 2`) (Q3):**
   - **LTN:** `19 / 17 / 21` resolvidos; solução variou em **19/30** tabuleiros; variância temporal intra-tabuleiro = **`423,66 s²`** (altíssima sensibilidade à inicialização contínua!).
   - **LBM:** `26 / 24 / 25` resolvidos; solução variou em **10/30** (3 multi-solução + 4 UNSAT + raros mínimos locais); variância temporal = **`0,0063 s²`** (**67.158× menor que LTN!**).
4. **Matriz de concordância 2×2 (`seed=0`) (Q4):** `Ambos resolvem = 19`, `Só LTN = 0`, `Só LBM = 7` (mínimos locais contínuos do LTN em SAT), `Ambos falham = 4` (os 4 UNSAT).
5. **Padrão de erro por regra R1–R4 (Q5 — o achado mais elegante do trabalho!):**
   - **LTN (33 falhas em 90 runs):** **`R1 = 0 (0,0%)`**, `R2 = 98 (37,1%)`, `R3 = 84 (31,8%)`, `R4 = 82 (31,1%)`. O `argmax` na extração impõe estruturalmente exatamente 1 dígito por célula, zerando R1 artificialmente e empurrando todos os conflitos para linhas, colunas e blocos.
   - **LBM (15 falhas em 90 runs, vetor bruto $\mathbf{x}$):** **`R1 = 10 (15,2%)`**, `R2 = 14 (21,2%)`, `R3 = 38 (57,6%)`, `R4 = 4 (6,1%)`. Como a LBM amostra diretamente sobre os 64 bits booleanos, diante de uma contradição UNSAT é energeticamente mais barato deixar uma célula com `0` bits ativos (violando R1) do que colocar um dígito conflituoso que quebra linha, coluna e bloco ao mesmo tempo!

### 3.4 Por que `degree` Venceu `random` e `greedy` na Tabela 2.4?

Na LBM (30/30 resolvidos pelas 3 heurísticas):
- **`degree`**: **`0,20` reparos médios** (`1,50` nos 4 UNSAT), **`0,126s`** — **1º lugar!**
- **`random`**: `0,23` reparos (`1,75` nos 4 UNSAT), `0,144s` — 2º lugar.
- **`greedy`**: `0,30` reparos (`2,25` nos 4 UNSAT), `0,172s` — 3º lugar.

**Explicação:** `degree` ataca imediatamente o nó-*hub* de conflitos no grafo de cláusulas violadas (normalmente a pista inconsistente R5), resolvendo em 1 reparo. Já `greedy` sofre de miopia de 1 passo: como zerar uma pista R5 adiciona uma violação extra de R5 na contagem imediata de `count_violations`, `greedy` prefere tentar primeiro resetar uma célula livre duplicada (gastando 1 iteração extra antes de detectar estagnação e relaxar a pista R5, como visto no **Caso 2 — Board 27**!).

---

## 4. Os 3 Bônus da Prova Final (+25 Pontos na PF)

### 4.1 Bônus 1 (+10 PF) — Sudoku 9×9 Completo (`sudoku_9x9/`)

Escalamos toda a arquitetura de $N=4$ para $N=9$:
- **Explosão combinatória:** de **64 variáveis e 448 cláusulas** para **729 variáveis booleanas e exatamente 11.988 cláusulas base** ($4 \times [81 + 81 \times \binom{9}{2}] = 4 \times 2.997 = 11.988$, mais $p$ cláusulas R5).
- **LTN 9×9 ([sudoku_9x9/ltn_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku_9x9/ltn_solver.py)):** em vez de loops Python lentos de `LTNtorch` em $9^4$, vetorizamos exatamente a mesma *Product Real Logic* (`AggregProbSum`, `AggregPMeanError(p=2)`, `AndProd`, `ImpliesReichenbach`) diretamente sobre tensores PyTorch `(9, 9, 9)`. Resolveu `easy_45` em **25 iterações (`3,74s`)**, mas estagnou em `32` violações em `classic_30` (mostrando na prática o limite da otimização contínua em 9×9 esparsos!).
- **LBM 9×9 ([sudoku_9x9/lbm_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku_9x9/lbm_solver.py)):** além do modo `bitflip` $O(1)$ (~36 cláusulas por bit), implementamos transições estruturadas **`block_swap`** intra-bloco $3\times 3$ (Lewis, 2007), que mantêm $R_1 = R_4 = R_5 = 0$ invariantes e computam exatamente as violações de $R_2 + R_3$ via contagens por linha/coluna ($\phi=1$ se `cnt==0`, mais $\binom{\text{cnt}}{2}$ pares duplicados) — validando o vetor final de 729 bits diretamente em $E_{\text{LBM}}(\mathbf{x})$!
  - `easy_45`: resolvido em **`0,05s`** (`37` passos)!
  - `classic_30` (clássico de 30 pistas): resolvido em **`0,29s`** (`17.700` passos)!
  - **Geração 9×9 a partir do tabuleiro vazio:** gerou um Sudoku 9×9 válido do zero em **`0,26s`**!
- **MaxSAT 9×9 + Oráculo RC2 ([sudoku_9x9/maxsat_repair.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku_9x9/maxsat_repair.py)):** na instância `unsat_31` (1 pista sutilmente conflituosa em `(1,3)`, sem duplicata direta!), `LBM + MaxSAT(degree)` corrigiu o tabuleiro em exatamente **1 reparo (`relaxed=[(1,3)]`, `2,72s`)** — **igualando o oráculo exato `RC2` (`min_relaxed=1 [(1,3)]`, `0,022s`)**!

### 4.2 Bônus 2 (+10 PF) — Estratégias Extras de Raciocínio (`sudoku/extra_strategies.py`)

Estendemos os três pilares do curso sobre a mesma KB 4×4:

| Pilar Estendido | Estratégia Implementada | Resultado Real | Insight Científico |
| :--- | :--- | :--- | :--- |
| **Diferenciação (LTN)** | Ablação de t-normas em 6 SAT (`600` iters): `product_pmean` vs `product_probsum` vs `lukasiewicz` vs **`product_orluk`** | `0/6` → `5/6` → `5/6` → **`6/6 (100%)`** | `AggregOrLuk` ($\min(1, \sum x_i)$) elimina a penalização do *one-hot* e supera todas as demais semânticas! |
| **Amostragem (LBM)** | **Block-Gibbs por célula** ($p(k \mid \mathbf{x}_{-(r,c)}) \propto e^{-E/\tau}$, atualização incremental) | `22/26` SAT (`106 ms`) | Mantém `R1=0` por construção e amostra a condicional exata dos 4 dígitos |
| **Amostragem (LBM)** | **Parallel Tempering** (8 réplicas MCMC em escada geométrica $T \in [0{,}3 .. 15{,}0]$) | `8/26` SAT (`478 ms`) | Prova que, em degraus discretos $\Delta E = \pm 10$, SA geométrico atravessa melhor $T_c \approx 3{,}5$ |
| **Simbólico Exato** | **Oráculo Partial MaxSAT (`RC2` / WCNF)** | **`30/30` em `2,23 ms`** (exatamente `4` relax.) | Fornece *gold standard* ótimo: mostra que `degree` ficou a apenas 1 pista extra do mínimo teórico! |
| **Híbrido NeSy** | **`AC-3 + LBM + RC2`** (consistência de arco + *hidden singles* → LBM / RC2) | **`30/30` em `3,32 ms`** | Resolve os 23 únicos simbolicamente (`0` passos LBM), detecta os 4 UNSAT em $<0{,}1\text{ ms}$ e delega só os 3 multi-solução à LBM! |

### 4.3 Bônus 3 (+5 PF) — Relatório Técnico SBC (`relatorio.pdf`)

Produzimos [relatorio.pdf](file:///c:/Users/ygorg/3_trabalho_FIA/relatorio.pdf) no padrão acadêmico oficial da **SBC** com **exatamente 5 páginas** (limite $\le 6$ páginas):
- Cabeçalho SBC com os 5 integrantes (ICOMP/UFAM), *Resumo* em português e *Abstract* em inglês.
- 3 tabelas acadêmicas estilo *booktabs* (Resultados 4×4 por dificuldade, Heurísticas MaxSAT e Bônus 9×9 + Estratégias Extras).
- **Figura 1 vetorial (SVG)** gerada dos dados reais comparando lado a lado `(a) Taxa de Resolução (%)` e `(b) Distribuição de Erros R1–R4 (LTN vs. LBM)`.
- Resposta explícita a todas as 5 perguntas par a par (§3.1), resumo de 3 traces completos e 10 referências no formato SBC.

---

## 5. Suíte Final de Testes e Comandos de Reprodução

Com os 10 novos testes de [test_week3.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week3.py) e os 4 testes integrados de [test_bonuses.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_bonuses.py), somamos **40/40 testes passando** em `python -m pytest -v`:

```bash
# Rodar toda a suíte de 40 testes (Semanas 1, 2, 3 + Bônus 1 e 2)
python -m pytest -v

# Reproduzir protocolo nos 30 tabuleiros
python -m sudoku.experiments --benchmark data/benchmark_30.csv \
    --out data/results_benchmark_30.csv --full-protocol-dir data/protocol --seed 0

# Reproduzir Bônus 1 (Sudoku 9x9) e Bônus 2 (Estratégias Extras)
python -m sudoku_9x9.benchmark_9x9
python -m sudoku.extra_strategies
```
