# Análise Crítica — Trabalho 3: Raciocínio em NeSy AI (Sudoku 4×4 com LTN, LBM e MaxSAT)

**Equipe:** Ygor Gutierrz Pereira, André Silveira Cavalcanti, Sofia Cavalcante Braga, Tiago Gil de Brito da Encarnação  
**Disciplina:** Fundamentos de Inteligência Artificial (IA Neuro-Simbólica) — Prof. Edjard Mota (ICOMP/UFAM)  
**Repositório:** https://github.com/YgtrZzz/Trabalho-3-FIA-Sudoku-NeSy-AI

---

## 1. Contexto e Abordagens — por Ygor Gutierrz Pereira

O Sudoku 4×4 não é apenas um passatempo combinatório de busca em árvore, mas um laboratório canônico de **raciocínio lógico sob restrições globais acopladas**. Em vez de explorar cegamente permutações no espaço de $4^{16} \approx 4{,}3 \times 10^9$ tabuleiros (ou $2^{64} \approx 1{,}8 \times 10^{19}$ atribuições booleanas), modelamos integralmente o domínio como uma **Base de Conhecimento (KB)** proposicional em Forma Normal Conjuntiva (CNF) sobre 64 variáveis $x_{r,c,k}$: exatamente **448 cláusulas estruturais** (112 para cada uma das regras R1 — célula, R2 — linha, R3 — coluna e R4 — bloco 2×2, sem deduplicar R4b contra R2b/R3b) acrescidas de $p$ cláusulas unitárias R5 para as pistas iniciais. Validamos formalmente essa KB via `Minisat22`, enumerando exatamente os **288 modelos válidos** de Sudoku 4×4 a partir do tabuleiro vazio.

Sobre essa **mesma KB**, implementamos e comparamos três paradigmas complementares de raciocínio em IA Neuro-Simbólica (NeSy AI):

1. **LTN (*Logic Tensor Networks* — raciocínio por diferenciação):** traduz as regras R1–R4 para *Product Real Logic* diferenciável (Badreddine et al., 2022) sobre um tensor contínuo $x \in [0,1]^{4\times 4\times 4}$ parametrizado por sigmoide. Em vez de busca discreta, o raciocínio ocorre por descida de gradiente (`Adam`) maximizando a satisfação agregada $\mathrm{SatAgg}(R_1, R_2, R_3, R_4)$ sob penalização quadrática das pistas R5. Um achado crucial do nosso estudo foi substituir o agregador existencial padrão `AggregPMean(p=2)` (que avalia vetores *one-hot* perfeitos como $0{,}50$ e recompensa duplicatas) por `AggregProbSum` ($1 - \prod_i (1 - \pi_1(x_i))$, dual $n$-ário exato de `AndProd`), elevando a taxa de resolução de ~8% para >70%.
2. **LBM (*Logical Boltzmann Machines* — raciocínio generativo por amostragem):** estende uma *Restricted Boltzmann Machine* (Hinton, 2002) convertendo cada cláusula $C_i$ da KB em um termo de energia não-negativo $\phi_i(\mathbf{x}) = \prod_{\ell \in C_i}(1 - \mathrm{val}_{\mathbf{x}}(\ell))$, com energia total $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$ (Tran, Mota & d'Avila Garcez, 2026). Diferentemente do LTN, a LBM é um **modelo generativo** porque define explicitamente uma distribuição de Boltzmann $p(\mathbf{x}) = \frac{1}{Z} e^{-E_{\text{LBM}}(\mathbf{x})}$ cuja massa probabilística se concentra exatamente nos estados que satisfazem a KB ($E_{\text{LBM}} = 0$). Assim, amostrar dessa distribuição via *Simulated Annealing* (Metropolis-Hastings com atualização incremental $O(1)$ de $\Delta E$ sobre as ~16 cláusulas incidentes a cada bit) *gera* soluções autênticas — seja em inferência condicional $p(\mathbf{x}_{\text{livres}} \mid \mathbf{x}_{\text{pistas}})$ com *clamping* das pistas R5, seja em geração incondicional a partir do tabuleiro vazio.
3. **MaxSAT Repair (raciocínio simbólico sobre a estrutura da KB):** trata R1–R4 como *hard clauses* e as pistas R5 como *soft clauses* (Orvalho, Alenyà & Manyà, 2026). Quando o solver neural/estocástico viola a KB — por mínimo local contínuo ou por inconsistência lógica do tabuleiro de entrada —, o laço identifica as cláusulas violadas e usa três heurísticas (`degree`, `random`, `greedy`) para selecionar células a liberar ou pistas a relaxar, reconstruindo a KB ativa e re-invocando o solver até zerar violações.

---

## 2. Resultados Experimentais — por André Silveira Cavalcanti

Para cumprir rigorosamente o protocolo experimental (3 dificuldades × 10 instâncias = **30 tabuleiros**), construímos e validamos formalmente via `Minisat22` o conjunto `data/benchmark_30.csv` (preservando integralmente `data/sample_boards.csv` e incorporando suas 6 instâncias nas respectivas dificuldades):
- **Fáceis (`0..9`, 10 instâncias):** 10/10 SAT com solução única (4–8 pistas, média 6,9 pistas, 3–7 *naked singles* iniciais).
- **Médios (`10..19`, 10 instâncias):** 9/10 SAT com solução única (4–5 pistas, 1–2 *naked singles* iniciais) + 1/10 UNSAT sutil (Board 10 = Board 2 de `sample_boards.csv`, sem conflito direto entre pistas, relaxável com 1 pista).
- **Difíceis (`20..29`, 10 instâncias):** 4/10 SAT minimais de 4 pistas com solução única (remover qualquer pista quebra a unicidade) + 3/10 SAT sub-restritos com múltiplas soluções (2–3 soluções, incluindo Board 24 = Board 5 de `sample_boards.csv`) + 3/10 UNSAT sutis (0 conflitos diretos entre pistas, todos relaxáveis em exatamente 1 pista via oráculo `RC2`, incluindo Board 27 = Board 4 de `sample_boards.csv`).

Total da composição validada: **26 tabuleiros SAT** (23 únicos + 3 multi-solução) e **4 tabuleiros UNSAT sutis** (13,3%), refletindo a mesma estrutura pedagógica de `sample_boards.csv` para exercitar de forma realista tanto a resolução direta quanto o relaxamento de *soft clauses* do MaxSAT. Todos os experimentos abaixo foram executados em `seed=0`, `timeout=120s`, `LTN max_iter=2000 (lr=1e-2)` e `LBM n_restarts=3, n_steps=20_000, tau_init=15.0, lam=10.0`.

### 2.1 Tabuleiros fáceis (10 instâncias — 10 SAT / 0 UNSAT)

| Método | Resolvidos | Taxa (%) | Tempo médio (s) | Iterações / Passos médios | Violações residuais | Reparos médios |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LTN | 9 / 10 | 90,0% | 12,383 | 335,0 | 0,60 | 0,00 |
| LBM | **10 / 10** | **100,0%** | **0,013** | 1.117,1 | **0,00** | 0,00 |
| LTN + MaxSAT(`degree`) | 9 / 10 | 90,0% | 19,769 | 535,0 | 0,60 | 1,00 |
| LBM + MaxSAT(`degree`) | **10 / 10** | **100,0%** | **0,013** | 1.117,1 | **0,00** | 0,00 |

### 2.2 Tabuleiros médios (10 instâncias — 9 SAT / 1 UNSAT)

| Método | Resolvidos | Taxa (%) | Tempo médio (s) | Iterações / Passos médios | Violações residuais | Reparos médios |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LTN | 5 / 10 | 50,0% | 37,775 | 1.110,0 | 3,00 | 0,00 |
| LBM | 9 / 10 | 90,0% *(9/9 SAT)* | **0,074** | 11.444,7 | 0,60 | 0,00 |
| LTN + MaxSAT(`degree`) | 6 / 10 | 60,0% | 66,703 | 1.930,0 | 2,20 | 4,10 |
| LBM + MaxSAT(`degree`) | **10 / 10** | **100,0%** | **0,087** | 13.750,0 | **0,00** | **0,10** |

### 2.3 Tabuleiros difíceis (10 instâncias — 7 SAT / 3 UNSAT)

| Método | Resolvidos | Taxa (%) | Tempo médio (s) | Iterações / Passos médios | Violações residuais | Reparos médios |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LTN | 5 / 10 | 50,0% | 37,528 | 1.107,5 | 5,40 | 0,00 |
| LBM | 7 / 10 | 70,0% *(7/7 SAT)* | **0,209** | 31.479,6 | 1,20 | 0,00 |
| LTN + MaxSAT(`degree`) | 6 / 10 | 60,0% | 63,884 | 1.927,5 | 4,20 | 4,10 |
| LBM + MaxSAT(`degree`) | **10 / 10** | **100,0%** | **0,277** | 44.202,0 | **0,00** | **0,50** |

**Síntese global nos 30 tabuleiros:** a LBM pura atingiu **26/26 (100%) de acerto nos tabuleiros SAT** em apenas **0,099s** de média global, falhando exclusivamente nos 4 tabuleiros matematicamente UNSAT; ao acoplar o MaxSAT(`degree`), **LBM + MaxSAT resolveu 30/30 (100%)** em **0,126s** de tempo médio e **0,00** violações residuais. O LTN puro resolveu **19/26 (73,1%) dos tabuleiros SAT** em **29,23s** de média (**296× mais lento que a LBM**), sofrendo com mínimos locais contínuos em 7 instâncias SAT; com MaxSAT(`degree`), subiu para **21/30 (70,0%)**, limitado pelo orçamento de `timeout=120s` (pois uma única falha de 2000 iterações do LTN consome ~66s, deixando margem para apenas 1 chamada de reparo antes do corte de tempo).

### 2.4 Comparação das Heurísticas do MaxSAT (`degree` vs. `random` vs. `greedy`)

Avaliamos as três heurísticas obrigatórias sobre todos os 30 tabuleiros tanto com LBM quanto com LTN (reportando a média global sobre os 30 tabuleiros e, entre parênteses, a média restrita aos casos em que o MaxSAT foi efetivamente acionado: 4 tabuleiros na LBM e 11 no LTN):

| Solver + Heurística | Resolvidos (30) | Nº médio de reparos *(acionados)* | Pistas relaxadas médias *(acionados)* | Tempo médio (s) *(acionados)* |
| :--- | :---: | :---: | :---: | :---: |
| **LBM + `degree`** | **30 / 30** | **0,20** *(1,50)* | 0,17 *(1,25)* | **0,126** *(0,599)* |
| LBM + `random` | 30 / 30 | 0,23 *(1,75)* | 0,17 *(1,25)* | 0,144 *(0,737)* |
| LBM + `greedy` | 30 / 30 | 0,30 *(2,25)* | 0,17 *(1,25)* | 0,172 *(0,946)* |
| LTN + `degree` | 21 / 30 | 3,07 *(8,36)* | 1,47 *(4,00)* | 50,119 *(124,28)* |
| LTN + `random` | 21 / 30 | 3,07 *(8,36)* | 1,47 *(4,00)* | 49,974 *(123,89)* |
| LTN + `greedy` | 20 / 30 | 3,37 *(9,18)* | 1,57 *(4,27)* | 51,385 *(127,74)* |
| **Consolidado `degree` (60 runs)** | **51 / 60** | **1,63** | — | 25,122 |
| **Consolidado `random` (60 runs)** | **51 / 60** | 1,65 | — | **25,059** |
| **Consolidado `greedy` (60 runs)** | 50 / 60 | 1,83 | — | 25,779 |

Em ambos os solvers, **`degree` obteve o menor número médio de reparos** (`0,20` na LBM; `1,63` consolidado), seguido de perto por `random` (`0,23`) e por `greedy` (`0,30`). Comparando contra o oráculo exato Partial MaxSAT (`RC2`, implementado no Bônus 2), que prova que o mínimo teórico global são exatamente **4 pistas relaxadas** nos 30 tabuleiros (`1,00` por tabuleiro UNSAT), a LBM + MaxSAT ficou a apenas **1 pista extra do ótimo absoluto** (5 pistas relaxadas no total = `1,25` por UNSAT).

---

## 3. Discussão — Comparação Par a Par e Análise Crítica

### 3.1 Comparação Direta Par a Par LTN × LBM — por Sofia Cavalcante Braga

Executamos LTN e LBM par a par com a **mesma semente aleatória** sobre os 30 tabuleiros (`seed=0` para comparação célula a célula e `seeds=(0, 1, 2)` para análise de estabilidade = 180 execuções). A seguir respondemos explicitamente às 5 questões obrigatórias do protocolo:

#### 1. Solução idêntica? (Tabela `tabuleiro × células diferentes`, `seed=0`)

| Idx | Dif. | Tipo (SAT) | LTN | LBM | Células diferentes | Idêntica? | Tempo LTN (s) | Tempo LBM (s) | Mais rápido |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | easy | Único (1 sol) | OK | OK | 0 | Sim | 10,93 | 0,010 | LBM |
| 1 | easy | Único (1 sol) | OK | OK | 0 | Sim | 13,22 | 0,019 | LBM |
| 2 | easy | Único (1 sol) | OK | OK | 0 | Sim | 7,07 | 0,011 | LBM |
| 3 | easy | Único (1 sol) | OK | OK | 0 | Sim | 8,46 | 0,012 | LBM |
| 4 | easy | Único (1 sol) | OK | OK | 0 | Sim | 4,66 | 0,008 | LBM |
| 5 | easy | Único (1 sol) | OK | OK | 0 | Sim | 3,87 | 0,012 | LBM |
| 6 | easy | Único (1 sol) | Falha | OK | 4 | Não | 66,18 | 0,010 | LBM |
| 7 | easy | Único (1 sol) | OK | OK | 0 | Sim | 3,12 | 0,027 | LBM |
| 8 | easy | Único (1 sol) | OK | OK | 0 | Sim | 2,36 | 0,012 | LBM |
| 9 | easy | Único (1 sol) | OK | OK | 0 | Sim | 3,97 | 0,010 | LBM |
| 10 | medium | UNSAT (0 sol) | Falha | Falha | 5 | Não | 66,65 | 0,335 | LBM |
| 11 | medium | Único (1 sol) | OK | OK | 0 | Sim | 6,67 | 0,272 | LBM |
| 12 | medium | Único (1 sol) | OK | OK | 0 | Sim | 11,68 | 0,023 | LBM |
| 13 | medium | Único (1 sol) | Falha | OK | 4 | Não | 66,23 | 0,016 | LBM |
| 14 | medium | Único (1 sol) | Falha | OK | 4 | Não | 66,23 | 0,017 | LBM |
| 15 | medium | Único (1 sol) | Falha | OK | 6 | Não | 68,89 | 0,012 | LBM |
| 16 | medium | Único (1 sol) | OK | OK | 0 | Sim | 5,96 | 0,023 | LBM |
| 17 | medium | Único (1 sol) | OK | OK | 0 | Sim | 7,28 | 0,013 | LBM |
| 18 | medium | Único (1 sol) | OK | OK | 0 | Sim | 11,11 | 0,010 | LBM |
| 19 | medium | Único (1 sol) | Falha | OK | 4 | Não | 67,04 | 0,022 | LBM |
| 20 | hard | Minimal (1 sol) | Falha | OK | 4 | Não | 67,51 | 0,267 | LBM |
| 21 | hard | Minimal (1 sol) | OK | OK | 0 | Sim | 10,15 | 0,021 | LBM |
| 22 | hard | Minimal (1 sol) | OK | OK | 0 | Sim | 5,58 | 0,250 | LBM |
| 23 | hard | Minimal (1 sol) | OK | OK | 0 | Sim | 7,18 | 0,018 | LBM |
| **24** | **hard** | **Multi (2 sols)** | **OK** | **OK** | **12** | **Não** | **10,01** | **0,017** | **LBM** |
| 25 | hard | Multi (3 sols) | OK | OK | 0 | Sim | 3,20 | 0,021 | LBM |
| 26 | hard | Multi (3 sols) | Falha | OK | 6 | Não | 68,49 | 0,250 | LBM |
| 27 | hard | UNSAT (0 sol) | Falha | Falha | 6 | Não | 67,75 | 0,430 | LBM |
| 28 | hard | UNSAT (0 sol) | Falha | Falha | 5 | Não | 67,86 | 0,498 | LBM |
| 29 | hard | UNSAT (0 sol) | Falha | Falha | 1 | Não | 67,55 | 0,315 | LBM |

**Resposta Q1:** Dos 30 tabuleiros, LTN e LBM produziram o tabuleiro exatamente idêntico em **18/30 (60,0%)** — exatamente todos os 18 tabuleiros de solução única (mais o multi-solução 25) em que ambos convergiram. O destaque empírico é o **Board 24 (`hard`, 2 soluções válidas)**: **ambos resolveram com 0 violações, mas divergiram em todas as 12 células livres (`cells_diff = 12`)**, pois LTN e LBM encontraram as duas soluções válidas distintas da mesma KB! Nos 7 casos em que só a LBM resolveu, o LTN ficou a `4–6` células da solução correta; nos 4 UNSAT, divergiram em `1–6` células porque cada mecanismo acomoda contradições de forma distinta.

#### 2. Qual convergiu primeiro? Isso muda com a dificuldade?

A **LBM convergiu primeiro em 30 de 30 tabuleiros (100%)**, sendo de **duas a três ordens de grandeza mais rápida** em todas as dificuldades (média sobre as 3 sementes):

| Dificuldade | Tempo médio LTN (3 sementes) | Tempo médio LBM (3 sementes) | Razão de velocidade (LTN / LBM) |
| :--- | :---: | :---: | :---: |
| Fácil (`easy`) | 9,862 s ($\sigma = 15{,}95$) | **0,018 s** ($\sigma = 0{,}028$) | **533× mais rápida** *(950× na seed 0)* |
| Médio (`medium`) | 35,959 s ($\sigma = 31{,}07$) | **0,110 s** ($\sigma = 0{,}141$) | **328× mais rápida** *(508× na seed 0)* |
| Difícil (`hard`) | 42,642 s ($\sigma = 31{,}35$) | **0,196 s** ($\sigma = 0{,}180$) | **218× mais rápida** *(180× na seed 0)* |

**Resposta Q2:** A vantagem absoluta da LBM se mantém em todas as dificuldades, mas a **razão relativa diminui de 533× (`easy`) para 218× (`hard`)**. O motivo é estrutural: nos tabuleiros difíceis (especialmente os 3 UNSAT), a LBM precisa percorrer todos os 3 restarts × 20.000 passos (~0,35–0,50s), enquanto o tempo do LTN satura no teto de `max_iter=2000` (~67s) já a partir dos tabuleiros médios que caem em mínimos locais. O salto de eficiência da LBM decorre do nosso índice invertido incremental $O(1)$ (~3 $\mu$s/passo contra ~33 ms/iteração da grafo-diferenciação `LTNtorch`).

#### 3. Estabilidade em 3 sementes (`seeds = 0, 1, 2`)

| Métrica de Estabilidade (3 sementes × 30 tabuleiros = 90 runs) | LTN | LBM |
| :--- | :---: | :---: |
| Tabuleiros resolvidos por semente (`seed 0 / 1 / 2`) | `19 / 17 / 21` | **`26 / 24 / 25`** |
| Tabuleiros cuja solução final variou entre sementes | **19 / 30 (63,3%)** | **10 / 30 (33,3%)** |
| Variância média do tempo *intra-tabuleiro* ($\text{s}^2$) | **423,66** | **0,0063** *(67.158× menor!)* |
| Variância global do tempo ($\text{s}^2$) | 909,71 | 0,0223 |
| Variância média de violações *intra-tabuleiro* | 7,29 | 9,10 |
| Variância global de violações residuais | 19,48 | 17,99 |

**Resposta Q3:** **Ambos variam com a semente, mas por razões muito diferentes.** No **LTN**, a inicialização gaussiana de quebra de simetria (`init_std=0.1`) decide drasticamente se o gradiente cai na bacia de atração da solução global (convergindo em ~5–12s) ou fica preso em um mínimo local até a iteração 2000 (~67s), gerando variância temporal intra-tabuleiro gigantesca (`423,66 s²`) e alterando o resultado em **19/30** tabuleiros! Na **LBM**, o tempo é ultra-estável (`0,0063 s²`) e todos os 23 tabuleiros SAT de solução única convergiram com altíssima regularidade (25/26 em média); a variação em **10/30** tabuleiros concentra-se majoritariamente nos 3 tabuleiros multi-solução (onde a LBM amostra legitimamente diferentes soluções válidas entre sementes!) e nos 4 UNSAT (cuja acomodação de conflito varia estocasticamente — elevando ligeiramente a variância intra-tabuleiro de violações para `9,10`, pois em algumas sementes a LBM deixa uma célula vazia em R1).

#### 4. Qualidade e Matriz de Concordância 2×2 (`seed=0`)

| | **LBM Resolveu** | **LBM Falhou** | **Total LTN** |
| :--- | :---: | :---: | :---: |
| **LTN Resolveu** | **19** *(ambos válidos, 0 viol.)* | **0** *(só LTN)* | **19** |
| **LTN Falhou** | **7** *(mínimos locais do LTN em SAT)* | **4** *(os 4 UNSAT)* | **11** |
| **Total LBM** | **26** *(100% dos SAT)* | **4** | **30** |

**Resposta Q4:** Sempre que ambos resolvem (`19/30`), as soluções têm **qualidade matematicamente idêntica** (0 violações em todas as 448+$p$ cláusulas da KB, validadas por `is_valid_solution`). Porém, as falhas **não são simétricas**: a LBM domina estritamente o LTN na matriz (`ltn_only = 0` vs. `lbm_only = 7`). Sempre que a LBM falhou (`4/30`), o LTN também falhou exatamente nos mesmos 4 tabuleiros — porque esses 4 são logicamente insatisfatíveis (UNSAT). Inversamente, o LTN falhou em 7 tabuleiros satisfatíveis onde a LBM obteve sucesso imediato.

#### 5. Padrão de Erro por Regra (R1, R2, R3, R4, R5) — O que revela sobre diferenciação vs. amostragem?

Somatório das cláusulas violadas nas execuções que falharam ao longo de todas as 3 sementes (`33` falhas no LTN; `15` falhas na LBM):

| Mecanismo (visão avaliada) | Falhas (90 runs) | **R1 (célula)** | **R2 (linha)** | **R3 (coluna)** | **R4 (bloco)** | **R5 (pistas)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LTN** (tabuleiro extraído) | 33 | **0 (0,0%)** | **98 (37,1%)** | **84 (31,8%)** | **82 (31,1%)** | 0 (0,0%) |
| **LBM** (vetor binário bruto $\mathbf{x} \in \{0,1\}^{64}$) | 15 | **10 (15,2%)** | 14 (21,2%) | **38 (57,6%)** | 4 (6,1%) | 0 (0,0%) |
| **LBM** (tabuleiro extraído, `0` = célula vazia) | 15 | **21 (17,1%)** | 28 (22,8%) | **54 (43,9%)** | 20 (16,3%) | 0 (0,0%) |

**Resposta Q5:** Este é um dos resultados mais reveladores do trabalho sobre a natureza íntima dos dois mecanismos:
- **No LTN (diferenciação + discretização posterior):** **`R1 = 0` em 100% das 33 falhas!** Isso ocorre porque o LTN otimiza probabilidades contínuas e, ao final, `extract_solution` aplica $\arg\max_k \sigma(x_{r,c,k})$ por célula (impondo estruturalmente exatamente 1 dígito por célula) e preserva as pistas fixas (`R5 = 0`). Quando o gradiente fica preso em um mínimo local contínuo (ex.: duas células disputando os mesmos dígitos com probabilidades `0,48/0,52`), o arredondamento `argmax` descarrega 100% das contradições de forma quase uniforme entre linhas (**R2: 37,1%**), colunas (**R3: 31,8%**) e blocos (**R4: 31,1%**).
- **Na LBM (amostragem discreta direta sobre variáveis proposicionais):** **`R1 > 0` aparece de forma genuína (15,2% das violações no vetor $\mathbf{x}$)!** Como o *Simulated Annealing* opera diretamente sobre os 64 bits proposicionais sem forçar *one-hot* por célula, diante de uma contradição inevitável (como no Board 10 UNSAT), a física da energia descobre que deixar uma célula com **0 bits ativos** (violando apenas `R1 = 1` + poucas cláusulas `at_least`) custa **menos energia total** ($E = 60$) do que preencher um dígito conflituoso que quebraria simultaneamente linha, coluna e bloco! Além disso, a LBM preserva `R5 = 0` por *clamping* condicional e concentra a maioria dos conflitos residuais em colunas (`R3: 57,6%`), refletindo a geometria dos conflitos dos tabuleiros UNSAT do benchmark.

---

### 3.2 Discussão Geral — por Tiago Gil de Brito da Encarnação

6. **Quando o LTN foi melhor? Por quê?**  
   Em termos de taxa de resolução e velocidade pura sobre a KB booleana do Sudoku 4×4, o LTN não superou a LBM em nenhuma instância (`ltn_only = 0`). Contudo, o LTN brilha conceitualmente em **dois cenários que o Sudoku puro não explora diretamente**: (i) quando o raciocínio exige **integração ponta a ponta por retropropagação** com redes neurais perceptuais (por exemplo, ler dígitos manuscritos de imagens MNIST e impor as regras do Sudoku no mesmo grafo diferenciável — impossível diretamente com flips discretos sem estimadores de gradiente estocástico); e (ii) pela **interpretação graduada (fuzzy)** de quão próxima uma configuração está da satisfatibilidade (`SatAgg` contínuo em $[0,1]$). Adicionalmente, nossa ablação do Bônus 2 provou que trocar o agregador existencial por `AggregOrLuk` ($\min(1, \sum x_i)$) eleva o LTN de `5/6` (`product_probsum`) para **6/6 (100%)** nas instâncias SAT testadas (enquanto o padrão `AggregPMean` do `LTNtorch` fica em **0/6**!).

7. **Quando a LBM foi melhor? Por quê?**  
   A LBM foi dramaticamente superior em **todos os 30 tabuleiros** tanto em eficácia (**26/26 SAT = 100%** vs. 73,1% do LTN) quanto em velocidade (**200× a 950× mais rápida**) e estabilidade temporal (**67.000× menor variância**). Isso ocorre porque o Sudoku é intrinsecamente um problema discreto de satisfação combinatória com barreiras não-convexas: o gradiente contínuo do LTN fica aprisionado em pontos de sela simétricos de probabilidades intermediárias (`0,5`), enquanto o *Simulated Annealing* da LBM aceita transições térmicas temporariamente desfavoráveis ($\Delta E > 0$ com probabilidade $e^{-\Delta E / \tau}$), saltando sobre barreiras de energia e aproveitando a esparsidade do grafo de cláusulas (~16 cláusulas/variável → $\Delta E$ em $O(1)$).

8. **Qual heurística do MaxSAT teve melhor desempenho? Por quê?**  
   A heurística **`degree`** foi a campeã clara: com LBM, resolveu **30/30** com apenas **0,20 reparos médios** (`1,50` nos tabuleiros UNSAT acionados) e **0,126s**, superando `random` (`0,23` reparos / `0,144s`) e `greedy` (`0,30` reparos / `0,172s`). O motivo é estrutural: em tabuleiros inconsistentes, a pista conflituosa atua como um *hub* de contradições participando simultaneamente de várias cláusulas violadas — exatamente o que `degree` (inspirada em Morris, 1993; Dechter, 2003) mede em $O(|V|)$. Já `greedy` sofreu de miopia de 1 passo amplificada pela semântica de `_eval_literal` (`cell == 0` retorna `0` mesmo para literais negativos): como resetar uma pista R5 adiciona uma violação extra de R5 na contagem imediata, `greedy` tende a tentar primeiro liberar uma célula livre duplicada (gastando uma iteração extra de refinamento parcial — exatamente o que vemos no Caso 2 da Seção 4!) antes de relaxar a pista inconsistente.

9. **Qual dos dois métodos se beneficia mais do MaxSAT?**  
   Na prática sob orçamento realista de tempo (`timeout=120s`), **a LBM se beneficia muito mais do MaxSAT** em ganho absoluto de taxa de solução (**+13,3 p.p., saltando de 26/30 [86,7%] para 30/30 [100%]** com acréscimo de apenas `+27 ms` na média global!). Por outro lado, **teoricamente o LTN precisa ainda mais do MaxSAT** porque falha também em 7 tabuleiros SAT (mínimos locais); porém, como cada invocação falha do LTN custa ~66s, o orçamento de `120s` só comporta 1–2 ciclos de reparo, limitando seu ganho observado a **+6,7 p.p.** (de `19/30` para `21/30`). Como demonstrado no Caso 4 da Seção 4 (sem corte de timeout), o MaxSAT consegue de fato resgatar o LTN de mínimos locais em 3 reparos, mas ao custo de `143,2s` — evidenciando que a velocidade do solver interno é determinante para a viabilidade prática do laço simbólico iterativo.

10. **O LBM gerou soluções a partir do vazio? O que isso ilustra?**  
    **Sim — tanto no 4×4 quanto no 9×9!** Partindo de um tabuleiro 4×4 completamente vazio (0 pistas, apenas as 448 cláusulas R1–R4), com apenas 1 restart (`n_steps=20_000`) a LBM gerou **17/20 Sudokus 4×4 válidos em 0,52s** (25,3 ms/tabuleiro, **16 grades distintas**); com `n_restarts=3` (Semana 2), atingiu **20/20 válidos (19 distintos = 95% de diversidade)** em `0,51s`. No Bônus 1 (`sudoku_9x9/`), a mesma energia estendida gerou um **Sudoku 9×9 completo e válido do zero em apenas 0,26s**! Isso ilustra concretamente o caráter **generativo** da LBM: sem nenhum dado de treino nem pistas de entrada, a máquina sintetiza amostras novas e diversas diretamente da variedade lógica de baixa energia $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})}$, algo estruturalmente fora do escopo de otimizadores discriminativos determinísticos.

11. **Limitações de cada abordagem (e achados dos Bônus 1 e 2):**
    - **LTN:** custo computacional alto em CPU (`LTNtorch` constrói broadcast cartesiano completo para quantificadores aninhados, ~33 ms/iteração no 4×4), forte sensibilidade à semente inicial (`var = 423,66 s²`) e vulnerabilidade a mínimos locais contínuos que se agravam fortemente na escala 9×9 (no Bônus 1, `LTNSudoku9x9` vetorizado resolveu `easy_45` em `3,74s`, mas estagnou em `32` violações no `classic_30` de 30 pistas).
    - **LBM:** exige calibração cuidadosa entre temperatura inicial e peso das cláusulas ($\tau_{\text{init}} = 15$ para $\lambda = 10$), requer *clamping* das unidades visíveis R5 para inferência condicional (sem *clamping*, cai em 1/4 nos testes da Semana 2) e, em escala 9×9 ($2^{729}$ estados), flips unitários puros misturam lentamente, exigindo movimentos estruturados (`block_swap`, que resolveu `classic_30` em `0,29s`!). Além disso, nosso Bônus 2 mostrou que *Parallel Tempering* em temperaturas fixas (`8/30`) tem mais dificuldade em atravessar degraus discretos $\Delta E = 10$ do que SA geométrico (`26/30`), enquanto *Block-Gibbs* alcança `22/30` em `106 ms`.
    - **MaxSAT Heurístico:** não oferece garantia formal de minimalidade do conjunto de pistas relaxadas (MCS mínimo), relaxando em média `1,25` pista nos UNSAT vs. exatamente `1,00` provado pelo oráculo exato **Partial MaxSAT (`RC2`)** do Bônus 2 (`30/30` em `2,23 ms`). A combinação híbrida **AC-3 + LBM + RC2** (Bônus 2) resolveu **30/30 em 3,32 ms**, demonstrando a sinergia máxima entre propagação simbólica exata e amostragem probabilística.

---

## 4. Trace de Resolução (4 Casos Completos) — por Ygor Gutierrz Pereira e André Silveira Cavalcanti

Abaixo apresentamos **4 casos reais e completos** extraídos diretamente de `data/protocol/protocol_report.json` (`seed=0`), cobrindo: (1) LBM + MaxSAT(`degree`) em UNSAT expondo erro R1; (2) LBM + MaxSAT(`greedy`) em UNSAT demonstrando os dois regimes e a iteração extra do `greedy`; (3) LTN + MaxSAT(`degree`) em UNSAT com curva `SatAgg`/`loss`; e (4) LTN + MaxSAT(`degree`) resgatando mínimo local em tabuleiro SAT difícil.

### Caso 1 — Board 10 (`medium`, UNSAT) com LBM + MaxSAT(`degree`) — 1 reparo (`0,455s`)

**Tabuleiro inicial (4 pistas — UNSAT sutil: nenhuma posição válida para o dígito 3 no Bloco 2):**
```text
. . | . 1
3 . | . .
----+----
. 2 | . .
. . | 3 .
```

**Trace da LBM — Chamada 0 (KB completa, 452 cláusulas):**
- `step=0`: $E=360{,}0$ (`36` viol) → `step=2000`: $E=160{,}0$ (`16` viol) → `step=4000`: $E=80{,}0$ (`8` viol) → `step=6000..20000`: platô em $E=60{,}0$ (`6` viol).
- Discriminação no estado bruto $\mathbf{x}$: **`R1=1, R2=3, R3=1, R4=1, R5=0`** (comprovando violação real de R1 na LBM!).

**Trace do MaxSAT(`degree`):**
- `iter=0`: `n_viol=6`, solução proposta `2431312442131332`, heurística `degree` seleciona diretamente a pista **`(4, 3)`** (maior grau de conflito) → relaxa pista `(4, 3)` na KB ativa (451 cláusulas).
- **Trace da LBM — Chamada 1 (KB relaxada):** `step=0`: $E=370{,}0$ (`37` viol) → `step=1000`: $E=100{,}0$ (`10` viol) → `step=3000`: $E=40{,}0$ (`4` viol) → **`step=3053`: $E=0{,}0$ (`0` viol — convergência exata!)**.
- `iter=1`: `n_viol=0`, `reset_cells=[]` → **FIM (`solved=True`, total = 1 reparo, pista relaxada `[(4, 3)]`, 3 pistas preservadas)**.

**Solução final válida (`0` violações na KB ativa):**
```text
2 4 | 3 1
3 1 | 4 2
----+----
4 2 | 1 3
1 3 | 2 4
```

---

### Caso 2 — Board 27 (`hard`, UNSAT) com LBM + MaxSAT(`greedy`) — 2 reparos (`0,706s`)

**Tabuleiro inicial (4 pistas — UNSAT sutil: o Bloco 4 fica sem posição válida para o dígito 2):**
```text
. . | . 2
1 . | . .
----+----
. . | 3 .
. . | 4 .
```

**Trace da LBM — Chamada 0:**
- `step=0`: $E=340{,}0$ (`34` viol) → `step=2000`: $E=120{,}0$ (`12` viol) → `step=4000..20000`: platô em $E=40{,}0$ (`4` viol, todas em **`R3=4`**).

**Trace do MaxSAT(`greedy`):**
- `iter=0`: `n_viol=4`, solução `3412124341322341`. Por evitar a penalidade imediata de R5, `greedy` escolhe a **célula livre `(2, 3)`** (Regime A — refinamento parcial preservando todas as pistas!).
- **Chamada 1 (refinamento parcial):** `step=0`: $E=100{,}0$ → `step=2000..20000`: estagna em $E=40{,}0$ (`n_viol=4`, `R3=4`).
- `iter=1`: `n_viol=4` (estagnação detectada!) → Regime B (fallback UNSAT): `greedy` seleciona a pista R5 ativa **`(1, 4)`** e remove sua *soft clause*.
- **Chamada 2 (KB relaxada):** `step=0`: $E=380{,}0$ → `step=1000`: $E=100{,}0$ → **`step=1733`: $E=0{,}0$ (`0` viol!)**.
- `iter=2`: `n_viol=0`, `reset_cells=[]` → **FIM (`solved=True`, total = 2 reparos, pista relaxada `[(1, 4)]`)**.

**Solução final válida:**
```text
2 4 | 1 3
1 3 | 2 4
----+----
4 2 | 3 1
3 1 | 4 2
```

---

### Caso 3 — Board 10 (`medium`, UNSAT) com LTN + MaxSAT(`degree`) — 1 reparo (`53,69s`)

**Tabuleiro inicial:** idêntico ao Caso 1 (4 pistas, UNSAT).

**Trace do LTN — Chamada 0 (`max_iter=2000`, `lr=1e-2`):**
- `iter=1`: `sat=0,7329`, `loss=9,7045` → `iter=200`: `sat=0,7719`, `loss=1,6026` → `iter=400`: `sat=0,8549`, `loss=0,6133` → `iter=800`: `sat=0,8791`, `loss=0,2656` → `iter=1400`: `sat=0,8820`, `loss=0,1715` → `iter=2000`: platô em `sat=0,8826`, `loss=0,1446` (`converged=False`).

**Trace do MaxSAT(`degree`):**
- `iter=0`: `n_viol=8`, solução `2341312342141432` (`R1=0` via `argmax`). Heurística `degree` seleciona a pista **`(2, 1)`** (dígito `3` da linha 2, que também gera o conflito no Bloco 2) e relaxa sua *soft clause* R5.
- **Trace do LTN — Chamada 1 (KB relaxada):** `iter=1`: `sat=0,7350`, `loss=7,8562` → `iter=100`: `sat=0,7527`, `loss=2,8900` → **`iter=200`: `sat=0,7733`, `loss=1,3483` (`converged=True`, `n_viol=0`!)**.
- `iter=1`: `n_viol=0`, `reset_cells=[]` → **FIM (`solved=True`, total = 1 reparo, pista relaxada `[(2, 1)]`)**.

**Solução final válida:**
```text
2 3 | 4 1
4 1 | 2 3
----+----
3 2 | 1 4
1 4 | 3 2
```

---

### Caso 4 — Board 20 (`hard`, SAT minimal de 4 pistas) com LTN + MaxSAT(`degree`) — 3 reparos (`143,17s`)

**Tabuleiro inicial (4 pistas minimais — SAT com solução única, porém difícil para o gradiente do LTN):**
```text
. . | . .
. . | 4 2
----+----
. . | 1 .
4 . | . .
```

**Trace do LTN + MaxSAT(`degree`):**
- **Chamada 0 (`iter=1..2000`):** `sat: 0,7329 → 0,8944`, `loss: 9,8227 → 0,1326` (`converged=False`). MaxSAT `iter=0`: **`n_viol=12`**, seleciona célula livre **`(1, 1)`** (Regime A — preserva todas as 4 pistas).
- **Chamada 1 (`iter=1..2000`):** `sat: 0,7350 → 0,9141`, `loss: 24,0332 → 0,1521` (`converged=False`). MaxSAT `iter=1`: **`n_viol=6`** (reduziu violações pela metade!), seleciona célula livre **`(2, 2)`**.
- **Chamada 2 (`iter=1..2000`):** `sat: 0,7348 → 0,8927`, `loss: 23,6295 → 0,1734`. MaxSAT `iter=2`: **`n_viol=12`** (estagnação no refinamento parcial!) → Regime B relaxa pista **`(2, 3)`** (`4`).
- **Chamada 3 (`iter=1..100`):** `sat: 0,7322 → 0,7525`, **`converged=True` em apenas 100 iterações!**
- MaxSAT `iter=3`: `n_viol=0`, `reset_cells=[]` → **FIM (`solved=True`, total = 3 reparos)**.

**Solução final válida:**
```text
2 3 | 4 1
1 4 | 3 2
----+----
3 2 | 1 4
4 1 | 2 3
```

---

## 5. Referências Consultadas — por Sofia Cavalcante Braga e Tiago Gil de Brito da Encarnação

1. **Tran, S., Mota, E., & d'Avila Garcez, A. (2026).** *Reasoning in Neurosymbolic AI: Logical Boltzmann Machines.* Material da disciplina Fundamentos de IA (ICOMP/UFAM) e `docs/teoria.md` / `docs/neurosymbolic_resumo.md`.
2. **Badreddine, S., d'Avila Garcez, A., Serafini, L., & Spranger, M. (2022).** Logic Tensor Networks. *Artificial Intelligence*, 303, 103649.
3. **Hinton, G. E. (2002).** Training products of experts by minimizing contrastive divergence. *Neural Computation*, 14(8), 1771–1800.
4. **Morris, P. (1993).** The Breakout Method for Escaping from Local Minima. *AAAI-93*, pp. 40–45.
5. **Dechter, R. (2003).** *Constraint Processing.* Morgan Kaufmann.
6. **Selman, B., Kautz, H. A., & Cohen, B. (1994).** Noise Strategies for Improving Local Search. *AAAI-94*, pp. 337–343.
7. **Cai, S., & Lei, Z. (2020).** Old techniques in new ways: Clause weighting, unit propagation and hybridization for maximum satisfiability (SATLike). *Artificial Intelligence*, 287, 103354.
8. **Orvalho, P., Alenyà, G., & Manyà, F. (2026).** MaxSAT-Based Feedback for Sudoku. *arXiv preprint*.
9. **Ignatiev, A., Morgado, A., & Marques-Silva, J. (2018–2019).** PySAT: A Python Toolkit for Prototyping with SAT Oracles & RC2: An Efficient MaxSAT Solver. *SAT 2018 / JSAT 2019*.
10. **Lewis, R. (2007).** Metaheuristics can solve Sudoku puzzles. *Journal of Heuristics*, 13(4), 387–401 (base para o operador `block_swap` no Bônus 9×9).
11. **LTNtorch (v1.0.2):** https://github.com/logictensornetworks/LTNtorch (consultado para compatibilidade de `Connective`, `Quantifier`, `AggregationOperator` e `SatAgg`).
12. **Assistência computacional (LLM — Antigravity / Google DeepMind):** utilizada como ferramenta de apoio na depuração de incompatibilidades da API `LTNtorch 1.0.2`, otimização do índice invertido $O(1)$ da LBM, geração/auditoria de testes `pytest` e revisão estrutural da documentação, com toda a validação experimental e verificação formal executada localmente pela equipe.
