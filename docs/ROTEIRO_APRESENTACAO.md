# Roteiro de Apresentação (Dividido em 2 Apresentadores) — Trabalho 3: Sudoku NeSy AI

> **Disciplina:** Fundamentos de Inteligência Artificial (IA Neuro-Simbólica) — **Prof. Edjard Mota** (ICOMP/UFAM)  
> **Projeto:** Trabalho 3 — *Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT* (+ 3 Bônus PF)  
> **Peso da Apresentação:** **10%** da nota do trabalho  
> **Formato:** **2 Apresentadores** (divisão equilibrada 50% / 50%) — calibrado para **12 minutos** (com indicação de corte rápido para **10 min** ou expansão para **15 min**) + 3–5 min de perguntas  
> **Equipe:** Ygor Gutierrz Pereira, André Silveira Cavalcanti, Sofia Cavalcante Braga, Tiago Gil de Brito, Gilson Martins Almeida

---

## 1. Mapa Geral da Apresentação (Divisão em 2 Blocos)

```mermaid
flowchart LR
    P1["Apresentador 1 (0:00 - 6:00): Motivacao + KB CNF + LTN (AggregProbSum) + LBM O(1) + Demo Vazio"] --> TRANS["Passagem de Bastao (6:00)"]
    TRANS --> P2["Apresentador 2 (6:00 - 12:00): MaxSAT (3 Heuristicas) + Experimento Par a Par (30 boards) + Traces + 3 Bonus PF + Conclusao"]
    P2 --> QA["Perguntas e Defesa (3 - 5 min)"]
```

| Bloco | Responsável | Slides | Duração Alvo | Tema Central |
| :--- | :--- | :---: | :---: | :--- |
| **Parte 1 — Fundamentos e Motores Neurais/Generativos** | **Apresentador 1** | Slides 1 a 6 | **6 min** *(5 min se curto)* | Problema NeSy, KB (448+$p$, 288 modelos), LTN (`AggregProbSum`), LBM ($E_{\text{LBM}}$, SA $O(1)$, *clamping*) + **Demo ao vivo #1** (geração do vazio) |
| **Parte 2 — Reparo Simbólico, Comparação Par a Par e Bônus** | **Apresentador 2** | Slides 7 a 12 | **6 min** *(5 min se curto)* | MaxSAT (`degree`/`random`/`greedy`), Benchmark 30 tabuleiros, Comparação Par a Par (5 perguntas + Figura 1), Traces, 3 Bônus PF (`9×9`, extras, SBC) + **Demo ao vivo #2** (9×9 + testes) |

---

## 2. Parte 1 — Roteiro do Apresentador 1 (Slides 1 a 6 | 0:00 – 6:00)

### Slide 1 — Capa e Problema (0:00 – 0:45)
- **O que mostrar no slide:** Título do trabalho, nomes dos 5 integrantes, link do repositório GitHub e o diagrama das 3 formas de raciocínio sobre a **mesma KB** (LTN = diferenciação, LBM = amostragem generativa, MaxSAT = reparo simbólico).
- **Fala sugerida:**
  > *"Bom dia/boa tarde, professor e colegas. Nós implementamos e comparamos três mecanismos de raciocínio em IA Neuro-Simbólica sobre exatamente a mesma Base de Conhecimento do Sudoku 4×4: LTN por diferenciação, LBM por amostragem generativa e MaxSAT por reparo simbólico — além dos três bônus da Prova Final: extensão para 9×9, estratégias extras de raciocínio e o relatório técnico no formato SBC. Eu vou apresentar a modelagem da KB, o LTN e a LBM; na sequência, [nome do Apresentador 2] apresenta o MaxSAT, os resultados experimentais par a par nos 30 tabuleiros e os três bônus."*

### Slide 2 — Por que Sudoku é Raciocínio e a Base de Conhecimento CNF (0:45 – 1:45)
- **O que mostrar no slide:**
  - 64 variáveis booleanas $x_{r,c,k}$ ($r,c,k \in \{1..4\}$), indexação DIMACS 1-indexada.
  - Tabela de contagem: **R1 (célula) = 112**, **R2 (linha) = 112**, **R3 (coluna) = 112**, **R4 (bloco 2×2) = 112** $\Rightarrow$ **448 cláusulas base** (sem deduplicar R4b contra R2b/R3b) + $p$ unitárias **R5**.
  - Selo de prova formal: **`Minisat22` enumerou exatamente os 288 Sudokus 4×4 válidos** a partir do tabuleiro vazio + achado de que `sample_boards.csv` contém **2 tabuleiros UNSAT sutis** (Boards 2 e 4) e 1 multi-solução (Board 5).
- **Fala sugerida:**
  > *"Em vez de busca cega sobre $4^{16}$ combinações, declaramos todas as leis do Sudoku como 448 cláusulas CNF sobre 64 variáveis proposicionais, mais uma cláusula unitária R5 por pista. Para garantir correção antes de treinar qualquer solver, exportamos a KB em DIMACS e validamos com `Minisat22`: no tabuleiro vazio, obtivemos exatamente os 288 modelos matemáticos do Sudoku 4×4 — e descobrimos que dois dos seis tabuleiros de exemplo (Boards 2 e 4) são sutilmente insatisfatíveis, o que guiou diretamente o desenho do nosso MaxSAT."*

### Slide 3 — Parte 1: LTN e o Achado do `AggregProbSum` (1:45 – 3:15)
- **O que mostrar no slide:**
  - Tradução de R1–R4 em *Product Real Logic* no `LTNtorch 1.0.2` (`AndProd`, `ImpliesReichenbach`, `AggregPMeanError(p=2)` para $\forall$/`SatAgg`).
  - Função de perda $\mathcal{L} = (1 - \mathrm{SatAgg}(R_1..R_4)) + \lambda\,\mathcal{L}_{\text{prefilled}}$.
  - **Destaque visual (quadro comparativo):** `AggregPMean(p=2)` em `[1,0,0,0]` dá `0,50` e sobe para `0,707` em `[1,1,0,0]` (recompensando duplicatas $\to$ **0/6** na ablação!) vs. nosso agregador nativo **`AggregProbSum`** ($1 - \prod_i (1 - \pi_1(x_i)) \approx 1{,}0$ em *one-hot* $\to$ **4/4 SAT** nos exemplos!).
- **Fala sugerida:**
  > *"No LTN, traduzimos R1 a R4 para lógica fuzzy diferenciável sobre um tensor contínuo $4\times 4\times 4$ treinado com Adam. Aqui fizemos nosso primeiro grande achado técnico: o agregador existencial padrão `AggregPMean` do LTNtorch avalia um vetor one-hot perfeito como apenas 0,50 e aumenta ao acender um segundo dígito na mesma célula, brigando diretamente com a regra de unicidade! Substituindo-o pelo dual $n$-ário exato de `AndProd` — o `AggregProbSum` — e adicionando uma pequena perturbação semeada para quebrar simetria dos gradientes, o LTN saltou de praticamente zero para resolver 4 de 4 tabuleiros satisfatíveis de exemplo em 150 a 300 iterações."*

### Slide 4 — Parte 2: LBM — Energia Lógica e Por que é Generativa (3:15 – 4:15)
- **O que mostrar no slide:**
  - Equação central: $\phi_i(\mathbf{x}) = \prod_{\ell \in C_i}(1 - \mathrm{val}_{\mathbf{x}}(\ell))$, $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$ e $p(\mathbf{x}) = \frac{1}{Z} e^{-E_{\text{LBM}}(\mathbf{x})}$.
  - Equivalência fundamental: $E_{\text{LBM}}(\mathbf{x}) = 0 \iff \mathbf{x} \models \text{KB}$.
  - Diferença conceitual: RBM aprende pesos de dados; **LBM injeta cláusulas lógicas diretamente na energia**, concentrando toda a probabilidade nas soluções válidas — logo **amostrar = gerar soluções**.
- **Fala sugerida:**
  > *"Já na Logical Boltzmann Machine, estendemos uma RBM transformando cada cláusula da mesma KB em uma penalidade de energia $\phi_i(\mathbf{x})$. Quando uma cláusula é satisfeita, $\phi_i$ zera; quando violada, soma $+\lambda$. Assim, a distribuição de Boltzmann $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})}$ concentra massa exatamente nos Sudokus válidos. É por isso que a LBM é um modelo generativo: amostrar dessa distribuição via Simulated Annealing gera soluções novas diretamente da lógica, sem precisar de exemplos de treino."*

### Slide 5 — Engenharia da LBM: $\Delta E$ Incremental $O(1)$, Clamping e Temperatura (4:15 – 5:15)
- **O que mostrar no slide:**
  - **Aceleração ~100×:** cada variável aparece em só 16–17 das 452 cláusulas $\to$ índice invertido + `sat_counts[c]` calcula $\Delta E$ em **$O(1)$** (~3 $\mu$s/passo; erro numérico $<10^{-12}$).
  - **2º grande achado (Calibração física):**
    - Sem *clamping*: 448 cláusulas R1–R4 esmagam 4 pistas R5 $\to$ só 1/4 resolvidos.
    - Com *clamping* condicional $p(\mathbf{x}_{\text{livres}} \mid \mathbf{x}_{\text{pistas}})$ + $\tau_{\text{init}} = 15{,}0$ (adequado a $\lambda = 10$): **4/4 SAT em 5–134 ms!**
- **Fala sugerida:**
  > *"Para rodar o Simulated Annealing rápido, exploramos a esparsidade do grafo lógico: cada bit incide em apenas 16 ou 17 cláusulas. Com um índice invertido e contagem incremental de literais satisfeitos, avaliamos $\Delta E$ em tempo $O(1)$ — 60 mil passos rodam em 0,20 segundos com exatidão verificada até $10^{-12}$. Além disso, descobrimos que fixar (clamp) as pistas observadas como unidades visíveis — fazendo inferência condicional — e calibrar $\tau_{\text{init}}=15$ para $\lambda=10$ elevou a taxa nos tabuleiros satisfatíveis de 1/4 para 100%."*

### Slide 6 — Prova Prática de Generatividade + Demo ao Vivo #1 (5:15 – 6:00)
- **O que mostrar no slide:** 3 grades 4×4 distintas geradas do zero + números reais: **20/20 válidos (19 únicos = 95% diversidade) em `0,51s`** (3 restarts) e **17/20 (16 únicos) em `0,52s`** (1 restart).
- **Demo rápida opcional (5–10s no terminal):**
  ```bash
  python -m sudoku.lbm_solver
  ```
- **Passagem de bastão para o Apresentador 2:**
  > *"Aqui vemos a LBM gerando Sudokus completamente novos a partir de um tabuleiro 100% vazio em meio segundo, comprovando seu caráter generativo. Mas o que acontece quando o solver cai em mínimo local ou quando o tabuleiro de entrada tem pistas contraditórias? Agora passo a palavra para [nome do Apresentador 2], que vai mostrar o MaxSAT Repair, a comparação par a par LTN × LBM nos 30 tabuleiros e nossos três bônus."*

---

## 3. Parte 2 — Roteiro do Apresentador 2 (Slides 7 a 12 | 6:00 – 12:00)

### Slide 7 — Parte 3: MaxSAT Repair e as 3 Heurísticas Obrigatórias (6:00 – 7:10)
- **O que mostrar no slide:**
  - Fluxograma do laço `repair()` em **2 Regimes**:
    - **Regime A (Mínimo local em tabuleiro SAT):** preserva 100% das pistas R5, libera células escolhidas + vizinhas de conflito (com conjunto tabu).
    - **Regime B (Tabuleiro UNSAT / estagnação):** relaxa pista R5 (*soft clause*), reconstrói KB ativa e re-invoca o solver.
  - As 3 heurísticas: **`degree`** (maior grau em cláusulas violadas), **`random`** (*random walk*), **`greedy`** (menor violação após reset — tratando `_eval_literal(0)==0` sem inicializar com `v_before`).
- **Fala sugerida:**
  > *"Obrigado, [Apresentador 1]. No MaxSAT Repair, tratamos R1 a R4 como hard clauses e as pistas R5 como soft clauses. Nosso laço opera em dois regimes: se o conflito está em células livres, primeiro tentamos refinamento parcial preservando todas as pistas válidas; se a heurística escolhe uma pista ou o refinamento estagna — como nos tabuleiros UNSAT — relaxamos aquela soft clause R5 e re-invocamos o solver. Implementamos as três heurísticas obrigatórias (`degree`, `random` e `greedy`), destacando um cuidado técnico importante em `greedy`: como `_eval_literal` do template retorna zero para células vazias mesmo em literais negativos, ordenamos diretamente pelo menor `v_after` resultante em vez de exigir redução abaixo de `v_before`."*

### Slide 8 — Benchmark de 30 Tabuleiros e Resultados Principais (7:10 – 8:10)
- **O que mostrar no slide:**
  - Composição do `data/benchmark_30.csv` validado via `Minisat22`: 10 fáceis (10 SAT), 10 médios (9 SAT + 1 UNSAT), 10 difíceis (4 minimais + 3 multi-solução + 3 UNSAT).
  - **Tabela Principal (Resumo 30 tabuleiros, `seed=0`):**
    - LTN: **19/30 (63,3%)**, `29,23s`
    - LBM: **26/30 (100% dos SAT)**, **`0,099s`** (**296× mais rápida!**)
    - LTN + MaxSAT(`degree`): **21/30 (70,0%)**, `50,12s` *(limitado pelo `timeout=120s`)*
    - **LBM + MaxSAT(`degree`):** **30/30 (100,0%)**, **`0,126s`**, `0,00` violações!
  - **Ranking Tabela 2.4 (LBM):** **`degree`** (`0,20` reparos / `0,126s`) > `random` (`0,23` / `0,144s`) > `greedy` (`0,30` / `0,172s`).
- **Fala sugerida:**
  > *"Validamos 30 tabuleiros distintos com Minisat22 — 26 satisfatíveis e 4 UNSAT sutis sem conflito direto. Os resultados são bem claros: a LBM pura resolveu 100% dos 26 tabuleiros satisfatíveis em 99 milissegundos de média — quase 300 vezes mais rápida que o LTN. Com o MaxSAT, LBM + degree fechou 30 de 30 em 126 milissegundos! Entre as heurísticas, `degree` venceu tanto na LBM quanto no LTN porque ataca diretamente a pista que é hub de mais cláusulas violadas, enquanto `greedy` tende a gastar uma iteração extra tentando limpar células livres antes de tocar em uma pista R5."*

### Slide 9 — Comparação Direta Par a Par LTN × LBM (As 5 Perguntas) (8:10 – 9:30)
- **O que mostrar no slide:** **Figura 1 do `relatorio.pdf`** (painel (a) Taxa de Resolução e painel (b) Padrão de Erro R1–R4!) + caixa com a **Matriz de Concordância 2×2** (`19 / 0 / 7 / 4`) e os números das 5 perguntas:
  1. **Solução idêntica?** `18/30` idênticos; **Board 24 (multi-solução)**: ambos acertam com **12 células diferentes**!
  2. **Velocidade por dificuldade:** LBM vence **30/30** (`533×` fácil, `328×` médio, `218×` difícil).
  3. **Estabilidade (3 sementes):** LTN variância temporal **`423,66 s²`** (`19/30` variam) vs. LBM **`0,0063 s²`** (**67.000× mais estável!**).
  4. **Concordância 2×2:** `19` ambos, `0` só LTN, `7` só LBM, `4` ambos falham (os 4 UNSAT).
  5. **Padrão de erro R1–R4 (90 runs):** LTN **`R1 = 0%`** (`argmax`) vs. LBM **`R1 = 15,2%`** no vetor binário $\mathbf{x}$!
- **Fala sugerida:**
  > *"Na comparação par a par com a mesma semente, cinco resultados se destacam. Primeiro, no Board 24 — que tem duas soluções válidas — LTN e LBM resolveram com zero violações, mas chegaram a tabuleiros que diferem em todas as 12 células livres! Segundo, a LBM venceu em tempo nos 30 tabuleiros, mantendo vantagem acima de 200 vezes mesmo nos difíceis. Terceiro, em três sementes, a variância de tempo do LTN foi de 423 segundos quadrados contra 0,006 da LBM — 67 mil vezes menor. Quarto, a matriz 2×2 mostra dominância estrita da LBM (`7` contra `0`). E quinto — talvez o achado mais interessante — o gráfico à direita mostra o padrão de erro: o LTN jamais viola R1 (0% em 33 falhas) porque o `argmax` força um número por célula, descarregando tudo em linha, coluna e bloco; já a LBM opera nos 64 bits reais e prefere deixar uma célula vazia (`R1 = 15,2%`) quando há contradição UNSAT, pois custa menos energia global!"*

### Slide 10 — Traces Reais de Resolução (9:30 – 10:15)
- **O que mostrar no slide:** Comparação visual lado a lado de 2 traces reais:
  - **Board 10 (UNSAT) — LBM + `degree`:** Chamada 0 ($E=360 \to 60$, `R1=1`) $\to$ relaxa `(4,3)` $\to$ Chamada 1 ($E=0$ em 3.053 passos, **1 reparo, `0,45s`**).
  - **Board 27 (UNSAT) — LBM + `greedy`:** `iter=0` tenta célula livre `(2,3)` $\to$ estagna em 4 viol $\to$ `iter=1` relaxa pista `(1,4)` $\to$ Chamada 2 ($E=0$ em 1.733 passos, **2 reparos, `0,71s`**).
- **Fala sugerida:**
  > *"Esses dois traces ilustram exatamente a diferença entre `degree` e `greedy`: no Board 10, `degree` identifica imediatamente a pista `(4,3)` e resolve em 1 reparo em menos de meio segundo; já no Board 27, `greedy` tenta primeiro reparar a célula livre `(2,3)` preservando as pistas, detecta estagnação no Regime A e só no passo seguinte relaxa `(1,4)`, resolvendo em 2 reparos."*

### Slide 11 — Os 3 Bônus da Prova Final (+ Demo ao Vivo #2) (10:15 – 11:25)
- **O que mostrar no slide:** Tabela compacta com os 3 Bônus:
  1. **Bônus 1 (`sudoku_9x9/`, +10 PF):** 729 variáveis, **11.988 cláusulas**. LBM 9×9 (`block_swap`) resolve o clássico de 30 pistas em **`0,29s`**, gera um 9×9 válido do vazio em **`0,26s`** e LBM+MaxSAT corrige `unsat_31` em **1 reparo** (`relaxed=[(1,3)]`, igual ao oráculo `RC2`); LTN 9×9 vetorizado resolve `easy_45` em `3,74s`.
  2. **Bônus 2 (`extra_strategies.py`, +10 PF):** Ablação fuzzy LTN (`AggregPMean` `0/6` $\to$ **`AggregOrLuk` `6/6`**!), `Block-Gibbs` (`22/26`, `106 ms`), `Parallel Tempering` (`8/26`), Oráculo exato `RC2` (`30/30`, `2,23 ms`) e Híbrido `AC-3+LBM+RC2` (`30/30`, `3,32 ms`).
  3. **Bônus 3 (`relatorio.pdf`, +5 PF):** Artigo completo de **5 páginas** no formato oficial da SBC.
- **Demo rápida opcional (5–10s no terminal):**
  ```bash
  python -m sudoku_9x9.benchmark_9x9
  ```
- **Fala sugerida:**
  > *"Além do escopo principal, entregamos os três bônus da Prova Final. Em `sudoku_9x9/`, escalamos para 729 variáveis e 11.988 cláusulas: a LBM resolve o Sudoku clássico de 30 pistas em 0,29 segundos, gera um 9×9 do vazio em 0,26 segundos e o MaxSAT corrige uma inconsistência sutil em exatamente 1 reparo, empatando com o oráculo exato RC2. Nas estratégias extras, mostramos que o agregador `OrLuk` leva o LTN a 6/6 na ablação, implementamos Block-Gibbs e Parallel Tempering na LBM, e criamos um híbrido AC-3 + LBM + RC2 que resolve os 30 tabuleiros em 3,3 milissegundos. Por fim, consolidamos tudo no `relatorio.pdf` de 5 páginas no formato SBC."*

### Slide 12 — Conclusão, Limitações e Abertura para Perguntas (11:25 – 12:00)
- **O que mostrar no slide:** 3 conclusões-chave (LBM+MaxSAT domina raciocínio combinatório puro; LTN tem papel complementar em pipelines neurais diferenciáveis ponta a ponta; híbridos simbólico+estocástico unem o melhor dos dois mundos) + selo **`40/40 testes pytest passando`** + QR/link do GitHub.
- **Fala sugerida:**
  > *"Concluindo: sobre exatamente a mesma KB, a LBM combinada ao MaxSAT(`degree`) entregou o melhor equilíbrio entre raciocínio probabilístico generativo e reparo simbólico, tanto em 4×4 quanto em 9×9; já o LTN se destaca quando precisamos de diferenciação ponta a ponta acoplada a redes perceptuais — desde que escolhida a semântica fuzzy correta. Todo o projeto está reproduzível no GitHub com 40 testes automatizados passando. Obrigado, e ficamos à disposição para perguntas!"*

---

## 4. Guia de Cortes de Tempo (10 min vs. 15 min)

- **Se o professor der apenas 10 minutos (5 min cada):** pular as execuções ao vivo no terminal (mostrar os prints nos slides) e condensar os Slides 5 e 10 em 30 segundos cada.
- **Se o professor der 15 minutos (7,5 min cada):** rodar as duas demos ao vivo (`python -m sudoku.lbm_solver` no Slide 6 e `python -m sudoku_9x9.benchmark_9x9` no Slide 11) + abrir a página 4 de `relatorio.pdf` para mostrar a Figura 1.

---

## 5. Banco de Perguntas Prováveis do Prof. Edjard Mota (Quem Responde?)

| Pergunta Provável da Banca | Quem Responde | Resposta Curta e Precisa |
| :--- | :---: | :--- |
| *"Por que não deduplicar R4b contra R2b/R3b na KB?"* | **Ap. 1** | Para manter a contagem canônica exata de 112 cláusulas por regra (448 base), compatível com o enunciado e o `_grader.py`, além de permitir auditoria limpa de violações por bloco R4. |
| *"Por que o LTN padrão falhava antes do `AggregProbSum`?"* | **Ap. 1** | `AggregPMean(p=2)` avalia `[1,0,0,0]` como `0,50` e cresce em `[1,1,0,0]`, gerando gradiente que compete com `at_most`. `AggregProbSum` (e `AggregOrLuk`) atingem `1,0` em *one-hot* sem premiar duplicatas. |
| *"Por que a LBM é generativa e o LTN não?"* | **Ap. 1** | A LBM define explicitamente $p(\mathbf{x}) = \frac{1}{Z}e^{-E_{\text{LBM}}(\mathbf{x})}$ sobre a variedade lógica ($E=0$); amostrar gera novas soluções válidas do zero (20/20 no 4×4 e 9×9 em 0,26s). O LTN otimiza deterministicamente um único tensor por gradiente. |
| *"Por que a LBM precisou de clamping e `tau_init=15`?"* | **Ap. 1** | Sem *clamping*, 448 cláusulas R1–R4 dominam 4 pistas R5 criando mínimos locais que ignoram pistas. Fixar as pistas realiza inferência condicional $p(\mathbf{x}_{\text{livres}}\mid\mathbf{x}_{\text{pistas}})$, e $\tau_{\text{init}}=15$ dá $e^{-10/15}\approx 0{,}51$ contra $0{,}135$ em $\tau=5$. |
| *"Por que `degree` venceu `greedy` no MaxSAT?"* | **Ap. 2** | `degree` escolhe o *hub* de maior conflito (pista inconsistente) em $O(|V|)$. `greedy` sofre de miopia de 1 passo: como zerar pista R5 gera penalidade R5 imediata em `count_violations`, ele tenta limpar uma célula livre antes, gastando 1 iteração extra. |
| *"Por que o LTN+MaxSAT só subiu de 19 para 21/30?"* | **Ap. 2** | Pelo `timeout=120s`: cada falha de 2000 iters do LTN leva cerca de 66s, só cabendo 1 ciclo de reparo antes do corte de tempo (sem corte, o Caso 4 mostra que o MaxSAT resgata o LTN em 3 reparos / 143s). Na LBM (cerca de 0,08s), cabem todos os 10 ciclos em $<1\text{s}$. |
| *"O que o padrão `R1=0%` no LTN vs `R1=15,2%` na LBM prova?"* | **Ap. 2** | Mostra a diferença entre otimização contínua pós-discretizada (`argmax` força 1 dígito por célula) e amostragem discreta direta sobre variáveis booleanas (onde deixar uma célula vazia pode minimizar a energia global em UNSAT). |
| *"Por que `Parallel Tempering` teve menos acerto que SA na LBM?"* | **Ap. 2** | Em paisagens discretas com degraus altos ($\Delta E = \pm 10$), réplicas em temperaturas fixas têm baixa taxa de troca através da transição de fase $T_c \approx 3{,}5$, enquanto o resfriamento contínuo do SA atravessa $T_c$ suavemente. |
