# Guia Didático Completo — Semana 1 (KB Proposicional, LTN e Logging)

> **Disciplina:** Fundamentos de Inteligência Artificial (IA Neuro-Simbólica) — **Prof. Edjard Mota** (ICOMP/UFAM)
> **Projeto:** Trabalho 3 — *Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT*
> **Equipe:** Ygor Gutierrz Pereira, André Silveira Cavalcanti, Sofia Cavalcante Braga, Tiago Gil de Brito, Gilson Martins Almeida
> **Objetivo deste documento:** explicar de forma clara, intuitiva e tecnicamente rigorosa **tudo o que foi construído na Semana 1**, **como funciona cada equação e cada bloco de código**, **quais armadilhas reais encontramos e resolvemos** e **como defender essas escolhas no relatório e na apresentação**.

---

## 1. Visão Geral: Onde a Semana 1 se Encaixa no Trabalho

O Trabalho 3 investiga o lema central da IA Neuro-Simbólica (*NeSy AI*): **"aprenda um pouco, raciocine um pouco"**. Em vez de usar uma rede neural caixa-preta que tenta "adivinhar" Sudokus sem garantia lógica, comparamos **três mecanismos formais de raciocínio** operando sobre **exatamente a mesma Base de Conhecimento (KB)**:

```mermaid
flowchart LR
    T["Tabuleiro 4x4 (Entrada)"] --> KB["Base de Conhecimento CNF (448 + p clausulas)"]
    KB --> SAT["Validacao Exata (Minisat22 / pySAT)"]
    KB --> LTN["Parte 1: LTN (Diferenciacao / Adam)"]
    KB --> LBM["Parte 2: LBM (Amostragem / SA - Semana 2)"]
    LTN --> MS["Parte 3: MaxSAT Repair (Semana 2-3)"]
    LBM --> MS
    LTN --> LOG["Logging + Diagnostico R1-R5"]
    LBM --> LOG
    MS --> LOG
```

Na **Semana 1**, concluímos toda a fundação do projeto:

| Módulo / Arquivo | Papel na Semana 1 | Verificação |
| :--- | :--- | :--- |
| [kb.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/kb.py) | Gera a KB proposicional completa (regras R1–R5 = `448 + p` cláusulas) e exporta para DIMACS CNF | Provada via `Minisat22` (**288 modelos exatos**) |
| [ltn_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py) | Traduz R1–R4 para *Real Logic* (`LTNtorch`), cria `AggregProbSum`, otimiza com Adam e extrai solução | **4/4 tabuleiros SAT resolvidos** (`lr=1e-2`) |
| [logging_utils.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/logging_utils.py) | Logger padronizado, formatação 4×4 e auditoria de violações separadas por R1, R2, R3, R4 e R5 | Testado e integrado ao LTN |
| [test_week1.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week1.py) | Suíte automatizada de 11 testes unitários e de integração | **11/11 passando** via `pytest` |
| [GEMINI.md](file:///c:/Users/ygorg/3_trabalho_FIA/GEMINI.md) | Memória persistente do enunciado, contratos do `_grader.py`, equipe e achados técnicos | Atualizado |

---

## 2. Módulo 1 — A Base de Conhecimento Proposicional ([kb.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/kb.py))

### 2.1 Por que Sudoku é um problema de raciocínio (e não de busca cega)?
Um tabuleiro 4×4 tem 16 células, cada uma podendo receber um dígito em $\{1, 2, 3, 4\}$. Se tentássemos testar todas as combinações possíveis sem usar lógica, teríamos $4^{16} = 4.294.967.296$ estados — dos quais apenas **288** são Sudokus válidos!

Raciocinar sobre o Sudoku significa declarar explicitamente **as regras que definem o que é válido** (a Base de Conhecimento) e deduzir ou otimizar atribuições que satisfaçam todas essas restrições simultaneamente.

### 2.2 Representação por 64 Variáveis Proposicionais
Como a lógica proposicional clássica trabalha com variáveis booleanas (Verdadeiro/Falso), não podemos ter uma variável inteira `celula(r,c) = 3`. Em vez disso, usamos codificação *one-hot* proposicional: para cada linha $r \in \{1..4\}$, coluna $c \in \{1..4\}$ e dígito $k \in \{1..4\}$, criamos uma variável booleana:

$$x_{r,c,k} \;\equiv\; \text{``a célula }(r,c)\text{ contém o número }k\text{''}$$

São $4 \times 4 \times 4 = \mathbf{64}$ variáveis. Em [kb.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/kb.py#L9-L10), um **literal** é uma tupla 1-indexada `(r, c, k, sign)`:
- `sign = +1` representa o literal positivo $x_{r,c,k}$ ("a célula $(r,c)$ contém $k$").
- `sign = -1` representa o literal negativo $\neg x_{r,c,k}$ ("a célula $(r,c)$ **não** contém $k$").

Para exportar a KB para solvers SAT externos (formato DIMACS), cada tripla $(r, c, k)$ vira um inteiro único em $\{1..64\}$ por meio de [`var_index`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/kb.py#L124-L126):

$$\mathrm{var\_index}(r, c, k) = (r - 1)\cdot 16 + (c - 1)\cdot 4 + k$$

**Exemplo prático:** a célula da linha 2, coluna 3 contendo o dígito 4 tem índice $(2-1)\cdot 16 + (3-1)\cdot 4 + 4 = 16 + 8 + 4 = \mathbf{28}$. No arquivo `.cnf`, o literal positivo $x_{2,3,4}$ é escrito como `28`, e o negativo $\neg x_{2,3,4}$ como `-28`.

### 2.3 O que é CNF e como a Lei de De Morgan entra nas regras?
Uma fórmula está em **CNF (Forma Normal Conjuntiva)** quando é um **E ($\land$) de cláusulas**, e cada cláusula é um **OU ($\lor$) de literais**.

No Sudoku, toda regra estrutural diz *"exatamente um elemento é verdadeiro"*, o que se divide em duas partes:
1. **Pelo menos um (*at least one*):** já é naturalmente uma cláusula positiva de tamanho 4:
   $$x_1 \lor x_2 \lor x_3 \lor x_4$$
2. **No máximo um (*at most one*):** para cada par distinto $(a, b)$, proibimos que ambos sejam verdadeiros ao mesmo tempo: $\neg(x_a \land x_b)$. Essa expressão ainda **não** está em CNF (tem uma negação fora de um `AND`), então aplicamos a **Lei de De Morgan**:
   $$\neg(x_a \land x_b) \;\equiv\; (\neg x_a \lor \neg x_b)$$
   Isso produz uma **cláusula binária negativa** `[(..., -1), (..., -1)]` para cada um dos $\binom{4}{2} = 6$ pares possíveis!

### 2.4 As 5 Famílias de Regras (R1–R5) e a Contagem Exata `448 + p`

Implementamos cada família diretamente nas funções [kb.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/kb.py#L27-L120):

| Regra | Função no código | Significado lógico | Cláusulas tam. 4 | Cláusulas binárias | Subtotal |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **R1** | `clause_cell_has_value`, `clause_cell_unique` | Para cada uma das 16 células $(r,c)$, há exatamente um dígito $k \in \{1..4\}$ | 16 | $16 \times 6 = 96$ | **112** |
| **R2** | `clause_row_has_value`, `clause_row_unique` | Para cada linha $r$ e cada dígito $k$ (16 pares), $k$ aparece em exatamente uma coluna $c$ | 16 | $16 \times 6 = 96$ | **112** |
| **R3** | `clause_col_has_value`, `clause_col_unique` | Para cada coluna $c$ e cada dígito $k$ (16 pares), $k$ aparece em exatamente uma linha $r$ | 16 | $16 \times 6 = 96$ | **112** |
| **R4** | `clause_block_has_value`, `clause_block_unique` | Para cada bloco $b \in \{1..4\}$ e cada dígito $k$ (16 pares), $k$ aparece em exatamente uma das 4 células de `block_cells(b)` | 16 | $16 \times 6 = 96$ | **112** |
| **R5** | `clause_prefilled` | Para cada pista $T_{r-1, c-1} = k^\ast \neq 0$, emite cláusula unitária `[(r, c, k*, +1)]` | — | — | **$p$** |
| **Total** | `build_kb(board)` | $R_1 \cup R_2 \cup R_3 \cup R_4 \cup R_5$ | **64** | **384** | **`448 + p`** |

> [!IMPORTANT]
> **Por que NÃO removemos cláusulas repetidas entre R4b e R2b/R3b?**
> Duas células no mesmo bloco 2×2 que compartilham linha (ex.: `(1,1)` e `(1,2)`) ou coluna (ex.: `(1,1)` e `(2,1)`) geram cláusulas binárias idênticas às de R2b e R3b. **Não deduplicamos propositalmente** por dois motivos:
> 1. O enunciado e o corretor automático (`_grader.py`) exigem exatamente **448 cláusulas** base (`448 + p` no total).
> 2. A ordem fixa de 112 cláusulas por família (`0..111` = R1, `112..223` = R2, `224..335` = R3, `336..447` = R4, `448..` = R5) permite que o nosso módulo de diagnóstico identifique exatamente qual regra foi violada sem ambiguidade.

### 2.5 Prova Formal da KB com SAT Solver (`Minisat22`) e Auditoria do Dataset

Para termos **certeza matemática** (e não apenas "achismo") de que nossa KB não tem nenhum bug sutil de índice, instalamos `python-sat` e submetemos os arquivos DIMACS gerados por [`write_cnf`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/kb.py#L128-L151) ao solver SAT exato **Minisat22**:

1. **Prova de Corretude (*Soundness*) e Completude (*Completeness*) no tabuleiro vazio:**
   - Pedimos ao `Minisat22` para enumerar **todos** os modelos booleanos que satisfazem as 448 cláusulas de R1–R4.
   - Resultado: **exatamente 288 modelos** — que é o número matemático exato de Sudokus 4×4 válidos existentes!
   - Verificamos que **todos os 288 modelos** formam grades 4×4 válidas (nenhuma solução inválida passa = *corretude*; nenhuma solução válida fica de fora = *completude*).

2. **Descoberta Crítica em [sample_boards.csv](file:///c:/Users/ygorg/3_trabalho_FIA/data/sample_boards.csv):**
   Ao validar os 6 tabuleiros fornecidos pelo professor via DIMACS + `Minisat22`, descobrimos algo fundamental que poucos perceberiam olhando a olho nu:

| Board | Dificuldade | Pistas ($p$) | Cláusulas | Status SAT | Soluções | Diagnóstico |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 0 | `easy` | 4 | 452 | `SATISFIABLE` | 1 | Solução única |
| 1 | `easy` | 5 | 453 | `SATISFIABLE` | 1 | Solução única |
| **2** | `medium` | 4 | 452 | **`UNSATISFIABLE`** | **0** | **Inconsistente!** |
| 3 | `medium` | 4 | 452 | `SATISFIABLE` | 1 | Solução única |
| **4** | `hard` | 4 | 452 | **`UNSATISFIABLE`** | **0** | **Inconsistente!** |
| 5 | `hard` | 4 | 452 | `SATISFIABLE` | **2** | **Múltiplas soluções** |

**Por que os Boards 2 e 4 são impossíveis mesmo sem nenhuma pista repetida na mesma linha/coluna/bloco?**

```text
Board 2 (medium - UNSAT):           Board 4 (hard - UNSAT):
. . | . 1                           . . | . 2
3 . | . .                           1 . | . .
----+----                           ----+----
. 2 | . .                           . . | 3 .
. . | 3 .                           . . | 4 .
```

- **No Board 2:** olhe para o **Bloco 2** (canto superior direito). Onde colocar o dígito `3`? A linha 2 já tem `3` em `(2,1)`, a coluna 3 já tem `3` em `(4,3)`, e a célula `(1,4)` já está ocupada por `1`. **Não sobra nenhuma célula possível para o `3` no Bloco 2!**
- **No Board 4:** olhe para o **Bloco 4** (canto inferior direito). As células `(3,3)=3` e `(4,3)=4` estão ocupadas, restando apenas `(3,4)` e `(4,4)` para receber `{1, 2}`. Porém a coluna 4 já tem `2` em `(1,4)`. **Não sobra nenhuma célula possível para o `2` no Bloco 4!**

> [!TIP]
> **Conexão direta com o resto do trabalho:**
> Essa auditoria explica duas peças-chave do enunciado:
> - Na **Parte 3 (MaxSAT)**, o enunciado afirma que *"se o tabuleiro for inconsistente, algumas pistas R5 precisam ser relaxadas"* — os Boards 2 e 4 são casos reais de inconsistência lógica!
> - Na **Semana 3**, como o protocolo experimental exige **30 tabuleiros** (10 fáceis, 10 médios, 10 difíceis), vamos gerar e validar `data/benchmark_30.csv` com `Minisat22` para controlar exatamente quais instâncias têm solução única ou múltipla (como o Board 5).

---

## 3. Módulo 2 — Raciocínio por Diferenciação com LTN ([ltn_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py))

### 3.1 A Ideia Central: Como Fazer Gradiente Atravessar Regras Lógicas?
Em lógica booleana clássica, os valores saltam abruptamente entre `0` e `1` — a derivada é zero em quase todo lugar e indefinida nos saltos, logo **não é possível usar descida de gradiente**.

As **Logic Tensor Networks (LTN)** (Badreddine et al., 2022) resolvem isso com a linguagem **Real Logic**:
1. Em vez de bits fixos, o modelo [`LTNSudoku`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L83-L96) mantém um tensor contínuo treinável `x_tensor` de forma `(4, 4, 4)` (64 parâmetros reais em $(-\infty, +\infty)$).
2. A função sigmoide transforma cada logit em um **grau de verdade contínuo** em $(0, 1)$:
   $$x(r, c, k) = \sigma\bigl(x_{\text{tensor}}[r, c, k]\bigr) = \frac{1}{1 + e^{-x_{\text{tensor}}[r, c, k]}}$$
3. Cada conectivo e quantificador lógico vira uma **operação fuzzy diferenciável** (*Product Real Logic*).
4. As 4 fórmulas fechadas $R_1, R_2, R_3, R_4 \in [0, 1]$ são combinadas por `SatAgg` em uma satisfação global, e o otimizador **Adam** minimiza a perda:
   $$\mathcal{L} = \bigl(1 - \mathrm{SatAgg}(R_1, R_2, R_3, R_4)\bigr) + \lambda \cdot \mathcal{L}_{\text{prefilled}}$$

```mermaid
flowchart TD
    P["Parametros x_tensor (4x4x4)"] --> SIG["sigmoid -> Graus de verdade em (0,1)"]
    SIG --> X["Predicado x(r, c, k)"]
    SIG --> XB["Predicado x_block(b, dr, dc, k)"]
    X --> R1["R1: Celula (at_least AND at_most)"]
    X --> R2["R2: Linha (at_least AND at_most)"]
    X --> R3["R3: Coluna (at_least AND at_most)"]
    XB --> R4["R4: Bloco 2x2 (at_least AND at_most)"]
    R1 --> AGG["SatAgg(R1, R2, R3, R4)"]
    R2 --> AGG
    R3 --> AGG
    R4 --> AGG
    SIG --> PL["prefilled_loss (pistas R5)"]
    AGG --> LOSS["Loss = (1 - SatAgg) + lambda * prefilled_loss"]
    PL --> LOSS
    LOSS --> BACK["loss.backward() + Adam.step()"]
    BACK --> P
    SIG --> EXT["extract_solution: argmax_k + preserva fixas"]
    EXT --> CHK["violations_by_rule == 0?"]
```

### 3.2 Operadores Fuzzy Adotados (*Product Real Logic* Estável)

Em [ltn_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L65-L80), configuramos a semântica fuzzy da *Product Real Logic* (recomendada em Badreddine et al., 2022 por produzir gradientes mais informativos do que Gödel/Łukasiewicz):

| Símbolo Lógico | Operador em `LTNtorch` | Fórmula Matemática | Por que usamos `stable=True`? |
| :--- | :--- | :--- | :--- |
| $\neg a$ | `NotStandard()` | $1 - a$ | Derivada constante $-1$ |
| $a \land b$ | `AndProd(stable=True)` | $\pi_0(a)\cdot\pi_0(b)$ | Sem $\pi_0$, se $a=b=0$ o gradiente zera (*vanishing gradient*) |
| $a \to b$ | `ImpliesReichenbach(stable=True)` | $1 - \pi_0(a) + \pi_0(a)\pi_1(b)$ | Evita gradiente nulo no canto $a=0, b=1$ |
| $\forall_i\, x_i$ | `AggregPMeanError(p=2, stable=True)` | $1 - \left(\frac{1}{n}\sum_i (1 - \pi_1(x_i))^2\right)^{1/2}$ | Sem $\pi_1$, derivada de $(1-x)^2$ explode/zera em $x=1$ |
| $\exists_i\, x_i$ | **`AggregProbSum(stable=True)`** | $1 - \prod_i \bigl(1 - \pi_1(x_i)\bigr)$ | Dual $n$-ário exato de `AndProd` (ver Seção 3.5!) |
| $\mathrm{SatAgg}$ | `SatAgg(AggregPMeanError(p=2))` | $1 - \left(\frac{1}{4}\sum_{j=1}^4 (1 - \pi_1(R_j))^2\right)^{1/2}$ | Penaliza mais fortemente a regra menos satisfeita |

As projeções de estabilidade internas da `LTNtorch` usam $\epsilon = 10^{-4}$:
$$\pi_0(x) = (1 - \epsilon)x + \epsilon \in (0, 1], \qquad \pi_1(x) = (1 - \epsilon)x \in [0, 1)$$

### 3.3 Como `x_block` Reorganiza o Tensor para a Regra R4
Para expressar a regra de bloco 2×2 sem laços em Python, [`LTNSudoku.x_block`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L91-L96) faz três transformações puras de visualização de eixos sobre `x_tensor` de forma `(4, 4, 4)`:
1. `.reshape(2, 2, 2, 2, 4)` divide a linha $r \in \{0..3\}$ em `(br, dr)` (bloco-linha `0..1`, deslocamento interno `0..1`) e a coluna $c \in \{0..3\}$ em `(bc, dc)`.
2. `.permute(0, 2, 1, 3, 4)` agrupa os índices de bloco juntos na frente: `(br, bc, dr, dc, k)`.
3. `.reshape(4, 2, 2, 4)` funde `(br, bc)` no índice de bloco `b = 2*br + bc` $\in \{0..3\}$, gerando `(b, dr, dc, k)` — **100% compatível com `block_cells(b)` e `block_of(r, c)` de `kb.py`** (verificado no teste unitário [`test_ltn_x_block_matches_kb_block_cells`](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week1.py#L177-L192)).

### 3.4 As 4 Regras Isomórficas e a Armadilha da Regra R4

As quatro funções [`compute_R1`..`compute_R4`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L134-L168) seguem exatamente o mesmo molde lógico:

$$\text{Regra} \;=\; \forall(\text{contexto}):\;\Bigl(\underbrace{\exists(\text{alvo})\, x(\dots)}_{\texttt{at\_least}} \;\land\; \underbrace{\forall(u, v):\; (u \neq v) \to \neg\bigl(x(\dots,u) \land x(\dots,v)\bigr)}_{\texttt{at\_most}}\Bigr)$$

- **R1 (`compute_R1`):** contexto $(r, c)$, alvo $k$, pares $(k_1, k_2)$ com $k_1 \neq k_2$.
- **R2 (`compute_R2`):** contexto $(r, k)$, alvo $c$, pares $(c_1, c_2)$ com $c_1 \neq c_2$.
- **R3 (`compute_R3`):** contexto $(c, k)$, alvo $r$, pares $(r_1, r_2)$ com $r_1 \neq r_2$.
- **R4 (`compute_R4`):** contexto $(b, k)$, alvo $(dr, dc)$, pares $((dr_1, dc_1), (dr_2, dc_2))$.

> [!WARNING]
> **Armadilha clássica em `compute_R4` que evitamos:**
> Duas posições $(dr_1, dc_1)$ e $(dr_2, dc_2)$ dentro de um bloco 2×2 são **células diferentes** se e somente se **não** têm linha e coluna iguais ao mesmo tempo:
> $$\texttt{neq} = \neg\bigl((dr_1 = dr_2) \land (dc_1 = dc_2)\bigr) \quad \text{em código: } \texttt{Not(And(eq(dr1, dr2), eq(dc1, dc2)))}$$
> Um erro muito comum é escrever `And(Not(eq(dr1, dr2)), Not(eq(dc1, dc2)))`, o que só exige $dr_1 \neq dr_2$ **e** $dc_1 \neq dc_2$ — verificando apenas as **diagonais** do bloco e deixando escapar duplicatas na mesma linha ou coluna dentro do bloco!

### 3.5 Três Incompatibilidades Críticas da `LTNtorch 1.0.2` que Resolvemos
Ao testar o template original no ambiente real (Python 3.14.3, `torch 2.15.0`, `LTNtorch 1.0.2`), encontramos três obstáculos de API que precisaram ser corrigidos sem quebrar nenhuma assinatura do template:
1. **`requirements.txt` (`ltn>=2.0`) vs `LTNtorch`:** no PyPI, o pacote chamado `ltn` (v2.0/2.1) é a versão antiga em **TensorFlow**, incompatível com PyTorch. O pacote PyTorch correto é **`LTNtorch`** (que também é importado como `import ltn`).
2. **Operadores de topo inexistentes:** o código de referência `compute_R1` no template chamava `ltn.Exists`, `ltn.Forall`, `ltn.And`, `ltn.Not`, `ltn.Implies` e `ltn.eq` — que **não existem** em `LTNtorch 1.0.2` (lançavam `AttributeError`). Instanciamos os operadores oficialmente com `ltn.Connective(...)`, `ltn.Quantifier(...)`, `ltn.Predicate(...)` e `ltn.fuzzy_ops.SatAgg(...)`.
3. **Validação estrita de `ltn.Predicate` e variáveis de índice:** dentro da biblioteca instalada (`ltn/core.py`), `ltn.Predicate(func=...)` verifica `isinstance(func, types.LambdaType)` e rejeita métodos ligados (`model.x` é `MethodType`) com `TypeError`. Por isso criamos [`_make_predicates`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L123-L131) envolvendo em `lambda`, e usamos `add_batch_dim=False` em [`_make_variables`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L99-L120) para variáveis que representam índices inteiros (`0..3` e `0..1`).

### 3.6 O Achado Científico Principal da Semana 1: `AggregProbSum` vs `AggregPMean`

Durante a calibração do LTN, fizemos uma descoberta matemática e experimental muito rica — que explica **por que uma implementação ingênua do LTN quase não resolve Sudoku 4×4**, e **como corrigi-la mantendo 100% da teoria de Real Logic**.

#### O problema matemático do `AggregPMean(p)` em restrições *one-hot*
O agregador existencial padrão sugerido em tutoriais da `LTNtorch` é a média de potências `AggregPMean(p)`:

$$A_{pM}(x_1, x_2, x_3, x_4) = \left(\frac{1}{4}\sum_{k=1}^4 x_k^p\right)^{1/p}$$

Compare o que acontece em uma célula do Sudoku com **1 dígito verdadeiro** (vetor válido `[1, 0, 0, 0]`) versus **2 dígitos verdadeiros simultâneos** (vetor **inválido** `[1, 1, 0, 0]`):

| Vetor de uma célula $(x_1, x_2, x_3, x_4)$ | É válido? | `AggregPMean(p=2)` | `AggregPMean(p=6)` | **`AggregProbSum`** |
| :--- | :---: | :---: | :---: | :---: |
| `[0, 0, 0, 0]` (vazio) | Não | `0,000` | `0,000` | **`0,000`** |
| `[1, 0, 0, 0]` (**one-hot perfeito!**) | **Sim** | **`0,500`** (erro = `0,50`!) | **`0,794`** (erro = `0,21`!) | **`0,9999`** (erro $\approx 0$!) |
| `[1, 1, 0, 0]` (2 dígitos — **violação!**) | **Não** | `0,707` (**+0,207 maior!**) | `0,891` (**+0,097 maior!**) | **`1,0000`** (**ganho zero!**) |

**O que observamos na prática com `AggregPMean`?**
Como `AggregPMean` **não chega a 1,0** num vetor *one-hot* válido e **sobe** quando um segundo dígito vira `1`, a cláusula `at_least` gera um gradiente perpétuo puxando outros dígitos para cima, **competindo contra `at_most`**. Inspecionando o tensor de probabilidades do Board 0 com `AggregPMean(p=6)`, vimos o otimizador literalmente "trapacear" a `prefilled_loss`: ele encontrou um Sudoku válido diferente e, nas duas células onde havia pistas fixas discordantes, ativou **dois dígitos ao mesmo tempo** (`[1.00, 0.01, 0.01, 0.96]` e `[0.01, 0.96, 1.00, 0.01]`), ficando preso em um mínimo local com 12 violações!

#### A solução formal: `AggregProbSum` ([ltn_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L22-L59))
Na *Product Real Logic*, a disjunção binária (*t-conorma* do Produto) é a soma probabilística $a \oplus b = a + b - ab = 1 - (1-a)(1-b)$. Sua generalização exata para $n$ elementos é:

$$A_{\text{PS}}(x_1, \dots, x_n) = 1 - \prod_{i=1}^{n} \bigl(1 - \pi_1(x_i)\bigr)$$

Implementamos `AggregProbSum` como subclasse nativa de `ltn.fuzzy_ops.AggregationOperator`, plugada diretamente em `ltn.Quantifier(AggregProbSum(stable=True), quantifier="e")`:
- Em `[1, 0, 0, 0]`, um fator $(1 - \pi_1(1)) = 10^{-4}$ já zera o produto, levando $A_{\text{PS}} \to 0{,}9999$ (**satisfação máxima no ponto correto**).
- Em `[1, 1, 0, 0]`, não há ganho algum sobre `[1, 0, 0, 0]`, então `at_most` elimina duplicatas sem oposição!
- Em `[0, 0, 0, 0]`, $A_{\text{PS}} = 0$ com gradiente unitário suave em todos os $x_i$.

#### Prova empírica (ablação em 4 tabuleiros SAT × 3 sementes = 12 execuções, `lr=0.1`, até 300 iters)

| Agregador em `Exists` | Resolvidos | Taxa de Solução | `sat` final típico | Comportamento |
| :--- | :---: | :---: | :---: | :--- |
| `AggregPMean(p=2)` | 1 / 12 | 8,3% | 0,4707 | Teto travado em 0,50; falha generalizada |
| `AggregPMean(p=6)` | 0 / 12 | 0,0% | 0,6894 | Ativa dois dígitos em células de pista |
| **`AggregProbSum` (adotado)** | **11 / 12** | **91,7%** | **0,9285** | **Dual exato de `AndProd`; converge em 20–120 iters** |
| `OrLuk` ($\min(1, \sum x_i)$) | 12 / 12 | 100,0% | 0,9365 | Ótimo candidato para o bônus de estratégias extras! |

### 3.7 Quebra de Simetria, Extração e Parada Antecipada em [`solve`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L245-L360)
Três decisões de engenharia completam o solucionador LTN:
1. **Perturbação inicial semeada (`init_std=0.1` + `torch.manual_seed(seed)`):** `LTNSudoku.__init__` cria `x_tensor = torch.zeros(4, 4, 4)` (mantivemos intacto para compatibilidade com `_grader.py`). Se otimizássemos a partir de zeros exatos, dígitos e células simétricos receberiam gradientes idênticos e nunca se separariam — além de anular qualquer efeito de `seed`. A pequena perturbação gaussiana em `solve()` quebra a simetria mantendo determinismo total para uma mesma semente.
2. **Extração discreta ([`extract_solution`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/ltn_solver.py#L228-L242)):** aplica $k^\ast = \arg\max_k \sigma(x_{\text{tensor}}[r, c, k]) + 1$ nas células vazias e **preserva obrigatoriamente** as pistas fixas de `board`.
3. **Parada antecipada verificada contra a KB (`check_every=25`):** a cada 25 passos, avaliamos `violations_by_rule(cand, clauses=kb)["total"] == 0`. Assim:
   - `iters` registra exatamente **quantas iterações foram necessárias até convergir** (métrica exigida na Seção 7 do enunciado);
   - economizamos tempo de CPU nos tabuleiros resolvidos;
   - garantimos que tabuleiros UNSAT (Boards 2 e 4) **jamais** retornem falso positivo `converged=True`.

---

## 4. Módulo 3 — Logging Estruturado e Diagnóstico ([logging_utils.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/logging_utils.py))

O cronograma da Semana 1 pede explicitamente **"KB (R1–R5) + LTN básico + logging"**. Em vez de espalhar `print()` soltos, criamos um módulo reutilizável para todas as 3 semanas:

- [`get_logger(name, level)`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/logging_utils.py#L14-L26): cria loggers formatados (`[HH:MM:SS] LEVEL nome: mensagem`) evitando duplicação de handlers.
- [`format_board(board)`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/logging_utils.py#L29-L38): imprime a grade 4×4 com separadores de blocos 2×2 (`|` e `----+----`) e `.` para zeros — pronto para colar na Seção 4 (*Trace de resolução*) do `ANALISE.md`.
- [`violations_by_rule(board, clauses)`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/logging_utils.py#L50-L82): aproveita o fatiamento exato da KB (`0..111`, `112..223`, `224..335`, `336..447`, `448..`) para devolver `{'R1': ..., 'R2': ..., 'R3': ..., 'R4': ..., 'R5': ..., 'total': ...}` — atendendo diretamente à **Pergunta 5 da Seção 3.1 do enunciado** (*"quando LTN falha, ele tende a violar quais regras?"*).
- [`is_valid_solution(solution, original_board)`](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/logging_utils.py#L85-L95): predicado booleano limpo para validação rápida.

---

## 5. Resultados Experimentais e Testes da Semana 1

### 5.1 Desempenho do LTN nos 6 Tabuleiros de [sample_boards.csv](file:///c:/Users/ygorg/3_trabalho_FIA/data/sample_boards.csv)
Executado com os hiperparâmetros padrão do template (`lr=1e-2`, `lambda_prefilled=10.0`, `seed=0`, `max_iter=1000`):

| Board | Dificuldade | Status SAT | Convergiu? | Iters | `sat` final | Violações (R1 / R2 / R3 / R4 / R5) | Tempo (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `easy` | SAT (1 sol.) | **Sim** | 225 | 0,7960 | **0** (0 / 0 / 0 / 0 / 0) | 9,13 |
| **1** | `easy` | SAT (1 sol.) | **Sim** | 300 | 0,8325 | **0** (0 / 0 / 0 / 0 / 0) | 7,68 |
| **2** | `medium` | UNSAT (0) | Não | 1000 | 0,8806 | 8 (0 / 4 / 0 / 4 / 0) | 27,67 |
| **3** | `medium` | SAT (1 sol.) | **Sim** | 150 | 0,7629 | **0** (0 / 0 / 0 / 0 / 0) | 3,26 |
| **4** | `hard` | UNSAT (0) | Não | 1000 | 0,8680 | 18 (0 / 6 / 6 / 6 / 0) | 28,76 |
| **5** | `hard` | SAT (2 sol.) | **Sim** | 300 | 0,8511 | **0** (0 / 0 / 0 / 0 / 0) | 7,77 |

**Leitura crítica do padrão de erro (já preparando a Seção 3.1 Q5 do `ANALISE.md`):**
Observe que, nos dois casos em que o LTN não pode convergir (Boards 2 e 4, ambos UNSAT), **R1 = 0 e R5 = 0 sempre!** Por quê?
- `R1 = 0` porque `extract_solution` aplica `argmax` sobre os 4 dígitos de cada célula, garantindo por construção exatamente um dígito por célula.
- `R5 = 0` porque `extract_solution` sobrescreve/preserva as pistas fixas do tabuleiro inicial.
- Consequentemente, toda impossibilidade lógica ou mínimo local do LTN no tabuleiro extraído se manifesta exclusivamente em **R2 (linhas), R3 (colunas) e R4 (blocos)** — um contraste que ficará ainda mais evidente quando compararmos com o vetor binário bruto de 64 bits do **LBM** na Semana 2!

### 5.2 Exemplo Real de Trace Capturado (Board 0 — `easy`)

```text
Tabuleiro inicial (4 pistas):       Solução encontrada pelo LTN (iter 225, viol=0):
1 . | . .                           1 4 | 2 3
. . | 4 .                           3 2 | 4 1
----+----                           ----+----
. 3 | . .                           2 3 | 1 4
. . | . 2                           4 1 | 3 2
```

| Iteração | `SatAgg(R1..R4)` | Perda total $\mathcal{L}$ | Observação |
| :---: | :---: | :---: | :--- |
| 1 | 0,7329 | 10,6706 | Início: `prefilled_loss` domina ($\lambda = 10$) |
| 100 | 0,7528 | 3,9047 | Pistas fixas convergem para $\sigma \to 1$; regras estruturais se propagam |
| 200 | 0,7764 | 1,7728 | Restrições de linha, coluna e bloco se alinham |
| **225** | **0,7960** | **1,5062** | **Parada antecipada: 0 violações em todas as 452 cláusulas!** |

### 5.3 Suíte de Testes Automatizados ([test_week1.py](file:///c:/Users/ygorg/3_trabalho_FIA/tests/test_week1.py))
Criamos **11 testes automatizados** (`11 passed in 30.50s` com `pytest`):
1. `test_kb_individual_rule_counts_and_bounds`: valida os tamanhos (4 e 6) de cada função R1–R4, total 448 (`64 + 384`) e limites 1-indexados.
2. `test_var_index_bijection`: garante bijeção exata sobre `{1..64}`.
3. `test_kb_prefilled_and_total_count`: valida R5 e contagem `448 + p`.
4. `test_kb_empty_board_has_exact_288_valid_sudoku_models`: prova exaustiva via `Minisat22` (288 modelos válidos).
5. `test_write_cnf_and_sample_boards_cross_validation`: valida cabeçalho DIMACS e contagem exata de soluções (`[1, 1, 0, 1, 0, 2]`) em `sample_boards.csv`.
6. `test_ltn_x_block_matches_kb_block_cells`: garante equivalência entre `x_block` e `block_cells`.
7. `test_ltn_rules_discriminate_valid_vs_violated_boards`: valida que cada uma das 4 regras `compute_R1`..`compute_R4` cai significativamente quando apenas aquela regra é violada.
8. `test_ltn_loss_and_gradients_finite`: verifica perda escalar finita e gradientes não-nulos e sem `NaN`.
9. `test_ltn_solve_converges_on_valid_sample_and_detects_unsat`: verifica convergência no Board 0, determinismo por `seed` e ausência de falso positivo no Board 2 (UNSAT).
10. `test_extract_solution_preserves_prefilled`: garante que pistas fixas nunca são sobrescritas.
11. `test_logging_utils_format_and_rule_breakdown`: valida formatação visual e contagem isolada de violação em R4.

**Comandos para qualquer integrante da equipe reproduzir tudo:**
```bash
python -m sudoku.kb
python -m sudoku.ltn_solver
python -m pytest -v tests/test_week1.py
```

---

## 6. Guia de Defesa para a Apresentação (Perguntas Prováveis & Respostas)

1. **"Por que a KB do Sudoku 4×4 tem exatamente 448 cláusulas base?"**
   - Porque há 4 famílias simétricas (célula, linha, coluna, bloco 2×2). Cada família tem 16 restrições "exatamente um": 1 cláusula positiva de tamanho 4 (*at least one*) + $\binom{4}{2} = 6$ cláusulas binárias negativas (*at most one* via De Morgan), totalizando $16 \times 7 = 112$ por família e $4 \times 112 = 448$ no total (sem deduplicar sobreposições de R4b com R2b/R3b).
2. **"Como vocês provaram que a KB não tem bug?"**
   - Exportamos a KB para DIMACS CNF via `write_cnf` e rodamos `Minisat22` no tabuleiro vazio: o solver enumerou exatamente **288 modelos** (o total combinatório conhecido de Sudokus 4×4) e verificamos que todos os 288 são válidos — provando corretude e completude.
3. **"Por que vocês substituíram `AggregPMean` por `AggregProbSum` no `Exists` do LTN?"**
   - Porque `AggregPMean(p)` divide a soma por $n=4$: um vetor *one-hot* perfeito `[1,0,0,0]` atinge no máximo $4^{-1/p} < 1$ (`0.50` para $p=2$; `0.794` para $p=6$) e **aumenta** se um segundo dígito for ativado (`[1,1,0,0]`), competindo com `at_most`. Já `AggregProbSum` ($1 - \prod_i (1 - \pi_1(x_i))$) é a t-conorma $n$-ária exata da *Product Real Logic*: atinge `~1.0` no vetor *one-hot* sem premiar duplicatas, elevando a convergência de ~8% para >90% (e 4/4 nos tabuleiros SAT de exemplo).
4. **"Por que `solve()` adiciona ruído pequeno semeado em `x_tensor`?"**
   - Porque `LTNSudoku` inicializa `x_tensor` em zeros exatos. Sem quebra de simetria, células e dígitos simétricos recebem gradientes idênticos em todas as iterações do Adam (ficando presos em empates) e diferentes sementes produziriam variância zero artificial.
5. **"Por que nos Boards 2 e 4 do `sample_boards.csv` o LTN não convergiu?"**
   - Porque esses dois tabuleiros são **logicamente insatisfatíveis (0 soluções)** — provamos via `Minisat22` que no Board 2 não há posição válida para o dígito `3` no Bloco 2 e no Board 4 não há posição válida para o dígito `2` no Bloco 4. Nenhum solver que preserve R5 pode zerar violações neles; eles servem exatamente para motivar o relaxamento de *soft clauses* no MaxSAT (Semana 2).
6. **"Por que o LTN teve `R1 = 0` mesmo quando falhou?"**
   - Porque a extração discreta usa `argmax_k` por célula, o que impõe por construção exatamente um valor por célula no tabuleiro final (mesmo que o tensor contínuo fuzzy ainda tenha dois dígitos altos internamente).

---

## 7. Ponte para a Semana 2

Com a base simbólica provada e o raciocínio por diferenciação (LTN) calibrado e testado, a **Semana 2** avança para os outros dois pilares:
1. **Fase 3 — LBM ([lbm_solver.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/lbm_solver.py)):** traduzir as mesmas `448 + p` cláusulas na função de energia $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$, implementar Simulated Annealing com atualização incremental $O(1)$ de $\Delta E$ (~16 cláusulas por bit) e demonstrar o caráter **generativo** gerando Sudokus válidos a partir de um tabuleiro completamente vazio.
2. **Fase 4 — MaxSAT Repair ([maxsat_repair.py](file:///c:/Users/ygorg/3_trabalho_FIA/sudoku/maxsat_repair.py)):** implementar as 3 heurísticas obrigatórias (`degree`, `random`, `greedy`) e o laço de reparo `repair()`, testando tanto o relaxamento de pistas nos Boards 2 e 4 (UNSAT) quanto o reparo de mínimos locais.
