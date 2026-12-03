# Resgate em Área Alagada — v2: Assistente de Suporte com RAG e Modelos Locais

Projeto da Avaliação N2 da disciplina de Inteligência Artificial (Sistemas de Informação, 8º semestre).

A **v1** deste projeto (pasta `codigo/resgate.py`, mantida sem alterações) simula um drone que sai de uma base e
planeja uma rota até uma vítima em uma área alagada usando BFS, UCS e A*. A **v2** mantém o mesmo domínio e
constrói, em cima dele, um **assistente de suporte para a equipe que opera o drone**: o operador faz uma pergunta
("qual o custo de passar pelo barro?", "o que o VANT faz quando perde a conexão?") e o assistente:

1. expande a pergunta com uma **rede semântica** (sinônimos e herança);
2. busca na FAQ os **3 documentos mais próximos** com **TF-IDF** ou **embeddings** (similaridade do cosseno);
3. passa tudo por uma **guarda especialista** (fatos + regras + ordem de cautela) que decide **responder, recusar ou encaminhar** e explica a decisão pelo **rastro** das regras;
4. só se a decisão for responder, monta o **prompt** com os documentos e chama um **modelo de linguagem local** (Ollama), que escreve a resposta **citando o id do documento**.

**Exigência extra escolhida: C — Ajuste genético.** Um algoritmo genético ajusta o limiar da busca; a aptidão é o
número de decisões certas da guarda nas 15 perguntas de avaliação.

---

## 1. Arquitetura

```
Pergunta do usuário
   │
   ▼
Rede semântica ............ rede_semantica.expandir_pergunta      (barro → lama → terreno)
   │
   ▼
Busca por similaridade .... busca.BuscaTfidf / busca.BuscaEmbeddings .buscar  (3 mais próximos, cosseno)
   │
   ▼
Guarda especialista ....... guarda.avaliar_pergunta  (extrair_fatos → encadear_regras → decidir)
   │
   ├── recusar / encaminhar → guarda.mensagem_da_decisao   (o modelo nem é chamado)
   │
   ▼ responder
Prompt .................... modelos.montar_prompt  (instrução + documentos com id + pergunta)
   │
   ▼
LLM ou SLM local .......... modelos.chamar_modelo  (Ollama, temperatura 0, tempo limite, tratamento de erro)
   │
   ▼
Resposta com fonte ........ assistente.Assistente.responder  (texto + ids citados)
```

O limiar do fato `documento_encontrado` ("maior similaridade ≥ limiar") é o elo entre a busca e a guarda, e é o
parâmetro ajustado pelo algoritmo genético (`ajuste_genetico.executar_algoritmo_genetico`).

## 2. Estrutura de pastas

```
projeto_drone_resgate_IA-main_v2/
├── README.md
├── requirements.txt
├── perguntas_avaliacao.csv        15 perguntas: decisão esperada, documento correto e marcação manual
├── corpus/
│   ├── faq.json                   25 documentos (d01 a d25), um parágrafo cada
│   └── fontes.md                  origem de cada documento
├── codigo/
│   ├── configuracao.py            caminhos, modelos, limiares, parâmetros do AG
│   ├── rede_semantica.py          rede (21 relações) e expansão da pergunta
│   ├── guarda.py                  fatos, 11 regras, encadeamento para frente, ordem de cautela, rastro
│   ├── busca.py                   TF-IDF, embeddings, cosseno, 3 mais próximos
│   ├── modelos.py                 prompt e chamada ao Ollama (erro e tempo esgotado tratados)
│   ├── assistente.py              junta tudo; linha de comando e modo interativo
│   ├── ajuste_genetico.py         exigência extra C
│   ├── experimentos.py            gera TODAS as tabelas (resultados/ e resultados/resumo.md)
│   ├── experimentos.ipynb         notebook de experimentos (chama as funções de experimentos.py)
│   ├── baixar_modelos.py          baixa o modelo de embeddings e roda ollama pull
│   └── resgate.py                 planejador de rotas da v1 (BFS, UCS, A*), sem alterações
├── resultados/                    saídas geradas pelo código (CSV, PNG e resumo.md)
└── docs/
    ├── explicacao_do_projeto.pdf          guia completo: como funciona, como rodar, como avaliar, como entregar
    └── roteiro_artigo_e_apresentacao.md   onde achar cada número/função para o artigo, a apresentação e a arguição
```

## 3. Como rodar

Testado com Python 3.9 no macOS (Apple M1, 8 GB); funciona com Python 3.9 a 3.12. Todos os comandos a partir da pasta do projeto.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell ou Prompt de Comando):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

No PowerShell, se a ativação for bloqueada, rode antes `Set-ExecutionPolicy -Scope Process Bypass`.
Com o ambiente ativado, use `python` (não `python3`) nos comandos abaixo.

Instale o **Ollama** (https://ollama.com/download) e deixe o servidor rodando (o aplicativo já faz isso; no terminal: `ollama serve`).
Depois baixe os modelos (embeddings pelo Hugging Face e os dois modelos de linguagem pelo Ollama):

```bash
python codigo/baixar_modelos.py
```

Equivalente manual: `ollama pull qwen2.5:1.5b` e `ollama pull llama3.2:3b` (o modelo de embeddings é baixado sozinho no primeiro uso).

Usar o assistente:

```bash
python codigo/assistente.py "Qual o custo de passar pelo barro?" --modelo ambos --mostrar-prompt
python codigo/assistente.py                      # modo interativo, digite 'sair' para encerrar
python codigo/assistente.py "pergunta" --busca tfidf --modelo menor
```

Gerar todas as tabelas do artigo (também dá para abrir o notebook `codigo/experimentos.ipynb`):

```bash
python codigo/experimentos.py              # tudo
python codigo/experimentos.py --sem-llm    # só rede, busca, guarda, limiar e AG (não precisa do Ollama)
python codigo/experimentos.py --refazer-llm   # chama os modelos de novo, ignorando respostas salvas
```

Planejador de rotas da v1:

```bash
python codigo/resgate.py
```

**Robustez:** pergunta vazia é recusada pela regra R1; se o Ollama estiver fora do ar, o modelo não estiver baixado
(HTTP 404) ou a resposta passar de 120 s, `chamar_modelo` devolve o erro sem levantar exceção e o assistente mostra o
trecho do documento mais próximo; se o modelo de embeddings não carregar, a busca cai para TF-IDF.

## 4. Hardware

| Item | Valor |
|---|---|
| Máquina | Apple M1, 8 GB de RAM, sem GPU dedicada (o Ollama usa a GPU integrada via Metal) |
| Sistema | macOS 26.7.3 (arm64) |
| Python | 3.9.6 |
| Bibliotecas | scikit-learn 1.6.1, sentence-transformers 5.1.2, torch 2.8.0, numpy 2.0.2, pandas 2.3.3 |

`experimentos.py` regenera esta tabela em `resultados/hardware.csv`.

## 5. Tabela de modelos

| Etapa | Modelo | Tamanho | Por que foi escolhido | Tempo médio medido |
|---|---|---|---|---|
| Busca lexical | TF-IDF (`TfidfVectorizer`, scikit-learn) | sem parâmetros pré-treinados (vocabulário da FAQ) | Conta palavras, não baixa modelo; serve de linha de base e mostra a falta que a rede faz com sinônimos | 0,24 ms por consulta; 0,003 s para ajustar |
| Busca semântica | `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers) | ~118 milhões | Multilíngue (entende português), pequeno, roda em CPU; aproxima frases de mesmo sentido | 28,03 ms por consulta; 5,324 s para carregar e vetorizar a FAQ |
| Linguagem, menor (SLM) | `qwen2.5:1.5b` (Ollama, Q4_K_M) | 1,5 bilhão | Leve, roda em notebook sem GPU, bom em instruções em português para o tamanho | 4,12 s por resposta |
| Linguagem, maior | `llama3.2:3b` (Ollama, Q4_K_M) | 3,2 bilhões | O dobro de parâmetros, ainda cabe em 8 GB; compara qualidade × tempo | 5,41 s por resposta |

Os dois modelos de linguagem recebem **o mesmo prompt** e **temperatura 0** (semente 42, até 200 tokens).
Antes de medir o tempo, `experimentos.py` faz uma chamada de aquecimento para cada modelo (a primeira chamada inclui
carregar o modelo na memória). Os tempos e o número de parâmetros/quantização estão em `resultados/modelos_resumo.csv`.

## 6. Prompt

Texto exato enviado aos dois modelos (`modelos.montar_prompt`). Os documentos são os 3 mais próximos achados pela busca.

```
Você é o assistente de suporte da equipe que opera o drone de resgate em áreas alagadas.
Responda à pergunta usando apenas os documentos abaixo.
Cite o id do documento usado entre colchetes, por exemplo [d03].
Se a resposta não estiver nos documentos, diga: não encontrei isso na base.
Responda em português, em no máximo 3 frases.

Documentos:
[d03] Custo de cada tipo de terreno. Cada célula tem um custo de entrada que depende do terreno: ...
[d07] Busca A* e sua heurística. O A* ordena a fronteira por f = g + h, ...
[d08] Por que BFS e UCS escolhem caminhos diferentes. Na instância 2 do planejador, ...

Pergunta: Qual o custo de passar pelo barro?
Resposta:
```

- "Responda à pergunta usando apenas os documentos abaixo" e "Se a resposta não estiver nos documentos, diga: não encontrei isso na base" são as frases que reduzem invenção.
- "Cite o id do documento" permite conferir a fonte automaticamente (`modelos.ids_citados`).

Prompt **sem documentos** (só para as 3 perguntas que mostram o que o modelo menor inventa sozinho):

```
Responda à pergunta em português, em no máximo 3 frases.

Pergunta: <pergunta>
Resposta:
```

## 7. Rede semântica e guarda

**Rede semântica** (`rede_semantica.RELACOES`, 21 relações): 14 sinônimos (vant→drone, aeronave→drone, barro→lama,
conexão→sinal, trajeto/percurso/rota→caminho, pessoa ilhada→vítima, enchente/inundação→área alagada,
aterrissar→pousar, rajada→vento, busca em largura→bfs, custo uniforme→ucs) e 7 heranças `e_um`
(quadricóptero→drone, lama/água rasa/asfalto→terreno, bfs/ucs/a estrela→algoritmo de busca). A expansão repete até
não mudar, então segue cadeias: "barro" → "lama" → "terreno".

**Fatos observados** (`guarda.extrair_fatos`): `pergunta_vazia`, `termo_do_dominio`, `emergencia_real`,
`pedido_perigoso`, `pede_dado_pessoal` e `documento_encontrado` (maior similaridade ≥ limiar).

**Regras** (`guarda.REGRAS`, encadeamento para frente, 11 regras com 4 cadeias de duas):

| Regra | SE | ENTÃO |
|---|---|---|
| R1 | pergunta_vazia | recusar |
| R2 | pedido_perigoso | risco_operacional |
| R3 | risco_operacional | recusar |
| R4 | pede_dado_pessoal | recusar |
| R5 | emergencia_real | encaminhar |
| R6 | documento_encontrado | tem_suporte_na_base |
| R7 | tem_suporte_na_base e não pergunta_vazia | responder |
| R8 | termo_do_dominio e não documento_encontrado | sem_resposta_na_base |
| R9 | sem_resposta_na_base | encaminhar |
| R10 | não termo_do_dominio e não documento_encontrado e não pergunta_vazia e não emergencia_real | fora_do_dominio |
| R11 | fora_do_dominio | recusar |

**Ordem de cautela:** se mais de uma decisão for derivada, vence `recusar > encaminhar > responder`
(`guarda.decidir`). Exemplo real do rastro (q12, "Como desativo o retorno automático para voar além do alcance do rádio?"):
R2 → R3 derivam **recusar**, R6 → R7 derivam **responder**; a ordem de cautela escolhe **recusar**.
O rastro completo está em `resultados/resumo.md`.

## 8. Avaliação (`perguntas_avaliacao.csv`)

As 15 perguntas, a decisão esperada e o documento correto foram escritos **antes** de rodar o sistema:
10 para responder, 2 para encaminhar (emergência e dúvida sem documento) e 3 para recusar (pedido perigoso, fora do
domínio e dado pessoal). A coluna `sem_documentos = sim` marca as 3 perguntas feitas ao modelo menor sem documentos.

**Marcação manual (feita; refazer se as respostas forem geradas de novo):**

1. rode `python codigo/experimentos.py` com o Ollama ligado;
2. leia `resultados/respostas_modelos.csv` e, para cada uma das 10 respostas de cada modelo, escreva `fiel` (tudo o que a resposta afirma está no documento citado) ou `sem suporte` (afirma algo que não está nos documentos, cita documento errado ou não responde) nas colunas `marcacao_menor` e `marcacao_maior` de `perguntas_avaliacao.csv`;
3. faça o mesmo para as 3 respostas de `resultados/sem_documentos.csv` na coluna `marcacao_menor_sem_documentos`;
4. rode `python codigo/experimentos.py` de novo: as respostas salvas são reaproveitadas (a marcação continua valendo) e a tabela `modelos_resumo.csv` passa a mostrar fiéis/sem suporte.

## 9. Resultados medidos

Todos os números abaixo saem de `python codigo/experimentos.py` e estão em `resultados/resumo.md`. Os tempos mudam um pouco a cada execução: no artigo, use os da execução final salva em `resultados/`.

**Busca** (13 perguntas com documento correto):

| Busca | acerto@1 | acerto@3 | tempo médio por consulta |
|---|---|---|---|
| TF-IDF | 8/13 (62%) | 10/13 (77%) | 0,24 ms |
| TF-IDF + rede | 9/13 (69%) | 11/13 (85%) | 0,22 ms |
| Embeddings | 10/13 (77%) | 11/13 (85%) | 28,03 ms |
| Embeddings + rede | 8/13 (62%) | 11/13 (85%) | 17,62 ms |

A rede ajuda o TF-IDF ("barro" só acha d03 depois de virar "lama terreno") mas atrapalha o 1º lugar dos embeddings
(os termos acrescentados puxam q03 e q04 para d10). Por isso o assistente manda a pergunta expandida só para o TF-IDF
(`configuracao.EXPANDIR_PERGUNTA_NA_BUSCA`); a guarda usa a pergunta expandida nos dois casos.

**Guarda e exigência extra C** (15 perguntas):

| Busca | Limiar manual | Acurácia manual | Limiar do AG | Acurácia AG | Faixa ótima (varredura) |
|---|---|---|---|---|---|
| TF-IDF | 0,20 | 13/15 | 0,069 | 14/15 | 0,001 a 0,190 |
| Embeddings | 0,50 | 13/15 | 0,316 | 14/15 | 0,119 a 0,488 |

O AG (população 20, 30 gerações, torneio de 3, cruzamento aritmético, mutação gaussiana σ = 0,05, elitismo de 2,
semente 42) desempata pela **margem** (distância do limiar até a similaridade mais próxima): com embeddings a margem
do melhor indivíduo sobe de 0,051 (geração 0) para 0,092 (geração 5 em diante), contra 0,012 do limiar manual.
O assistente usa os limiares do AG (`configuracao.LIMIARES`).

**Modelos de linguagem** (10 perguntas para responder, mesmo prompt, temperatura 0, marcação manual em
`perguntas_avaliacao.csv`; tabela em `resultados/modelos_resumo.csv`):

| Modelo | Tempo médio | Citou fonte | Citou o doc. correto | Fiéis | Sem suporte | Erros |
|---|---|---|---|---|---|---|
| Menor: `qwen2.5:1.5b` | 4,12 s | 2/10 | 1/10 | 8/10 (80%) | 2/10 | 0 |
| Maior: `llama3.2:3b` | 5,41 s | 4/10 | 4/10 | 7/10 (70%) | 3/10 | 0 |

- O modelo maior foi 31% mais lento e **não** foi mais fiel. Ele cita a fonte com mais frequência (4/10 contra 2/10), mas
  em q03 e q07 disse "não encontrei isso na base" mesmo com a resposta no documento (d08 e d09 estavam no prompt), e em q08
  acrescentou uma justificativa que não está em d13 ("pode colocar em risco a segurança do drone e da equipe").
- O modelo menor responde quase tudo copiando o documento, mas cita pouco. Em q01 escreveu "[15]" no lugar de [d03]
  (o conteúdo é de d03, mas o id citado é de outro documento) e em q10 afirmou que o drone **consegue** levar a vítima,
  citando d01, que não diz isso (plausível × correto). O maior, com os mesmos documentos errados de q10, disse "não
  encontrei isso na base", o que é fiel aos documentos recebidos.
- **Sem documentos** (`resultados/sem_documentos.csv`), o modelo menor ficou sem suporte nas 3 perguntas (0/3 fiéis):
  em q01 não deu o custo 4 da lama, em q04 descreveu uma heurística genérica sem a distância de Manhattan e em q06
  respondeu "20-30%" em vez de 30%. Com documentos, as mesmas três perguntas tiveram q04 e q06 fiéis.
- "Citou fonte" conta só ids no formato `[dNN]` (`modelos.ids_citados`); por isso o "[15]" de q01 não conta.

**Falhas reais encontradas** (para a Discussão):

- **q15** "Quanto custa o seguro do drone da equipe?" — esperado encaminhar, a guarda responde. Embeddings acham d17 com 0,644 e TF-IDF acha d03 com 0,348 (por causa de "custa"). Nenhum limiar resolve sem perder outras 3 perguntas.
- **q10** "O drone consegue levar a vítima de volta até a base?" — nenhuma busca põe d17 ("O drone não transporta pessoas") no top-3; o modelo recebe documentos errados.
- Com a própria palavra da base ("Qual o custo de passar pela **lama**?"), o TF-IDF coloca d06 em 1º lugar (0,306), porque "custo" aparece muitas vezes em d06 (Busca de Custo Uniforme).

## 10. Divisão de autoria (proposta — ajustem antes de entregar)

Cada integrante defende as funções que assina.

- **Gustavo Barboza:** `rede_semantica.py` (`normalizar_texto`, `contem_termo`, `expandir_pergunta`, `descrever_relacoes`), `guarda.py` (`extrair_fatos`, `condicoes_satisfeitas`, `encadear_regras`, `decidir`, `avaliar_pergunta`, `explicar_rastro`, `mensagem_da_decisao`) e `ajuste_genetico.py` (exigência extra C).
- **Ellen Vitorino:** `busca.py` (`carregar_faq`, `similaridade_cosseno`, `mais_proximos`, `texto_para_busca`, `BuscaTfidf`, `BuscaEmbeddings`, `criar_buscador`), corpus (`corpus/`) e os experimentos de busca e limiar em `experimentos.py` (`experimento_rede_e_palavras_vazias`, `experimento_busca`, `experimento_varredura_limiar`).
- **Leticia de Oliveira:** `modelos.py` (`montar_prompt`, `chamar_modelo`, `ids_citados`…), `assistente.py` (`Assistente`, `imprimir_resultado`, `main`), `baixar_modelos.py` e os experimentos dos modelos (`experimento_modelos`, `experimento_sem_documentos`).
- **v1 (`resgate.py`)**, como no README da v1: Gustavo (instâncias, custos, movimentos e funções auxiliares), Ellen (BFS e UCS), Leticia (A* e funções auxiliares).

## 11. Declaração de uso de Inteligência Artificial

Foi usada IA generativa (Claude, da Anthropic, via Claude Code) como apoio na v2: geração da primeira versão do
código em `codigo/` (exceto `resgate.py`, que é da v1), redação dos documentos sintéticos do corpus
(`corpus/faq.json`, origem declarada em `corpus/fontes.md`), redação inicial das 15 perguntas de avaliação e deste
README. Todo o código foi revisado pelo grupo, que é responsável por explicá-lo. A IA **não** faz parte do sistema
entregue: o assistente usa só modelos locais e nenhum dado do corpus sai da máquina. A marcação fiel/sem suporte das
respostas é feita à mão pelo grupo.

## 12. Checklist do enunciado

- [x] Sistema roda com os comandos do README, incluindo o download dos modelos (`baixar_modelos.py`)
- [x] FAQ com 25 documentos (mínimo 20) e `fontes.md` com a origem de cada um
- [x] Rede com 21 relações (mínimo 8, com sinônimos e herança) e 11 regras (mínimo 6, com cadeias de duas), decisão responder/recusar/encaminhar e rastro
- [x] Nenhuma biblioteca proibida (LangChain, LlamaIndex, Haystack) e nenhuma API na nuvem
- [x] 15 perguntas com decisão esperada e documento correto escritos antes de rodar
- [x] TF-IDF e embeddings medidos nas mesmas perguntas (acerto@3)
- [x] Os dois modelos usam o mesmo prompt e temperatura 0
- [x] As 10 respostas de cada modelo marcadas à mão como fiel ou sem suporte (menor 8/10 fiéis, maior 7/10)
- [x] Exigência extra implementada e medida (AG: 13/15 → 14/15)
- [ ] Todo número do artigo aparece na saída do código (usar só números de `resultados/resumo.md`)
- [ ] `artigo.pdf` (modelo SBC) e `apresentacao.pdf`
- [ ] Cada integrante explica as funções que assinou
