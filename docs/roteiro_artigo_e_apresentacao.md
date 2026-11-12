# Roteiro para o artigo e a apresentação

Este arquivo **não é o artigo**: o enunciado exige que a seção de Implementação seja escrita pelo grupo.
Ele só aponta de onde tirar cada coisa. Use apenas números que aparecem em `resultados/resumo.md`.

## Artigo (SBC, 5 a 7 páginas)

| Seção | O que usar |
|---|---|
| Introdução | Domínio da v1 (drone em área alagada) e o que o assistente responde (FAQ d01–d25) |
| Fundamentação | Rede semântica, sistema especialista, TF-IDF, embeddings, RAG, Transformer/atenção em alto nível, LLM × SLM, algoritmo genético |
| Metodologia | `corpus/fontes.md`, `perguntas_avaliacao.csv` (10 responder, 2 encaminhar, 3 recusar), critério fiel/sem suporte (README, seção 8), modelos (README, seção 5), hardware (`resultados/hardware.csv`) |
| Implementação | Fluxo: `expandir_pergunta` → `buscar` → `avaliar_pergunta` (`extrair_fatos`, `encadear_regras`, `decidir`) → `montar_prompt` → `chamar_modelo`. Rastro de q12 (resumo.md). Prompt completo (README, seção 6). Trechos ≤ 15 linhas: `encadear_regras` + `decidir`, `similaridade_cosseno` + `BuscaEmbeddings.buscar`, `chamar_modelo`. Decisões com números: limiar (13/15 → 14/15 pelo AG), rede só no TF-IDF (acerto@1 dos embeddings 10/13 → 8/13 com rede) |
| Resultados | `busca_resumo.csv`, `guarda_*.csv`, `ajuste_genetico.csv` + `ajuste_genetico.png`, `limiar_varredura.png`, `modelos_resumo.csv`, `sem_documentos.csv` |
| Discussão | Combinação escolhida e por quê; tamanho × qualidade × tempo; três falhas reais (q15, q10, TF-IDF com "lama" → d06 — README, seção 9); plausível × correto (usar a marcação manual); o que a guarda evitou (q12, q13, q14 nem chegam ao modelo) |

## Apresentação (15 min)

1. **Problema, FAQ e arquitetura (3 min):** diagrama do README, seção 1.
2. **Uma pergunta passando por tudo (4 min):** `python codigo/assistente.py "Qual o custo de passar pelo barro?" --modelo ambos --mostrar-prompt` mostra rede, documentos, rastro, prompt e as duas respostas.
3. **Leitura de código (3 min):** `guarda.encadear_regras`/`decidir`, `busca.BuscaEmbeddings.buscar` + `guarda.extrair_fatos` (limiar), `modelos.chamar_modelo` (erros e tempo esgotado).
4. **Resultados e demonstração (2 min):** tabelas do `resumo.md` + modo interativo para a pergunta do professor.

## Banco da arguição: onde está a resposta

| # | Pergunta | Onde mostrar |
|---|---|---|
| 1 | Rastro de uma decisão | q12: R2→R3 (recusar) e R6→R7 (responder); cautela escolhe recusar |
| 2 | Por que a guarda vem antes do modelo | q12/q14: sem guarda o modelo receberia d14/d21 e responderia |
| 3 | Pergunta que só acertou pela rede | q02 no TF-IDF: sem rede 1º lugar é d06 (0,507); com rede vira d03 (0,369). Na guarda, "barro" só vira termo do domínio via barro→lama→terreno |
| 4 | O que é embedding | `BuscaEmbeddings`: vetor de 384 dimensões; cosseno alto = sentidos próximos |
| 5 | TF-IDF e embeddings divergem | `resultados/busca_divergencias.csv` (q03, q04, q06, q10, q11, q14) |
| 6 | Por que tirar palavras vazias | `exemplo_rede.csv`: sem filtro, d06 com 0,429 para a pergunta do barro |
| 7 | Como o limiar foi escolhido / metade | `limiar_varredura.csv` e coluna `aptidao_AG_metade`; limiar muito baixo deixa q13 (0,119) ser respondida |
| 8 | Frase que reduz invenção | "usando apenas os documentos" e "não encontrei isso na base" |
| 9 | Temperatura 0 | `configuracao.TEMPERATURA`: mesma entrada → mesma saída, comparação justa |
| 10 | LLM × SLM | `modelos_resumo.csv`: tempo médio × fiéis |
| 11 | Resposta sem suporte | escolher uma marcada à mão em `respostas_modelos.csv` |
| 12 | O que inventou sem documentos | `sem_documentos.csv` (q01, q04, q06) |
| 13 | O que acerto@3 mede | doc correto entre os 3 primeiros; não mede se a resposta final é fiel |
| 14 | Exigência extra | `ajuste_genetico.csv`: 13/15 → 14/15; margem 0,012 → 0,092 |
| 15 | Trecho feito com IA | cada integrante revisa as funções que assinou (README, seção 10) |
