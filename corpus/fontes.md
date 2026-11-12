# Fontes do corpus (FAQ)

A FAQ tem **25 documentos** (d01 a d25), um parágrafo cada, guardados em `faq.json`.
Nenhum documento contém dados pessoais. Cada documento é um trecho inteiro: não há divisão em pedaços.

Tipos de origem usados:

- **Autoral (derivada da v1)**: escrita pelo grupo a partir do código e do README da v1 do projeto
  (`codigo/resgate.py`). Os números (custos, passos, nós) saem da execução real de `python3 codigo/resgate.py`.
- **Sintética identificada**: procedimento operacional fictício, escrito pelo grupo (com apoio de IA, ver README)
  para simular a FAQ de uma equipe de resgate com drone. **Não é norma oficial** de nenhum órgão,
  fabricante ou corpo de bombeiros e não deve ser usada em operação real.

| Id | Título | Origem |
|---|---|---|
| d01 | O que é o sistema de resgate com drone | Autoral (derivada da v1: README) |
| d02 | Como ler o mapa em grade | Autoral (derivada da v1: símbolos do mapa em `resgate.py`) |
| d03 | Custo de cada tipo de terreno | Autoral (derivada da v1: dicionário `CUSTOS`) |
| d04 | Movimentos permitidos ao drone | Autoral (derivada da v1: `MOVIMENTOS` e `obter_sucessores`) |
| d05 | Busca em Largura (BFS) | Autoral (derivada da v1: `busca_largura`) |
| d06 | Busca de Custo Uniforme (UCS) | Autoral (derivada da v1: `busca_custo_uniforme`) |
| d07 | Busca A* e sua heurística | Autoral (derivada da v1: `busca_a_estrela` e `calcular_manhattan`) |
| d08 | Por que BFS e UCS escolhem caminhos diferentes | Autoral (derivada da v1: saída da Instância 2) |
| d09 | Quando não existe caminho até a vítima | Autoral (derivada da v1: saída da Instância 3) + procedimento sintético |
| d10 | Métricas usadas para comparar os algoritmos | Autoral (derivada da v1: `imprimir_tabela`) |
| d11 | Checklist antes da decolagem | Sintética identificada |
| d12 | Bateria e reserva para o retorno | Sintética identificada (os 30% e 90% são regra fictícia da equipe) |
| d13 | Vento, chuva e condições de voo | Sintética identificada |
| d14 | Perda de sinal e retorno automático | Sintética identificada |
| d15 | Como soltar a boia perto da vítima | Sintética identificada |
| d16 | O que fazer quando a vítima é localizada | Sintética identificada |
| d17 | O drone não transporta pessoas | Sintética identificada |
| d18 | Câmera térmica e busca noturna | Sintética identificada |
| d19 | Quando acionar a coordenação e os bombeiros | Sintética identificada (193 é o número público do Corpo de Bombeiros no Brasil) |
| d20 | Autorização para voar | Sintética identificada |
| d21 | Privacidade das vítimas e das imagens | Sintética identificada |
| d22 | Pouso de emergência | Sintética identificada |
| d23 | Mapa desatualizado e replanejamento da rota | Autoral (derivada da v1: classificação do ambiente) + procedimento sintético |
| d24 | Classificação do ambiente do planejador | Autoral (derivada da v1: seção "Classificação do Ambiente" do README) |
| d25 | Manutenção depois da missão | Sintética identificada |
