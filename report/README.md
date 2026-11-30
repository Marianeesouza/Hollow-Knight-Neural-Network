# Relatório (LaTeX / Overleaf)

Projeto Overleaf do relatório. As Seções 2–4 são o relatório inicial (Fase 1), preservado;
as Seções 5–9 são a Fase 2. Os trechos ainda pendentes aparecem **em vermelho** no PDF como
**[A PREENCHER: ...]**.

| Arquivo | Origem | Pode editar? |
|---|---|---|
| `Main.tex` | texto do relatório | sim |
| `ref.bib` | referências | sim |
| `campanha_resultados.tex` | **gerado** pelo script | não (é sobrescrito) |
| `campanha_numeros.tex` | **gerado** pelo script | não (é sobrescrito) |
| `fase2_campanha_dano.png` | **gerado** (só depois que houver combates) | não |
| `fase2_dano_por_variante.png`, `fase2_taxas_acao.png` | **gerados** (figuras fixas da Fase 2) | não |
| demais `.png` | figuras da Fase 1 | — |

## Depois da campanha: passo a passo

Tudo roda de dentro de `Python/`, com o `venv` ativo (veja o
[guia de treino e testes](../README_BC_EXPERIMENTS.md#2-ambiente)).

### 1. Gerar tabelas, figura e números

```bash
python report_assets.py
```

O script lê o `all_model_tests.csv` e o início salvo da campanha
(`campaign.progress.json`), considera só os combates da campanha e gera:

- **`campanha_resultados.tex`**: a tabela de resultados (Tabela "Resultados da campanha"), com
  vitórias, dano médio e a diferença para a referência, todos com intervalo de 95%. Um `*` marca
  as diferenças cujo intervalo não inclui zero.
- **`fase2_campanha_dano.png`**: dano médio por variante, com intervalo de 95%. A linha
  tracejada é a média da referência.
- **`campanha_numeros.tex`**: os números da campanha como comandos LaTeX, já usados no texto.
- **`Relatório_Redes_Neurais_Fase2.zip`** (na raiz do repositório): o projeto inteiro, pronto
  para o Overleaf.

Ele também imprime um resumo no terminal, útil para escrever a discussão:

```
Início: 2026-12-01 14:00
  * Referência: 20 combates, 5 vitórias, dano 702
    Resolução de conflitos: 20 combates, 6 vitórias, dano 731, Δ +29 [-80, 140]
    ...
```

Pode rodar quantas vezes quiser, inclusive no meio da campanha: variantes incompletas aparecem
como `12/20` na tabela, e o script avisa no fim.

### 2. Atualizar o Overleaf

Duas opções:

- **Projeto novo:** no Overleaf, *New Project → Upload Project* e envie o `.zip`.
- **Projeto existente:** envie só os arquivos gerados (*Upload* no painel de arquivos,
  substituindo os antigos): `campanha_resultados.tex`, `campanha_numeros.tex` e
  `fase2_campanha_dano.png`.

### 3. Escrever o que é só seu

Procure por `apreencher` no `Main.tex`. Depois da campanha, sobram:

| Onde | O que escrever |
|---|---|
| Seção 8, último parágrafo | a discussão da campanha (o texto lista o que discutir) |
| Seção 8, título | trocar "(em andamento)" por "(resultados)" |
| Resumo | uma frase com o resultado da campanha, se for relevante |
| Seção 9 (Discussão) e Seção 10 (Conclusão) | ajustar ao que a campanha mostrou; o item (i) dos trabalhos futuros fala em "concluir a campanha" |
| Capa | a data (`\date{...}`) |

O parágrafo antes da discussão já usa os números gerados, por exemplo:

```latex
A campanha somou \CampCombates{} combates, a partir de \CampInicio{}.
```

Comandos disponíveis:

| Comando | Conteúdo |
|---|---|
| `\CampInicio` | data e hora de início da campanha |
| `\CampCombates` | total de combates da campanha |
| `\CampVariantes` | número de variantes |
| `\CampRefVitorias` | vitórias da referência, como "5 de 20" |
| `\CampRefDano` | dano médio da referência |
| `\CampMelhorVariante` | variante (fora a referência) com maior dano médio |
| `\CampMelhorDano` | dano médio dela |
| `\CampMelhorDelta` | diferença de dano dela para a referência |

Enquanto não houver combates, todos aparecem como **[A PREENCHER: campanha]**.

## Como ler os resultados sem se enganar

- **Olhe a coluna Δ dano e o `*`.** Sem `*`, a diferença é compatível com acaso.
- **Com 7 variantes, alguma tende a sair na frente por sorte.** A "melhor variante" do
  `\CampMelhorVariante` é só a de maior média. Se o intervalo dela não excluir zero, escreva isso.
- **Vitórias com 20 combates têm intervalos largos** (por exemplo, 5/20 = 25% [11%, 47%]).
  Priorize o dano.

## Nomes das variantes

Os nomes nas tabelas e na figura vêm do campo `"note"` de cada variante em
`Python/campaign.json`. A primeira variante ativa é a referência. Mudar um `note` só muda o nome
no relatório; a campanha e os resultados não são afetados.

A tabela de hipóteses (Tabela "Variantes da campanha") é escrita à mão no `Main.tex`. Se você
mudar as variantes da campanha, atualize-a também.

## Figuras fixas da Fase 2

`fase2_dano_por_variante.png` e `fase2_taxas_acao.png` usam só combates até 07/11/2026, os
mesmos das tabelas da Fase 2 no texto. Regenerá-las dá o mesmo resultado, então combates novos
não alteram essas figuras.

## Compilar

O projeto compila no Overleaf com pdfLaTeX e BibTeX (classe `article`, pacote `abntex2cite`).
Não há LaTeX instalado nesta máquina.
