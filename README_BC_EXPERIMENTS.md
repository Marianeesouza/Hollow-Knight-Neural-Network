# Guia: treino e testes do Behavior Cloning

Como treinar os modelos, rodar cada teste no jogo e comparar os resultados.

- [1. Visão geral](#1-visão-geral)
- [2. Ambiente](#2-ambiente)
- [3. Treinamento](#3-treinamento)
- [4. Testes no jogo](#4-testes-no-jogo)
- [5. Cada teste da campanha atual](#5-cada-teste-da-campanha-atual)
- [6. Comparar resultados](#6-comparar-resultados)
- [7. Referência das opções](#7-referência-das-opções)
- [8. Como achar a melhor combinação sem se enganar](#8-como-achar-a-melhor-combinação-sem-se-enganar)
- [9. Testes automatizados do código](#9-testes-automatizados-do-código)
- [10. Problemas comuns](#10-problemas-comuns)
- [11. Já testado](#11-já-testado)
- [12. DAgger interativo (correções em jogo)](#12-dagger-interativo-correções-em-jogo)

## 1. Visão geral

Tudo gira em torno de [`Python/campaign.json`](Python/campaign.json). Cada linha dele é uma
**variante**: um modelo, opções de treino (`train`) e opções de decisão no jogo (`bot`).

| Script | Para quê |
|---|---|
| `train_bc.py` | treina os pesos que a campanha precisa |
| `main_tests.py` | roda as variantes no jogo, revezando entre elas |
| `compare_results.py` | compara os resultados, com intervalos de confiança |

O fluxo é sempre o mesmo: **escolher as variantes → treinar o que falta → conferir → jogar → comparar.**

## 2. Ambiente

Use o `venv` da raiz do repositório (Python 3.13, torch 2.10 em CPU). Ative-o uma vez por terminal.

No PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

No Git Bash:

```bash
source venv/Scripts/activate
```

**Todos os comandos deste guia rodam de dentro de `Python/`:**

```bash
cd Python
```

A sua GPU AMD não acelera o treino: estes modelos são pequenos, e a CPU foi tão rápida quanto
a GPU via DirectML (a GRU nem roda nela).

## 3. Treinamento

### 3.1 O que é treinado

Cada combinação **(modelo, opções de treino)** gera um conjunto de pesos próprio:

```
Python/Checkpoints/BC_v2/<opções>/<modelo>/best.pth       ← pesos
Python/Checkpoints/BC_v2/<opções>/<modelo>/metrics.json   ← métricas e opções usadas
```

Com as opções padrão, a pasta é `Python/Checkpoints/BC_v2/<modelo>/` — são os pesos v2 que você
já testou. Opções de `bot` **não** precisam de treino.

Todas as combinações usam as mesmas lutas de validação e de teste, então os números offline são
comparáveis entre si.

### 3.2 Treinar tudo que a campanha pede

```bash
python train_bc.py --campaign campaign.json
```

Ele lê as variantes **ativas**, pula o que já foi treinado e treina o resto, um por vez. Pode
interromper (Ctrl+C) e rodar de novo: o que terminou não é refeito.

Tempo por época medido num Ryzen 5 5500 (o treino para sozinho quando a validação para de
melhorar, em até 40 épocas):

| Modelo | Por época | Treino típico | Com `mirror` |
|---|---|---|---|
| MLP | ~3 s | ~2 min | ~4 min |
| CNN | ~9 s | ~5 min | ~10 min |
| MLP_TEMPORAL | ~12 s | ~8 min | ~16 min |
| GRU | ~60 s | ~30–40 min | ~1–1,5 h |

Some ~30 s para ler as 200 lutas (bem mais na primeira vez, quando o cache é criado). As 3
variantes que faltam na campanha atual são todas CNN: cerca de 20–25 min no total.

### 3.3 Treinar uma combinação avulsa

As mesmas opções existem na linha de comando:

```bash
python train_bc.py --model CNN --mirror --low-hp-weight 3
```

`python train_bc.py --help` lista todas. A equivalência é direta: `"low_hp_weight": 3` no JSON é
`--low-hp-weight 3`; `"mirror": true` é `--mirror`; `"clean": false` é `--no-clean`. Os pesos
caem na mesma pasta que a campanha procura, então dá para treinar avulso e testar pela campanha.

### 3.4 O que olhar no fim do treino

```
=== TESTE (29 lutas) — CNN [mirror] ===
ação     taxa real  taxa@0.2 thr cal  F1@0.2  F1@cal
...
macro F1: @0.2 0.650 | calibrado 0.775
recall de cast/cura com hp<=2 @0.2: 0.412 (850 frames)
```

- **`taxa@0.2` muito longe da `taxa real`**: o modelo aperta demais ou de menos aquela ação.
- **`F1@0.2` despencando** em relação ao padrão (~0,65): o treino quebrou. Não vale levar ao jogo.
- **`recall de cast/cura com hp<=2`**: o que `low_hp_weight` e `heal_weight` tentam aumentar.

O F1 offline **não** previu o desempenho no jogo neste projeto. Use-o para descartar treino
quebrado, não para escolher o melhor.

### 3.5 Retreinar e testar rápido

- `--force` refaz mesmo o que já existe.
- `--max-demos 10 --epochs 1 --out <pasta temporária>` faz um teste de poucos segundos. O
  `--out` é obrigatório nesse caso, para pesos incompletos não ocuparem o lugar dos reais.

### 3.6 Quando você gravar demos novos

Pesos existentes **não** são refeitos sozinhos, e o sorteio de validação/teste muda quando o
número de lutas muda. Depois de gravar demos novos:

1. Retreine **tudo** com `--force`, inclusive a referência.
2. Comece uma campanha nova (`main_tests.py --new`) e compare com `compare_results.py --campaign`
   (seção 6), para usar só lutas feitas depois disso, porque os pesos mudaram mas
   os nomes das variantes não.

## 4. Testes no jogo

### 4.1 Antes de começar

1. Hollow Knight com o BepInEx e o `DataExtractor.dll` (veja o [README](README.md#installation)).
2. Driver ViGEmBus instalado (usado pelo `vgamepad`).
3. Personagem parado na frente da estátua do **Hornet Protector** no **Hall of Gods**.

### 4.2 Conferir sem abrir o jogo

```bash
python main_tests.py --check
```

Lista o nome de cada variante ativa e carrega todos os pesos. Se faltar algum, aparece ❌ com o
caminho, e a campanha não começa. Rode **sempre** antes de uma campanha longa.

### 4.3 Rodar a campanha

```bash
python main_tests.py
```

1. O bot espera o jogo abrir o canal de comunicação.
2. **Inicie a primeira luta você mesmo.** O bot assume quando a luta começa.
3. Dali em diante é automático: ao fim de cada luta ele volta à arena (segura cima e aperta A).
4. As variantes se revezam em blocos de `block_size` lutas (padrão 5) até cada uma ter
   `fights_per_variant` (padrão 20). Assim nenhuma fica com todo o começo ou todo o fim da sessão.

Com 7 variantes ativas são 140 lutas — várias horas. Dá para dividir em quantas sessões quiser
(seção 4.5).

Na primeira vez, o bot salva a data e a hora de início em `Python/campaign.progress.json`. Você não
precisa anotar nada.

### 4.4 Rodar um teste só

Use o nome exato que o `--check` mostra:

```bash
python main_tests.py --only CNN_V2_mirror_T20
```

Repita `--only` para rodar algumas variantes. Inclua sempre a referência:

```bash
python main_tests.py --only CNN_V2_T20 --only CNN_V2_mirror_T20
```

A variante precisa estar ativa no `campaign.json`.

### 4.5 Várias sessões: interromper e continuar

- **Ctrl+C** encerra e mostra o placar. A luta em andamento é **descartada**: o CSV dela vira
  `.csv.aborted` e nada entra em `all_model_tests.csv`. Fechar o jogo no meio de uma luta tem o
  mesmo efeito.
- Para continuar, rode **o mesmo comando de sempre**:

```bash
python main_tests.py
```

Ele lê o início salvo em `campaign.progress.json`, conta as lutas que cada variante já tem desde
então e faz só as que faltam. A primeira linha mostra de qual início ele está partindo:

```
Continuando a campanha iniciada em 2026-12-01 14:00 (salvo em campaign.progress.json). Para começar outra: --new
```

Quando todas tiverem as lutas pedidas, ele avisa e não roda mais nada.

**Para começar um experimento novo**, use `--new`. Ele substitui o início salvo:

```bash
python main_tests.py --new
```

**Proteção contra misturar experimentos:** o arquivo também guarda quais variantes estavam ativas
no início. Se você acrescentar variantes ao `campaign.json` e esquecer o `--new`, o bot **para** e
pergunta o que você quer:

| Situação | Comando |
|---|---|
| é outro experimento | `python main_tests.py --new` |
| quer acrescentar variantes à campanha em andamento | `python main_tests.py --add-variants` |

Rodar a campanha em partes com `--only` não dispara essa proteção: as variantes já estavam no
`campaign.json` desde o início.

`--resume-since "AAAA-MM-DD HH:MM"` ainda existe para casos especiais: conta as lutas a partir de
uma data qualquer, sem alterar o arquivo salvo. **Não use uma data anterior ao início**: lutas
antigas de mesmo nome (por exemplo as 20 de `CNN_V2_T20` de novembro) contariam como feitas.

Vale commitar o `campaign.progress.json` junto com o `all_model_tests.csv`: fica registrado a
partir de quando cada campanha foi contada.

### 4.6 Onde ficam os resultados

| Arquivo | Conteúdo |
|---|---|
| `all_model_tests.csv` | uma linha por luta: variante, resultado, dano, tempo, golpes |
| `dataset/test_runs/<variante>/` | um CSV por luta, frame a frame, com as probabilidades do modelo |

O nome da variante é gerado a partir das opções diferentes do padrão, então combinações
diferentes nunca se misturam. A **mesma** combinação acumula com lutas antigas de mesmo nome.

## 5. Cada teste da campanha atual

### Ativos

| # | Nome | O que testa | Treino | Rodar sozinho (com a referência) |
|---|---|---|---|---|
| 1 | `CNN_V2_T20` | **referência**: pesos v2, threshold 0,2 | já existe | `python main_tests.py --only CNN_V2_T20` |
| 2 | `CNN_V2_T20_RC` | resolve esquerda+direita e garante lado no dash | não precisa | `--only CNN_V2_T20 --only CNN_V2_T20_RC` |
| 3 | `CNN_V2_T20_TH-left30-right30-up40` | aperta menos esquerda, direita e cima | não precisa | `--only CNN_V2_T20 --only CNN_V2_T20_TH-left30-right30-up40` |
| 4 | `ENS-CNN-GRU-MLP_TEMPORAL_V2_T20` | média de três modelos | não precisa | `--only CNN_V2_T20 --only ENS-CNN-GRU-MLP_TEMPORAL_V2_T20` |
| 5 | `CNN_V2_mirror_T20` | treino com a arena espelhada | `python train_bc.py --model CNN --mirror` | `--only CNN_V2_T20 --only CNN_V2_mirror_T20` |
| 6 | `CNN_V2_lowhp3_heal3_T20` | peso 3× em vida baixa e cura | `python train_bc.py --model CNN --low-hp-weight 3 --heal-weight 3` | `--only CNN_V2_T20 --only CNN_V2_lowhp3_heal3_T20` |
| 7 | `CNN_V2_s3_T20` | janela de ~0,6 s | `python train_bc.py --model CNN --stride 3` | `--only CNN_V2_T20 --only CNN_V2_s3_T20` |

Os 5, 6 e 7 também são treinados de uma vez por `python train_bc.py --campaign campaign.json`.

### Desligados (apague `"enabled": false` para ativar)

| Nome | O que testa | Treino |
|---|---|---|
| `CNN_V2_onset3_T20` | peso 3× quando a ação muda | `--model CNN --onset-weight 3` |
| `CNN_V2_noflags_T20` | esconde do modelo o que ele mesmo está fazendo | `--model CNN --hide-action-flags` |
| `CNN_V2_shift3_T20` | prevê a ação 60 ms à frente | `--model CNN --label-shift 3` |
| `CNN_V2_abspos_T20` | o modelo vê a própria posição na arena | `--model CNN --abs-pos` |
| `CNN_V2_quality_T20` | mais peso às lutas em que você tomou menos golpes | `--model CNN --quality-weight` |
| `CNN_V2_pw0_T20` | sem peso extra para ações raras | `--model CNN --pos-weight-power 0` |
| `CNN_V2_T20_EMA50` | suaviza as probabilidades entre frames | não precisa |
| `CNN_V2_T20_DB-on2off2-skip-dash-jump-attack` | debounce mais leve que o já testado | não precisa |
| `CNN` | pesos originais do Kaggle (soma às 85 lutas antigas com esse nome) | não precisa |

### Criar um teste novo

Acrescente uma linha ao `campaign.json`, por exemplo a combinação de duas mudanças:

```json
{"model": "CNN", "train": {"mirror": true, "low_hp_weight": 3.0}, "bot": {"resolve_conflicts": true}}
```

Depois: `train_bc.py --campaign campaign.json` (se tiver `train`), `main_tests.py --check` para ver
o nome gerado, e `main_tests.py --only <nome>`.

Para testar outra arquitetura, troque `"model"` e inclua também a referência dela
(`{"model": "GRU"}`), para ter com o que comparar.

## 6. Comparar resultados

```bash
python compare_results.py --campaign
```

`--campaign` usa o início salvo da campanha, então compara só as lutas dela, todas jogadas nas
mesmas condições. Sem ele, entra todo o histórico de `all_model_tests.csv`.

| Coluna | Significado |
|---|---|
| `vit%` e `IC95 vit%` | taxa de vitória e intervalo de 95% |
| `dano` | dano médio na Hornet (900 = matou) |
| `vs` | com quem foi comparada (padrão: `<MODELO>_V2_T20`) |
| `Δdano` e `IC95 Δdano` | diferença de dano para a referência; `*` = o intervalo não inclui zero |

- `--since "AAAA-MM-DD HH:MM"` limita às lutas a partir de uma data/hora qualquer.
- `--baseline <nome>` compara todas com uma variante escolhida. Ensembles não têm referência
  automática: use `--baseline CNN_V2_T20`.
- `--offline` mostra as métricas de teste de cada treino (seção 3.4).

### Levar os resultados para o relatório

```bash
python report_assets.py
```

Gera a tabela, a figura e os números da campanha para o relatório LaTeX e o `.zip` para o
Overleaf. O passo a passo está em [`report/README.md`](report/README.md).

### Depois da rodada de testes: guardar os arquivos

Faça isso ao terminar a campanha, da raiz do repositório.

**1. Compactar as gravações das lutas.** A pasta `dataset/test_runs/` não vai para o git: é grande
(547 MB antes da campanha, cerca de 70 MB comprimida) e **não pode ser recriada**. No PowerShell:

```powershell
Compress-Archive -Path dataset\test_runs -DestinationPath "$HOME\Documents\hk_test_runs_$(Get-Date -Format yyyy-MM-dd).zip"
```

O `.zip` é criado em Documentos, fora do repositório.

**2. Anexar o `.zip` a um Release do GitHub.** O arquivo fica junto do projeto sem entrar no
histórico do git (o limite é de 2 GB por arquivo).

1. Faça o commit dos resultados (passo 3) e o `git push`, para o Release apontar para o código certo.
2. No GitHub, abra o repositório e vá em **Releases → Draft a new release**.
3. Em **Choose a tag**, crie uma, por exemplo `campanha-2026-12`. Em **Target**, escolha o branch
   da campanha (`develop`).
4. Arraste o `.zip` para a área de anexos e clique em **Publish release**.
5. Coloque o link do Release no [README.md](README.md), na seção "Dataset" ou em "Results".

Se o repositório for público, o arquivo também será.

**3. Commitar os resultados:** `all_model_tests.csv` e `Python/campaign.progress.json`.

**Pesos:** os `.pth` de `Python/Checkpoints/BC_v2/` são versionados. Se você treinar uma variante
nova (ou usar `--force`), commite os pesos **só se eles forem testados no jogo**, junto com o
`metrics.json` da mesma pasta. Cada versão commitada fica guardada no histórico.

## 7. Referência das opções

### `train` — muda os pesos (precisa treinar)

| Opção (JSON) | Linha de comando | Padrão | O que faz | O que tenta resolver |
|---|---|---|---|---|
| `mirror` | `--mirror` | `false` | dobra o treino espelhando a arena | viés de lado, dash para o lado errado |
| `low_hp_weight` | `--low-hp-weight` | `1.0` | peso maior nos frames com vida ≤ 2 | morrer com pouca vida |
| `heal_weight` | `--heal-weight` | `1.0` | peso maior em cast/cura apertado com vida incompleta (inclui feitiço lançado ferido) | quase não curar |
| `stride` | `--stride` | `1` | pula frames na janela: `3` cobre ~0,6 s em vez de 0,2 s | pouco contexto do ataque da chefe |
| `window` | `--window` | `10` | frames na janela | idem |
| `onset_weight` / `onset_window` | `--onset-weight` / `--onset-window` | `1.0` / `3` | peso maior quando a ação muda | modelo que só continua o que já fazia |
| `hide_action_flags` | `--hide-action-flags` | `false` | zera `isAttacking`, `dashing`, `jumping`, `focusing` etc. | idem (copiar a própria ação) |
| `label_shift` | `--label-shift` | `0` | prevê a ação N frames à frente (1 frame = 20 ms) | reagir tarde |
| `abs_pos` | `--abs-pos` | `false` | adiciona `px`, `py` | não saber onde estão as paredes |
| `quality_weight` | `--quality-weight` | `false` | mais peso às lutas em que você tomou menos golpes | demos de qualidade desigual |
| `pos_weight_power` | `--pos-weight-power` | `0.5` | peso das ações raras; `0` desliga | testar se o `pos_weight` ajuda |
| `clean` | `--no-clean` | `true` | `false` inclui no treino os 5 demos contaminados | testar se a limpeza ajuda |
| `dagger` | `--dagger` | `false` | inclui trechos gravados em `dataset/hornet_boss_dagger/` apenas no treino | corrigir estados ruins visitados pelo bot |
| `seed`, `epochs`, `patience`, `batch_size`, `lr`, `weight_decay` | `--seed` etc. | | otimização | medir o quanto é sorte (`seed`) |

`window` e `stride` não valem para o MLP. `mirror` supõe que a arena é simétrica.

As opções que mudam a entrada ficam salvas no `metrics.json`. O bot monta a entrada com o mesmo
código do treino e recusa pesos treinados com opções diferentes das pedidas.

### `bot` — muda só a decisão (não precisa treinar)

| Opção | Padrão | O que faz |
|---|---|---|
| `threshold` | `0.2` | número, ou `"calibrated"` (já foi muito ruim no jogo: bot parado) |
| `thresholds` | `{}` | por ação: `{"up": 0.4, "left": 0.3}` |
| `resolve_conflicts` | `false` | esquerda+direita / cima+baixo: fica a mais provável; dash sempre com lado |
| `ema` | `0.0` | suaviza as probabilidades (`0.5` = metade do frame anterior) |
| `debounce` | `false` | só liga/desliga uma ação após vários frames seguidos |
| `debounce_on`, `debounce_off`, `debounce_skip` | `3`, `2`, `["attack"]` | ajustes do debounce |

Ações: `dash`, `jump`, `cast`, `attack`, `left`, `right`, `up`, `down`.

### Outras chaves do `campaign.json`

| Chave | O que faz |
|---|---|
| `fights_per_variant` | lutas por variante (padrão 20) |
| `block_size` | lutas seguidas de uma variante antes de trocar (padrão 5) |
| `model` | `CNN`, `MLP`, `MLP_TEMPORAL`, `GRU`, ou lista (ensemble: média das probabilidades) |
| `weights` | `"v1"` usa os pesos originais do Kaggle (sem `train`) |
| `enabled` | `false` desliga a linha sem apagá-la |
| `note` | comentário livre |

Chave, tipo ou valor inválido interrompe com erro, em vez de ser ignorado.

## 8. Como achar a melhor combinação sem se enganar

Testar todas as combinações no jogo é inviável: só 6 opções liga/desliga já dão 64 variantes, ou
1.280 lutas com 20 cada.

1. **Uma mudança por vez** contra a referência (é como o `campaign.json` começa).
2. **Combine só as que ajudaram.** Duas boas separadas podem não somar, então teste a combinação.
3. **Confirme a vencedora** numa campanha nova, só ela e a referência, com 40–50 lutas cada.
   Com muitas variantes, alguma sai na frente por sorte.

Com 20 lutas, só diferenças grandes aparecem: nas rodadas anteriores, o intervalo de 95% da
diferença de dano ficou em torno de ±100 a ±130. Olhe o **dano** antes das vitórias.

Mantenha a referência em toda campanha e compare com `compare_results.py --campaign`.

## 9. Testes automatizados do código

Verificam o código, não o bot. Precisam do `pytest`, que não está no `venv`:

```bash
pip install pytest
```

```bash
python -m pytest -q
```

Cobrem, entre outros: nomes das variantes (inclusive iguais aos já registrados), janela do treino
igual à do jogo, espelhamento, pesos de amostra, validação do `campaign.json`, revezamento e
retomada da campanha, e luta interrompida não virar resultado.

## 10. Problemas comuns

| Mensagem | Causa e solução |
|---|---|
| `❌ ... No such file or directory ... metrics.json` | pesos não treinados: `python train_bc.py --campaign campaign.json` |
| `pesos treinados com outras opções` | a pasta tem pesos de outra combinação: retreine com `--force` |
| `opção desconhecida` / `tipo inválido` | erro de digitação ou de tipo no `campaign.json` (a mensagem mostra a linha) |
| `--only: [...] não estão ativas` | nome digitado diferente do mostrado pelo `--check`, ou a linha está com `"enabled": false` |
| `variantes repetidas` | duas linhas com as mesmas opções |
| `window/stride não se aplicam ao MLP` | o MLP usa um único frame |
| `Todas as variantes já têm as lutas pedidas` | a campanha terminou: compare os resultados, ou comece outra com `--new` |
| `O campaign.json ganhou variantes desde o início` | escolha `--new` (outro experimento) ou `--add-variants` (seção 4.5) |

O painel em `analysis/app.py` só lê as pastas `cnn`, `gru`, `mlp` e `mlp_temporal` de
`dataset/test_runs/`. Ele não mostra as variantes v2 (isso já acontecia antes destas mudanças).
Use o `compare_results.py`.

## 11. Já testado

20 lutas por modelo (CNN, GRU, MLP, MLP_TEMPORAL), salvo indicação:

| Variante | Resultado |
|---|---|
| pesos v1 (Kaggle), threshold 0,2 | 20/342 vitórias |
| v2, threshold calibrado por F1 | 0/80; bot parado em 59–87% dos frames |
| v2, threshold 0,2 (`_V2_T20`) | 16/80; melhor até agora |
| v2, `resolve_conflicts` + `debounce` juntos | 9/80; dano menor; causa não isolada |

## 12. DAgger interativo (correções em jogo)

Permite deixar o bot jogar contra a Hornet e assumir o controle pontualmente quando ele entra em apuros, gravando só as suas correções em `dataset/hornet_boss_dagger/` (analógico esquerdo).

### 12.1 Configuração (`Python/dagger.json`)

O arquivo [`Python/dagger.json`](Python/dagger.json) define a variante base (por padrão `CNN_V2_lowhp3_heal3_T20`), a pasta de saída e as opções de sessão:

- `variant`: modelo e opções de treino/bot usados para jogar (ex.: `CNN` com `low_hp_weight: 3.0`, `heal_weight: 3.0`).
- `dagger_dir`: pasta dos CSVs gravados (`dataset/hornet_boss_dagger`).
- `takeover_mode`: `"instant"` (padrão) assume na hora em que você mexe no controle, sem abrir menu; `"pause"` alterna só via menu de pausa (`Esc`).
- `release_idle_sec`: tempo sem comando (padrão `1.2` s) para devolver automaticamente ao bot no modo `"instant"` (`0` desliga a devolução automática, deixando só manual).
- `sound_cue`: `true` (padrão) toca um bipe curto agudo ao assumir e grave ao devolver ao bot (`--mute` desliga).
- `pause_gap_sec`: tempo sem quadros no pipe para detectar pausa (padrão `0.35` s).
- `auto_reenter`: reentra automaticamente na arena entre lutas.
- `proxy_gamepad`: `false` (padrão) solta o `VirtualGamePad` enquanto você joga no controle físico; use `true` (`--proxy`) se ocultar o controle físico do jogo com HidHide.

### 12.2 Conferir e gravar

De dentro de `Python/`, com o `venv` ativo:

```powershell
python main_dagger.py --check          # confere config, pesos e controles sem abrir o jogo
python main_dagger.py --list-gamepads  # lista os controles detectados pelo pygame
python main_dagger.py                  # inicia o loop de coleta (tomada instantânea)
```

**Dica de velocidade (câmera lenta):** no jogo, aperte **`F1`** (BepInEx Configuration Manager) e ajuste **`VelocidadeDoJogo`** em `Geral` (ex.: `0.5` ou `0.6`) durante o DAgger — lembre de voltar para `1.0` ao rodar campanhas no `main_tests.py`.

**Durante a luta (modo `instant`, padrão):**

1. O bot começa jogando sozinho.
2. Para assumir a qualquer instante (sem pausar), basta **mexer no analógico esquerdo ou apertar `A` / `B` / `X` / `RT`** no controle físico. Você ouve um bipe agudo, o `VirtualGamePad` é solto na hora e a gravação começa.
3. Ao terminar a correção, **mexa o analógico direito (ou clique `R3`)** para devolver na hora (sem ativar nada no combate) — ou **solte o controle por ~1,2 s**. Você ouve um bipe grave e os quadros finais da entrega são descartados automaticamente.
4. `Esc` no teclado continua funcionando se quiser pausar para olhar a cena ou conectar o controle depois. (Para usar o modo antigo de alternar só via `Esc`, rode com `--takeover pause`.)

*Dica:* intervenha de forma pontual (~2–4 s nos momentos em que o bot erra ou vai morrer), sem jogar a luta inteira por ele, para não diluir os estados de recuperação.

### 12.3 Treinar e testar o modelo com DAgger

Os trechos de DAgger entram **apenas no conjunto de treino** (validação e teste permanecem fixos nas demos originais):

```powershell
python train_bc.py --model CNN --low-hp-weight 3 --heal-weight 3 --dagger
```

- Os pesos são salvos em `Python/Checkpoints/BC_v2/dagger_lowhp3_heal3/cnn/`.
- Para fazer uma **2ª rodada de DAgger** já usando o modelo retreinado:
  ```powershell
  python main_dagger.py --dagger
  ```
- Para comparar o modelo com DAgger no `main_tests.py`, adicione uma linha com `"dagger": true` no JSON de campanha (ex.: `{"model": "CNN", "train": {"low_hp_weight": 3.0, "heal_weight": 3.0, "dagger": true}, "note": "Vida baixa + cura + DAgger"}`).
- Sobrescritas rápidas disponíveis no `main_dagger.py`: `--model`, `--low-hp-weight`, `--heal-weight`, `--threshold`, `--proxy`, `--gamepad-index` e `--no-auto-reenter`.
