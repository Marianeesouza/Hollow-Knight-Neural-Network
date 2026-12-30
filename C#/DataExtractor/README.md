# Mod DataExtractor

Mod do Hollow Knight (BepInEx) que envia o estado da luta para os scripts em Python. Foi criado
no [projeto original](https://github.com/Vitao2/Hollow-Knight-Neural-Network) e adaptado neste fork.

- [Como funciona](#como-funciona)
- [Instalar e compilar](#instalar-e-compilar)
- [Configurar](#configurar)
- [Desligar ou remover](#desligar-ou-remover)
- [O que o mod grava no disco](#o-que-o-mod-grava-no-disco)
- [Dados enviados](#dados-enviados)
- [Problemas comuns](#problemas-comuns)

## Como funciona

Ao abrir o jogo, o mod cria um *named pipe* do Windows chamado `HK_RL_Pipe` e espera um script
conectar. Ele só envia dados: não recebe comandos. Quem controla o personagem é o Python, por um
controle virtual (`vgamepad`).

O mod tem dois estados:

| | **Jogo normal** (sem Python) | **Modo de teste** (script conectado) |
|---|---|---|
| Leitura do estado do jogo | nenhuma | a cada ciclo de física (`FixedUpdate`, ~50 por segundo), em cenas de jogo |
| Morte do jogador | normal | não acontece: a vida é restaurada e a sala recarrega |
| Morte de inimigos e chefes | normal | idem: a sala recarrega |
| Velocidade do jogo | normal | fixada em 1× ao ler os dados de um chefe |

No jogo normal, a única atividade é uma thread parada esperando conexão.

O modo de teste **liga sozinho** quando um script conecta e **desliga** quando ele fecha.
Scripts que conectam ao pipe:

| Script (em `Python/`) | Uso |
|---|---|
| `main_tests.py` | testa os modelos de Behavior Cloning |
| `main_extraction.py` | grava demonstrações suas |
| `main.py` | treino/execução do PPO (projeto original) |

Só um script pode estar conectado por vez.

O mod percebe que o script saiu quando tenta enviar o próximo quadro, ou seja, assim que o jogo
volta a rodar uma cena.

> ⚠️ **Enquanto um script estiver conectado, o modo de teste vale para o jogo inteiro**, não só
> para a luta. Feche o script antes de voltar a jogar normalmente.

A recarga na morte existe para repetir lutas sem passar pela tela de morte ou de vitória. Os
scripts percebem o fim da luta pela vida do jogador ou do chefe chegar a zero.

## Instalar e compilar

### Requisitos

- Hollow Knight (testado na versão da Steam).
- [BepInEx 5.4.x](https://github.com/BepInEx/BepInEx/releases) instalado na pasta do jogo (testado
  com 5.4.23.2).
- Opcional: [BepInEx Configuration Manager](https://github.com/BepInEx/BepInEx.ConfigurationManager),
  para configurar pelo jogo.

### Instalar a DLL pronta

Com o jogo fechado, copie o `DataExtractor.dll` da raiz do repositório para:

```
...\Hollow Knight\BepInEx\plugins\
```

### Compilar

É preciso ter o Visual Studio (ou Build Tools) com suporte a .NET Framework 4.7.2. O projeto usa
DLLs do próprio jogo e do BepInEx, então o jogo precisa estar instalado.

No Visual Studio, abra `DataExtractor.sln`, escolha **Release** e compile. Ou pelo PowerShell, a
partir da raiz do repositório (ajuste o caminho do MSBuild à sua versão):

```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe" "C#\DataExtractor\DataExtractor.sln" -p:Configuration=Release
```

Se o jogo estiver em outra pasta, acrescente:

```powershell
-p:HollowKnightDir="D:\SteamLibrary\steamapps\common\Hollow Knight"
```

O resultado é `C#\DataExtractor\DataExtractor\bin\Release\DataExtractor.dll`. Copie-o para a pasta
`plugins` com o jogo fechado. As pastas `bin/` e `obj/` não são versionadas; ao mudar o mod,
atualize também a DLL da raiz do repositório.

O BepInEx carrega todo arquivo `.dll` de `plugins`. Backups precisam ter outra extensão (por
exemplo `DataExtractor.dll.bak`).

### Conferir se funcionou

1. **Sem Python:** derrote um inimigo e confira que ele morre normalmente.
2. **Com Python:** rode o ensaio de dentro de `Python/` e veja se a luta recomeça sozinha:

```bash
python main_tests.py --campaign campaign_trial.json --new
```

O arquivo `...\Hollow Knight\BepInEx\LogOutput.log` deve ter a linha
`Loading [Hollow Knight Data Extractor 1.0.0]` e, quando um script conecta,
`Cliente conectado ao pipe: modo de teste ativo.`

## Configurar

Na primeira execução, o BepInEx cria o arquivo:

```
...\Hollow Knight\BepInEx\config\com.victorchristofoletti.dataextractor.cfg
```

Edite-o com o jogo fechado, ou use o Configuration Manager no jogo (tecla **F1**).

| Seção | Opção | Padrão | O que faz |
|---|---|---|---|
| `Geral` | `SempreAtivo` | `false` | `true` mantém o modo de teste **mesmo sem Python** (comportamento antigo do mod). Com ele ligado, nada morre no jogo normal |
| `Geral` | `VelocidadeDoJogo` | `1` | escala de velocidade nas lutas em modo de teste (`0.25` a `3.0`). Ex.: `0.5` para câmera lenta no DAgger, `1.0` para testes comparáveis |
| `Depuracao` | `CapturarEstadosDoChefe` | `false` | salva um print na primeira vez que o chefe entra em cada estado, a cada abertura do jogo. Pode causar travadas |
| `Depuracao` | `SalvarNomesDosEstados` | `false` | salva o número e o nome de cada estado da máquina de estados do chefe |

As opções de depuração só têm efeito em modo de teste (com um script conectado ou com
`SempreAtivo`). Servem para o registro de estados descrito no
[README_BOSS_STATES.md](../../README_BOSS_STATES.md). Desligue-as depois.

### Velocidade do jogo

Use a opção `VelocidadeDoJogo` no Configuration Manager (**F1** no jogo) ou no `.cfg`
(padrão `1.0`). Para coleta de **DAgger**, valores entre `0.5` e `0.7` dão mais tempo de reação
mantendo a física por quadro idêntica; para **testes comparativos** (`main_tests.py`), mantenha
em `1.0` para os tempos e resultados continuarem comparáveis com o restante do histórico.

## Desligar ou remover

Normalmente não é preciso: sem Python, o mod não interfere. Se quiser tirá-lo do caminho, com o
jogo fechado:

| Objetivo | Como |
|---|---|
| desligar só este mod | renomeie `plugins\DataExtractor.dll` para `DataExtractor.dll.off` |
| desligar o BepInEx e todos os mods | em `doorstop_config.ini`, na pasta do jogo, use `enabled = false` |
| remover | apague `plugins\DataExtractor.dll` e o `.cfg` do mod |

Para voltar, desfaça a mudança.

## O que o mod grava no disco

| Arquivo | Quando | Tamanho |
|---|---|---|
| `BepInEx\config\...dataextractor.cfg` | criado na primeira execução | mínimo |
| `BepInEx\plugins\boss_state_shots\` | só com `CapturarEstadosDoChefe = true` | grande (já chegou a 92 MB com 38 imagens) |
| `BepInEx\plugins\boss_states_dump.txt` | só com `SalvarNomesDosEstados = true`; não é refeito se já existir | ~1 KB |
| linhas em `BepInEx\LogOutput.log` | quando um script conecta ou desconecta | mínimo |

O `LogOutput.log` é do BepInEx, que o escreve em qualquer execução. Com a configuração padrão
(`AppendLog = false` em `BepInEx.cfg`), ele é substituído a cada abertura do jogo.

Os CSVs das lutas e os resultados são gravados **pelos scripts Python**, dentro do repositório
(`dataset/` e `all_model_tests.csv`), nunca pelo mod.

## Dados enviados

A cada quadro, o mod envia um bloco binário de tamanho fixo, na ordem dos campos de
[`PipeThreadLoop`](DataExtractor/DataExtractorMod.cs). Quem o lê é
[`ClientPipe.py`](../../Python/Src/Data/ClientPipe.py), com o formato `struct`:

```
<ffffiiii???????f?f????fff?????ffffiiiii
```

| Grupo | Campos |
|---|---|
| jogador | posição, velocidade, vida, alma, direção, flags de movimento, dash, cura e ataque |
| chefe | posição, velocidade, vida, vida máxima, estado atual e quantidade de estados |
| cena | `sceneName.GetHashCode()` (a arena da Hornet usada aqui é `423158243`) |

Os campos estão em [`GameStates.cs`](DataExtractor/GameStates.cs).

> ⚠️ **O formato precisa mudar dos dois lados.** Ao adicionar, remover ou reordenar um campo no
> C#, atualize a `format_string` e o dicionário em `ClientPipe.py`. Se um lado ficar diferente, os
> valores chegam trocados, sem nenhum erro.

Duas particularidades:

- **`bossMaxHp`** é o maior valor de vida de chefe visto desde que o jogo abriu, e só é observado
  em modo de teste. Ele não volta a zero entre lutas nem entre chefes.
- **Dados do chefe** só são atualizados em cenas de chefe do Godhome. Fora delas, ficam com os
  últimos valores.

## Problemas comuns

| Sintoma | O que verificar |
|---|---|
| inimigos ou o personagem não morrem | há um script Python conectado, ou `SempreAtivo = true` |
| o script fica em "Aguardando o Hollow Knight..." | o jogo está aberto? O `LogOutput.log` mostra o mod carregado? Há outro script conectado? |
| o bot não assume a luta | **conecte o script antes de entrar na luta**: ele só começa se a vida do chefe estiver igual a `bossMaxHp`. Se você lutou antes, na mesma sessão, contra um chefe com mais vida, reinicie o jogo |
| travadas durante a luta | `CapturarEstadosDoChefe` está ligado |
| erro de compilação sobre tipos do jogo ou do BepInEx | confira o caminho em `HollowKnightDir` e se o BepInEx está instalado |

Os amuletos equipados também afetam os testes, e o mod não os registra. Use os mesmos em todas as
demonstrações e campanhas.
