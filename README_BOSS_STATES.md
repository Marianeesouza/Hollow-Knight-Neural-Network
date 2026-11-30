# Passo a passo — Estados do boss (registro + screenshots + revisão)

Fluxo para deixar tudo rodando sozinho e revisar os estados da Hornet depois.

## 1. Preparar o mod

Instale o mod conforme o [guia do DataExtractor](C%23/DataExtractor/README.md). A lista de nomes e os
screenshots vêm **desligados**. Para este passo, ligue no jogo (F1) ou no arquivo
`BepInEx\config\com.victorchristofoletti.dataextractor.cfg`:

- `SalvarNomesDosEstados = true`: salva **`boss_states_dump.txt`** (id → nome dos 77 estados da FSM);
- `CapturarEstadosDoChefe = true`: tira **1 screenshot por estado** na 1ª ocorrência de cada um na
  sessão (`boss_state_shots/state_<id>.png` + `captures_log.txt` com data/hora).

Os arquivos vão para a **mesma pasta da DLL** (`BepInEx\plugins\`) e só são gerados com um script
Python conectado. Apague `boss_states_dump.txt` e/ou a pasta `boss_state_shots\` para regenerar.
**Desligue as duas opções quando terminar**: os prints causam travadas e ocupam muito espaço.

## 2. Rodar lutas

Com o jogo aberto na estátua da Hornet (Hall of Gods), com o `venv` ativo:

```powershell
cd Python
python main_tests.py --campaign campaign_trial.json --new
```

A campanha roda sozinha, incluindo a reentrada automática. Não use lutas feitas com os prints
ligados para comparar modelos. Veja o [guia de testes](README_BC_EXPERIMENTS.md).

## 3. Preencher os nomes dos estados no registro

Volte para a **raiz do projeto** (`cd ..`). Depois da primeira luta (com a DLL nova):

```powershell
.\venv\Scripts\python.exe Python\build_boss_state_registry.py --names-from "C:\Program Files (x86)\Steam\steamapps\common\Hollow Knight\BepInEx\plugins\boss_states_dump.txt"
```

Isso preenche `state_name` dos 77 estados em `Python\Src\Data\boss_state_config.json`
(sem tocar nos estados que você já marcou `reviewed: true`).

## 4. Revisar as hipóteses no viewer

Ainda na **raiz do projeto**:

```powershell
.\venv\Scripts\streamlit.exe run analysis\app.py
```

Na aba **Batalha**:
- faixa **bossState** com hover `nome (id)` e realce: vermelho = `is_offensive`,
  laranja = `is_vulnerable` (hipóteses automáticas dos demos);
- expander **Estatísticas por estado** — frames, % de uso, |bvx|/|bvy|, closing, score;
- expander **Capturas de tela dos estados** — a foto de cada estado junto das
  suas características (caminho da pasta detectado/salvo em `analysis\settings.json`).

## 5. Confirmar no registro

Abra `Python\Src\Data\boss_state_config.json` e, para cada estado conferido na arena/viewer:
1. corrija `state_name`, `is_offensive`, `is_vulnerable` (e anote em `notes` se quiser);
2. marque **`"reviewed": true`** — estados revisados nunca são sobrescritos pelo gerador.

As métricas contextuais (`M_cura`, `M_evasao`, `M_punicao`, ...) usam
`is_offensive` (janela de ameaça) e `is_vulnerable` (janela de abertura)
automaticamente — não há outra config pra editar.

## Referência rápida

| O quê                     | Onde                                                     |
|---------------------------|----------------------------------------------------------|
| Registro dos estados      | `Python\Src\Data\boss_state_config.json`                 |
| Gerador do registro       | `python Python\build_boss_state_registry.py`             |
| Teste do bot (campanha)   | [README_BC_EXPERIMENTS.md](README_BC_EXPERIMENTS.md)     |
| Logs por frame dos testes | `dataset\test_runs\<variante>\demo_*.csv`                |
| Resumo por luta           | `all_model_tests.csv`                                    |
| Dump de nomes / screenshots | `BepInEx\plugins\boss_states_dump.txt` / `boss_state_shots\` |
| Viewer                    | `streamlit run analysis\app.py`                          |
