# Hollow-Knight-Neural-Network
A neural network model capable of playing Hollow Knight to defeat the Hornet Protector at Hall of Gods.

> **Fork note.** This fork extends the original PPO/Actor-Critic project with a **Behavior Cloning (BC) pipeline** that learns from recorded human demonstrations and benchmarks four additional model architectures (MLP, MLP_Temporal, CNN, GRU) against the live boss. The Reinforcement Learning (PPO) pipeline from upstream is kept and coexists with the new BC pipeline.

## Guides

The detailed guides are written in Portuguese:

| Guide | What it covers |
|---|---|
| [BC experiments](README_BC_EXPERIMENTS.md) | training, toggleable options, test campaigns, comparing results |
| [DataExtractor mod](C%23/DataExtractor/README.md) | how the mod works, building, configuring, disabling |
| [Report](report/README.md) | LaTeX/Overleaf report and how to generate its tables and figures |
| [Boss-state registry](README_BOSS_STATES.md) | mapping the boss animation states |

## Overview
This project combines a Unity mod that extracts data from the game in real time with a Python model that fights the Hornet Protector boss. Two pipelines are available:

- **Reinforcement Learning (RL / PPO)** — the original upstream approach. An Actor-Critic (Bernoulli policy + value head) is trained online inside the game using Proximal Policy Optimization with GAE.
- **Behavior Cloning (BC)** — added by this fork. A supervised model (MLP, MLP_Temporal, CNN, or GRU) is trained offline on recorded demonstrations (game telemetry + physical gamepad inputs), then plays against the live boss through a virtual gamepad.

Both share the same data-extraction layer:

- **Data Extractor**: a C# BepInEx mod that sends the game state through a named pipe. It only changes the game while a Python script is connected ([details](C%23/DataExtractor/README.md)).
- **Python**: connects to the pipe to train or run the RL model (`main.py`), record demonstrations (`main_extraction.py`), or test BC models (`main_tests.py`). Inputs are sent with `vgamepad`.

## Results

### RL (PPO) — original upstream results
- **Best mean reward**: 405.49
- Trained for **5758** episodes

![demo](assets/hkgif.gif)

<!-- ![video](assets/videolink.txt) -->

![graph](assets/performance_graph.png)

### BC — fights against the live boss

Two generations of BC weights, both played with a decision threshold of `0.2`. **v1** was trained in a Kaggle notebook; **v2** is trained locally with `train_bc.py`. Numbers cover fights up to 2026-11-07, from [`all_model_tests.csv`](all_model_tests.csv). Damage is the mean per fight (900 kills the boss).

| Model          | v1 wins | v1 damage | v1 survival (s) | v2 wins | v2 damage | v2 survival (s) |
|----------------|---------|-----------|-----------------|---------|-----------|-----------------|
| `MLP`          | 2/86    | 431       | 53.2            | 1/20    | 571       | 79.5            |
| `MLP_TEMPORAL` | 1/85    | 460       | 53.5            | 4/20    | 636       | 89.4            |
| `CNN`          | 11/85   | 563       | 60.4            | 5/20    | 702       | 96.6            |
| `GRU`          | 6/86    | 511       | 55.6            | 6/20    | **726**   | 95.8            |
| **Total**      | **20/342 (5.8%)** | | | **16/80 (20%)** | | |

- The mean damage gain from v1 to v2 has a 95% bootstrap interval above zero in all four architectures.
- v1 and v2 fights were played at different times, not interleaved.
- With 20 fights per model, win counts per architecture are too small to rank them.
- Offline F1 did **not** predict arena performance: v1 and v2 tie offline.
- **Negative results:** per-action thresholds calibrated on offline F1 left the bot idle (0/80 wins); enabling conflict resolution and action debouncing together lowered damage (9/80 wins).

A campaign comparing further options (mirrored training data, low-HP weighting, longer time window, ensemble and others) is set up in [`Python/campaign.json`](Python/campaign.json) and has not been run yet. The full analysis is in the [report](report/README.md).

## Pipelines

| Aspect           | RL (PPO, original)                                       | BC (Behavior Cloning, fork)                                              |
|------------------|----------------------------------------------------------|--------------------------------------------------------------------------|
| Input source     | Live game state via named pipe                           | Demonstrations in `dataset/hornet_boss/*.csv`                            |
| Models           | `ActorCritic` (Bernoulli actor + scalar critic)          | `MLP`, `MLP_Temporal`, `CNN`, `GRU`                                      |
| Frame window     | 4                                                        | 10 by default (single frame for `MLP`)                                   |
| Output dim       | 9 (Bernoulli, includes Idle)                             | 8 (idle is implicit)                                                     |
| Action selection | Bernoulli sampling (stochastic)                          | `sigmoid(logits)` above a threshold, `0.2` by default                    |
| Entry points     | `main.py`                                                | `main_extraction.py` (record), `main_dagger.py` (DAgger), `train_bc.py`, `main_tests.py`, `compare_results.py` |
| Training         | `main.py --train`                                        | `train_bc.py` (local, CPU)                                               |
| Weights          | `Checkpoints/Weights/HK_Model_best.pth`                  | v2: `Checkpoints/BC_v2/`; v1: `Checkpoints/BC_weights/`                  |
| Logging          | `stats.pkl` + reward graph (`StatsUtilities.plot_graph`) | `all_model_tests.csv` + per-frame CSVs in `dataset/test_runs/`           |

## Architecture

### RL — Actor-Critic (PPO)
- **Input**: Game state (player/boss position, velocity, HP, etc.)
- **Preprocessing**: normalization + frame stacking (4 frames)
- **Model**: `ActorCritic` — a 2-layer Linear MLP sharing a `Linear(input→256)→ReLU→Linear(256→256)→ReLU` trunk, with a Bernoulli actor head (`Linear(256→n_actions)→Sigmoid`) and a scalar critic head (`Linear(256→1)`). *(The original README referred to this as "CNN-based"; the network has no convolutional layers.)*
- **Algorithm**: PPO with GAE (λ=0.95)
- **Output**: Virtual gamepad inputs (stochastic, sampled via Bernoulli)

### BC — Backbones
Four supervised backbones that emit raw `logits` over 8 binary actions (dash, jump, cast, attack, left, right, up, down). They only cover the policy (no value head, no `act`/`evaluate` methods), so they cannot be dropped into the PPO loop.

- **`MLP_HollowKnight`** — feed-forward network on a single frame, `Linear(num_features→256)→Linear(256→128)→Linear(128→64)→Linear(64→8)` with ReLU + dropout.
- **`MLP_Temporal`** — flattens the frame window into one vector, `Linear(10*num_features→512)→Linear(512→256)→Linear(256→128)→Linear(128→8)`.
- **`CNN_HollowKnight`** — 1D convolution over the time window (each feature as a channel), `Conv1d(num_features→32, k=3)→Conv1d(32→64, k=3)→Linear(64*10→128)→Linear(128→8)`.
- **`GRU_HollowKnight`** — GRU over the window, `nn.GRU(num_features→128, 2 layers)→Linear(128→8)`, takes the last frame's hidden state.
- **`RNN_HollowKnight`** — Elman RNN, same shape contract as the GRU. *(Not used by training or tests.)*

## State Representation

The mod sends a state dictionary per frame. Both pipelines normalize it with `DataHandler.treat_data`; BC restricts it to the 35 keys in `CHAVES_TREINO` ([`Python/Src/config.py`](Python/Src/config.py)). The default BC input has 104 features: relative position and velocity, player and boss status, and the one-hot boss state. Absolute positions are left out unless the `abs_pos` training option is on.

- **Player States**
    - `px`: Player x position
    - `py`: Player y position
    - `pvx`: Player x velocity
    - `pvy`: Player y velocity
    - `hp`: Player health points
    - `maxHp`: Player maximum health points possible
    - `soul`: Player magic points
    - `maxSoul`: Player maximum magic points possible
    - `facingRight`: If the player facing direction
    - `onGround`: If the player is currently on ground
    - `jumping`: If the player is currently jumping
    - `doubleJumping`: If the player is currently performing a double jump
    - `dashing`: If the player is currently dashing
    - `shadowDashing`: If the player is currently performing a shadow dash
    - `dashCoolDown`: Dash cooldown, as exposed by the game
    - `shadowDashCoolDown`: Shadow dash cooldown, as exposed by the game
    - `invulnerable`: If the player is currently invulnerable to damage
    - `isAttacking`: If the player is currently performing an attack
    - `attackDown`: If the player is currently performing a downward attack
    - `attackUp`: If the player is currently performing an upward attack
    - `attackForward`: If the player is currently performing a forward attack
    - `attackDuration`: Duration of an attack, as exposed by the game
    - `falling`: If the player is currently falling
    - `focusing`: If the player is currently focusing (healing)
    - `canCast`: If the player can currently cast a spell
    - `casting`: If the player is currently casting a spell

- **Boss States**
    - `bx`: Boss x position
    - `by`: Boss y position
    - `bvx`: Boss x velocity
    - `bvy`: Boss y velocity
    - `bossHp`: Boss health points
    - `bossMaxHp`: Highest boss HP seen by the mod
    - `bossState`: Boss current animation state
    - `bossStateAmount`: Amount of boss animation states
    - `bossScene`: Hashcode of the boss arena

### Demonstration schema (BC dataset)
Each row of `dataset/hornet_boss/demo_<unix-ts>_hash<arena>.csv` has **42 columns**:

- `timestamp`
- the 35 telemetry columns listed above (booleans stored as 0/1)
- 6 gamepad-input columns: `gp_axis_left_x`, `gp_axis_left_y`, `gp_trigger_right`, `gp_btn_a`, `gp_btn_b`, `gp_btn_x`

`InputExtractor` (via `pygame.joystick`) also captures other axes and buttons; `FileUtilities.normalize_and_discretize` drops them.

## Reward Function (RL only)

- Boss damage: +damage dealt
- Player damage: -40
- Heal: +5
- Death: -1 (insignificant)
- Boss kill: +1 (insignificant)
- Distance shaping: encourages approaching the boss

## Training

### RL — PPO
- Algorithm: PPO
- Learning rate: 0.0003
- Gamma: 0.99
- GAE lambda: 0.95
- Clip: 0.2
- Batch size: 4096
- Mini-batch: 64
- Epochs: 8

### BC — Behavior Cloning
Done by [`Python/train_bc.py`](Python/train_bc.py) on CPU. By default:

- train/validation/test split **by fight** (137/29/29 on the current 200 demonstrations; 5 contaminated ones are dropped);
- windows never cross fights or recording pauses;
- BCE loss with a per-action positive weight;
- Adam, batch 512, up to 40 epochs, early stopping on validation macro F1.

Training options (data mirroring, sample weights, window stride and others) can be toggled; see the [experiments guide](README_BC_EXPERIMENTS.md). Outputs go to `Python/Checkpoints/BC_v2/`.

The **v1** weights in `Checkpoints/BC_weights/` were trained in a [Kaggle notebook](https://www.kaggle.com/code/marianeesouza/projetoredesneurais). Their training curves are in [`Python/Graphs/`](Python/Graphs).

The v2 weights in `Checkpoints/BC_v2/` are versioned along with their `metrics.json`, as are the older v1 and RL weights. Other `*.pth` files are git-ignored.

## Setup

### Requirements
- Hollow Knight (tested on the Steam version)
- [BepInEx 5.4.x](https://github.com/BepInEx/BepInEx/releases)
- [ViGEmBus](https://github.com/nefarius/ViGEmBus/releases) driver, used by `vgamepad`
- Python (tested with 3.13.9)
- Python packages in [`Python/requirements.txt`](Python/requirements.txt)

### Installation
1. With the game closed, copy `DataExtractor.dll` from the repository root to `...\Hollow Knight\BepInEx\plugins`. To build it yourself, see the [mod guide](C%23/DataExtractor/README.md).
2. Create a virtual environment at the repository root and install the dependencies (PowerShell):

```powershell
python -m venv venv
```

```powershell
.\venv\Scripts\Activate.ps1
```

```powershell
pip install -r Python/requirements.txt
```

For the analysis dashboard, report figures and tests, also install `Python/requirements-analysis.txt`.

## Run

Scripts that use the game run **from inside `Python/`**. Start them before entering the fight, then go to the **Hornet Protector** statue in the **Hall of Gods** (Attuned difficulty). Only one script can be connected at a time.

Equipped charms change the game and are not recorded: keep the same ones across demonstrations and tests.

### BC: train, test, compare
1. Choose the variants in [`Python/campaign.json`](Python/campaign.json).
2. Train whatever is missing:
   ```
   python train_bc.py --campaign campaign.json
   ```
3. Check the configuration and weights without the game:
   ```
   python main_tests.py --check
   ```
4. Run the campaign and start the first fight yourself; re-entry is automatic afterwards. Run the same command again to resume an interrupted campaign, or add `--new` to start a new one.
   ```
   python main_tests.py
   ```
5. Compare the results:
   ```
   python compare_results.py --campaign
   ```
6. Generate the report assets:
   ```
   python report_assets.py
   ```

### Record demonstrations
`main_extraction.py` reads a **physical gamepad** (via `pygame`) along with the game state and writes one CSV per fight to `dataset/hornet_boss/`:

```
python main_extraction.py
```

Recording starts once you enter the Hornet arena and move the gamepad, and stops when the fight ends. The dataset folder is normalized on exit. After recording new demonstrations, retrain with `--force` (see the [experiments guide](README_BC_EXPERIMENTS.md)).

To record targeted **DAgger** recoveries while the bot plays (pausing with `Esc`/`Start` to take over and hand back control), run `python main_dagger.py` and retrain with `--dagger` (details in [section 12 of the experiments guide](README_BC_EXPERIMENTS.md#12-dagger-interativo-correções-em-jogo)).

### RL (PPO)
```
python main.py            # inference only
python main.py --train    # updates weights online
```

## Evaluation Metrics (BC)

`TestLogger` appends one row per fight to [`all_model_tests.csv`](all_model_tests.csv). Interrupted fights are discarded.

| Column              | Meaning                                                                     |
|---------------------|-----------------------------------------------------------------------------|
| `Timestamp`         | When the fight ended                                                        |
| `Model`             | Variant name, built from its options (e.g. `CNN`, `CNN_V2_T20`, `CNN_V2_mirror_T20`) |
| `Result`            | `WIN` if the player is alive when the fight ends, otherwise `LOSS`          |
| `Survival_Time_Sec` | Fight duration in seconds                                                   |
| `Damage_Dealt`      | Damage dealt to the boss; the boss max HP on a win                          |
| `Total_Nail_Hits`   | Times the boss HP decreased (any damage source)                             |
| `Nail_Accuracy`     | `Total_Nail_Hits / attack presses` (percent)                                |
| `Final_Bot_HP`      | Player HP at the end                                                        |
| `Hits_Taken`        | Times the player HP decreased                                               |
| `Spells_Casted`     | Soul spent while not focusing                                               |
| `Spell_Hits`        | Boss HP drops shortly after a spell                                         |
| `Successful_Heals`  | Player HP increases after focusing                                          |
| `Dashes_Executed`   | Dash presses                                                                |
| `Successful_Dodges` | Left blank, for manual annotation                                           |
| `Complex_Behaviors` | Left blank, for manual annotation                                           |

## Dataset

The demonstrations live in `dataset/hornet_boss/`, one CSV per fight (200 at the moment, all won by the human player). `dataset/dataset_upload.py` pushes the folder to Kaggle as a versioned dataset (`<KAGGLE_USERNAME>/hollow-knight-dataset`, license CC0-1.0), reading credentials with `python-dotenv`.

## Tests

From the repository root:

```
python -m pytest
python Python/check_pipeline.py [demo.csv]   # feature-equivalence smoke check
```

Some tests are skipped when `torch` or other optional packages are missing.

## Analysis tools

- `analysis/` — statistical analysis, contextual metrics and a Streamlit dashboard (`analysis/app.py`). The dashboard only reads the v1 test-run folders; use `compare_results.py` for newer variants.
- `Python/build_boss_state_registry.py` — boss-state registry ([guide](README_BOSS_STATES.md)).
- `Python/build_training_set.py` — exports retraining arrays to `dataset/training_export/` (git-ignored).
- `dataset/test_runs/` — frame-by-frame logs of the bot fights (git-ignored; they cannot be regenerated, so back them up if you need them).

## Project Structure

```
.
├─ README.md
├─ README_BC_EXPERIMENTS.md          # BC training and testing guide
├─ README_BOSS_STATES.md
├─ all_model_tests.csv               # one row per bot fight
├─ pyproject.toml                    # pytest config
├─ DataExtractor.dll                 # built mod
├─ C#/DataExtractor/                 # mod source and guide
├─ analysis/                         # statistics, contextual metrics, dashboard
├─ assets/
├─ report/                           # LaTeX report
├─ dataset/
│  ├─ hornet_boss/                   # human demonstrations
│  ├─ hornet_boss_dagger/            # interactive DAgger recovery segments
│  ├─ test_runs/                     # bot fight logs (git-ignored)
│  └─ dataset_upload.py
└─ Python/
   ├─ main.py                        # PPO runner
   ├─ main_extraction.py             # record demonstrations
   ├─ main_dagger.py                 # interactive DAgger collector (pause-gated)
   ├─ train_bc.py                    # BC training
   ├─ main_tests.py                  # BC test campaigns in game
   ├─ compare_results.py             # compare variants
   ├─ report_assets.py               # report tables and figures
   ├─ campaign.json                  # variants to test
   ├─ campaign_confirm.json          # confirmation campaign (50v50)
   ├─ campaign_trial.json            # short rehearsal campaign
   ├─ dagger.json                    # default DAgger config
   ├─ tests/                         # pytest suite
   ├─ Checkpoints/
   │  ├─ Weights/                    # RL weights
   │  ├─ BC_weights/                 # v1 BC weights
   │  └─ BC_v2/                      # v2 BC weights and metrics
   ├─ Graphs/                        # v1 training curves
   └─ Src/
      ├─ config.py                   # shared constants and paths
      ├─ BCConfig.py                 # training/bot options and variant names
      ├─ BotPolicy.py                # in-game decision for a variant
      ├─ Data/                       # pipe client, features, datasets
      ├─ Models/                     # ActorCritic, BC backbones, PPO training
      └─ Utils/                      # gamepad, logging, campaign, filters, metrics
```

## Repository hygiene

IDE and build artifacts are git-ignored, and so are `*.pth` files outside `Checkpoints/BC_v2/`. Weights and demonstration CSVs are tracked; moving them to Git LFS, GitHub Releases or Kaggle is recommended if the repository keeps growing.

## Future Improvements

- **Collect corrections (BC)**: record human corrections in states where the bot fails (DAgger) and demonstrations with recoveries, which the current dataset lacks.
- **Reward Function Refinement (RL)**: a more balanced reward scale between intermediate actions (damage dealt/taken) and terminal states (victory/defeat) to prevent reward hacking and encourage more aggressive play.
- **Hyperparameter Tuning (RL)**: experiment with learning rates and entropy coefficients to improve early exploration.

## Resumo em Português

Este fork mantém o pipeline original de Aprendizado por Reforço (PPO) em `main.py` e adiciona um **pipeline de Behavior Cloning**, que treina quatro arquiteturas (MLP, MLP_Temporal, CNN e GRU) a partir de demonstrações humanas.

Até 07/11/2026, com limiar 0,2, os pesos antigos (v1, treinados no Kaggle) venceram 20 de 342 lutas (5,8%) e os novos (v2, treinados localmente) venceram 16 de 80 (20%), com mais dano nas quatro arquiteturas. As lutas das duas versões foram jogadas em períodos diferentes. A campanha com novas variantes ainda não foi rodada.

Os guias detalhados, em português, estão na seção [Guides](#guides).
