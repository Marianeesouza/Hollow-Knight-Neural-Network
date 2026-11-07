import json
import torch
import numpy as np
import os
from collections import deque
import time

from Src.config import (BC_WEIGHTS_DIR as CHECKPOINT_DIR, CHECKPOINTS_DIR, BOSS_SCENE_HASH, CHAVES_TREINO,
                        BC_NUM_FEATURES, BC_NUM_ACTIONS, BC_NUM_FRAMES, BC_THRESHOLD)
from Src.Data import ClientPipe
from Src.Data.DataHandler import DataHandler
from Src.Utils.CampaignManager import CampaignManager
from Src.Utils.TestLogger import TestLogger
from Src.Utils.VirtualGamePad import VirtualGamePad
from Src.Models.CNN_HollowKnight import CNN_HollowKnight
from Src.Models.MLP_HollowKnight import MLP_HollowKnight
from Src.Models.MLP_Temporal import MLP_Temporal
from Src.Models.GRU_HollowKnight import GRU_HollowKnight

# --- Campanha: roda LUTAS_POR_MODELO lutas por arquitetura (nesta ordem) e
# --- troca o modelo automaticamente, mantendo a reentrada autônoma.
# --- Lista vazia = usa TIPO_MODELO único, lutas ilimitadas (até Ctrl+C).
CAMPANHA_MODELOS = ["CNN", "MLP", "MLP_TEMPORAL", "GRU"]
LUTAS_POR_MODELO = 20
TIPO_MODELO = "GRU"  # usado apenas quando CAMPANHA_MODELOS == []

# --- Versão dos pesos ---
# "v1": Checkpoints/BC_weights (treino do Kaggle) com threshold único BC_THRESHOLD.
# "v2": Checkpoints/BC_v2/<modelo>/ (gerado por train_bc.py) com threshold calibrado POR AÇÃO,
#       lido de metrics.json. As lutas v2 são registradas como <MODELO>_V2 (pasta e CSV
#       próprios em dataset/test_runs/ e all_model_tests.csv), sem misturar com as v1.
WEIGHTS_VERSION = "v2"

# Só vale em "v2": threshold único aplicado a todas as ações no lugar dos calibrados do
# metrics.json (que ficaram altos demais jogando e deixaram o bot parado). None = usa os
# calibrados. As lutas saem como <MODELO>_V2_T<valor*100> (ex.: CNN_V2_T20).
V2_THRESHOLD_OVERRIDE = 0.2

THRESHOLD = BC_THRESHOLD

NUM_FRAMES = BC_NUM_FRAMES  # Tamanho da janela temporal (conforme treino)

# --- Reentrada automática: segura D-PAD cima e pulsa A até a luta começar ---
AUTO_REENTER = True
REENTRY_PRESS_FRAMES = 6     # ~0.1s segurando A (loop ~60 fps)
REENTRY_RELEASE_FRAMES = 24  # ~0.4s solto (ciclo de 30 frames = ~2 pulsos/s)
REENTRY_STATUS_EVERY_SEC = 5.0


# nome -> (construtor, arquivo de pesos)
MODEL_REGISTRY = {
    "CNN": (lambda: CNN_HollowKnight(BC_NUM_FEATURES, BC_NUM_ACTIONS, NUM_FRAMES),
            'melhor_modelo_cnn_hollowknight.pth'),
    "MLP": (lambda: MLP_HollowKnight(BC_NUM_FEATURES, BC_NUM_ACTIONS, taxa_dropout=0.2),
            'melhor_modelo_mlp_hollowknight.pth'),
    "MLP_TEMPORAL": (lambda: MLP_Temporal(BC_NUM_FEATURES, BC_NUM_ACTIONS, NUM_FRAMES),
                     'melhor_modelo_mlp_temporal.pth'),
    "GRU": (lambda: GRU_HollowKnight(BC_NUM_FEATURES, BC_NUM_ACTIONS, NUM_FRAMES),
            'melhor_modelo_gru_hollowknight.pth'),
}


def build_model(tipo):
    if tipo not in MODEL_REGISTRY:
        raise ValueError(f"Tipo inválido! Escolha entre {', '.join(MODEL_REGISTRY)}.")
    construtor, arquivo = MODEL_REGISTRY[tipo]
    if WEIGHTS_VERSION == "v2":
        return construtor(), os.path.join(CHECKPOINTS_DIR, 'BC_v2', tipo.lower(), 'best.pth')
    return construtor(), os.path.join(CHECKPOINT_DIR, arquivo)


def load_thresholds(tipo):
    """Vetor (BC_NUM_ACTIONS,) de thresholds: calibrado por ação (v2) ou o THRESHOLD único (v1)."""
    if WEIGHTS_VERSION != "v2":
        return np.full(BC_NUM_ACTIONS, THRESHOLD, dtype=np.float32)
    if V2_THRESHOLD_OVERRIDE is not None:
        return np.full(BC_NUM_ACTIONS, V2_THRESHOLD_OVERRIDE, dtype=np.float32)
    caminho = os.path.join(CHECKPOINTS_DIR, 'BC_v2', tipo.lower(), 'metrics.json')
    with open(caminho, encoding='utf-8') as f:
        limiares = np.array(json.load(f)['thresholds'], dtype=np.float32)
    if limiares.shape != (BC_NUM_ACTIONS,):
        raise ValueError(f"{caminho}: esperados {BC_NUM_ACTIONS} thresholds, veio {limiares.shape}")
    return limiares


def log_name(tipo):
    """Nome usado nos logs de teste (separa v2 das lutas v1 já registradas)."""
    if WEIGHTS_VERSION != "v2":
        return tipo
    if V2_THRESHOLD_OVERRIDE is not None:
        return f"{tipo}_V2_T{round(V2_THRESHOLD_OVERRIDE * 100)}"
    return f"{tipo}_V2"


# índice da saída da rede -> código de ação do VirtualGamePad
ACTION_TO_PAD = (6, 5, 8, 7, 3, 4, 1, 2)  # Dash, Pulo(A), Cast(B), Ataque(X), Esq, Dir, Cima, Baixo


def actions_to_pad(acoes_binarias):
    """Traduz o vetor binário de 8 saídas da rede para os códigos do VirtualGamePad."""
    return [ACTION_TO_PAD[i] for i, ativo in enumerate(acoes_binarias) if ativo == 1]


def build_input_tensor(tipo, data, frame_stack, device):
    """Monta o tensor de entrada: janela (1, T, F) para modelos temporais, (1, F) para MLP."""
    if tipo == "MLP":
        return torch.FloatTensor(data).unsqueeze(0).to(device)
    if len(frame_stack) == 0:
        frame_stack.extend([data] * NUM_FRAMES)
    else:
        frame_stack.append(data)
    stacked = np.array(frame_stack, dtype=np.float32)
    return torch.FloatTensor(stacked).unsqueeze(0).to(device)


def load_campaign_models(tipos, device):
    """Carrega checkpoints e thresholds de todas as arquiteturas da campanha na memória.

    Retorna (modelos, limiares), ambos dict {tipo: ...}. Modelos com checkpoint ou
    thresholds ausentes/corrompidos são descartados com aviso."""
    modelos, limiares = {}, {}
    for tipo in tipos:
        try:
            modelo, caminho_pesos = build_model(tipo)
            modelo.load_state_dict(torch.load(caminho_pesos, map_location=device, weights_only=True))
            modelo.eval()
            limiares[tipo] = load_thresholds(tipo)
            modelos[tipo] = modelo
            print(f"✅ {tipo} ({WEIGHTS_VERSION}): pesos carregados de {caminho_pesos}")
            print(f"   thresholds: {[round(float(t), 2) for t in limiares[tipo]]}")
        except (FileNotFoundError, RuntimeError, OSError, KeyError, ValueError) as e:
            print(f"⚠️ {tipo} descartado da campanha (checkpoint indisponível): {e}")
    return modelos, limiares


def main():
    campanha_planejada = CAMPANHA_MODELOS if CAMPANHA_MODELOS else [TIPO_MODELO]
    campanha_limitada = bool(CAMPANHA_MODELOS)

    print(f"Iniciando o Bot - campanha: {' -> '.join(campanha_planejada)} "
          f"({LUTAS_POR_MODELO} lutas por modelo)..." if campanha_limitada
          else f"Iniciando o Bot com a arquitetura: {TIPO_MODELO}...")

    pipe = ClientPipe.Pipe()
    print("Aguardando o Hollow Knight criar o canal de comunicação...")
    while True:
        try:
            pipe.connect()
            break
        except OSError:
            time.sleep(2)

    virtual_gamepad = VirtualGamePad()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Todos os modelos carregados de uma vez: a troca é só trocar a referência.
    modelos, limiares = load_campaign_models(campanha_planejada, device)
    if not modelos:
        print("Nenhum checkpoint disponível. Encerrando.")
        return

    manager = CampaignManager([t for t in campanha_planejada if t in modelos],
                              LUTAS_POR_MODELO, modelos)
    manager.start()

    # Cada luta gera em dataset/test_runs/<modelo>/ um CSV puro frame a frame,
    # com colunas pred_* / prob_* extras além do schema de treino.
    logger = TestLogger(log_name(manager.tipo_atual), BOSS_SCENE_HASH,
                        threshold=limiares[manager.tipo_atual].tolist())

    print(f"✅ {manager.tipo_atual} pronto para a luta 1"
          + (f"/{LUTAS_POR_MODELO}" if campanha_limitada else ""))

    frame_stack = deque(maxlen=NUM_FRAMES)
    battle_active = False
    acoes_binarias = None
    probs_numpy = None
    ultimo_state = None

    # Estado da reentrada automática (só ativa após o fim da 1ª luta,
    # para não conflitar com a entrada manual do jogador)
    reentry_armed = False
    reentry_pulse_frame = 0
    reentry_started_at = None
    reentry_last_status = 0.0

    try:
        while True:
            state = pipe.read_state()
            if state is None:
                print("Conexão perdida.")
                if battle_active and ultimo_state is not None:
                    logger.end_battle(ultimo_state)
                break

            ultimo_state = state
            boss_scene = state.get('bossScene')
            hp_player = state.get('hp', 0)
            hp_boss = state.get('bossHp', 0)
            boss_max_hp = state.get('bossMaxHp', 900)

            # --- DETECÇÃO DE FIM DE COMBATE (luta vigente) ---
            if battle_active and (hp_player <= 0 or boss_scene != BOSS_SCENE_HASH or hp_boss <= 0):
                result = logger.end_battle(state)
                manager.record_result(result)
                battle_active = False
                frame_stack.clear()
                virtual_gamepad.update_gamepad([])
                acoes_binarias = None
                probs_numpy = None
                # reentra no próximo ciclo (modo autônomo) sem intervenção
                reentry_armed = AUTO_REENTER
                reentry_pulse_frame = 0
                reentry_started_at = time.time()
                reentry_last_status = 0.0

                # --- TROCA AUTOMÁTICA DE MODELO AO COMPLETAR A COTA ---
                if campanha_limitada and manager.quota_reached():
                    if manager.next_model():
                        print(f"\n🔄 {LUTAS_POR_MODELO} lutas de "
                              f"{manager.queue[manager.idx - 1]} completas. "
                              f"Trocando para {manager.tipo_atual}...")
                        frame_stack.clear()
                        logger = TestLogger(log_name(manager.tipo_atual), BOSS_SCENE_HASH,
                                            threshold=limiares[manager.tipo_atual].tolist())
                    else:
                        print("\n" + manager.summary())
                        virtual_gamepad.update_gamepad([])
                        break
                else:
                    meta = f"/{LUTAS_POR_MODELO}" if campanha_limitada else ""
                    print(f"[{manager.tipo_atual}] {manager.lutas_do_modelo} luta(s) "
                          f"completa(s){meta}. Reentrada automática ativa.")
                continue

            if not battle_active:
                # luta nova: cena da Hornet com barras de vida originais
                if (boss_scene == BOSS_SCENE_HASH and hp_player > 0
                        and hp_boss > 0 and hp_boss >= boss_max_hp):
                    logger.start_battle(state)
                    battle_active = True
                    frame_stack.clear()
                    # solta cima/A assim que a luta começa
                    virtual_gamepad.update_gamepad([])
                    reentry_armed = False
                    reentry_started_at = None
                else:
                    if AUTO_REENTER and reentry_armed:
                        # segura D-PAD cima e pulsa A até entrar na arena
                        pulse_phase = reentry_pulse_frame % (
                            REENTRY_PRESS_FRAMES + REENTRY_RELEASE_FRAMES)
                        reentry_actions = [1]  # cima contínuo
                        if pulse_phase < REENTRY_PRESS_FRAMES:
                            reentry_actions.append(5)  # pulso do A
                        virtual_gamepad.update_gamepad(reentry_actions)
                        reentry_pulse_frame += 1

                        now = time.time()
                        if reentry_started_at is None:
                            reentry_started_at = now
                        if now - reentry_last_status >= REENTRY_STATUS_EVERY_SEC:
                            reentry_last_status = now
                            elapsed = now - reentry_started_at
                            print(f"Aguardando entrada na arena... {elapsed:.0f}s "
                                  f"(cima+A automático, modelo: {manager.tipo_atual})")
                    continue

            state_limpo = {}
            for chave in CHAVES_TREINO:
                state_limpo[chave] = state.get(chave, 0.0)

            data = DataHandler.treat_data(state_limpo)

            # --- FORMATAÇÃO DO TENSOR DE ENTRADA ---
            state_tensor = build_input_tensor(manager.tipo_atual, data, frame_stack, device)

            # --- INFERÊNCIA DA REDE ---
            with torch.no_grad():
                logits = manager.modelo(state_tensor)
                probs = torch.sigmoid(logits)
                probs_numpy = probs.squeeze(0).cpu().numpy()
                acoes_binarias = (probs_numpy > limiares[manager.tipo_atual]).astype(int)

            # --- REGISTRO PURO FRAME A FRAME (schema de treino + saída do modelo) ---
            logger.log_frame(state, acoes_binarias, probs_numpy)

            # --- TRADUTOR PARA O VIRTUALGAMEPAD ---
            virtual_gamepad.update_gamepad(actions_to_pad(acoes_binarias))

    except KeyboardInterrupt:
        if battle_active and ultimo_state is not None:
            logger.end_battle(ultimo_state)
        virtual_gamepad.update_gamepad([])  # solta cima/A da reentrada
        if campanha_limitada:
            print("\n" + manager.summary())
        print("Bot desligado manualmente.")
    finally:
        pipe.disconnect()


if __name__ == "__main__":
    main()
