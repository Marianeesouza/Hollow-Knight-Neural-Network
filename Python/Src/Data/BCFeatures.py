"""Entrada do modelo BC: transformações usadas IGUALMENTE no treino e no jogo.

A base é o vetor de `DataHandler.treat_data`. As opções de TrainOptions que mexem na
entrada são aplicadas aqui, e só aqui, para o bot nunca divergir do treino.
"""
from functools import lru_cache

import numpy as np

from ..config import BC_NUM_FEATURES, CHAVES_TREINO
from .DataHandler import (DataHandler, MAX_POSITION_X, MAX_POSITION_Y, MIN_POSITION_X,
                          MIN_POSITION_Y)

# flags que são consequência da ação que o próprio jogador está executando
ACTION_FLAG_KEYS = ('attackDown', 'attackDuration', 'attackForward', 'attackUp', 'casting',
                    'dashing', 'doubleJumping', 'focusing', 'isAttacking', 'jumping',
                    'shadowDashing')

# posições das 4 features relativas que treat_data coloca no começo do vetor
DELTA_X, DELTA_VX = 0, 2
NUM_RELATIVE = 4


@lru_cache(maxsize=None)
def feature_index(key):
    """Posição de `key` no vetor de treat_data (descoberta sondando, sem índice fixo)."""
    probe = {k: 0.0 for k in CHAVES_TREINO}
    probe.update(bossStateAmount=77, bossState=0, maxHp=1, maxSoul=1, bossMaxHp=1)
    before = DataHandler.treat_data(probe)
    probe[key] = 1.0
    changed = np.flatnonzero(DataHandler.treat_data(probe) != before)
    changed = changed[changed >= NUM_RELATIVE]  # pvx também mexe na velocidade relativa
    if len(changed) != 1:
        raise ValueError(f"não foi possível localizar a feature {key!r}")
    return int(changed[0])


def num_features(options):
    return BC_NUM_FEATURES + (2 if options.abs_pos else 0)


def apply_options(base, px, py, options):
    """base: (N, BC_NUM_FEATURES); px, py: (N,). Retorna (N, num_features(options))."""
    X = np.array(base, dtype=np.float32)
    if options.hide_action_flags:
        X[:, [feature_index(k) for k in ACTION_FLAG_KEYS]] = 0.0
    if options.abs_pos:
        nx = (np.asarray(px, np.float32) - MIN_POSITION_X) / (MAX_POSITION_X - MIN_POSITION_X)
        ny = (np.asarray(py, np.float32) - MIN_POSITION_Y) / (MAX_POSITION_Y - MIN_POSITION_Y)
        extra = np.stack([np.clip(nx, 0, 1), np.clip(ny, 0, 1)], axis=1).astype(np.float32)
        X = np.concatenate([X, extra], axis=1)
    return X


def mirror(X, Y, options):
    """Reflete a luta no eixo horizontal: inverte o que tem lado e troca esquerda <-> direita."""
    X, Y = X.copy(), Y.copy()
    for i in (DELTA_X, DELTA_VX, feature_index('pvx')):
        X[:, i] = -X[:, i]
    facing = feature_index('facingRight')
    X[:, facing] = 1.0 - X[:, facing]
    if options.abs_pos:
        X[:, BC_NUM_FEATURES] = 1.0 - X[:, BC_NUM_FEATURES]
    Y[:, [4, 5]] = Y[:, [5, 4]]  # esquerda, direita
    return X, Y


def window_offsets(window, stride):
    """Deslocamentos (negativos até 0) dos frames de uma janela terminada no frame atual."""
    return np.arange(-(window - 1) * stride, 1, stride)
