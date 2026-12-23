"""Decisão do bot para uma variante: estado do jogo -> ações binárias.

Ordem: features -> rede(s) -> média (ensemble) -> EMA -> threshold -> debounce -> conflitos.
"""
import json
from collections import deque

import numpy as np
import torch

from .BCConfig import ACTION_NAMES, TrainOptions, options_dict, weights_paths
from .config import BC_NUM_ACTIONS, CHAVES_TREINO
from .Data import BCFeatures
from .Data.DataHandler import DataHandler
from .Models.registry import build_network, is_temporal
from .Utils.ActionDebouncer import ActionDebouncer

# índices da saída da rede
DASH, ESQ, DIR, CIMA, BAIXO = 0, 4, 5, 6, 7


def resolve_actions(probs, acoes):
    """Torna as ações coerentes antes de enviá-las ao gamepad virtual.

    * esquerda+direita (ou cima+baixo) juntas se anulam no jogo: fica a de maior probabilidade;
    * o dash segue a direção apertada no instante do dash; sem esquerda/direita ele sai para o
      lado em que o personagem olha, que nada garante ser o desejado: escolhe-se o lado de
      maior probabilidade.
    """
    acoes = np.array(acoes, dtype=int)
    for a, b in ((ESQ, DIR), (CIMA, BAIXO)):
        if acoes[a] and acoes[b]:
            acoes[a] = acoes[b] = 0
            acoes[a if probs[a] >= probs[b] else b] = 1
    if acoes[DASH] and not (acoes[ESQ] or acoes[DIR]):
        acoes[ESQ if probs[ESQ] >= probs[DIR] else DIR] = 1
    return acoes


class _Member:
    """Uma rede com seu histórico de frames."""

    def __init__(self, arch, train, weights, device):
        weights_file, metrics_file = weights_paths(arch, train, weights)
        self.metrics = None
        if metrics_file is not None:
            with open(metrics_file, encoding='utf-8') as f:
                self.metrics = json.load(f)
            self._check_options(train, metrics_file)
        self.arch, self.options, self.device = arch, train, device
        self.model = build_network(arch, BCFeatures.num_features(train), BC_NUM_ACTIONS, train.window)
        self.model.load_state_dict(torch.load(weights_file, map_location=device, weights_only=True))
        self.model.to(device).eval()
        self.weights_file = weights_file
        self.offsets = BCFeatures.window_offsets(train.window, train.stride)
        self.history = deque(maxlen=int(-self.offsets[0]) + 1)

    def _check_options(self, train, metrics_file):
        # metrics.json anteriores a este esquema não têm 'train_options' ou campos novos (ex.: 'dagger')
        defaults = options_dict(TrainOptions())
        saved = self.metrics.get('train_options', defaults)
        if 'dagger' not in saved:
            saved = {**saved, 'dagger': False}
        if saved != options_dict(train):
            raise ValueError(f"{metrics_file}: pesos treinados com outras opções: {saved}")

    def reset(self):
        self.history.clear()

    def window_for(self, base, px, py):
        """Tensor de entrada: (1, T, F) nos modelos temporais, (1, F) no MLP."""
        feat = BCFeatures.apply_options(base[None], [px], [py], self.options)[0]
        if not is_temporal(self.arch):
            return torch.from_numpy(feat[None])
        if not self.history:  # início de luta: repete o 1º frame, como no treino
            self.history.extend([feat] * self.history.maxlen)
        else:
            self.history.append(feat)
        frames = np.stack(list(self.history)[::self.options.stride])
        return torch.from_numpy(frames[None])

    def probs(self, base, px, py):
        with torch.no_grad():
            logits = self.model(self.window_for(base, px, py).to(self.device))
        return torch.sigmoid(logits)[0].cpu().numpy()


class BotPolicy:

    def __init__(self, variant, device='cpu'):
        self.variant = variant
        self.label = variant.label
        self.members = [_Member(a, variant.train, variant.weights, device) for a in variant.models]
        bot = variant.bot
        if bot.threshold == 'calibrated':
            self.thresholds = np.array(self.members[0].metrics['thresholds'], dtype=np.float32)
        else:
            self.thresholds = np.full(BC_NUM_ACTIONS, bot.threshold, dtype=np.float32)
        for name, value in bot.thresholds.items():
            self.thresholds[ACTION_NAMES.index(name)] = value
        self.debouncer = None
        if bot.debounce:
            skip = [name in bot.debounce_skip for name in ACTION_NAMES]
            self.debouncer = ActionDebouncer([1 if s else bot.debounce_on for s in skip],
                                             [1 if s else bot.debounce_off for s in skip])
        self.reset()

    def reset(self):
        """Chamar no início e no fim de cada luta."""
        for member in self.members:
            member.reset()
        if self.debouncer:
            self.debouncer.reset()
        self._smoothed = None

    def act(self, state):
        """Retorna (ações 0/1 (8,), probabilidades usadas na decisão (8,))."""
        base = DataHandler.treat_data({k: state.get(k, 0.0) for k in CHAVES_TREINO})
        base = base.astype(np.float32)
        px, py = state.get('px', 0.0), state.get('py', 0.0)
        probs = np.mean([m.probs(base, px, py) for m in self.members], axis=0)
        ema = self.variant.bot.ema
        if ema and self._smoothed is not None:
            probs = ema * self._smoothed + (1.0 - ema) * probs
        self._smoothed = probs
        actions = (probs > self.thresholds).astype(int)
        if self.debouncer:
            actions = self.debouncer.update(actions)
        if self.variant.bot.resolve_conflicts:
            actions = resolve_actions(probs, actions)
        return actions, probs
