"""Filtro de estabilidade das ações do bot.

A rede decide quadro a quadro, então a saída oscila: nas lutas v2, ~67% dos pulsos de
esquerda/direita duram só 1–2 frames (3–5% nos demos humanos) e 25% dos casts duram o mesmo.
O filtro só liga uma ação depois de `on_frames` quadros seguidos acima do threshold, e só a
desliga depois de `off_frames` quadros seguidos abaixo.
"""
import numpy as np


class ActionDebouncer:

    def __init__(self, on_frames, off_frames):
        """on_frames / off_frames: quadros consecutivos para ligar / desligar cada ação."""
        self.on_frames = np.asarray(on_frames, dtype=int)
        self.off_frames = np.asarray(off_frames, dtype=int)
        if self.on_frames.shape != self.off_frames.shape or self.on_frames.min() < 1 or self.off_frames.min() < 1:
            raise ValueError("on_frames e off_frames devem ter o mesmo tamanho e valores >= 1")
        self.reset()

    def reset(self):
        self.active = np.zeros(self.on_frames.shape, dtype=bool)
        self.streak = np.zeros(self.on_frames.shape, dtype=int)

    def update(self, raw):
        """raw: ações brutas (0/1) deste quadro. Retorna as ações filtradas (int)."""
        raw = np.asarray(raw).astype(bool)
        differs = raw != self.active
        self.streak = np.where(differs, self.streak + 1, 0)
        need = np.where(raw, self.on_frames, self.off_frames)
        flip = differs & (self.streak >= need)
        self.active = np.where(flip, raw, self.active)
        self.streak = np.where(flip, 0, self.streak)
        return self.active.astype(int)
