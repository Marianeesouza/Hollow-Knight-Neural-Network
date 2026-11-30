import numpy as np

from Src.config import CHAVES_TREINO
from Src.Data.DataHandler import DataHandler


BOOLS = {'attackDown', 'attackForward', 'attackUp', 'canCast', 'casting', 'dashing',
         'doubleJumping', 'facingRight', 'falling', 'focusing', 'invulnerable',
         'isAttacking', 'jumping', 'onGround', 'shadowDashing'}
BOSS_STATE_AMOUNT = 50


def _state(boss_state=3):
    s = {k: (False if k in BOOLS else 0.0) for k in CHAVES_TREINO}
    s.update(bossState=boss_state, bossStateAmount=BOSS_STATE_AMOUNT)
    return s


def test_chaves_treino_sem_duplicatas_e_com_35_itens():
    assert len(CHAVES_TREINO) == 35
    assert len(set(CHAVES_TREINO)) == len(CHAVES_TREINO)


def test_treat_data_vetor_finito_e_dimensao_estavel():
    a = DataHandler.treat_data(_state(boss_state=3))
    b = DataHandler.treat_data(_state(boss_state=7))
    assert a.shape == b.shape and np.isfinite(a).all()
    assert not np.array_equal(a, b)  # one-hot do bossState muda


def test_treat_data_one_hot_do_boss_state():
    base = DataHandler.treat_data(_state(boss_state=0))
    assert (base == 1.0).sum() >= 1


def test_treat_data_vazio():
    assert DataHandler.treat_data({}).size == 0


def test_treat_data_posicao_relativa_limitada():
    s = _state()
    s.update(px=0.0, bx=1000.0)
    data = DataHandler.treat_data(s)
    assert -1.0 <= data[0] <= 1.0
