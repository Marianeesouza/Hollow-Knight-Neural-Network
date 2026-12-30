"""Opções liga/desliga: nomes, paridade treino x jogo e revezamento da campanha."""
import json
import os
from collections import deque

import numpy as np
import pytest

from Src.BCConfig import BotOptions, TrainOptions, Variant, load_campaign, weights_paths
from Src.config import BC_NUM_FEATURES, CHAVES_TREINO, PYTHON_DIR
from Src.Data import BCFeatures
from Src.Data.DataHandler import DataHandler, MAX_POSITION_X, MIN_POSITION_X
from Src.Utils.ActionDebouncer import ActionDebouncer
from Src.Utils.CampaignManager import CampaignManager


def _state(**changes):
    s = {k: 0.0 for k in CHAVES_TREINO}
    s.update(bossState=3, bossStateAmount=77, maxHp=8, hp=8, maxSoul=99, bossMaxHp=900,
             bossHp=900, px=22.0, py=29.0, bx=30.0, by=29.0)
    s.update(changes)
    return s


def _variant(models=('CNN',), train=None, bot=None, weights='v2'):
    return Variant(models, TrainOptions(**(train or {})), BotOptions(**(bot or {})), weights)


# ---------------------------------------------------------------- nomes e configuração

def test_labels_batem_com_os_ja_registrados():
    assert _variant().label == 'CNN_V2_T20'
    assert _variant(bot={'resolve_conflicts': True}).label == 'CNN_V2_T20_RC'
    assert _variant(bot={'resolve_conflicts': True, 'debounce': True}).label == 'CNN_V2_T20_RC_DB'
    assert _variant(bot={'threshold': 'calibrated'}).label == 'CNN_V2'
    assert _variant(weights='v1').label == 'CNN'


def test_labels_diferentes_para_opcoes_diferentes():
    variants = [
        _variant(), _variant(train={'mirror': True}), _variant(train={'stride': 3}),
        _variant(train={'low_hp_weight': 3.0}), _variant(train={'low_hp_weight': 2.5}),
        _variant(train={'clean': False}), _variant(bot={'ema': 0.5}),
        _variant(bot={'thresholds': {'up': 0.4}}), _variant(bot={'threshold': 0.3}),
        _variant(bot={'debounce': True}), _variant(bot={'debounce': True, 'debounce_on': 2}),
        _variant(bot={'debounce': True, 'debounce_skip': ['attack', 'dash']}),
        _variant(models=('CNN', 'GRU')),
    ]
    labels = [v.label for v in variants]
    assert len(set(labels)) == len(labels)
    assert all('.' not in x and ' ' not in x for x in labels)


def test_opcoes_padrao_usam_os_pesos_atuais():
    path, _ = weights_paths('CNN', TrainOptions())
    assert os.path.normpath(path).endswith(os.path.join('BC_v2', 'cnn', 'best.pth'))
    other, _ = weights_paths('CNN', TrainOptions(mirror=True))
    assert os.path.normpath(other).endswith(os.path.join('mirror', 'cnn', 'best.pth'))


@pytest.mark.parametrize('kwargs', [
    {'models': ('XYZ',)}, {'models': ()}, {'models': ('CNN', 'CNN')},
    {'models': ('MLP',), 'train': {'stride': 3}},
    {'models': ('CNN', 'GRU'), 'bot': {'threshold': 'calibrated'}},
    {'weights': 'v1', 'train': {'mirror': True}},
    {'bot': {'threshold': 1.5}}, {'bot': {'thresholds': {'cima': 0.3}}}, {'bot': {'ema': 1.0}},
])
def test_combinacoes_invalidas(kwargs):
    with pytest.raises(ValueError):
        _variant(**kwargs)


def _write(tmp_path, variants, **extra):
    path = tmp_path / 'c.json'
    path.write_text(json.dumps({'variants': variants, **extra}), encoding='utf-8')
    return str(path)


def test_campanha_enabled(tmp_path):
    path = _write(tmp_path, [{'model': 'CNN'}, {'model': 'GRU', 'enabled': False}])
    variants, fights, block = load_campaign(path)
    assert [v.label for v in variants] == ['CNN_V2_T20'] and (fights, block) == (20, 5)


@pytest.mark.parametrize('bad', [
    [{'model': 'CNN', 'train': {'miror': True}}],  # erro de digitação
    [{'model': 'CNN', 'bots': {}}],
    [{'model': 'CNN', 'train': {'mirror': 'false'}}],
    [{'model': 'CNN'}, {'model': 'CNN'}],          # repetida
    [{'model': 'CNN', 'enabled': False}],          # nenhuma ativa
])
def test_campanha_com_erro_nao_passa_batido(tmp_path, bad):
    with pytest.raises(ValueError):
        load_campaign(_write(tmp_path, bad))


def test_campanha_do_repo_e_valida():
    variants, _, _ = load_campaign(os.path.join(PYTHON_DIR, 'campaign.json'))
    assert variants[0].label == 'CNN_V2_T20'


# ---------------------------------------------------------------- features

def test_apply_options_padrao_nao_muda_nada():
    base = DataHandler.treat_data(_state()).astype(np.float32)
    out = BCFeatures.apply_options(base[None], [22.0], [29.0], TrainOptions())
    assert np.array_equal(out[0], base) and len(base) == BC_NUM_FEATURES


def test_abs_pos_e_flags_zeradas():
    options = TrainOptions(abs_pos=True, hide_action_flags=True)
    base = DataHandler.treat_data(_state(isAttacking=1.0, dashing=1.0, onGround=1.0))
    out = BCFeatures.apply_options(base[None], [22.0], [29.0], options)[0]
    assert len(out) == BCFeatures.num_features(options) == BC_NUM_FEATURES + 2
    assert out[BCFeatures.feature_index('isAttacking')] == 0
    assert out[BCFeatures.feature_index('dashing')] == 0
    assert out[BCFeatures.feature_index('onGround')] == 1


def test_mirror_igual_a_espelhar_o_estado_do_jogo():
    """Espelhar o vetor tem que dar o mesmo que treat_data numa arena refletida."""
    reflect = lambda x: MIN_POSITION_X + MAX_POSITION_X - x
    options = TrainOptions(abs_pos=True)
    a = _state(px=20.0, bx=31.0, pvx=8.3, bvx=-5.0, facingRight=1.0)
    b = _state(px=reflect(20.0), bx=reflect(31.0), pvx=-8.3, bvx=5.0, facingRight=0.0)
    feats = [BCFeatures.apply_options(DataHandler.treat_data(s)[None], [s['px']], [s['py']],
                                      options) for s in (a, b)]
    Y = np.array([[1, 0, 0, 0, 1, 0, 0, 1]], dtype=np.float32)
    mx, my = BCFeatures.mirror(feats[0], Y, options)
    assert np.allclose(mx, feats[1], atol=1e-5)
    assert my.tolist() == [[1, 0, 0, 0, 0, 1, 0, 1]]


# ---------------------------------------------------------------- treino

def _demo(n, **extra):
    demo = {'X': np.repeat(np.arange(n, dtype=np.float32)[:, None], BC_NUM_FEATURES, 1),
            'Y': np.zeros((n, 8), np.float32), 'start': np.zeros(n, np.int32),
            'px': np.zeros(n, np.float32), 'py': np.zeros(n, np.float32),
            'hp': np.full(n, 8, np.float32), 'max_hp': np.full(n, 8, np.float32),
            'hits': np.array(0), 'contaminated': np.array(False)}
    demo.update(extra)
    return demo


@pytest.fixture
def train_bc():
    pytest.importorskip('torch')
    import train_bc
    return train_bc


@pytest.mark.parametrize('stride', [1, 3])
def test_janela_do_treino_igual_a_do_jogo(train_bc, stride):
    from Src.BotPolicy import _Member
    options = TrainOptions(window=4, stride=stride)
    split = train_bc.Split([_demo(20)], options, temporal=True)

    member = object.__new__(_Member)  # só a montagem da janela, sem pesos
    member.arch, member.options = 'CNN', options
    member.offsets = BCFeatures.window_offsets(options.window, options.stride)
    member.history = deque(maxlen=int(-member.offsets[0]) + 1)

    for t in range(20):
        base = np.full(BC_NUM_FEATURES, t, dtype=np.float32)
        bot = member.window_for(base, 0.0, 0.0)[0, :, -1].tolist()
        treino = split.batch(np.array([t]))[0][0, :, -1].tolist()
        assert bot == treino, (t, bot, treino)


def test_label_shift_nao_cruza_trechos(train_bc):
    Y = np.arange(6, dtype=np.float32)[:, None]
    start = np.array([0, 0, 0, 3, 3, 3])
    assert train_bc.shift_labels(Y, start, 2)[:, 0].tolist() == [2, 2, 2, 5, 5, 5]
    assert train_bc.shift_labels(Y, start, 0) is Y


def test_pesos_de_amostra(train_bc):
    demo = _demo(6, hp=np.array([8, 8, 2, 2, 5, 8], np.float32))
    demo['Y'][[3, 4, 5], 2] = 1  # cast
    w = lambda **o: train_bc.sample_weights(demo, TrainOptions(**o), 0.0).tolist()
    assert w() == [1] * 6
    assert w(low_hp_weight=3.0) == [1, 1, 3, 3, 1, 1]
    assert w(heal_weight=2.0) == [1, 1, 1, 2, 2, 1]
    assert w(onset_weight=4.0, onset_window=2) == [1, 1, 1, 4, 4, 1]


def test_split_de_teste_igual_com_ou_sem_limpeza(train_bc):
    demos = {f'd{i:02d}': _demo(3, contaminated=np.array(i % 7 == 0)) for i in range(40)}
    clean = train_bc.split_names(demos, TrainOptions())
    dirty = train_bc.split_names(demos, TrainOptions(clean=False))
    assert clean[1:] == dirty[1:]
    assert set(clean[0]) < set(dirty[0])
    assert not any(demos[n]['contaminated'] for part in clean for n in part)


def test_mirror_dobra_so_o_treino(train_bc):
    demos = {f'd{i:02d}': _demo(5) for i in range(10)}
    plain = train_bc.build_splits(demos, TrainOptions(), temporal=True)
    mirror = train_bc.build_splits(demos, TrainOptions(mirror=True), temporal=True)
    assert len(mirror[0]) == 2 * len(plain[0])
    assert (len(mirror[1]), len(mirror[2])) == (len(plain[1]), len(plain[2]))


def test_cli_de_treino(train_bc):
    with pytest.raises(SystemExit):  # pesos incompletos não podem cair na pasta real
        train_bc.parse_args(['--model', 'CNN', '--max-demos', '5'])
    _, overrides = train_bc.parse_args(['--model', 'CNN', '--mirror', '--low-hp-weight', '3'])
    assert overrides == {'mirror': True, 'low_hp_weight': 3.0}


# ---------------------------------------------------------------- jogo

def test_resolve_actions():
    pytest.importorskip('torch')
    from Src.BotPolicy import resolve_actions
    probs = np.array([0.9, 0, 0, 0, 0.3, 0.6, 0.2, 0.5])
    # direções opostas: fica a mais provável
    assert resolve_actions(probs, [0, 0, 0, 0, 1, 1, 1, 1]).tolist() == [0, 0, 0, 0, 0, 1, 0, 1]
    # dash sem direção: ganha o lado mais provável
    assert resolve_actions(probs, [1, 0, 0, 0, 0, 0, 0, 0]).tolist() == [1, 0, 0, 0, 0, 1, 0, 0]
    # sem conflito nada muda
    assert resolve_actions(probs, [0, 1, 0, 1, 0, 0, 0, 0]).tolist() == [0, 1, 0, 1, 0, 0, 0, 0]
    assert resolve_actions(probs, [1, 0, 0, 0, 1, 0, 0, 0]).tolist() == [1, 0, 0, 0, 1, 0, 0, 0]


def test_actions_to_pad():
    pytest.importorskip('torch')
    pytest.importorskip('vgamepad')
    import main_tests
    assert main_tests.actions_to_pad([0] * 8) == []
    assert main_tests.actions_to_pad([1, 0, 0, 1, 0, 1, 0, 0]) == [6, 7, 4]


def test_action_debouncer():
    f = ActionDebouncer(on_frames=(3, 1), off_frames=(2, 1))
    # pulso de 2 frames na ação 0 (on=3) nunca liga; a ação 1 (on=1) passa direto
    assert [f.update(x).tolist() for x in ([1, 1], [1, 0], [0, 0])] == [[0, 1], [0, 0], [0, 0]]
    # 3 quadros seguidos ligam; uma falha (off=2) não desliga; duas desligam
    f.reset()
    seq = [[1, 0], [1, 0], [1, 0], [0, 0], [1, 0], [0, 0], [0, 0]]
    assert [f.update(x)[0] for x in seq] == [0, 0, 1, 1, 1, 1, 0]
    with pytest.raises(ValueError):
        ActionDebouncer((0, 1), (1, 1))


def test_campanha_reveza_em_blocos():
    m = CampaignManager(['a', 'b'], lutas_por_variante=3, tamanho_bloco=2)
    ordem = []
    while True:
        ordem.append(m.atual)
        m.record_result('WIN')
        if m.should_switch() and not m.advance():
            break
    assert ordem == ['a', 'a', 'b', 'b', 'a', 'b']


@pytest.mark.parametrize('arch', ['CNN', 'MLP', 'MLP_TEMPORAL', 'GRU'])
@pytest.mark.parametrize('weights', ['v1', 'v2'])
def test_checkpoints_existentes_rodam(arch, weights):
    pytest.importorskip('torch')
    import os.path
    from Src.BotPolicy import BotPolicy
    variant = _variant(models=(arch,), weights=weights)
    if not os.path.exists(weights_paths(arch, variant.train, weights)[0]):
        pytest.skip('checkpoint ausente')
    policy = BotPolicy(variant)
    for _ in range(3):
        actions, probs = policy.act(_state())
    assert actions.shape == probs.shape == (8,) and np.all((probs >= 0) & (probs <= 1))


def test_nomes_de_pasta_longos_sao_encurtados_sem_colidir():
    from Src.BCConfig import short_dirname
    assert short_dirname('cnn_v2_t20') == 'cnn_v2_t20'
    a, b = 'x' * 150 + 'a', 'x' * 150 + 'b'
    assert len(short_dirname(a)) <= 70 and short_dirname(a) != short_dirname(b)


@pytest.mark.parametrize('bad', [
    {'train': {'stride': 2.5}}, {'train': {'stride': True}}, {'train': {'low_hp_weight': '3'}},
    {'bot': {'threshold': True}}, {'bot': {'thresholds': [0.3]}}, {'bot': {'debounce_skip': 'attack'}},
])
def test_campanha_recusa_tipos_errados(tmp_path, bad):
    with pytest.raises(ValueError):
        load_campaign(_write(tmp_path, [{'model': 'CNN', **bad}]))


def test_campanha_aceita_inteiro_onde_cabe_float(tmp_path):
    variants, _, _ = load_campaign(_write(tmp_path, [{'model': 'CNN', 'train': {'low_hp_weight': 3}}]))
    assert variants[0].train.low_hp_weight == 3.0 and variants[0].label == 'CNN_V2_lowhp3_T20'


def test_campanha_retomada_pula_o_que_ja_foi_feito():
    feitas = {'a': {'WIN': 1, 'LOSS': 2}, 'b': {'WIN': 0, 'LOSS': 1}}
    m = CampaignManager(['a', 'b'], lutas_por_variante=3, tamanho_bloco=2, ja_feitas=feitas)
    assert m.atual == 'b' and not m.concluida()
    m.record_result('LOSS')
    m.record_result('WIN')
    assert m.should_switch() and not m.advance() and m.concluida()
    assert m.placar['a'] == {'WIN': 1, 'LOSS': 2}  # não altera o dict recebido de fora
    assert feitas['b'] == {'WIN': 0, 'LOSS': 1}


@pytest.fixture
def main_tests():
    pytest.importorskip('torch')
    pytest.importorskip('vgamepad')
    import main_tests
    return main_tests


def test_resultados_desde_uma_data(tmp_path, main_tests):
    csv = tmp_path / 'r.csv'
    csv.write_text('Timestamp,Model,Result\n2026-11-01 10:00,A,WIN\n2026-12-01 10:00,A,WIN\n'
                   '2026-12-01 11:00,A,LOSS\n2026-12-01 12:00,B,WIN\n2026-12-01 13:00,A,ABORT\n',
                   encoding='utf-8')
    assert main_tests.fights_since(['A'], '2026-12-01', str(csv)) == {'A': {'WIN': 1, 'LOSS': 1}}


def test_only_filtra_e_recusa_nome_inexistente(main_tests):
    variants = [_variant(), _variant(bot={'resolve_conflicts': True})]
    assert [v.label for v in main_tests.select_variants(variants, ['CNN_V2_T20_RC'])] == ['CNN_V2_T20_RC']
    assert main_tests.select_variants(variants, None) == variants
    with pytest.raises(SystemExit):
        main_tests.select_variants(variants, ['CNN_V2_T30'])


def _logger(tmp_path, monkeypatch):
    from Src.Utils import TestLogger as module
    monkeypatch.setattr(module, 'AGG_CSV', str(tmp_path / 'agg.csv'))
    logger = module.TestLogger('CNN_V2_T20', out_root=str(tmp_path))
    logger.start_battle(_state())
    logger.log_frame(_state(), [0] * 8, [0.1] * 8)
    return logger


def test_luta_interrompida_nao_vira_resultado(tmp_path, monkeypatch):
    logger = _logger(tmp_path, monkeypatch)
    logger.abort_battle()
    files = os.listdir(tmp_path / 'cnn_v2_t20')
    assert len(files) == 1 and files[0].endswith('.csv.aborted')
    assert not (tmp_path / 'agg.csv').exists()
    logger.abort_battle()  # sem luta aberta: não faz nada


def test_luta_terminada_vira_resultado(tmp_path, monkeypatch):
    logger = _logger(tmp_path, monkeypatch)
    assert logger.end_battle(_state(hp=0, bossHp=500)) == 'LOSS'
    assert 'CNN_V2_T20,LOSS' in (tmp_path / 'agg.csv').read_text(encoding='utf-8')


def test_inicio_da_campanha_fica_salvo(tmp_path):
    from Src.BCConfig import progress_path, read_campaign_start, write_campaign_start
    campaign = str(tmp_path / 'campaign.json')
    assert progress_path(campaign) == str(tmp_path / 'campaign.progress.json')
    assert read_campaign_start(campaign) is None
    from Src.BCConfig import read_campaign_progress
    started = write_campaign_start(campaign, ['A', 'B'])
    assert read_campaign_start(campaign) == started and len(started) == len('2026-12-01 14:00')
    assert read_campaign_progress(campaign)['variants'] == ['A', 'B']
    write_campaign_start(campaign, ['C'], '2026-12-02 09:30')  # --new substitui
    assert read_campaign_start(campaign) == '2026-12-02 09:30'
    (tmp_path / 'campaign.progress.json').write_text('{"started": "ontem"}', encoding='utf-8')
    with pytest.raises(ValueError):
        read_campaign_start(campaign)


def test_referencia_padrao_da_comparacao():
    from compare_results import default_baseline
    assert default_baseline('MLP_V2_mirror_T20') == 'MLP_V2_T20'
    assert default_baseline('MLP_TEMPORAL_V2_T20_RC') == 'MLP_TEMPORAL_V2_T20'
    assert default_baseline('CNN_RC') == 'CNN_V2_T20'
    assert default_baseline('ENS-CNN-GRU_V2_T20') is None


# ---------------------------------------------------------------- DAgger

def test_dagger_config_do_repo_e_valido():
    from Src.BCConfig import DEFAULT_DAGGER_CONFIG, load_dagger_config
    cfg = load_dagger_config(DEFAULT_DAGGER_CONFIG)
    assert cfg['variant'].label == 'CNN_V2_lowhp3_heal3_T20'
    assert cfg['pause_gap_sec'] > 0
    assert cfg['takeover_mode'] == 'instant' and cfg['release_idle_sec'] > 0


def test_dagger_split_entra_so_no_treino(train_bc):
    demos = {f'd{i:02d}': _demo(3) for i in range(20)}
    demos['dagger/dagger_1.csv'] = _demo(4)
    base = train_bc.split_names(demos, TrainOptions())
    with_dagger = train_bc.split_names(demos, TrainOptions(dagger=True))
    assert base[1:] == with_dagger[1:]
    assert 'dagger/dagger_1.csv' not in base[0]
    assert 'dagger/dagger_1.csv' in with_dagger[0]


def test_dagger_session_alterna_por_pausa():
    pytest.importorskip('torch')
    import main_dagger
    s = main_dagger.DaggerSessionState(pause_gap_sec=0.35, takeover_mode='pause')
    s.start_battle(10.0)
    assert s.on_pause_timeout(10.2) is None
    assert s.on_pause_timeout(10.4) == 'HUMAN'
    assert s.paused
    assert s.toggle_pending() == 'BOT'
    assert s.toggle_pending() == 'HUMAN'
    unpaused, mode = s.on_frame_arrived(15.0)
    assert unpaused and mode == 'HUMAN' and not s.paused
    assert s.on_pause_timeout(15.4) == 'BOT'
    unpaused, mode = s.on_frame_arrived(18.0)
    assert unpaused and mode == 'BOT'
    s.end_battle()
    assert not s.battle_active and s.mode == 'BOT'


def test_dagger_tomada_instantanea_e_buffer_ocioso(tmp_path):
    pytest.importorskip('torch')
    import main_dagger
    from Src.Data.InputExtractor import has_gameplay_input, has_handback_input
    assert has_gameplay_input({'axis_left_x': 0.0, 'btn_y': 1}) is False
    assert has_gameplay_input({'axis_left_x': -1.0, 'btn_y': 0}) is True
    assert has_gameplay_input({'btn_a': 1}) is True
    assert has_handback_input({'axis_right_x': 0.0, 'btn_r3': 0}) is False
    assert has_handback_input({'axis_right_x': 1.0}) is True
    assert has_handback_input({'btn_r3': 1}) is True

    s = main_dagger.DaggerSessionState(takeover_mode='instant', release_idle_sec=1.2)
    s.start_battle(0.0)
    assert s.on_human_input(False, 0.1) is None and s.mode == 'BOT'
    assert s.on_human_input(True, 1.0) == 'TO_HUMAN' and s.mode == 'HUMAN'
    # pequena espera no meio da ação não devolve e é gravada ao voltar a agir
    assert s.on_human_input(False, 1.2) == 'IDLE_WAIT'
    assert s.on_human_input(True, 1.5) == 'ACTIVE'
    # soltar por >= 1.2s devolve ao BOT
    assert s.on_human_input(False, 2.0) == 'IDLE_WAIT'
    assert s.on_human_input(False, 3.3) == 'TO_BOT_IDLE' and s.mode == 'BOT'

    # release_idle_sec=0 desliga devolução automática
    s_manual = main_dagger.DaggerSessionState(takeover_mode='instant', release_idle_sec=0.0)
    s_manual.start_battle(0.0)
    assert s_manual.on_human_input(True, 1.0) == 'TO_HUMAN'
    assert s_manual.on_human_input(False, 99.0) == 'IDLE_WAIT' and s_manual.mode == 'HUMAN'
    assert s_manual.force_bot() is True and s_manual.mode == 'BOT'

    rec = main_dagger.DaggerRecorder(str(tmp_path))
    rec.start_battle()
    rec.log_frame(_state(hp=2), {'axis_left_x': -1.0}, now=1.0)
    rec.buffer_idle_frame(_state(hp=2), {'axis_left_x': 0.0}, now=1.2)
    rec.log_frame(_state(hp=2), {'btn_b': 1}, now=1.5)  # descarrega o quadro 1.2
    rec.buffer_idle_frame(_state(hp=2), {'axis_left_x': 0.0}, now=2.0)  # descartado ao devolver
    rec.discard_pending()
    _, frames = rec.close()
    assert frames == 3


def test_dagger_recorder_gera_csv_compativel_com_treino(tmp_path, train_bc):
    pytest.importorskip('torch')
    import main_dagger
    rec = main_dagger.DaggerRecorder(str(tmp_path))
    rec.start_battle()
    path, frames = rec.close()
    assert path is None and frames == 0  # sem intervenção não cria arquivo

    rec.start_battle()
    rec.log_frame(_state(bossHp=450, hp=2), {'axis_left_x': -1.0, 'btn_b': 1}, now=100.0)
    rec.log_frame(_state(bossHp=450, hp=2), {'axis_left_x': 0.0, 'btn_b': 1}, now=100.02)
    path, frames = rec.close()
    assert frames == 2 and os.path.exists(path)

    strict = train_bc.process_csv(path, allow_midfight=False)
    dagger = train_bc.process_csv(path, allow_midfight=True)
    assert bool(strict['contaminated']) is True
    assert bool(dagger['contaminated']) is False
    assert dagger['Y'][:, 2].tolist() == [1.0, 1.0]
    assert dagger['Y'][:, 4].tolist() == [1.0, 0.0]


def test_physical_gamepad_reader_exclui_virtual(monkeypatch):
    from Src.Data import InputExtractor

    class FakeJoy:
        def __init__(self, idx):
            self.idx = idx
            self.id = 100 + idx
            self.name = f'Pad {idx}'

        def init(self):
            pass

        def get_instance_id(self):
            return self.id

        def get_name(self):
            return self.name

        def get_numaxes(self):
            return 2

        def get_numbuttons(self):
            return 4

        def get_axis(self, idx):
            return -1.0 if idx == 0 else 0.0

        def get_button(self, idx):
            return 1 if idx == 3 else 0

    monkeypatch.setattr(InputExtractor, 'init_pygame_joystick', lambda: None)
    monkeypatch.setattr(InputExtractor.pygame.event, 'get', lambda: [])
    monkeypatch.setattr(InputExtractor.pygame.joystick, 'get_count', lambda: 2)
    monkeypatch.setattr(InputExtractor.pygame.joystick, 'Joystick', FakeJoy)

    reader = InputExtractor.PhysicalGamepadReader(exclude_instance_ids={100})
    snap, ev = reader.read()
    assert ev == 'connected' and reader.instance_id == 101
    assert snap['axis_left_x'] == -1.0 and snap['btn_y'] == 1
    assert InputExtractor.summarize_snapshot(snap) == ['esq', 'Y']
