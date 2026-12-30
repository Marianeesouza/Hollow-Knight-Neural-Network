"""Opções liga/desliga do pipeline BC e o nome único que cada combinação recebe.

Duas famílias:
  * TrainOptions: mudam os PESOS. Exigem treinar (train_bc.py).
  * BotOptions:   mudam só a DECISÃO no jogo. Não exigem treinar (main_tests.py).

Os valores padrão reproduzem a melhor referência atual (`<MODELO>_V2_T20`). O nome de uma
variante é derivado das opções diferentes do padrão, então combinações distintas nunca se
misturam em all_model_tests.csv.
"""
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime

from .config import (BC_NUM_FRAMES, BC_THRESHOLD, BC_WEIGHTS_DIR, CHECKPOINTS_DIR,
                     DAGGER_DATASET_DIR, PROJECT_ROOT, PYTHON_DIR)

ACTION_NAMES = ('dash', 'jump', 'cast', 'attack', 'left', 'right', 'up', 'down')
ARCHITECTURES = ('CNN', 'MLP', 'MLP_TEMPORAL', 'GRU')
EXPERIMENTS_DIR = os.path.join(CHECKPOINTS_DIR, 'BC_v2')
DEFAULT_CAMPAIGN = os.path.join(PYTHON_DIR, 'campaign.json')
DEFAULT_DAGGER_CONFIG = os.path.join(PYTHON_DIR, 'dagger.json')
TIMESTAMP_FORMAT = '%Y-%m-%d %H:%M'  # o mesmo da coluna Timestamp de all_model_tests.csv


def _opt(default, tag, help_text):
    return field(default=default, metadata={'tag': tag, 'help': help_text})


@dataclass(frozen=True)
class TrainOptions:
    # dados
    clean: bool = _opt(True, 'dirty', 'descarta demos contaminados (False = inclui no treino)')
    dagger: bool = _opt(False, 'dagger', 'inclui trechos gravados com DAgger apenas no treino')
    mirror: bool = _opt(False, 'mirror', 'dobra o treino espelhando a arena (esquerda <-> direita)')
    # peso da loss
    pos_weight_power: float = _opt(0.5, 'pw', 'pos_weight=((1-p)/p)**power; 0 desliga')
    low_hp_weight: float = _opt(1.0, 'lowhp', 'multiplica o peso dos frames com hp <= 2')
    heal_weight: float = _opt(1.0, 'heal', 'multiplica o peso de cast apertado com vida incompleta')
    onset_weight: float = _opt(1.0, 'onset', 'multiplica o peso dos frames em que a ação muda')
    onset_window: int = _opt(3, 'onsetn', 'quantos frames após a mudança recebem onset_weight')
    quality_weight: bool = _opt(False, 'quality', 'dá mais peso às lutas em que você tomou menos golpes')
    # entrada e alvo
    abs_pos: bool = _opt(False, 'abspos', 'adiciona posição absoluta do player (noção de parede)')
    hide_action_flags: bool = _opt(False, 'noflags',
                                   'zera flags que são consequência da própria ação (anti-cópia)')
    label_shift: int = _opt(0, 'shift', 'prevê a ação N frames à frente (antecipação)')
    window: int = _opt(BC_NUM_FRAMES, 'w', 'frames na janela temporal')
    stride: int = _opt(1, 's', 'pula frames dentro da janela (10 x 3 = 0,6 s de histórico)')
    # otimização
    seed: int = _opt(42, 'seed', 'inicialização e embaralhamento (o split de teste é fixo)')
    epochs: int = _opt(40, 'ep', 'máximo de épocas')
    patience: int = _opt(8, 'pat', 'early stopping')
    batch_size: int = _opt(512, 'bs', 'tamanho do batch')
    lr: float = _opt(1e-3, 'lr', 'learning rate')
    weight_decay: float = _opt(1e-4, 'wd', 'weight decay')

    def __post_init__(self):
        if self.window < 1 or self.stride < 1 or self.onset_window < 1:
            raise ValueError('window, stride e onset_window devem ser >= 1')
        if self.label_shift < 0:
            raise ValueError('label_shift deve ser >= 0')
        if min(self.low_hp_weight, self.heal_weight, self.onset_weight) <= 0:
            raise ValueError('os pesos de amostra devem ser > 0')

    def tag(self):
        """'' para o padrão; senão ex.: 'mirror_lowhp3'."""
        parts = []
        for f in fields(self):
            value = getattr(self, f.name)
            if value == f.default:
                continue
            short = f.metadata['tag']
            parts.append(short if isinstance(value, bool) else f"{short}{_num(value)}")
        return '_'.join(parts)

    def check_arch(self, arch):
        if arch == 'MLP' and (self.window != BC_NUM_FRAMES or self.stride != 1):
            raise ValueError('window/stride não se aplicam ao MLP (ele usa um único frame)')


@dataclass(frozen=True)
class BotOptions:
    threshold: object = BC_THRESHOLD  # número ou "calibrated"
    thresholds: dict = field(default_factory=dict)  # sobrescreve por ação: {"up": 0.35}
    ema: float = 0.0  # suavização das probabilidades: p = ema*anterior + (1-ema)*atual
    resolve_conflicts: bool = False
    debounce: bool = False
    debounce_on: int = 3
    debounce_off: int = 2
    debounce_skip: tuple = ('attack',)  # ações sem debounce

    def __post_init__(self):
        object.__setattr__(self, 'debounce_skip', tuple(self.debounce_skip))
        if self.threshold != 'calibrated':
            _check_prob('threshold', self.threshold)
        for name, value in self.thresholds.items():
            _check_action(name)
            _check_prob(f'thresholds.{name}', value)
        for name in self.debounce_skip:
            _check_action(name)
        if not 0.0 <= self.ema < 1.0:
            raise ValueError('ema deve estar em [0, 1)')
        if self.debounce_on < 1 or self.debounce_off < 1:
            raise ValueError('debounce_on e debounce_off devem ser >= 1')

    def tag(self, v1=False):
        parts = []
        # nos pesos v1 o threshold 0.2 é o histórico e não aparece no nome
        if self.threshold != 'calibrated' and not (v1 and self.threshold == BC_THRESHOLD):
            parts.append(f"T{_pct(self.threshold)}")
        if self.thresholds:
            parts.append('TH-' + '-'.join(f"{a}{_pct(self.thresholds[a])}"
                                          for a in ACTION_NAMES if a in self.thresholds))
        if self.ema:
            parts.append(f"EMA{_pct(self.ema)}")
        if self.resolve_conflicts:
            parts.append('RC')
        if self.debounce:
            tag = 'DB'
            default = BotOptions()
            if (self.debounce_on, self.debounce_off) != (default.debounce_on, default.debounce_off):
                tag += f"-on{self.debounce_on}off{self.debounce_off}"
            if set(self.debounce_skip) != set(default.debounce_skip):
                tag += '-skip' + ''.join(f"-{a}" for a in ACTION_NAMES if a in self.debounce_skip)
            parts.append(tag)
        return '_'.join(parts)


@dataclass(frozen=True)
class Variant:
    """Uma combinação testável: arquitetura(s) + pesos + opções de treino e de jogo."""
    models: tuple  # mais de um = ensemble (média das probabilidades)
    train: TrainOptions = field(default_factory=TrainOptions)
    bot: BotOptions = field(default_factory=BotOptions)
    weights: str = 'v2'  # "v1" = pesos originais do Kaggle

    def __post_init__(self):
        for arch in self.models:
            if arch not in ARCHITECTURES:
                raise ValueError(f"Modelo inválido {arch!r}. Escolha entre {', '.join(ARCHITECTURES)}.")
            self.train.check_arch(arch)
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError('informe ao menos um modelo, sem repetir')
        if self.weights not in ('v1', 'v2'):
            raise ValueError('weights deve ser "v1" ou "v2"')
        if self.weights == 'v1' and self.train != TrainOptions():
            raise ValueError('pesos v1 não aceitam opções de treino')
        if self.bot.threshold == 'calibrated' and (self.weights == 'v1' or len(self.models) > 1):
            raise ValueError('threshold "calibrated" só vale para um único modelo v2')

    @property
    def label(self):
        name = self.models[0] if len(self.models) == 1 else 'ENS-' + '-'.join(self.models)
        parts = [name]
        if self.weights == 'v2':
            parts.append('V2')
            parts.append(self.train.tag())
        parts.append(self.bot.tag(v1=self.weights == 'v1'))
        return '_'.join(p for p in parts if p)


def short_dirname(name, limit=70):
    """Nome de pasta que cabe no limite de caminho do Windows, sem colisão entre combinações."""
    if len(name) <= limit:
        return name
    digest = hashlib.sha1(name.lower().encode('utf-8')).hexdigest()[:8]
    return f"{name[:limit - 9]}-{digest}"


def train_dir(arch, train, root):
    return os.path.join(root, short_dirname(train.tag()), arch.lower())


def weights_paths(arch, train, weights='v2'):
    """(caminho do .pth, caminho do metrics.json ou None)."""
    if weights == 'v1':
        files = {'CNN': 'melhor_modelo_cnn_hollowknight.pth',
                 'MLP': 'melhor_modelo_mlp_hollowknight.pth',
                 'MLP_TEMPORAL': 'melhor_modelo_mlp_temporal.pth',
                 'GRU': 'melhor_modelo_gru_hollowknight.pth'}
        return os.path.join(BC_WEIGHTS_DIR, files[arch]), None
    folder = train_dir(arch, train, EXPERIMENTS_DIR)
    return os.path.join(folder, 'best.pth'), os.path.join(folder, 'metrics.json')


def build_options(cls, data, where):
    """dict -> dataclass, recusando chaves desconhecidas (um erro de digitação não passa batido)."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"{where}: opção desconhecida {sorted(unknown)}. Válidas: {sorted(known)}")
    out = {}
    defaults = cls()
    for name, value in data.items():
        default = getattr(defaults, name)
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if name == 'threshold':
            ok = value == 'calibrated' or is_number
        elif isinstance(default, bool):
            ok = isinstance(value, bool)
        elif isinstance(default, int):
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(default, float):
            ok = is_number
            value = float(value) if ok else value
        elif isinstance(default, dict):
            ok = isinstance(value, dict)
        else:  # tupla de ações
            ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        if not ok:
            raise ValueError(f"{where}.{name}: tipo inválido {value!r} (padrão: {default!r})")
        out[name] = value
    return cls(**out)


def variant_from_dict(raw, where='variant'):
    """Converte um dict {'model', 'train', 'bot', 'weights'} em Variant validada."""
    extra = set(raw) - {'model', 'train', 'bot', 'weights', 'enabled', 'note'}
    if extra:
        raise ValueError(f"{where}: chave desconhecida {sorted(extra)}")
    models = raw['model'] if isinstance(raw['model'], list) else [raw['model']]
    return Variant(
        models=tuple(models),
        train=build_options(TrainOptions, raw.get('train', {}), f"{where}.train"),
        bot=build_options(BotOptions, raw.get('bot', {}), f"{where}.bot"),
        weights=raw.get('weights', 'v2'))


def load_campaign(path):
    """Lê o JSON da campanha -> (variantes ativas, lutas_por_variante, tamanho_do_bloco)."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    extra = set(data) - {'fights_per_variant', 'block_size', 'variants', 'note'}
    if extra:
        raise ValueError(f"{path}: chave desconhecida {sorted(extra)}")
    variants = []
    for i, raw in enumerate(data['variants']):
        where = f"variants[{i}]"
        extra = set(raw) - {'model', 'train', 'bot', 'weights', 'enabled', 'note'}
        if extra:
            raise ValueError(f"{where}: chave desconhecida {sorted(extra)}")
        if not raw.get('enabled', True):
            continue
        variants.append(variant_from_dict(raw, where))
    labels = [v.label for v in variants]
    repeated = sorted({x for x in labels if labels.count(x) > 1})
    if repeated:
        raise ValueError(f"variantes repetidas na campanha: {repeated}")
    if not variants:
        raise ValueError('nenhuma variante ativa na campanha')
    fights = int(data.get('fights_per_variant', 20))
    block = int(data.get('block_size', 5))
    if fights < 1 or block < 1:
        raise ValueError('fights_per_variant e block_size devem ser >= 1')
    return variants, fights, block


def load_dagger_config(path):
    """Lê o JSON de configuração do DAgger -> dict normalizado com 'variant' (Variant)."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    allowed = {'note', 'variant', 'dagger_dir', 'pause_gap_sec', 'auto_reenter',
               'proxy_gamepad', 'takeover_mode', 'release_idle_sec', 'sound_cue'}
    extra = set(data) - allowed
    if extra:
        raise ValueError(f"{path}: chave desconhecida {sorted(extra)}")
    if 'variant' not in data or not isinstance(data['variant'], dict):
        raise ValueError(f"{path}: informe o objeto 'variant' (ex.: {{\"model\": \"CNN\"}})")
    dagger_dir = data.get('dagger_dir', DAGGER_DATASET_DIR)
    if not os.path.isabs(dagger_dir):
        dagger_dir = os.path.join(PROJECT_ROOT, dagger_dir)
    dagger_dir = os.path.normpath(dagger_dir)
    pause_gap_sec = float(data.get('pause_gap_sec', 0.35))
    if pause_gap_sec <= 0:
        raise ValueError(f"{path}: pause_gap_sec deve ser > 0")
    takeover_mode = data.get('takeover_mode', 'instant')
    if takeover_mode not in ('instant', 'pause'):
        raise ValueError(f"{path}: takeover_mode deve ser 'instant' ou 'pause', veio {takeover_mode!r}")
    release_idle_sec = float(data.get('release_idle_sec', 1.2))
    if release_idle_sec < 0:
        raise ValueError(f"{path}: release_idle_sec deve ser >= 0 (0 desliga devolução automática)")
    return {
        'variant': variant_from_dict(data['variant'], 'variant'),
        'dagger_dir': dagger_dir,
        'pause_gap_sec': pause_gap_sec,
        'auto_reenter': bool(data.get('auto_reenter', True)),
        'proxy_gamepad': bool(data.get('proxy_gamepad', False)),
        'takeover_mode': takeover_mode,
        'release_idle_sec': release_idle_sec,
        'sound_cue': bool(data.get('sound_cue', True)),
    }


def progress_path(campaign_path):
    """campaign.json -> campaign.progress.json (ao lado da campanha)."""
    return os.path.splitext(campaign_path)[0] + '.progress.json'


def read_campaign_progress(campaign_path):
    """{'started': 'AAAA-MM-DD HH:MM', 'variants': [...]} salvo, ou None se nunca iniciada."""
    path = progress_path(campaign_path)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    datetime.strptime(data['started'], TIMESTAMP_FORMAT)  # arquivo editado à mão: falha cedo
    data.setdefault('variants', [])
    return data


def read_campaign_start(campaign_path):
    data = read_campaign_progress(campaign_path)
    return data['started'] if data else None


def write_campaign_start(campaign_path, variants=(), started=None):
    """Salva o início da campanha (agora, se não informado) e as variantes; retorna o início."""
    started = started or datetime.now().strftime(TIMESTAMP_FORMAT)
    with open(progress_path(campaign_path), 'w', encoding='utf-8') as f:
        json.dump({'campaign': os.path.basename(campaign_path), 'started': started,
                   'variants': list(variants)}, f, indent=2, ensure_ascii=False)
        f.write('\n')
    return started


def options_dict(options):
    return asdict(options)


def _check_action(name):
    if name not in ACTION_NAMES:
        raise ValueError(f"ação desconhecida {name!r}. Válidas: {', '.join(ACTION_NAMES)}")


def _check_prob(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < 1.0:
        raise ValueError(f"{name} deve ser um número entre 0 e 1, veio {value!r}")


def _num(value):
    """3.0 -> '3'; 0.25 -> '0p25' (seguro em nome de pasta)."""
    text = f"{value:g}" if isinstance(value, float) else str(value)
    return text.replace('.', 'p')


def _pct(value):
    return _num(float(round(value * 100, 2)))
