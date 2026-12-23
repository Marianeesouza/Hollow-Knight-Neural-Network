"""Treino local (CPU) de Behavior Cloning com opções liga/desliga.

Uso (de dentro de Python/):
    python train_bc.py --campaign campaign.json     # treina tudo que a campanha pede e ainda falta
    python train_bc.py --model CNN                  # um modelo com as opções padrão
    python train_bc.py --model CNN --mirror --low-hp-weight 3
    python train_bc.py --help                       # lista todas as opções de treino

Sempre feito:
  * split treino/validação/teste POR LUTA, igual para todas as combinações (comparáveis);
    o checkpoint é escolhido na validação e o teste só é lido no final;
  * janelas não atravessam pausas nem fronteiras entre lutas, e o começo de cada trecho
    repete o 1º frame, igual ao bot;
  * threshold calibrado por ação na validação (só informativo: jogando, o bot usa o
    threshold da campanha).

Saída em Checkpoints/BC_v2/<opções>/<modelo>/ (opções padrão: Checkpoints/BC_v2/<modelo>/):
best.pth e metrics.json. Um treino já concluído não é refeito sem --force.
"""
import argparse
import json
import os
import time
from dataclasses import fields

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from Src.BCConfig import (ACTION_NAMES, ARCHITECTURES, EXPERIMENTS_DIR, TrainOptions,
                          load_campaign, options_dict, train_dir)
from Src.config import (BC_NUM_ACTIONS, BC_NUM_FEATURES, CHAVES_TREINO, DAGGER_DATASET_DIR,
                        DATASET_DIR, PROJECT_ROOT)
from Src.Data import BCFeatures
from Src.Data.DataHandler import DataHandler
from Src.Models.registry import build_network, is_temporal

CACHE_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'training_export', 'local_cache')
CACHE_VERSION = 2
THRESHOLD_GRID = np.arange(0.05, 0.91, 0.01)
SPLIT_SEED, VAL_FRAC, TEST_FRAC = 42, 0.15, 0.15
MAX_GAP_SECONDS = 0.5
LOW_HP = 2
CAST = ACTION_NAMES.index('cast')


# ----------------------------------------------------------------------------- dados

def process_csv(path, allow_midfight=False):
    """CSV -> dict com features base, rótulos e as colunas cruas usadas pelas opções."""
    df = pd.read_csv(path).fillna(0)
    X = np.array([DataHandler.treat_data(r) for r in df[CHAVES_TREINO].to_dict('records')],
                 dtype=np.float32)
    if X.shape[1] != BC_NUM_FEATURES:
        return {'reason': f'{X.shape[1]} features (esperado {BC_NUM_FEATURES})'}

    x_gp, y_gp = df.gp_axis_left_x.values, df.gp_axis_left_y.values
    Y = np.stack([df.gp_trigger_right.values, df.gp_btn_a.values, df.gp_btn_b.values,
                  df.gp_btn_x.values, x_gp < -0.5, x_gp > 0.5, y_gp > 0.5, y_gp < -0.5],
                 axis=1).astype(np.float32)  # mesma ordem de ACTION_NAMES

    # início de cada trecho contínuo (pausas longas quebram a janela)
    ts = df.timestamp.values
    new_seg = np.r_[True, np.diff(ts) > MAX_GAP_SECONDS]
    start = np.maximum.accumulate(np.where(new_seg, np.arange(len(ts)), 0)).astype(np.int32)

    contaminated = False if allow_midfight else bool(
        df.bossMaxHp.iloc[0] != 900 or df.bossHp.iloc[0] < df.bossMaxHp.iloc[0])
    return {'X': X, 'Y': Y, 'start': start,
            'px': df.px.values.astype(np.float32), 'py': df.py.values.astype(np.float32),
            'hp': df.hp.values.astype(np.float32), 'max_hp': df.maxHp.values.astype(np.float32),
            'hits': np.array(int((df.hp.diff() < 0).sum())),
            'contaminated': np.array(contaminated)}


def load_demo(path, allow_midfight=False):
    """Usa cache por CSV (o .npz só é refeito se o CSV mudou)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    prefix = 'dagger.' if allow_midfight else ''
    key = (f"{prefix}{os.path.basename(path)}.{os.path.getsize(path)}."
           f"{int(os.path.getmtime(path))}.v{CACHE_VERSION}.npz")
    cache = os.path.join(CACHE_DIR, key)
    if os.path.exists(cache):
        with np.load(cache, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    demo = process_csv(path, allow_midfight=allow_midfight)
    if 'reason' not in demo:
        np.savez(cache, **demo)
    return demo


def split_names(demos, options):
    """Split por luta, determinístico e independente das opções.

    Validação e teste saem sempre das lutas limpas originais. Com clean=False as contaminadas
    entram só no treino; com dagger=True os trechos de DAgger também entram só no treino.
    """
    base = {n: d for n, d in demos.items() if not n.startswith('dagger/')}
    clean = sorted(n for n, d in base.items() if not d['contaminated'])
    order = np.random.default_rng(SPLIT_SEED).permutation(len(clean))
    n_test = max(1, round(len(clean) * TEST_FRAC))
    n_val = max(1, round(len(clean) * VAL_FRAC))
    pick = lambda sl: [clean[i] for i in order[sl]]
    test, val = pick(slice(0, n_test)), pick(slice(n_test, n_test + n_val))
    train = pick(slice(n_test + n_val, None))
    if not options.clean:
        train += sorted(n for n, d in base.items() if d['contaminated'])
    if options.dagger:
        dagger_names = sorted(n for n in demos if n.startswith('dagger/'))
        if not dagger_names:
            raise ValueError('dagger=True exige pelo menos um CSV em dataset/hornet_boss_dagger/')
        train += dagger_names
    return train, val, test


def segment_end(start):
    """Para cada frame, o índice do último frame do seu trecho contínuo."""
    n = len(start)
    last = np.r_[start[1:] != start[:-1], True]
    idx = np.where(last, np.arange(n), n)
    return np.minimum.accumulate(idx[::-1])[::-1]


def shift_labels(Y, start, shift):
    """Alvo do frame t = ação em t+shift, sem passar do fim do trecho."""
    if not shift:
        return Y
    return Y[np.minimum(np.arange(len(Y)) + shift, segment_end(start))]


def prepare(demo, options):
    """Demo com a entrada e o alvo conforme as opções."""
    return {**demo,
            'X': BCFeatures.apply_options(demo['X'], demo['px'], demo['py'], options),
            'Y': shift_labels(demo['Y'], demo['start'], options.label_shift)}


def sample_weights(demo, options, mean_hits):
    """Peso de cada frame na loss (antes da normalização para média 1)."""
    Y, n = demo['Y'], len(demo['Y'])
    w = np.ones(n, dtype=np.float32)
    if options.low_hp_weight != 1.0:
        w[demo['hp'] <= LOW_HP] *= options.low_hp_weight
    if options.heal_weight != 1.0:
        w[(Y[:, CAST] > 0.5) & (demo['hp'] < demo['max_hp'])] *= options.heal_weight
    if options.onset_weight != 1.0:
        changed = np.r_[False, (Y[1:] != Y[:-1]).any(1)]
        changed &= demo['start'] != np.arange(n)  # início de trecho não é mudança
        near = np.zeros(n, dtype=bool)
        for k in range(options.onset_window):
            near[k:] |= changed[:n - k]
        w[near] *= options.onset_weight
    if options.quality_weight:
        w *= float(np.clip((1.0 + mean_hits) / (1.0 + int(demo['hits'])), 0.5, 2.0))
    return w


def mirrored(demo, options):
    X, Y = BCFeatures.mirror(demo['X'], demo['Y'], options)
    return {**demo, 'X': X, 'Y': Y}


def window_index(start, window, stride):
    """(N, W) com os índices dos frames de cada janela; antes do início do trecho repete o 1º frame."""
    base = np.arange(len(start))[:, None] + BCFeatures.window_offsets(window, stride)[None, :]
    return torch.from_numpy(np.maximum(base, start[:, None]).astype(np.int64))


class Split:
    """Demos concatenadas; as janelas são montadas por índice."""

    def __init__(self, demos, options, temporal, weights=None):
        offsets = np.cumsum([0] + [len(d['X']) for d in demos[:-1]])
        start = np.concatenate([d['start'] + o for d, o in zip(demos, offsets)])
        self.X = torch.from_numpy(np.concatenate([d['X'] for d in demos]))
        self.Y = torch.from_numpy(np.concatenate([d['Y'] for d in demos]))
        self.hp = np.concatenate([d['hp'] for d in demos])
        self.weight = None if weights is None else torch.from_numpy(np.concatenate(weights))
        self.idx = window_index(start, options.window, options.stride) if temporal else None

    def __len__(self):
        return len(self.Y)

    def batch(self, rows):
        x = self.X[rows] if self.idx is None else self.X[self.idx[rows]]
        return x, self.Y[rows]


def build_splits(demos, options, temporal):
    train_n, val_n, test_n = split_names(demos, options)
    train = [prepare(demos[n], options) for n in train_n]
    mean_hits = float(np.mean([int(d['hits']) for d in train]))
    weights = [sample_weights(d, options, mean_hits) for d in train]
    if options.mirror:
        train += [mirrored(d, options) for d in train]
        weights += weights
    mean = np.concatenate(weights).mean()
    weights = [(w / mean).astype(np.float32) for w in weights]
    val = [prepare(demos[n], options) for n in val_n]
    test = [prepare(demos[n], options) for n in test_n]
    return (Split(train, options, temporal, weights), Split(val, options, temporal),
            Split(test, options, temporal), {'train': train_n, 'val': val_n, 'test': test_n})


# ----------------------------------------------------------------------------- métricas

def f1_at(probs, targets, thr):
    """F1 por ação para thr escalar ou vetor (8,)."""
    pred = probs > thr
    tp = (pred & (targets > 0.5)).sum(0)
    denom = pred.sum(0) + (targets > 0.5).sum(0)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def tune_thresholds(probs, targets):
    """Threshold por ação que maximiza F1."""
    scores = np.stack([f1_at(probs, targets, t) for t in THRESHOLD_GRID])  # (grid, 8)
    best = scores.argmax(0)
    return THRESHOLD_GRID[best], scores[best, np.arange(scores.shape[1])]


def low_hp_cast_recall(probs, targets, hp, thr):
    """Dos frames com vida baixa em que você apertou cast/cura, quantos o modelo também aperta."""
    rows = (hp <= LOW_HP) & (targets[:, CAST] > 0.5)
    if not rows.any():
        return None, 0
    return float((probs[rows, CAST] > thr).mean()), int(rows.sum())


@torch.no_grad()
def predict(model, split, device, chunk=4096):
    """Logits (N, 8) do split inteiro."""
    model.eval()
    logits = []
    for s in range(0, len(split), chunk):
        x, _ = split.batch(torch.arange(s, min(s + chunk, len(split))))
        logits.append(model(x.to(device)).cpu())
    return torch.cat(logits)


# ----------------------------------------------------------------------------- treino

def load_dataset(folder, max_demos=0, dagger_dir=None):
    files = sorted(f for f in os.listdir(folder) if f.endswith('.csv'))
    if max_demos:
        files = files[:max_demos]
    print(f"{len(files)} CSVs em {folder} (cache: {CACHE_DIR})")
    t0 = time.time()
    demos, unusable = {}, {}
    for f in files:
        d = load_demo(os.path.join(folder, f))
        if 'reason' in d:
            unusable[f] = str(d['reason'])
            print(f"  inutilizável {f}: {d['reason']}")
        else:
            demos[f] = d
    if dagger_dir:
        if not os.path.isdir(dagger_dir):
            raise SystemExit(f"Pasta DAgger não encontrada: {dagger_dir}")
        d_files = sorted(f for f in os.listdir(dagger_dir) if f.endswith('.csv'))
        if not d_files:
            raise SystemExit(f"Nenhum CSV de DAgger encontrado em {dagger_dir}")
        for f in d_files:
            d = load_demo(os.path.join(dagger_dir, f), allow_midfight=True)
            key = f"dagger/{f}"
            if 'reason' in d:
                unusable[key] = str(d['reason'])
                print(f"  inutilizável {key}: {d['reason']}")
            else:
                demos[key] = d
        print(f"  + {sum(k.startswith('dagger/') for k in demos)} arquivo(s) DAgger de {dagger_dir}")
    print(f"{len(demos)} lutas carregadas ({sum(bool(d['contaminated']) for d in demos.values())} "
          f"contaminadas) em {time.time() - t0:.0f}s")
    return demos, unusable


def train_one(arch, options, demos, unusable, out_root, device_name='cpu', force=False):
    """Treina uma combinação. Retorna a pasta de saída."""
    options.check_arch(arch)
    out_dir = train_dir(arch, options, out_root)
    metrics_path = os.path.join(out_dir, 'metrics.json')
    title = f"{arch} [{options.tag() or 'padrão'}]"
    if os.path.exists(metrics_path) and not force:
        print(f"⏭️  {title}: já treinado em {out_dir} (use --force para refazer)")
        return out_dir

    print(f"\n######## {title}")
    torch.manual_seed(options.seed)
    device = torch.device(device_name)
    train, val, test, names = build_splits(demos, options, is_temporal(arch))
    print(f"lutas treino/val/teste: {len(names['train'])}/{len(names['val'])}/{len(names['test'])} | "
          f"frames: {len(train)}/{len(val)}/{len(test)}")

    # prevalência ponderada pelos pesos de amostra, que é o que a loss enxerga
    prevalence = ((train.Y * train.weight[:, None]).sum(0) / train.weight.sum()).numpy()
    pos_weight = np.clip(((1 - prevalence) / np.maximum(prevalence, 1e-6))
                         ** options.pos_weight_power, 1.0, 30.0)
    print("pos_weight:", dict(zip(ACTION_NAMES, pos_weight.round(2).tolist())))

    model = build_network(arch, BCFeatures.num_features(options), BC_NUM_ACTIONS,
                          options.window).to(device)
    pw = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    train_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')
    val_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=options.lr, weight_decay=options.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.2, patience=3)

    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(metrics_path):  # metrics.json é o marcador de treino concluído
        os.remove(metrics_path)
    weights_path = os.path.join(out_dir, 'best.pth')

    best_f1, bad, history = -1.0, 0, []
    val_targets = val.Y.numpy()
    for epoch in range(1, options.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(train))
        total = 0.0
        for s in range(0, len(perm), options.batch_size):
            rows = perm[s:s + options.batch_size]
            x, y = train.batch(rows)
            opt.zero_grad()
            per_frame = train_loss_fn(model(x.to(device)), y.to(device)).mean(1)
            loss = (per_frame * train.weight[rows].to(device)).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        train_loss = total / len(train)

        val_logits = predict(model, val, device)
        val_loss = val_loss_fn(val_logits.to(device), val.Y.to(device)).item()
        _, tuned_f1 = tune_thresholds(torch.sigmoid(val_logits).numpy(), val_targets)
        macro = float(tuned_f1.mean())
        sched.step(val_loss)

        improved = macro > best_f1
        if improved:
            best_f1, bad = macro, 0
            torch.save(model.state_dict(), weights_path)
        else:
            bad += 1
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
                        'val_macro_f1': macro})
        print(f"época {epoch:3d}/{options.epochs} | loss treino {train_loss:.4f} val {val_loss:.4f} | "
              f"F1 val {macro:.4f}{' *' if improved else ''} | {time.time() - t0:.0f}s", flush=True)
        if bad >= options.patience:
            print(f"early stopping (sem melhora há {options.patience} épocas)")
            break

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    thresholds, _ = tune_thresholds(torch.sigmoid(predict(model, val, device)).numpy(), val_targets)
    probs, targets = torch.sigmoid(predict(model, test, device)).numpy(), test.Y.numpy()
    f1_02, f1_cal = f1_at(probs, targets, 0.2), f1_at(probs, targets, thresholds)
    heal_02, heal_frames = low_hp_cast_recall(probs, targets, test.hp, 0.2)

    print(f"\n=== TESTE ({len(names['test'])} lutas) — {title} ===")
    print(f"{'ação':8s} {'taxa real':>9s} {'taxa@0.2':>9s} {'thr cal':>7s} {'F1@0.2':>7s} {'F1@cal':>7s}")
    for i, n in enumerate(ACTION_NAMES):
        print(f"{n:8s} {targets[:, i].mean():9.3f} {(probs[:, i] > 0.2).mean():9.3f} "
              f"{thresholds[i]:7.2f} {f1_02[i]:7.3f} {f1_cal[i]:7.3f}")
    print(f"macro F1: @0.2 {f1_02.mean():.3f} | calibrado {f1_cal.mean():.3f}")
    if heal_02 is not None:
        print(f"recall de cast/cura com hp<={LOW_HP} @0.2: {heal_02:.3f} ({heal_frames} frames)")

    metrics = {
        'model': arch, 'train_options': options_dict(options), 'action_names': list(ACTION_NAMES),
        'thresholds': [round(float(t), 2) for t in thresholds],
        'pos_weight': [round(float(w), 3) for w in pos_weight],
        'test': {'f1_thr_0.2': f1_02.tolist(), 'f1_tuned': f1_cal.tolist(),
                 'true_rate': targets.mean(0).tolist(),
                 'pred_rate_thr_0.2': (probs > 0.2).mean(0).tolist(),
                 'low_hp_cast_recall_0.2': heal_02, 'low_hp_cast_frames': heal_frames},
        'history': history,
        'demos': {**names, 'unusable': unusable},
    }
    with open(metrics_path, 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(f"Pesos e metrics.json em {out_dir}")
    return out_dir


def campaign_jobs(path):
    """Combinações (arquitetura, opções) que a campanha exige, sem repetir."""
    variants, _, _ = load_campaign(path)
    jobs = []
    for v in variants:
        if v.weights == 'v2':
            jobs += [(a, v.train) for a in v.models if (a, v.train) not in jobs]
    return jobs


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument('--model', choices=list(ARCHITECTURES))
    what.add_argument('--campaign', help='JSON da campanha: treina tudo que falta')
    ap.add_argument('--force', action='store_true', help='retreina mesmo se já existir')
    ap.add_argument('--dataset', default=DATASET_DIR)
    ap.add_argument('--dagger-dir', default=DAGGER_DATASET_DIR,
                    help='pasta com CSVs gravados pelo main_dagger.py (usada quando --dagger)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default=EXPERIMENTS_DIR)
    ap.add_argument('--max-demos', type=int, default=0,
                    help='teste rápido com poucas lutas (exige --out diferente)')
    group = ap.add_argument_group('opções de treino (só com --model)')
    defaults = TrainOptions()
    for f in fields(TrainOptions):
        flag, value = '--' + f.name.replace('_', '-'), getattr(defaults, f.name)
        kwargs = {'dest': f.name, 'default': None, 'help': f"{f.metadata['help']} (padrão: {value})"}
        if isinstance(value, bool):
            kwargs['action'] = argparse.BooleanOptionalAction
        else:
            kwargs['type'] = type(value)
        group.add_argument(flag, **kwargs)
    args = ap.parse_args(argv)

    overrides = {f.name: getattr(args, f.name) for f in fields(TrainOptions)
                 if getattr(args, f.name) is not None}
    if args.campaign and overrides:
        ap.error('com --campaign as opções de treino vêm do JSON')
    if args.max_demos and os.path.abspath(args.out) == os.path.abspath(EXPERIMENTS_DIR):
        ap.error('--max-demos produz pesos incompletos: use também --out <outra pasta>')
    return args, overrides


def main():
    args, overrides = parse_args()
    jobs = (campaign_jobs(args.campaign) if args.campaign
            else [(args.model, TrainOptions(**overrides))])
    for arch, options in jobs:  # valida tudo antes de gastar horas
        options.check_arch(arch)

    pending = [(a, o) for a, o in jobs if args.force or not os.path.exists(
        os.path.join(train_dir(a, o, args.out), 'metrics.json'))]
    print(f"{len(jobs)} treino(s) pedidos, {len(pending)} a fazer")
    if not pending:
        return
    need_dagger = any(o.dagger for _, o in pending)
    demos, unusable = load_dataset(args.dataset, args.max_demos,
                                   args.dagger_dir if need_dagger else None)
    for i, (arch, options) in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}]")
        train_one(arch, options, demos, unusable, args.out, args.device, args.force)


if __name__ == '__main__':
    main()
