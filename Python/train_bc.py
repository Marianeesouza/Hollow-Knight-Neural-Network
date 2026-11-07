"""Treino local (CPU) de Behavior Cloning, com as correções apontadas na análise dos demos.

Uso (de dentro de Python/):
    python train_bc.py --model CNN
    python train_bc.py --model MLP --epochs 60 --pos-weight-power 0.5
    python train_bc.py --model GRU --epochs 20 --batch-size 512

Diferenças em relação ao notebook do Kaggle:
  * split treino/validação/teste POR LUTA; o checkpoint é escolhido na validação e o teste
    só é lido no final;
  * descarta demos contaminados (bossMaxHp != 900 ou luta começando com o boss já machucado);
  * janelas não atravessam pausas (gap > --max-gap segundos) nem fronteiras entre lutas, e o
    começo de cada trecho repete o 1º frame, igual ao bot em main_tests.py;
  * BCEWithLogits com pos_weight por ação (--pos-weight-power 0 desliga);
  * threshold calibrado POR AÇÃO na validação (maximiza F1); o relatório compara 0.2 / 0.5 / calibrado;
  * janelas montadas por índice (sem materializar o tensor 3D inteiro).

Saída em Checkpoints/BC_v2/<modelo>/: pesos .pth, metrics.json (inclui thresholds por ação e
quais lutas foram treino/val/teste). Os pesos em BC_weights/ não são tocados.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from Src.config import (CHECKPOINTS_DIR, DATASET_DIR, PROJECT_ROOT, CHAVES_TREINO,
                        BC_NUM_FEATURES, BC_NUM_ACTIONS, BC_NUM_FRAMES)
from Src.Data.DataHandler import DataHandler
from Src.Models.MLP_HollowKnight import MLP_HollowKnight
from Src.Models.MLP_Temporal import MLP_Temporal
from Src.Models.CNN_HollowKnight import CNN_HollowKnight
from Src.Models.GRU_HollowKnight import GRU_HollowKnight

CACHE_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'training_export', 'local_cache')
ACTION_NAMES = ['dash', 'jump', 'cast', 'attack', 'left', 'right', 'up', 'down']
THRESHOLD_GRID = np.arange(0.05, 0.91, 0.01)

# dropout igual ao do notebook do Kaggle
MODELS = {
    'MLP': lambda F, A, W: MLP_HollowKnight(F, A, taxa_dropout=0.25),
    'MLP_TEMPORAL': lambda F, A, W: MLP_Temporal(F, A, W, taxa_dropout=0.4),
    'CNN': lambda F, A, W: CNN_HollowKnight(F, A, W, taxa_dropout=0.3),
    'GRU': lambda F, A, W: GRU_HollowKnight(F, A, W, taxa_dropout=0.3),
}


# ----------------------------------------------------------------------------- dados

def process_csv(path, max_gap):
    """CSV -> dict(X, Y, start, reason). `reason` != None quando o demo é descartado."""
    df = pd.read_csv(path).fillna(0)
    if df.bossMaxHp.iloc[0] != 900 or df.bossHp.iloc[0] < df.bossMaxHp.iloc[0]:
        return {'reason': f'boss {df.bossHp.iloc[0]:.0f}/{df.bossMaxHp.iloc[0]:.0f} no início'}

    x_gp, y_gp = df.gp_axis_left_x.values, df.gp_axis_left_y.values
    Y = np.stack([df.gp_trigger_right.values, df.gp_btn_a.values, df.gp_btn_b.values,
                  df.gp_btn_x.values, x_gp < -0.5, x_gp > 0.5, y_gp > 0.5, y_gp < -0.5],
                 axis=1).astype(np.float32)  # mesma ordem do notebook / main_tests.py

    X = np.array([DataHandler.treat_data(r) for r in df[CHAVES_TREINO].to_dict('records')],
                 dtype=np.float32)
    if X.shape[1] != BC_NUM_FEATURES:
        return {'reason': f'{X.shape[1]} features (esperado {BC_NUM_FEATURES})'}

    # início de cada trecho contínuo (pausas longas quebram a janela)
    ts = df.timestamp.values
    new_seg = np.r_[True, np.diff(ts) > max_gap]
    start = np.maximum.accumulate(np.where(new_seg, np.arange(len(ts)), 0)).astype(np.int32)
    return {'X': X, 'Y': Y, 'start': start, 'reason': None}


def load_demo(path, max_gap):
    """Usa cache por CSV (os .npz só são refeitos se o CSV mudou ou --max-gap mudou)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = f"{os.path.basename(path)}.{os.path.getsize(path)}.{int(os.path.getmtime(path))}.g{max_gap}.npz"
    cache = os.path.join(CACHE_DIR, key)
    if os.path.exists(cache):
        with np.load(cache, allow_pickle=False) as z:
            if 'reason' in z:
                return {'reason': str(z['reason'])}
            return {'X': z['X'], 'Y': z['Y'], 'start': z['start'], 'reason': None}
    demo = process_csv(path, max_gap)
    if demo['reason']:
        np.savez(cache, reason=np.array(demo['reason']))
    else:
        np.savez(cache, X=demo['X'], Y=demo['Y'], start=demo['start'])
    return demo


def concat(demos):
    """Concatena demos; `start` vira índice global."""
    X = np.concatenate([d['X'] for d in demos])
    Y = np.concatenate([d['Y'] for d in demos])
    offs = np.cumsum([0] + [len(d['X']) for d in demos[:-1]])
    start = np.concatenate([d['start'] + o for d, o in zip(demos, offs)])
    return torch.from_numpy(X), torch.from_numpy(Y), start


def window_index(start, window):
    """(N, W) com os índices dos frames de cada janela; antes do início do trecho repete o 1º frame."""
    base = np.arange(len(start))[:, None] + np.arange(-window + 1, 1)[None, :]
    return torch.from_numpy(np.maximum(base, start[:, None]).astype(np.int64))


class Split:
    def __init__(self, demos, window, temporal):
        self.X, self.Y, start = concat(demos)
        self.idx = window_index(start, window) if temporal else None

    def __len__(self):
        return len(self.Y)

    def batch(self, rows):
        if self.idx is None:
            return self.X[rows], self.Y[rows]
        return self.X[self.idx[rows]], self.Y[rows]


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


@torch.no_grad()
def predict(model, split, device, chunk=4096):
    """Logits (N, 8) do split inteiro."""
    model.eval()
    logits = []
    for s in range(0, len(split), chunk):
        rows = torch.arange(s, min(s + chunk, len(split)))
        x, _ = split.batch(rows)
        logits.append(model(x.to(device)).cpu())
    return torch.cat(logits)


# ----------------------------------------------------------------------------- treino

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='CNN', choices=list(MODELS))
    ap.add_argument('--dataset', default=DATASET_DIR)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=8, help='épocas sem melhora do F1 de validação')
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--pos-weight-power', type=float, default=0.5,
                    help='pos_weight = ((1-p)/p)**power, p = taxa da ação no treino; 0 desliga')
    ap.add_argument('--pos-weight-max', type=float, default=30.0)
    ap.add_argument('--val-frac', type=float, default=0.15)
    ap.add_argument('--test-frac', type=float, default=0.15)
    ap.add_argument('--max-gap', type=float, default=0.5, help='pausa (s) que quebra a janela')
    ap.add_argument('--max-demos', type=int, default=0, help='limita nº de lutas (teste rápido)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default=os.path.join(CHECKPOINTS_DIR, 'BC_v2'))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    window = BC_NUM_FRAMES
    temporal = args.model != 'MLP'

    # --- dados -------------------------------------------------------------------
    files = sorted(f for f in os.listdir(args.dataset) if f.endswith('.csv'))
    if args.max_demos:
        files = files[:args.max_demos]
    print(f"{len(files)} CSVs em {args.dataset} (cache: {CACHE_DIR})")
    t0 = time.time()
    demos, dropped = {}, {}
    for f in files:
        d = load_demo(os.path.join(args.dataset, f), args.max_gap)
        if d['reason']:
            dropped[f] = d['reason']
        else:
            demos[f] = d
    print(f"{len(demos)} lutas usadas, {len(dropped)} descartadas ({time.time() - t0:.0f}s)")
    for f, why in dropped.items():
        print(f"  descartada {f}: {why}")

    names = sorted(demos)
    order = rng.permutation(len(names))
    n_test = max(1, round(len(names) * args.test_frac))
    n_val = max(1, round(len(names) * args.val_frac))
    pick = lambda sl: [names[i] for i in order[sl]]
    test_n, val_n, train_n = pick(slice(0, n_test)), pick(slice(n_test, n_test + n_val)), pick(slice(n_test + n_val, None))

    mk = lambda ns: Split([demos[n] for n in ns], window, temporal)
    train, val, test = mk(train_n), mk(val_n), mk(test_n)
    print(f"lutas treino/val/teste: {len(train_n)}/{len(val_n)}/{len(test_n)} | "
          f"frames: {len(train)}/{len(val)}/{len(test)}")

    prevalence = train.Y.mean(0).numpy()
    pos_weight = np.clip(((1 - prevalence) / np.maximum(prevalence, 1e-6)) ** args.pos_weight_power,
                         1.0, args.pos_weight_max)
    print("taxa no treino :", dict(zip(ACTION_NAMES, prevalence.round(3).tolist())))
    print("pos_weight     :", dict(zip(ACTION_NAMES, pos_weight.round(2).tolist())))

    # --- modelo ------------------------------------------------------------------
    model = MODELS[args.model](BC_NUM_FEATURES, BC_NUM_ACTIONS, window).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.2, patience=3)

    out_dir = os.path.join(args.out, args.model.lower())
    os.makedirs(out_dir, exist_ok=True)
    weights_path = os.path.join(out_dir, 'best.pth')

    best_f1, bad, history = -1.0, 0, []
    val_targets = val.Y.numpy()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(train))
        total = 0.0
        for s in range(0, len(perm), args.batch_size):
            x, y = train.batch(perm[s:s + args.batch_size])
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        train_loss = total / len(train)

        val_logits = predict(model, val, device)
        val_loss = loss_fn(val_logits.to(device), val.Y.to(device)).item()
        val_probs = torch.sigmoid(val_logits).numpy()
        _, tuned_f1 = tune_thresholds(val_probs, val_targets)
        macro = float(tuned_f1.mean())
        sched.step(val_loss)

        improved = macro > best_f1
        if improved:
            best_f1, bad = macro, 0
            torch.save(model.state_dict(), weights_path)
        else:
            bad += 1
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, 'val_macro_f1': macro})
        print(f"época {epoch:3d}/{args.epochs} | loss treino {train_loss:.4f} val {val_loss:.4f} | "
              f"F1 val (thr calibrado) {macro:.4f}{' *' if improved else ''} | {time.time() - t0:.0f}s")
        if bad >= args.patience:
            print(f"early stopping (sem melhora há {args.patience} épocas)")
            break

    # --- avaliação final ---------------------------------------------------------
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    thresholds, _ = tune_thresholds(torch.sigmoid(predict(model, val, device)).numpy(), val_targets)
    test_probs, test_targets = torch.sigmoid(predict(model, test, device)).numpy(), test.Y.numpy()
    f1_02, f1_05 = f1_at(test_probs, test_targets, 0.2), f1_at(test_probs, test_targets, 0.5)
    f1_tuned = f1_at(test_probs, test_targets, thresholds)
    pred_rate = (test_probs > thresholds).mean(0)

    print(f"\n=== TESTE ({len(test_n)} lutas, nunca usadas para escolher nada) — {args.model} ===")
    print(f"{'ação':8s} {'taxa real':>9s} {'taxa prev.':>10s} {'thr':>5s} {'F1@0.2':>7s} {'F1@0.5':>7s} {'F1@cal':>7s}")
    for i, n in enumerate(ACTION_NAMES):
        print(f"{n:8s} {test_targets[:, i].mean():9.3f} {pred_rate[i]:10.3f} {thresholds[i]:5.2f} "
              f"{f1_02[i]:7.3f} {f1_05[i]:7.3f} {f1_tuned[i]:7.3f}")
    print(f"{'macro':8s} {'':9s} {'':10s} {'':5s} {f1_02.mean():7.3f} {f1_05.mean():7.3f} {f1_tuned.mean():7.3f}")

    metrics = {
        'args': vars(args), 'model': args.model, 'action_names': ACTION_NAMES,
        'thresholds': [round(float(t), 2) for t in thresholds],
        'pos_weight': [round(float(w), 3) for w in pos_weight],
        'test': {'f1_thr_0.2': f1_02.tolist(), 'f1_thr_0.5': f1_05.tolist(), 'f1_tuned': f1_tuned.tolist(),
                 'true_rate': test_targets.mean(0).tolist(), 'pred_rate_tuned': pred_rate.tolist()},
        'history': history,
        'demos': {'train': train_n, 'val': val_n, 'test': test_n, 'dropped': dropped},
    }
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(f"\nPesos e metrics.json em {out_dir}")


if __name__ == '__main__':
    main()
