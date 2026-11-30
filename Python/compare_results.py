"""Compara as variantes testadas.

Uso (de dentro de Python/):
    python compare_results.py --campaign           # só lutas da campanha atual (início salvo)
    python compare_results.py                      # todo o histórico (all_model_tests.csv)
    python compare_results.py --baseline CNN_V2_T20
    python compare_results.py --since 2026-11-30   # só lutas a partir de uma data
    python compare_results.py --offline            # métricas de teste de cada treino

Sem --baseline, cada variante é comparada com <MODELO>_V2_T20 do mesmo modelo.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from Src.BCConfig import ACTION_NAMES, DEFAULT_CAMPAIGN, EXPERIMENTS_DIR, read_campaign_start
from Src.config import PROJECT_ROOT

RESULTS_CSV = os.path.join(PROJECT_ROOT, 'all_model_tests.csv')


def wilson(wins, n, z=1.96):
    """Intervalo de confiança de 95% para a taxa de vitória (bom com n pequeno)."""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_diff(a, b, rounds=5000, seed=0):
    """IC 95% de mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    da = rng.choice(a, (rounds, len(a))).mean(1)
    db = rng.choice(b, (rounds, len(b))).mean(1)
    return np.percentile(da - db, [2.5, 97.5])


def default_baseline(label):
    if label.startswith('ENS-'):
        return None  # ensembles: use --baseline
    for arch in ('MLP_TEMPORAL', 'CNN', 'MLP', 'GRU'):  # MLP_TEMPORAL antes de MLP
        if label == arch or label.startswith(arch + '_'):
            return f"{arch}_V2_T20"
    return None


def results_table(df, baseline=None):
    rows = []
    for label, g in df.groupby('Model'):
        wins, n = int((g.Result == 'WIN').sum()), len(g)
        low, high = wilson(wins, n)
        row = {'variante': label, 'lutas': n, 'vitórias': wins,
               'vit%': 100 * wins / n, 'IC95 vit%': f"[{100 * low:.0f}, {100 * high:.0f}]",
               'dano': g.Damage_Dealt.mean(), 'sobrev_s': g.Survival_Time_Sec.mean(),
               'vs': '', 'Δdano': np.nan, 'IC95 Δdano': ''}
        ref = baseline or default_baseline(label)
        ref_rows = df[df.Model == ref] if ref else df.iloc[0:0]
        if ref != label and len(ref_rows):
            a, b = g.Damage_Dealt.to_numpy(), ref_rows.Damage_Dealt.to_numpy()
            lo, hi = bootstrap_diff(a, b)
            mark = ' *' if lo > 0 or hi < 0 else ''
            row.update({'vs': ref, 'Δdano': a.mean() - b.mean(),
                        'IC95 Δdano': f"[{lo:.0f}, {hi:.0f}]{mark}"})
        rows.append(row)
    return pd.DataFrame(rows).sort_values('dano', ascending=False)


def offline_table(root=EXPERIMENTS_DIR):
    rows = []
    for folder, _, files in os.walk(root):
        if 'metrics.json' not in files:
            continue
        with open(os.path.join(folder, 'metrics.json'), encoding='utf-8') as f:
            m = json.load(f)
        parent = os.path.relpath(os.path.dirname(folder), root)
        test = m['test']
        rows.append({'treino': 'padrão' if parent == '.' else parent, 'modelo': m['model'],
                     'F1@0.2': np.mean(test['f1_thr_0.2']), 'F1 cal': np.mean(test['f1_tuned']),
                     'recall cura hp<=2': test.get('low_hp_cast_recall_0.2'),
                     **{f"F1 {a}": test['f1_thr_0.2'][ACTION_NAMES.index(a)]
                        for a in ('dash', 'up', 'down')}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--baseline', help='compara todas as variantes com esta')
    period = ap.add_mutually_exclusive_group()
    period.add_argument('--since', help='considera só lutas a partir desta data (AAAA-MM-DD)')
    period.add_argument('--campaign', nargs='?', const=DEFAULT_CAMPAIGN, metavar='ARQUIVO',
                        help='considera só lutas desde o início salvo da campanha '
                             '(padrão: campaign.json)')
    ap.add_argument('--offline', action='store_true')
    args = ap.parse_args()
    if args.campaign:
        args.since = read_campaign_start(args.campaign)
        if args.since is None:
            raise SystemExit(f"{args.campaign} ainda não foi iniciada com main_tests.py")
        print(f"Lutas desde o início da campanha: {args.since}\n")
    pd.set_option('display.width', 200)

    if args.offline:
        table = offline_table()
        if table.empty:
            print(f"Nenhum metrics.json em {EXPERIMENTS_DIR}")
            return
        print(table.sort_values(['modelo', 'F1@0.2']).to_string(index=False, float_format='%.3f'))
        print("\nF1 offline NÃO previu o desempenho no jogo neste projeto: use só para achar "
              "treinos quebrados.")
        return

    df = pd.read_csv(RESULTS_CSV, index_col=False)
    df = df[df.Result.isin(['WIN', 'LOSS'])]
    if args.since:
        df = df[df.Timestamp >= args.since]
    if args.baseline and args.baseline not in set(df.Model):
        raise SystemExit(f"baseline {args.baseline!r} não tem lutas no CSV")
    if df.empty:
        raise SystemExit('nenhuma luta no filtro')
    print(results_table(df, args.baseline).to_string(index=False, float_format='%.1f'))
    print("\n* = intervalo de 95% da diferença de dano não inclui zero.")
    print("Testando muitas variantes, a melhor pode estar na frente por sorte (e alguns '*' surgem "
          "ao acaso).\nAntes de concluir, rode de novo só a vencedora contra a referência.")


if __name__ == '__main__':
    main()
