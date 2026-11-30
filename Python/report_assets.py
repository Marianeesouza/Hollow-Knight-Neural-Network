"""Gera as tabelas, figuras e números do relatório (pasta report/) e o .zip para o Overleaf.

Uso (de dentro de Python/):
    python report_assets.py                         # tudo, com a campanha de campaign.json
    python report_assets.py --campaign outra.json
    python report_assets.py --no-zip

Gera em report/:
    campanha_resultados.tex   tabela de resultados da campanha (\\input no Main.tex)
    campanha_numeros.tex      números da campanha como comandos LaTeX (\\CampCombates etc.)
    fase2_campanha_dano.png   figura de dano por variante (só quando há lutas)
    fase2_dano_por_variante.png, fase2_taxas_acao.png   figuras fixas da Fase 2

Antes da campanha, a tabela sai com [A PREENCHER] e o relatório compila do mesmo jeito.
Veja report/README.md.
"""
import argparse
import glob
import json
import os
import zipfile

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from compare_results import RESULTS_CSV, wilson  # noqa: E402
from Src.BCConfig import DEFAULT_CAMPAIGN, load_campaign, read_campaign_start  # noqa: E402
from Src.config import DATASET_DIR, PROJECT_ROOT  # noqa: E402

REPORT_DIR = os.path.join(PROJECT_ROOT, 'report')
ZIP_PATH = os.path.join(PROJECT_ROOT, 'Relatório_Redes_Neurais_Fase2.zip')
TEST_RUNS = os.path.join(PROJECT_ROOT, 'dataset', 'test_runs')
ZIP_SKIP = {'README.md'}

# Dados que entraram no texto da Fase 2 (combates até 07/11/2026): as figuras fixas
# usam o mesmo recorte, para continuarem batendo com as tabelas do relatório.
PHASE2_UNTIL = '2026-11-08'
PHASE2_UNTIL_EPOCH = 1795000000  # demo_<epoch>_... de dataset/test_runs

# paleta categórica validada (claro); texto e grade em tons neutros
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
ACTIONS = ['dash', 'jump', 'cast', 'attack', 'left', 'right', 'up', 'down']
ACTION_LABELS = ['Dash', 'Pulo (A)', 'Cast/cura (B)', 'Ataque (X)', 'Esquerda', 'Direita', 'Cima', 'Baixo']
BOOTSTRAP_ROUNDS, SEED = 5000, 0


def style():
    plt.rcParams.update({
        'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED,
        'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.spines.top': False, 'axes.spines.right': False})


# ----------------------------------------------------------------------------- estatística

def mean_ci(values, rng):
    """Média e IC 95% por bootstrap."""
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (BOOTSTRAP_ROUNDS, len(values))).mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return values.mean(), low, high


def diff_ci(a, b, rng):
    """mean(a) - mean(b) e IC 95% por bootstrap."""
    da = rng.choice(np.asarray(a, float), (BOOTSTRAP_ROUNDS, len(a))).mean(1)
    db = rng.choice(np.asarray(b, float), (BOOTSTRAP_ROUNDS, len(b))).mean(1)
    low, high = np.percentile(da - db, [2.5, 97.5])
    return float(np.mean(a) - np.mean(b)), low, high


def load_results(csv_path=RESULTS_CSV):
    df = pd.read_csv(csv_path, index_col=False)
    return df[df.Result.isin(['WIN', 'LOSS'])]


def campaign_table(df, variants, notes, since):
    """Uma linha por variante, na ordem da campanha. A primeira é a referência."""
    rng = np.random.default_rng(SEED)
    df = df[df.Timestamp >= since] if since else df.iloc[0:0]
    ref = df[df.Model == variants[0]]
    rows = []
    for i, label in enumerate(variants):
        g = df[df.Model == label]
        row = {'label': label, 'note': notes.get(label, label), 'is_ref': i == 0, 'n': len(g)}
        if len(g):
            wins = int((g.Result == 'WIN').sum())
            low, high = wilson(wins, len(g))
            mean, dlow, dhigh = mean_ci(g.Damage_Dealt, rng)
            row.update(wins=wins, win_low=low, win_high=high, dmg=mean, dmg_low=dlow,
                       dmg_high=dhigh, surv=g.Survival_Time_Sec.mean())
            if i and len(ref):
                row.update(zip(('delta', 'delta_low', 'delta_high'),
                               diff_ci(g.Damage_Dealt, ref.Damage_Dealt, rng)))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- LaTeX

def tex_escape(text):
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('_', r'\_'),
                 ('#', r'\#'), ('$', r'\$'), ('{', r'\{'), ('}', r'\}')):
        text = text.replace(a, b)
    return text


def num(value, decimals=0):
    """1234.5 -> '1\\,234,5' no padrão brasileiro."""
    text = f"{value:,.{decimals}f}".replace(',', 'X').replace('.', ',').replace('X', r'\,')
    return text.replace('-', '$-$') if value < 0 else text


def display_name(row):
    """Nome da variante para tabela/figura; marca a referência sem repetir a palavra."""
    note = row['note']
    if row['is_ref'] and 'referência' not in note.lower():
        note += ' (referência)'
    return note


def campaign_tex(rows, since, fights):
    fill = r'\apreencher{}'
    lines = [
        '% Gerado por Python/report_assets.py: não edite à mão (será sobrescrito).',
        r'\begin{table}[htbp]', r'\centering',
        r'\caption{Resultados da campanha' + (f' (combates a partir de {tex_escape(since)})' if since else '')
        + r'. Dano médio e diferença para a referência com IC 95\% (\textit{bootstrap}); '
        r'vitórias com IC 95\% de Wilson. $*$: o intervalo da diferença não inclui zero.}',
        r'\label{tab:f2campanharesultados}',
        r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lrcccr}', r'\toprule',
        r'Variante & Combates & Vitórias [IC 95\%] & Dano médio [IC 95\%] & '
        r'$\Delta$ dano vs.\ referência [IC 95\%] & Sobrev.\ (s) \\', r'\midrule']
    for r in rows:
        name = tex_escape(display_name(r))
        if not r['n']:
            lines.append(f"{name} & {fill} & {fill} & {fill} & {'---' if r['is_ref'] else fill} & {fill} \\\\")
            continue
        n = f"{r['n']}" + ('' if r['n'] >= fights else f"/{fights}")
        wins = f"{r['wins']} ({num(100 * r['wins'] / r['n'])}\\%) [{num(100 * r['win_low'])}, {num(100 * r['win_high'])}]"
        dmg = f"{num(r['dmg'])} [{num(r['dmg_low'])}, {num(r['dmg_high'])}]"
        if r['is_ref']:
            delta = '---'
        elif 'delta' in r:
            star = '$*$' if r['delta_low'] > 0 or r['delta_high'] < 0 else ''
            sign = '+' if r['delta'] >= 0 else ''
            delta = f"{sign}{num(r['delta'])} [{num(r['delta_low'])}, {num(r['delta_high'])}]{star}"
        else:
            delta = fill
        lines.append(f"{name} & {n} & {wins} & {dmg} & {delta} & {num(r['surv'], 1)} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}%', '}', r'\end{table}', '']
    return '\n'.join(lines)


def numbers_tex(rows, since):
    """Comandos LaTeX para usar no texto; com [A PREENCHER] enquanto não houver lutas."""
    done = [r for r in rows if r['n']]
    fill = r'\apreencher{campanha}'
    total = sum(r['n'] for r in rows)
    best = max((r for r in done if not r['is_ref']), key=lambda r: r['dmg'], default=None)
    ref = rows[0] if rows[0]['n'] else None
    value = lambda cond, text: text if cond else fill  # noqa: E731
    defs = {
        'CampInicio': value(since, tex_escape(since or '')),
        'CampCombates': value(total, str(total)),
        'CampVariantes': str(len(rows)),
        'CampRefVitorias': value(ref, f"{ref['wins']} de {ref['n']}" if ref else ''),
        'CampRefDano': value(ref, num(ref['dmg']) if ref else ''),
        'CampMelhorVariante': value(best, tex_escape(best['note']) if best else ''),
        'CampMelhorDano': value(best, num(best['dmg']) if best else ''),
        'CampMelhorDelta': value(best and 'delta' in best,
                                 f"{'+' if best and best.get('delta', 0) >= 0 else ''}{num(best['delta'])}"
                                 if best and 'delta' in best else ''),
    }
    lines = ['% Gerado por Python/report_assets.py: não edite à mão (será sobrescrito).',
             '% Uso no texto: \\CampCombates{}, \\CampMelhorVariante{} etc.']
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in defs.items()]
    return '\n'.join(lines) + '\n'


# ----------------------------------------------------------------------------- figuras

def campaign_figure(rows, path):
    """Dano médio por variante com IC 95%; linha tracejada = média da referência."""
    done = [r for r in rows if r['n']]
    if os.path.exists(path):
        os.remove(path)  # figura antiga não pode sobrar quando os dados somem
    if not done:
        return False
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    style()
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(done) + 1.2), dpi=200)
    y = np.arange(len(done))[::-1]
    for yi, r in zip(y, done):
        color = SERIES[0] if r['is_ref'] else SERIES[2]
        ax.errorbar(r['dmg'], yi, xerr=[[r['dmg'] - r['dmg_low']], [r['dmg_high'] - r['dmg']]],
                    fmt='o', color=color, ecolor=color, elinewidth=1.6, capsize=3, markersize=7, zorder=3)
        ax.text(r['dmg_high'] + 12, yi, f"{r['dmg']:.0f}  ({r['wins']}/{r['n']} vitórias)",
                va='center', fontsize=8, color=INK)
    if done[0]['is_ref']:
        ax.axvline(done[0]['dmg'], color=SERIES[0], lw=1, ls='--', zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([display_name(r) for r in done], fontsize=8)
    ax.set_xlabel('Dano médio na chefe (900 = vitória), IC 95%')
    ax.set_xlim(0, 1100)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def phase2_damage_figure(df, path):
    """Figura fixa da Fase 2: dano por arquitetura e configuração (até 07/11/2026)."""
    rng = np.random.default_rng(SEED)
    df = df[df.Timestamp < PHASE2_UNTIL]
    archs = [('MLP', 'MLP'), ('MLP_TEMPORAL', 'MLP com Janela\nTemporal'), ('CNN', 'CNN 1-D'), ('GRU', 'GRU')]
    configs = [('', 'v1 (Kaggle), limiar 0,2'), ('_V2', 'v2, limiar calibrado'),
               ('_V2_T20', 'v2, limiar 0,2'), ('_V2_T20_RC_DB', 'v2, limiar 0,2 + RC + DB')]
    style()
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    width = 0.2
    # mesma ordem de sorteio (arquitetura -> configuração) usada nas tabelas do texto
    table = {(a, suffix): mean_ci(df[df.Model == a + suffix].Damage_Dealt, rng)
             for a, _ in archs for suffix, _ in configs}
    for j, (suffix, label) in enumerate(configs):
        stats = [table[(a, suffix)] for a, _ in archs]
        means = [s[0] for s in stats]
        x = np.arange(len(archs)) + (j - 1.5) * width
        ax.bar(x, means, width=width - 0.03, color=SERIES[j], label=label, zorder=3)
        ax.errorbar(x, means, yerr=[[m - s[1] for m, s in zip(means, stats)],
                                    [s[2] - m for m, s in zip(means, stats)]],
                    fmt='none', ecolor=INK, elinewidth=0.8, capsize=2, zorder=4)
    ax.set_xticks(np.arange(len(archs)))
    ax.set_xticklabels([n for _, n in archs])
    ax.set_ylabel('Dano médio na chefe (900 = vitória)')
    ax.set_ylim(0, 900)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0),
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return table


def _human_rates():
    rows = []
    for f in glob.glob(os.path.join(DATASET_DIR, '*.csv')):
        if int(os.path.basename(f).split('_')[1]) >= PHASE2_UNTIL_EPOCH:
            continue  # demos gravados depois da Fase 2 não mudam esta figura
        g = pd.read_csv(f, usecols=['gp_axis_left_x', 'gp_axis_left_y', 'gp_trigger_right',
                                    'gp_btn_a', 'gp_btn_b', 'gp_btn_x'])
        x, y = g.gp_axis_left_x, g.gp_axis_left_y
        rows.append(np.stack([g.gp_trigger_right > .5, g.gp_btn_a > .5, g.gp_btn_b > .5,
                              g.gp_btn_x > .5, x < -.5, x > .5, y > .5, y < -.5], 1))
    return np.concatenate(rows).mean(0) * 100


def _bot_rates(folders):
    frames = [pd.read_csv(f, usecols=['pred_' + a for a in ACTIONS])
              for folder in folders for f in glob.glob(os.path.join(TEST_RUNS, folder, '*.csv'))
              if int(os.path.basename(f).split('_')[1]) < PHASE2_UNTIL_EPOCH]
    return pd.concat(frames).mean().values * 100


def phase2_actions_figure(path):
    """Figura fixa da Fase 2: taxa de cada ação, humano x agentes (até 07/11/2026)."""
    archs = ['mlp', 'mlp_temporal', 'cnn', 'gru']
    series = [(_human_rates(), 'Jogador humano (200 demonstrações)'),
              (_bot_rates(archs), 'Agente v1, limiar 0,2'),
              (_bot_rates([a + '_v2_t20' for a in archs]), 'Agente v2, limiar 0,2')]
    style()
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    width = 0.26
    for j, (values, label) in enumerate(series):
        ax.bar(np.arange(len(ACTIONS)) + (j - 1) * width, values, width=width - 0.03,
               color=SERIES[j], label=label, zorder=3)
    ax.set_xticks(np.arange(len(ACTIONS)))
    ax.set_xticklabels(ACTION_LABELS, fontsize=8)
    ax.set_ylabel('% dos quadros com a ação ativa')
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0),
              handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def campaign_notes(path):
    """{nome da variante: descrição} a partir do campo "note" do JSON (ou o próprio nome)."""
    variants, _, _ = load_campaign(path)
    with open(path, encoding='utf-8') as f:
        raw = [v for v in json.load(f)['variants'] if v.get('enabled', True)]
    return [v.label for v in variants], {v.label: r.get('note', v.label) for v, r in zip(variants, raw)}


def build_zip(report_dir=REPORT_DIR, zip_path=ZIP_PATH):
    target = os.path.abspath(zip_path)
    # lista antes de abrir o zip: ele pode estar dentro da própria pasta
    names = [n for n in sorted(os.listdir(report_dir))
             if n not in ZIP_SKIP and os.path.isfile(os.path.join(report_dir, n))
             and os.path.abspath(os.path.join(report_dir, n)) != target]
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(os.path.join(report_dir, name), name)
    return zip_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--campaign', default=DEFAULT_CAMPAIGN)
    ap.add_argument('--no-zip', action='store_true')
    ap.add_argument('--results', default=RESULTS_CSV, help=argparse.SUPPRESS)  # testes
    ap.add_argument('--out', default=REPORT_DIR, help=argparse.SUPPRESS)  # testes
    args = ap.parse_args()
    out = args.out

    labels, notes = campaign_notes(args.campaign)
    _, fights, _ = load_campaign(args.campaign)
    since = read_campaign_start(args.campaign)
    df = load_results(args.results)
    rows = campaign_table(df, labels, notes, since)

    with open(os.path.join(out, 'campanha_resultados.tex'), 'w', encoding='utf-8') as f:
        f.write(campaign_tex(rows, since, fights))
    with open(os.path.join(out, 'campanha_numeros.tex'), 'w', encoding='utf-8') as f:
        f.write(numbers_tex(rows, since))
    has_fig = campaign_figure(rows, os.path.join(out, 'fase2_campanha_dano.png'))
    phase2_damage_figure(df, os.path.join(out, 'fase2_dano_por_variante.png'))
    phase2_actions_figure(os.path.join(out, 'fase2_taxas_acao.png'))

    print(f"Campanha: {args.campaign}")
    print(f"Início: {since or 'ainda não iniciada'}")
    for r in rows:
        status = (f"{r['n']} combates, {r['wins']} vitórias, dano {r['dmg']:.0f}"
                  + (f", Δ {r['delta']:+.0f} [{r['delta_low']:.0f}, {r['delta_high']:.0f}]" if 'delta' in r else '')
                  if r['n'] else 'sem combates')
        print(f"  {'*' if r['is_ref'] else ' '} {display_name(r)}: {status}")
    print(f"\nGerados em {out}: campanha_resultados.tex, campanha_numeros.tex, "
          f"{'fase2_campanha_dano.png, ' if has_fig else ''}fase2_dano_por_variante.png, fase2_taxas_acao.png")
    if not args.no_zip:
        zip_path = ZIP_PATH if out == REPORT_DIR else os.path.join(out, 'relatorio.zip')
        print(f"Zip para o Overleaf: {build_zip(out, zip_path)}")
    missing = sum(r['n'] < fights for r in rows)
    if since and missing:
        print(f"\nAtenção: {missing} variante(s) com menos de {fights} combates; a tabela mostra n/{fights}.")


if __name__ == '__main__':
    main()
