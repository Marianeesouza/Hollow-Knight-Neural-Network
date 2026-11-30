"""Geração das tabelas/figuras do relatório a partir de uma campanha simulada."""
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

pytest.importorskip('matplotlib')
import report_assets as ra  # noqa: E402
from Src.BCConfig import write_campaign_start  # noqa: E402

PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _campaign(tmp_path, started=None):
    path = tmp_path / 'c.json'
    path.write_text(json.dumps({'fights_per_variant': 4, 'block_size': 2, 'variants': [
        {'model': 'CNN', 'note': 'Referência'},
        {'model': 'CNN', 'bot': {'resolve_conflicts': True}, 'note': 'Conflitos & 50% _x_'},
        {'model': 'CNN', 'bot': {'ema': 0.5}, 'note': 'Sem dados'},
        {'model': 'GRU', 'enabled': False, 'note': 'desligada'},
    ]}), encoding='utf-8')
    if started:
        write_campaign_start(str(path), ['CNN_V2_T20', 'CNN_V2_T20_RC', 'CNN_V2_T20_EMA50'], started)
    return str(path)


def _results(tmp_path):
    rows = ['Timestamp,Model,Result,Survival_Time_Sec,Damage_Dealt',
            '2026-11-30 10:00,CNN_V2_T20,WIN,90,900']  # antes do início: não conta
    for i, (dmg, res) in enumerate([(500, 'LOSS'), (600, 'LOSS'), (900, 'WIN'), (400, 'LOSS')]):
        rows.append(f'2026-12-01 1{i}:00,CNN_V2_T20,{res},80,{dmg}')
    for i, dmg in enumerate([800, 850, 900]):  # só 3 de 4
        rows.append(f'2026-12-01 1{i}:30,CNN_V2_T20_RC,{"WIN" if dmg == 900 else "LOSS"},95,{dmg}')
    rows.append('2026-12-01 15:00,CNN_V2_T20_RC,ABORT,10,0')  # resultado inválido: ignorado
    path = tmp_path / 'r.csv'
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    return str(path)


def test_tabela_e_numeros_com_campanha_parcial(tmp_path):
    labels, notes = ra.campaign_notes(_campaign(tmp_path))
    assert labels == ['CNN_V2_T20', 'CNN_V2_T20_RC', 'CNN_V2_T20_EMA50']
    rows = ra.campaign_table(ra.load_results(_results(tmp_path)), labels, notes, '2026-12-01 00:00')
    ref, rc, empty = rows
    assert (ref['n'], ref['wins'], ref['dmg']) == (4, 1, 600)  # a luta de 30/11 ficou de fora
    assert (rc['n'], rc['wins']) == (3, 1) and np.isclose(rc['delta'], 850 - 600)
    assert empty['n'] == 0

    tex = ra.campaign_tex(rows, '2026-12-01 00:00', fights=4)
    assert 'Referência &' in tex and '(referência) (referência)' not in tex
    assert r'Conflitos \& 50\% \_x\_' in tex  # caracteres especiais escapados
    assert '3/4' in tex  # variante incompleta
    assert r'+250 [' in tex
    assert tex.count(r'\apreencher{}') == 5  # só a variante sem dados

    numbers = ra.numbers_tex(rows, '2026-12-01 00:00')
    assert r'\newcommand{\CampCombates}{7}' in numbers
    assert r'\newcommand{\CampRefVitorias}{1 de 4}' in numbers
    assert r'\newcommand{\CampMelhorVariante}{Conflitos \& 50\% \_x\_}' in numbers
    assert r'\newcommand{\CampMelhorDelta}{+250}' in numbers


def test_sem_campanha_tudo_fica_a_preencher(tmp_path):
    labels, notes = ra.campaign_notes(_campaign(tmp_path))
    rows = ra.campaign_table(ra.load_results(_results(tmp_path)), labels, notes, None)
    assert all(r['n'] == 0 for r in rows)
    assert r'\apreencher{campanha}' in ra.numbers_tex(rows, None)
    figure = tmp_path / 'fig.png'
    figure.write_text('antiga')
    assert not ra.campaign_figure(rows, str(figure)) and not figure.exists()


def test_zip_dentro_da_propria_pasta_nao_se_inclui(tmp_path):
    (tmp_path / 'Main.tex').write_text('x', encoding='utf-8')
    (tmp_path / 'README.md').write_text('x', encoding='utf-8')
    target = str(tmp_path / 'relatorio.zip')
    for _ in range(2):  # a 2ª vez já encontra o zip na pasta
        ra.build_zip(str(tmp_path), target)
    with zipfile.ZipFile(target) as z:
        assert z.namelist() == ['Main.tex']


def test_formato_brasileiro():
    assert ra.num(1234.5, 1) == r'1\,234,5'
    assert ra.num(-28) == '$-$28'
    assert ra.num(0.4) == '0'


def test_script_completo(tmp_path):
    campaign = _campaign(tmp_path, '2026-12-01 00:00')
    out = tmp_path / 'out'
    out.mkdir()
    run = subprocess.run([sys.executable, '-W', 'ignore', 'report_assets.py', '--campaign', campaign,
                          '--results', _results(tmp_path), '--out', str(out)],
                         cwd=PYTHON_DIR, capture_output=True, text=True, encoding='utf-8', timeout=120,
                         env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    assert run.returncode == 0, run.stderr
    files = set(os.listdir(out))
    assert {'campanha_resultados.tex', 'campanha_numeros.tex', 'fase2_campanha_dano.png',
            'fase2_dano_por_variante.png', 'fase2_taxas_acao.png', 'relatorio.zip'} <= files
    assert 'Atenção: 2 variante(s)' in run.stdout
