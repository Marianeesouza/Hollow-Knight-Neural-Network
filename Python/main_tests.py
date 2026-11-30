"""Roda o bot no jogo, revezando as variantes definidas em um arquivo de campanha.

Uso (de dentro de Python/):
    python main_tests.py                          # começa, ou continua de onde parou
    python main_tests.py --new                    # começa uma campanha nova do zero
    python main_tests.py --check                  # só confere a campanha e os pesos, sem o jogo
    python main_tests.py --only CNN_V2_mirror_T20 # só uma variante (repita para mais)
    python main_tests.py --campaign outra.json

O início da campanha fica salvo em <campanha>.progress.json (ex.: campaign.progress.json). Ao
rodar de novo, as lutas feitas desde esse início são descontadas: dá para dividir a campanha em
quantas sessões quiser. Veja README_BC_EXPERIMENTS.md.
"""
import argparse
import os
import time

import pandas as pd
import torch

from Src.BCConfig import (DEFAULT_CAMPAIGN, load_campaign, progress_path, read_campaign_progress,
                          write_campaign_start)
from Src.BotPolicy import BotPolicy
from Src.config import BOSS_SCENE_HASH, PROJECT_ROOT
from Src.Data import ClientPipe
from Src.Utils.CampaignManager import CampaignManager
from Src.Utils.TestLogger import TestLogger
from Src.Utils.VirtualGamePad import VirtualGamePad

# --- Reentrada automática: segura D-PAD cima e pulsa A até a luta começar ---
AUTO_REENTER = True
REENTRY_PRESS_FRAMES = 6     # ~0.1s segurando A (loop ~60 fps)
REENTRY_RELEASE_FRAMES = 24  # ~0.4s solto (ciclo de 30 frames = ~2 pulsos/s)
REENTRY_STATUS_EVERY_SEC = 5.0

# índice da saída da rede -> código de ação do VirtualGamePad
ACTION_TO_PAD = (6, 5, 8, 7, 3, 4, 1, 2)  # Dash, Pulo(A), Cast(B), Ataque(X), Esq, Dir, Cima, Baixo


def actions_to_pad(acoes_binarias):
    """Traduz o vetor binário de 8 saídas da rede para os códigos do VirtualGamePad."""
    return [ACTION_TO_PAD[i] for i, ativo in enumerate(acoes_binarias) if ativo == 1]


def load_policies(variants, device):
    """Carrega todas as variantes antes de começar. Retorna ({nome: BotPolicy}, [erros]).

    Pesos ausentes ou incompatíveis viram erro: uma campanha de horas não deve rodar
    faltando uma variante sem que você perceba."""
    policies, errors = {}, []
    for variant in variants:
        try:
            policy = BotPolicy(variant, device)
        except (FileNotFoundError, RuntimeError, OSError, KeyError, ValueError) as e:
            errors.append(f"{variant.label}: {e}")
            print(f"❌ {variant.label}: {e}")
            continue
        policies[variant.label] = policy
        print(f"✅ {variant.label} | thresholds "
              f"{[round(float(t), 2) for t in policy.thresholds]}")
    return policies, errors


def new_logger(policy):
    return TestLogger(policy.label, BOSS_SCENE_HASH, threshold=policy.thresholds.tolist())


def fights_since(labels, since, csv_path=os.path.join(PROJECT_ROOT, 'all_model_tests.csv')):
    """{variante: {'WIN': n, 'LOSS': n}} das lutas registradas a partir de `since`."""
    if not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path, index_col=False)
    df = df[(df.Timestamp >= since) & df.Model.isin(labels) & df.Result.isin(['WIN', 'LOSS'])]
    return {label: {r: int((g.Result == r).sum()) for r in ('WIN', 'LOSS')}
            for label, g in df.groupby('Model')}


def select_variants(variants, only):
    """Filtra pelas variantes de --only, que precisam existir (ativas) na campanha."""
    if not only:
        return variants
    labels = [v.label for v in variants]
    missing = [x for x in only if x not in labels]
    if missing:
        raise SystemExit(f"--only: {missing} não estão ativas na campanha. Ativas: {labels}")
    return [v for v in variants if v.label in only]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--campaign', default=DEFAULT_CAMPAIGN)
    ap.add_argument('--check', action='store_true', help='valida campanha e pesos e sai')
    ap.add_argument('--only', action='append', metavar='VARIANTE',
                    help='roda só esta variante (nome como em --check); pode repetir')
    start = ap.add_mutually_exclusive_group()
    start.add_argument('--new', action='store_true',
                       help='começa uma campanha nova (substitui o início salvo)')
    start.add_argument('--resume-since', metavar='"AAAA-MM-DD HH:MM"',
                       help='usa esta data/hora em vez do início salvo (não altera o arquivo)')
    start.add_argument('--add-variants', action='store_true',
                       help='aceita variantes acrescentadas ao campaign.json depois do início')
    args = ap.parse_args()

    all_variants, lutas_por_variante, tamanho_bloco = load_campaign(args.campaign)
    all_labels = [v.label for v in all_variants]
    variants = select_variants(all_variants, args.only)
    print(f"Campanha {args.campaign}: {len(variants)} variante(s), "
          f"{lutas_por_variante} lutas cada, blocos de {tamanho_bloco} "
          f"({len(variants) * lutas_por_variante} lutas no total)")

    labels = [v.label for v in variants]
    progress = read_campaign_progress(args.campaign)
    saved = progress['started'] if progress else None
    if args.resume_since:
        since = args.resume_since
        print(f"Contando lutas desde {since} (--resume-since; o início salvo não muda)")
    elif saved and not args.new:
        since = saved
        print(f"Continuando a campanha iniciada em {saved} "
              f"(salvo em {os.path.basename(progress_path(args.campaign))}). "
              "Para começar outra: --new")
        added = [x for x in all_labels if progress['variants'] and x not in progress['variants']]
        if added and not args.add_variants:
            raise SystemExit(
                f"\nO campaign.json ganhou variantes desde o início da campanha: {added}\n"
                "  - experimento novo?                       rode com --new\n"
                "  - acrescentar à campanha em andamento?    rode com --add-variants")
        if added and not args.check:
            write_campaign_start(args.campaign, progress['variants'] + added, saved)
            print(f"Variantes acrescentadas à campanha: {added}")
    else:
        since = None
        if saved:
            print(f"--new: a campanha iniciada em {saved} será substituída quando esta começar")
    ja_feitas = fights_since(labels, since) if since else {}
    for label, placar in ja_feitas.items():
        print(f"  {label}: {sum(placar.values())} luta(s) já feita(s)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Todas carregadas de uma vez: a troca é só trocar a referência.
    policies, errors = load_policies(variants, device)
    if errors:
        print('\nCorrija os erros acima (ou desative a variante com "enabled": false). '
              'Pesos faltando: python train_bc.py --campaign <arquivo>')
        raise SystemExit(1)
    manager = CampaignManager(labels, lutas_por_variante, tamanho_bloco, ja_feitas)
    if args.check:
        print("\nCampanha OK.")
        return
    if manager.concluida():
        print(f"\nTodas as variantes já têm as lutas pedidas desde {since}. "
              "Compare com: python compare_results.py --campaign | Nova campanha: --new")
        return
    if since is None:
        since = write_campaign_start(args.campaign, all_labels)
        print(f"Início da campanha salvo: {since} ({progress_path(args.campaign)})")

    pipe = ClientPipe.Pipe()
    print("Aguardando o Hollow Knight criar o canal de comunicação...")
    while True:
        try:
            pipe.connect()
            break
        except OSError:
            time.sleep(2)

    virtual_gamepad = VirtualGamePad()

    policy = policies[manager.atual]

    # Cada luta gera em dataset/test_runs/<variante>/ um CSV puro frame a frame,
    # com colunas pred_* / prob_* extras além do schema de treino.
    logger = new_logger(policy)

    print(f"✅ {policy.label} pronto para a primeira luta")

    battle_active = False

    # Estado da reentrada automática (só ativa após o fim da 1ª luta,
    # para não conflitar com a entrada manual do jogador)
    reentry_armed = False
    reentry_pulse_frame = 0
    reentry_started_at = None
    reentry_last_status = 0.0

    try:
        while True:
            state = pipe.read_state()
            if state is None:
                print("Conexão perdida.")
                logger.abort_battle()
                break

            boss_scene = state.get('bossScene')
            hp_player = state.get('hp', 0)
            hp_boss = state.get('bossHp', 0)
            boss_max_hp = state.get('bossMaxHp', 900)

            # --- DETECÇÃO DE FIM DE COMBATE (luta vigente) ---
            if battle_active and (hp_player <= 0 or boss_scene != BOSS_SCENE_HASH or hp_boss <= 0):
                result = logger.end_battle(state)
                manager.record_result(result)
                battle_active = False
                policy.reset()
                virtual_gamepad.update_gamepad([])
                # reentra no próximo ciclo (modo autônomo) sem intervenção
                reentry_armed = AUTO_REENTER
                reentry_pulse_frame = 0
                reentry_started_at = time.time()
                reentry_last_status = 0.0

                print(f"[{manager.atual}] {manager.lutas(manager.atual)}/{lutas_por_variante} "
                      "luta(s) completa(s). Reentrada automática ativa.")

                # --- REVEZAMENTO DAS VARIANTES ---
                if manager.should_switch():
                    anterior = manager.atual
                    if not manager.advance():
                        print("\n" + manager.summary())
                        break
                    if manager.atual != anterior:
                        policy = policies[manager.atual]
                        policy.reset()
                        logger = new_logger(policy)
                        print(f"\n🔄 Trocando de {anterior} para {policy.label}")
                continue

            if not battle_active:
                # luta nova: cena da Hornet com barras de vida originais
                if (boss_scene == BOSS_SCENE_HASH and hp_player > 0
                        and hp_boss > 0 and hp_boss >= boss_max_hp):
                    logger.start_battle(state)
                    battle_active = True
                    policy.reset()
                    # solta cima/A assim que a luta começa
                    virtual_gamepad.update_gamepad([])
                    reentry_armed = False
                    reentry_started_at = None
                else:
                    if AUTO_REENTER and reentry_armed:
                        # segura D-PAD cima e pulsa A até entrar na arena
                        pulse_phase = reentry_pulse_frame % (
                            REENTRY_PRESS_FRAMES + REENTRY_RELEASE_FRAMES)
                        reentry_actions = [1]  # cima contínuo
                        if pulse_phase < REENTRY_PRESS_FRAMES:
                            reentry_actions.append(5)  # pulso do A
                        virtual_gamepad.update_gamepad(reentry_actions)
                        reentry_pulse_frame += 1

                        now = time.time()
                        if reentry_started_at is None:
                            reentry_started_at = now
                        if now - reentry_last_status >= REENTRY_STATUS_EVERY_SEC:
                            reentry_last_status = now
                            elapsed = now - reentry_started_at
                            print(f"Aguardando entrada na arena... {elapsed:.0f}s "
                                  f"(cima+A automático, variante: {manager.atual})")
                    continue

            # --- INFERÊNCIA ---
            acoes_binarias, probs_numpy = policy.act(state)

            # --- REGISTRO PURO FRAME A FRAME (schema de treino + saída do modelo) ---
            logger.log_frame(state, acoes_binarias, probs_numpy)

            # --- TRADUTOR PARA O VIRTUALGAMEPAD ---
            virtual_gamepad.update_gamepad(actions_to_pad(acoes_binarias))

    except KeyboardInterrupt:
        logger.abort_battle()
        print("\n" + manager.summary())
        print("Bot desligado manualmente.")
    finally:
        virtual_gamepad.update_gamepad([])  # solta tudo (inclusive cima/A da reentrada)
        pipe.disconnect()


if __name__ == "__main__":
    main()
