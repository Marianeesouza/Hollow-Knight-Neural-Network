"""Coleta interativa de DAgger (HG-DAgger) com tomada instantânea pelo controle.

Uso (de dentro de Python/, com o venv ativo):
    python main_dagger.py                     # usa dagger.json (CNN lowhp3_heal3, tomada instantânea)
    python main_dagger.py --check             # confere config, pesos e controles sem abrir o jogo
    python main_dagger.py --list-gamepads     # lista controles detectados pelo pygame
    python main_dagger.py --dagger            # usa pesos já retreinados com --dagger (rodada 2+)
    python main_dagger.py --proxy             # modo HidHide: repassa seu controle via VirtualGamePad
    python main_dagger.py --takeover pause    # volta ao modo antigo de alternar só via menu de pausa

Fluxo durante a luta (modo instantâneo, padrão):
    1. O bot começa jogando sozinho.
    2. Mexa no analógico esquerdo ou aperte A/B/X/RT no controle físico para assumir na hora
       (sem menu de pausa; o VirtualGamePad é solto imediatamente e a gravação começa).
    3. Para devolver ao bot: mexa o analógico direito (ou clique R3) — não dispara nada
       no combate — ou solte os comandos por ~1,2 s. Os quadros finais parados são descartados.
    4. Esc no teclado continua pausando o jogo caso queira analisar a tela ou ligar o controle.
"""
import argparse
import csv
import os
import queue
import threading
import time
from dataclasses import replace

import torch

from Src.BCConfig import (ARCHITECTURES, DEFAULT_DAGGER_CONFIG, TrainOptions, Variant,
                          load_dagger_config)
from Src.BotPolicy import BotPolicy
from Src.config import BOSS_SCENE_HASH
from Src.Data import ClientPipe
from Src.Data.DataExtractor import mapear_snapshot_para_virtual_actions
from Src.Data.InputExtractor import (PhysicalGamepadReader, has_gameplay_input,
                                     has_handback_input, list_gamepads, summarize_snapshot)
from Src.Data.TelemetryDataset import GP_KEYS, STATE_KEYS

# índice da saída da rede -> código de ação do VirtualGamePad
ACTION_TO_PAD = (6, 5, 8, 7, 3, 4, 1, 2)  # Dash, Pulo(A), Cast(B), Ataque(X), Esq, Dir, Cima, Baixo

REENTRY_PRESS_FRAMES = 6
REENTRY_RELEASE_FRAMES = 24
REENTRY_STATUS_EVERY_SEC = 5.0


def actions_to_pad(acoes_binarias):
    return [ACTION_TO_PAD[i] for i, ativo in enumerate(acoes_binarias) if ativo == 1]


class DaggerSessionState:
    """Máquina de estados para alternar BOT <-> HUMANO (instantâneo ou via pausa)."""

    def __init__(self, pause_gap_sec=0.35, takeover_mode='instant', release_idle_sec=0.8):
        self.pause_gap_sec = pause_gap_sec
        self.takeover_mode = takeover_mode
        self.release_idle_sec = release_idle_sec
        self.battle_active = False
        self.mode = 'BOT'
        self.paused = False
        self.pending_mode = 'BOT' if takeover_mode == 'instant' else 'HUMAN'
        self.last_frame_at = None
        self.idle_since = None

    def start_battle(self, now):
        self.battle_active = True
        self.mode = 'BOT'
        self.paused = False
        self.pending_mode = 'BOT' if self.takeover_mode == 'instant' else 'HUMAN'
        self.last_frame_at = now
        self.idle_since = None

    def end_battle(self):
        self.battle_active = False
        self.mode = 'BOT'
        self.paused = False
        self.pending_mode = 'BOT' if self.takeover_mode == 'instant' else 'HUMAN'
        self.last_frame_at = None
        self.idle_since = None

    def on_human_input(self, active, now):
        """Atualiza alternância instantânea em combate.

        Retorna:
          - 'TO_HUMAN': estava no BOT e o jogador assumiu agora
          - 'ACTIVE': já estava em HUMAN com comando ativo
          - 'IDLE_WAIT': em HUMAN sem comando, aguardando release_idle_sec
          - 'TO_BOT_IDLE': soltou por release_idle_sec -> devolvido ao BOT
          - None: segue em BOT sem comando humano
        """
        if self.mode == 'BOT':
            if active:
                self.mode = 'HUMAN'
                self.idle_since = None
                return 'TO_HUMAN'
            return None

        if active or self.release_idle_sec <= 0:
            self.idle_since = None
            return 'ACTIVE' if active else 'IDLE_WAIT'
        if self.idle_since is None:
            self.idle_since = now
        if now - self.idle_since >= self.release_idle_sec:
            self.mode = 'BOT'
            self.idle_since = None
            return 'TO_BOT_IDLE'
        return 'IDLE_WAIT'

    def force_bot(self):
        if self.mode != 'HUMAN':
            return False
        self.mode = 'BOT'
        self.idle_since = None
        return True

    def on_pause_timeout(self, now):
        """Retorna o modo previsto ao despausar se acabou de detectar pausa, senão None."""
        if not self.battle_active or self.paused or self.last_frame_at is None:
            return None
        if now - self.last_frame_at < self.pause_gap_sec:
            return None
        self.paused = True
        self.idle_since = None
        if self.takeover_mode == 'instant':
            self.pending_mode = 'BOT'
        else:
            self.pending_mode = 'HUMAN' if self.mode == 'BOT' else 'BOT'
        return self.pending_mode

    def toggle_pending(self):
        if not self.paused:
            return None
        self.pending_mode = 'BOT' if self.pending_mode == 'HUMAN' else 'HUMAN'
        return self.pending_mode

    def on_frame_arrived(self, now):
        """Atualiza timestamp; se estava pausado, retorna (unpaused=True, novo_modo)."""
        self.last_frame_at = now
        if self.paused:
            self.paused = False
            self.mode = self.pending_mode
            self.idle_since = None
            return True, self.mode
        return False, self.mode


class DaggerRecorder:
    """Grava apenas os quadros de intervenção humana no schema de 42 colunas."""

    def __init__(self, out_dir, boss_scene_hash=BOSS_SCENE_HASH):
        self.out_dir = out_dir
        self.boss_scene_hash = boss_scene_hash
        self.csv_path = None
        self.file_handle = None
        self.writer = None
        self.frames = 0
        self._pending_idle = []

    def start_battle(self):
        self.close()
        self.csv_path = None
        self.frames = 0
        self._pending_idle = []

    def _open_file(self):
        os.makedirs(self.out_dir, exist_ok=True)
        ts = int(time.time())
        path = os.path.join(self.out_dir, f"dagger_{ts}_hash{self.boss_scene_hash}.csv")
        seq = 2
        while os.path.exists(path):
            path = os.path.join(self.out_dir, f"dagger_{ts}_{seq}_hash{self.boss_scene_hash}.csv")
            seq += 1
        self.csv_path = path
        self.file_handle = open(path, 'w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file_handle)
        self.writer.writerow(['timestamp', *STATE_KEYS, *GP_KEYS])

    def _write_row(self, state, gp_snapshot, ts):
        if self.writer is None:
            self._open_file()
        gp = gp_snapshot or {}
        row = [f"{ts:.6f}"]
        for key in STATE_KEYS:
            value = state.get(key, 0.0)
            if isinstance(value, bool):
                value = int(value)
            row.append(value)
        for key in GP_KEYS:
            raw_key = key[3:]  # remove 'gp_'
            row.append(gp.get(raw_key, 0.0))
        self.writer.writerow(row)
        self.frames += 1

    def log_frame(self, state, gp_snapshot, now=None):
        self.flush_pending()
        ts = time.time() if now is None else now
        self._write_row(state, gp_snapshot, ts)

    def buffer_idle_frame(self, state, gp_snapshot, now=None):
        """Guarda quadros ociosos enquanto espera para saber se o jogador soltou para entregar ao bot."""
        ts = time.time() if now is None else now
        self._pending_idle.append((dict(state), dict(gp_snapshot or {}), ts))

    def flush_pending(self):
        if not self._pending_idle:
            return
        for st, gp, ts in self._pending_idle:
            self._write_row(st, gp, ts)
        self._pending_idle.clear()

    def discard_pending(self):
        self._pending_idle.clear()

    def flush(self):
        if self.file_handle is not None:
            self.file_handle.flush()

    def close(self):
        self._pending_idle.clear()
        saved_path, saved_frames = self.csv_path, self.frames
        if self.file_handle is not None:
            self.file_handle.flush()
            self.file_handle.close()
        self.file_handle = None
        self.writer = None
        self.csv_path = None
        self.frames = 0
        return saved_path, saved_frames


def _poll_terminal_toggle():
    """Lê Espaço ou 't' no terminal Windows sem bloquear."""
    try:
        import msvcrt
    except ImportError:
        return False
    toggled = False
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in (' ', 't', 'T'):
            toggled = True
    return toggled


def _start_pipe_reader(pipe, out_queue):
    def _worker():
        while True:
            state = pipe.read_state()
            out_queue.put((time.time(), state))
            if state is None:
                break

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


def _play_cue(enabled, freq, duration_ms=55):
    """Aviso sonoro curto em background (não trava o loop a 50 fps)."""
    if not enabled:
        return
    try:
        import winsound
    except ImportError:
        return
    threading.Thread(target=winsound.Beep, args=(freq, duration_ms), daemon=True).start()


def _mode_desc(mode):
    return "HUMANO (gravando)" if mode == 'HUMAN' else "BOT"


def _apply_cli_overrides(cfg, args):
    v = cfg['variant']
    train = v.train
    bot = v.bot
    models = (args.model,) if args.model else v.models
    if args.dagger:
        train = replace(train, dagger=True)
    if args.low_hp_weight is not None:
        train = replace(train, low_hp_weight=args.low_hp_weight)
    if args.heal_weight is not None:
        train = replace(train, heal_weight=args.heal_weight)
    if args.threshold is not None:
        bot = replace(bot, threshold=args.threshold)
    cfg['variant'] = Variant(models=models, train=train, bot=bot, weights=v.weights)
    if args.dagger_dir:
        cfg['dagger_dir'] = args.dagger_dir
    if args.proxy:
        cfg['proxy_gamepad'] = True
    if args.no_auto_reenter:
        cfg['auto_reenter'] = False
    if args.takeover:
        cfg['takeover_mode'] = args.takeover
    if args.release_idle is not None:
        if args.release_idle < 0:
            raise SystemExit('--release-idle deve ser >= 0 (0 desliga devolução automática)')
        cfg['release_idle_sec'] = args.release_idle
    if args.mute:
        cfg['sound_cue'] = False
    return cfg


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=DEFAULT_DAGGER_CONFIG,
                    help='JSON de configuração do DAgger (padrão: Python/dagger.json)')
    ap.add_argument('--check', action='store_true',
                    help='valida config, carrega pesos e lista controles, sem abrir o jogo')
    ap.add_argument('--list-gamepads', action='store_true',
                    help='lista os controles detectados pelo pygame e sai')
    ap.add_argument('--gamepad-index', type=int, default=None,
                    help='índice manual do controle físico (opcional)')
    ap.add_argument('--model', choices=list(ARCHITECTURES), help='sobrescreve a arquitetura')
    ap.add_argument('--dagger', action='store_true',
                    help='usa pesos treinados com --dagger (rodada 2+)')
    ap.add_argument('--low-hp-weight', type=float, default=None)
    ap.add_argument('--heal-weight', type=float, default=None)
    ap.add_argument('--threshold', type=float, default=None)
    ap.add_argument('--dagger-dir', default=None, help='pasta de saída dos CSVs de DAgger')
    ap.add_argument('--takeover', choices=('instant', 'pause'), default=None,
                    help='instant = assume ao mexer no controle (padrão); pause = alterna via Esc')
    ap.add_argument('--release-idle', type=float, default=None,
                    help='segundos parado para devolver ao bot (0 = só analógico direito/R3; padrão: 1.2)')
    ap.add_argument('--mute', action='store_true',
                    help='desliga o bipe sonoro de troca BOT <-> HUMANO')
    ap.add_argument('--proxy', action='store_true',
                    help='repassa comandos humanos pelo VirtualGamePad (use com HidHide)')
    ap.add_argument('--no-auto-reenter', action='store_true',
                    help='não reentra automaticamente na arena após o fim da luta')
    return ap.parse_args(argv)


def main():
    args = parse_args()
    if args.list_gamepads:
        devs = list_gamepads()
        print("Controles detectados:" if devs else "Nenhum controle detectado.")
        for idx, inst_id, name in devs:
            print(f"  [{idx}] id={inst_id} | {name}")
        return

    cfg = _apply_cli_overrides(load_dagger_config(args.config), args)
    variant = cfg['variant']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        policy = BotPolicy(variant, device)
    except (FileNotFoundError, RuntimeError, OSError, KeyError, ValueError) as e:
        print(f"❌ {variant.label}: {e}")
        print("   Treine primeiro ou ajuste Python/dagger.json "
              "(ex.: python train_bc.py --model CNN --low-hp-weight 3 --heal-weight 3 --dagger)")
        raise SystemExit(1)

    print(f"✅ Modelo DAgger base: {policy.label}")
    print(f"   Saída dos trechos: {cfg['dagger_dir']}")
    idle_desc = (f"após {cfg['release_idle_sec']:.1f}s parado ou analógico direito/R3"
                 if cfg['release_idle_sec'] > 0 else "somente com analógico direito/R3")
    print(f"   Tomada de controle: {cfg['takeover_mode']}"
          + (f" (devolve {idle_desc})"
             if cfg['takeover_mode'] == 'instant' else " (alterna ao pausar com Esc)"))
    print(f"   Aviso sonoro: {'ligado' if cfg['sound_cue'] else 'mudo'}")
    print(f"   Modo controle: {'proxy (HidHide)' if cfg['proxy_gamepad'] else 'direto (VirtualGamePad solto em modo HUMANO)'}")
    devs = list_gamepads()
    if devs:
        for idx, inst_id, name in devs:
            print(f"   Controle [{idx}] id={inst_id}: {name}")
    else:
        print("   Nenhum controle físico ligado ainda (pode ligar depois no menu de pausa).")

    if args.check:
        print("\nConfiguração DAgger OK.")
        return

    from Src.Utils.VirtualGamePad import VirtualGamePad

    pre_ids = {inst_id for _, inst_id, _ in list_gamepads()}
    virtual_gamepad = VirtualGamePad()
    time.sleep(0.25)
    post_ids = {inst_id for _, inst_id, _ in list_gamepads()}
    virtual_ids = post_ids - pre_ids

    reader = PhysicalGamepadReader(
        exclude_instance_ids=virtual_ids,
        preferred_index=args.gamepad_index,
    )
    reader.read()
    if reader.device_name:
        print(f"🎮 Controle físico selecionado: {reader.device_name} (id={reader.instance_id})")
    else:
        print("🎮 Aguardando controle físico (pode ligar durante uma pausa com Esc).")

    pipe = ClientPipe.Pipe()
    print("Aguardando o Hollow Knight criar o canal de comunicação...")
    while True:
        try:
            pipe.connect()
            break
        except OSError:
            time.sleep(2)

    state_queue = queue.Queue()
    _start_pipe_reader(pipe, state_queue)

    session = DaggerSessionState(
        pause_gap_sec=cfg['pause_gap_sec'],
        takeover_mode=cfg['takeover_mode'],
        release_idle_sec=cfg['release_idle_sec'],
    )
    recorder = DaggerRecorder(cfg['dagger_dir'], BOSS_SCENE_HASH)
    if cfg['takeover_mode'] == 'instant':
        print("✅ Pronto! Inicie a luta contra a Hornet. Mexa no controle a qualquer hora para assumir.")
    else:
        print("✅ Pronto! Inicie a luta contra a Hornet. Pause com Esc para assumir.")

    reentry_armed = False
    reentry_pulse_frame = 0
    reentry_started_at = None
    reentry_last_status = 0.0
    prev_y = 0
    prev_handback = False
    prev_start = 0
    last_menu_summary = None
    warned_no_pad_in_human = False

    def _log_conn_event(conn_ev):
        if conn_ev == 'connected':
            print(f"\n🎮 Controle físico conectado: {reader.device_name}")
        elif conn_ev == 'disconnected':
            print("\n⚠️  Controle físico desconectado.")

    try:
        while True:
            try:
                now, state = state_queue.get(timeout=0.02)
            except queue.Empty:
                now = time.time()
                pending = session.on_pause_timeout(now)
                if pending is not None:
                    virtual_gamepad.update_gamepad([])
                    recorder.discard_pending()
                    recorder.flush()
                    last_menu_summary = None
                    prev_y = 0
                    print(f"\n⏸️  JOGO PAUSADO | Ao despausar: {_mode_desc(pending)}")
                    print("    (Y no controle ou Espaço no terminal para alternar destino)")

                if session.paused:
                    gp_snap, conn_ev = reader.read()
                    _log_conn_event(conn_ev)

                    btn_y = int(gp_snap.get('btn_y', 0)) if gp_snap else 0
                    if (btn_y == 1 and prev_y == 0) or _poll_terminal_toggle():
                        new_pending = session.toggle_pending()
                        print(f"\n🔁 Destino alterado | Ao despausar: {_mode_desc(new_pending)}")
                    prev_y = btn_y

                    if cfg['proxy_gamepad'] and gp_snap is not None:
                        btn_start = int(gp_snap.get('btn_start', 0))
                        if btn_start == 1 and prev_start == 0:
                            virtual_gamepad.update_gamepad([9])
                            time.sleep(0.05)
                            virtual_gamepad.update_gamepad([])
                        prev_start = btn_start

                    if gp_snap is not None:
                        summary = tuple(summarize_snapshot(gp_snap))
                        if summary != last_menu_summary:
                            last_menu_summary = summary
                            text = ', '.join(summary) if summary else 'neutro'
                            print(f"\r🎮 Controle OK ({text}) | Próximo: {_mode_desc(session.pending_mode)}   ",
                                  end='', flush=True)
                continue

            if state is None:
                print("\nConexão perdida.")
                break

            unpaused, current_mode = session.on_frame_arrived(now)
            if unpaused:
                warned_no_pad_in_human = False
                if current_mode == 'HUMAN':
                    if not cfg['proxy_gamepad']:
                        virtual_gamepad.update_gamepad([])
                    print(f"\n🎮 MODO HUMANO ATIVO — gravando em {cfg['dagger_dir']}")
                else:
                    policy.reset()
                    print("\n🤖 BOT NO CONTROLE")

            boss_scene = state.get('bossScene')
            hp_player = state.get('hp', 0)
            hp_boss = state.get('bossHp', 0)
            boss_max_hp = state.get('bossMaxHp', 900)

            # --- FIM DE COMBATE ---
            if session.battle_active and (hp_player <= 0 or boss_scene != BOSS_SCENE_HASH or hp_boss <= 0):
                saved_path, saved_frames = recorder.close()
                session.end_battle()
                policy.reset()
                virtual_gamepad.update_gamepad([])
                reentry_armed = cfg['auto_reenter']
                reentry_pulse_frame = 0
                reentry_started_at = now
                reentry_last_status = 0.0
                if saved_path:
                    print(f"\n💾 Luta finalizada — {saved_frames} frame(s) de DAgger salvos em {saved_path}")
                else:
                    print("\n🏁 Luta finalizada (sem intervenções gravadas).")
                continue

            # --- FORA DE COMBATE / REENTRADA ---
            if not session.battle_active:
                if (boss_scene == BOSS_SCENE_HASH and hp_player > 0
                        and hp_boss > 0 and hp_boss >= boss_max_hp):
                    session.start_battle(now)
                    recorder.start_battle()
                    policy.reset()
                    virtual_gamepad.update_gamepad([])
                    reentry_armed = False
                    reentry_started_at = None
                    print("\n⚔️  Nova luta iniciada (BOT no controle).")
                elif cfg['auto_reenter'] and reentry_armed:
                    pulse_phase = reentry_pulse_frame % (REENTRY_PRESS_FRAMES + REENTRY_RELEASE_FRAMES)
                    reentry_actions = [1]
                    if pulse_phase < REENTRY_PRESS_FRAMES:
                        reentry_actions.append(5)
                    virtual_gamepad.update_gamepad(reentry_actions)
                    reentry_pulse_frame += 1
                    if reentry_started_at is None:
                        reentry_started_at = now
                    if now - reentry_last_status >= REENTRY_STATUS_EVERY_SEC:
                        reentry_last_status = now
                        print(f"Aguardando entrada na arena... {now - reentry_started_at:.0f}s")
                continue

            # --- EM COMBATE ---
            gp_snap, conn_ev = reader.read()
            _log_conn_event(conn_ev)
            if conn_ev == 'connected':
                warned_no_pad_in_human = False

            proxy_start = [9] if (cfg['proxy_gamepad'] and gp_snap and gp_snap.get('btn_start')) else []

            if cfg['takeover_mode'] == 'instant':
                handback_now = has_handback_input(gp_snap)
                handback_pressed = handback_now and not prev_handback
                prev_handback = handback_now

                if session.mode == 'HUMAN' and handback_pressed:
                    recorder.discard_pending()
                    session.force_bot()
                    policy.reset()
                    _play_cue(cfg['sound_cue'], 440)
                    print("\n🤖 BOT NO CONTROLE (devolvido via analógico direito/R3)")
                else:
                    transition = session.on_human_input(has_gameplay_input(gp_snap), now)
                    if transition == 'TO_HUMAN':
                        warned_no_pad_in_human = False
                        _play_cue(cfg['sound_cue'], 880)
                        print("\n🎮 MODO HUMANO ATIVO (tomada instantânea)")
                    elif transition == 'TO_BOT_IDLE':
                        recorder.discard_pending()
                        policy.reset()
                        _play_cue(cfg['sound_cue'], 440)
                        print("\n🤖 BOT NO CONTROLE (inatividade)")

                if session.mode == 'BOT':
                    acoes_binarias, _ = policy.act(state)
                    virtual_gamepad.update_gamepad(actions_to_pad(acoes_binarias) + proxy_start)
                else:
                    if cfg['proxy_gamepad'] and gp_snap is not None:
                        virtual_gamepad.update_gamepad(
                            mapear_snapshot_para_virtual_actions(gp_snap) + proxy_start)
                    else:
                        virtual_gamepad.update_gamepad([])
                    if session.idle_since is not None:
                        recorder.buffer_idle_frame(state, gp_snap, now=now)
                    else:
                        recorder.log_frame(state, gp_snap, now=now)
            else:
                if session.mode == 'BOT':
                    acoes_binarias, _ = policy.act(state)
                    virtual_gamepad.update_gamepad(actions_to_pad(acoes_binarias) + proxy_start)
                else:
                    if gp_snap is None and not warned_no_pad_in_human:
                        warned_no_pad_in_human = True
                        print("\n⚠️  Nenhum controle físico detectado! Pause com Esc para conectar.")
                    if cfg['proxy_gamepad'] and gp_snap is not None:
                        virtual_gamepad.update_gamepad(
                            mapear_snapshot_para_virtual_actions(gp_snap) + proxy_start)
                    recorder.log_frame(state, gp_snap, now=now)

    except KeyboardInterrupt:
        print("\n👋 DAgger encerrado manualmente.")
    finally:
        saved_path, saved_frames = recorder.close()
        if saved_path and saved_frames:
            print(f"💾 Trecho em andamento salvo: {saved_path} ({saved_frames} frames)")
        virtual_gamepad.update_gamepad([])
        pipe.disconnect()


if __name__ == "__main__":
    main()
