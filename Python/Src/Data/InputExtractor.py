import pygame

_GAMEPAD = None


def init_pygame_joystick():
    """Garante pygame e o subsistema de joystick inicializados."""
    if not pygame.get_init():
        pygame.init()
    if not pygame.joystick.get_init():
        pygame.joystick.init()


def normalize_trigger(value):
    if value is None:
        return None
    if value < 0.0:
        return (value + 1) / 2
    return value


def discretize_axis(value, threshold=0.2):
    if value is None or abs(value) <= threshold:
        return 0.0
    return 1.0 if value > 0 else -1.0


def discretize_trigger(value, threshold=0.2):
    if value is None:
        return 0.0
    return 1.0 if value > threshold else 0.0


def _read_joystick_snapshot(joystick, include_y=False):
    """Lê e discretiza os eixos e botões de um objeto pygame.joystick.Joystick."""
    num_eixos = joystick.get_numaxes()
    num_botoes = joystick.get_numbuttons()

    def safe_axis(idx, default=None):
        try:
            return joystick.get_axis(idx) if idx < num_eixos else default
        except Exception:
            return default

    def safe_button(idx, default=0):
        try:
            return joystick.get_button(idx) if idx < num_botoes else default
        except Exception:
            return default

    # --- AJUSTE DOS GATILHOS (Prevenção de erro de 0.5 parado) ---
    axis_4 = safe_axis(4)
    axis_5 = safe_axis(5)

    trigger_l = normalize_trigger(axis_4)
    trigger_r = normalize_trigger(axis_5)

    # Fallback para joysticks que expõem gatilhos como botões em vez de eixos.
    if trigger_l is None:
        trigger_l = float(safe_button(6)) if num_botoes > 6 else 0.0
    if trigger_r is None:
        trigger_r = float(safe_button(7)) if num_botoes > 7 else 0.0

    snapshot = {
        # Analógicos (Eixos Y invertidos: CIMA = 1.0, BAIXO = -1.0)
        "axis_left_x":   discretize_axis(safe_axis(0, 0.0)),
        "axis_left_y":   discretize_axis(safe_axis(1, 0.0) * -1),
        "axis_right_x":  discretize_axis(safe_axis(2, 0.0)) if num_eixos > 2 else 0.0,
        "axis_right_y":  discretize_axis(safe_axis(3, 0.0) * -1) if num_eixos > 3 else 0.0,

        # Gatilhos discretos (0.0 ou 1.0)
        "trigger_left":  discretize_trigger(trigger_l),
        "trigger_right": discretize_trigger(trigger_r),

        # Botões digitais principais (0 ou 1)
        "btn_a":         safe_button(0),
        "btn_b":         safe_button(1),
        "btn_x":         safe_button(2),

        # Sistema
        "btn_back":      safe_button(6),
        "btn_start":     safe_button(7),
        "btn_r3":        safe_button(9),
    }
    if include_y:
        snapshot["btn_y"] = safe_button(3)
    return snapshot


def list_gamepads():
    """Lista controles detectados como [(indice, instance_id, nome), ...]."""
    init_pygame_joystick()
    pygame.event.pump()
    devices = []
    for i in range(pygame.joystick.get_count()):
        js = pygame.joystick.Joystick(i)
        js.init()
        devices.append((i, js.get_instance_id(), js.get_name()))
    return devices


def summarize_snapshot(snapshot):
    """Lista legível das ações ativas num snapshot (para feedback no menu de pausa)."""
    if not snapshot:
        return []
    labels = []
    lx, ly = snapshot.get("axis_left_x", 0.0), snapshot.get("axis_left_y", 0.0)
    if lx < -0.5:
        labels.append("esq")
    elif lx > 0.5:
        labels.append("dir")
    if ly > 0.5:
        labels.append("cima")
    elif ly < -0.5:
        labels.append("baixo")
    if snapshot.get("trigger_right", 0.0) > 0.5:
        labels.append("dash(RT)")
    for key, name in (("btn_a", "A"), ("btn_b", "B"), ("btn_x", "X"),
                      ("btn_y", "Y"), ("btn_start", "Start")):
        if snapshot.get(key, 0):
            labels.append(name)
    return labels


def has_gameplay_input(snapshot):
    """True se o jogador estiver apertando movimento, pulo, ataque, cura/cast ou dash."""
    if not snapshot:
        return False
    return (
        abs(float(snapshot.get("axis_left_x", 0.0))) > 0.5
        or abs(float(snapshot.get("axis_left_y", 0.0))) > 0.5
        or float(snapshot.get("trigger_right", 0.0)) > 0.5
        or int(snapshot.get("btn_a", 0)) >= 1
        or int(snapshot.get("btn_b", 0)) >= 1
        or int(snapshot.get("btn_x", 0)) >= 1
    )


def has_handback_input(snapshot):
    """True se o jogador mexeu o analógico direito ou clicou R3 (sem ação no combate do HK)."""
    if not snapshot:
        return False
    return (
        abs(float(snapshot.get("axis_right_x", 0.0))) > 0.5
        or abs(float(snapshot.get("axis_right_y", 0.0))) > 0.5
        or int(snapshot.get("btn_r3", 0)) >= 1
    )


class PhysicalGamepadReader:
    """Leitor com hot-plug que ignora controles virtuais (ex.: VirtualGamePad)."""

    def __init__(self, exclude_instance_ids=None, preferred_index=None):
        self.exclude_instance_ids = set(exclude_instance_ids or ())
        self.preferred_index = preferred_index
        self.joystick = None
        self.instance_id = None
        self.device_name = None

    def _disconnect(self):
        self.joystick = None
        self.instance_id = None
        self.device_name = None

    def _try_connect(self):
        init_pygame_joystick()
        count = pygame.joystick.get_count()
        if count == 0:
            return False
        indices = [self.preferred_index] if self.preferred_index is not None else range(count)
        for idx in indices:
            if idx < 0 or idx >= count:
                continue
            try:
                js = pygame.joystick.Joystick(idx)
                js.init()
                inst_id = js.get_instance_id()
                if self.preferred_index is None and inst_id in self.exclude_instance_ids:
                    continue
                self.joystick = js
                self.instance_id = inst_id
                self.device_name = js.get_name()
                return True
            except Exception:
                continue
        return False

    def read(self):
        """Retorna (snapshot | None, evento_conexao: 'connected' | 'disconnected' | None)."""
        init_pygame_joystick()
        connection_event = None
        for ev in pygame.event.get():
            if ev.type == pygame.JOYDEVICEREMOVED and ev.instance_id == self.instance_id:
                self._disconnect()
                connection_event = "disconnected"

        if self.joystick is None:
            if self._try_connect():
                connection_event = "connected"
            else:
                return None, connection_event

        try:
            snapshot = _read_joystick_snapshot(self.joystick, include_y=True)
            return snapshot, connection_event
        except Exception:
            self._disconnect()
            return None, "disconnected"


def capturar_snapshot_gamepad():
    """
    Captura e retorna o estado atual do primeiro gamepad conectado.
    Garante mapeamento consistente para controles padrão Xbox/XInput.
    """
    global _GAMEPAD

    init_pygame_joystick()

    if _GAMEPAD is None:
        if pygame.joystick.get_count() == 0:
            return None
        _GAMEPAD = pygame.joystick.Joystick(0)
        try:
            _GAMEPAD.init()
        except Exception:
            _GAMEPAD = None
            return None

    # Atualiza o hardware
    pygame.event.pump()

    try:
        return _read_joystick_snapshot(_GAMEPAD, include_y=False)
    except Exception:
        # Problema ao ler joystick nesse frame — considerar joystick desconectado
        try:
            if pygame.joystick.get_count() == 0:
                _GAMEPAD = None
        except Exception:
            pass
        return None