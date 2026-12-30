using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using HarmonyLib;
using HutongGames.PlayMaker;
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.IO.Pipes;
using System.Text;
using System.Threading;
using UnityEngine;


[BepInPlugin("com.victorchristofoletti.dataextractor", "Hollow Knight Data Extractor", "1.0.0")]
public class DataExtractorMod : BaseUnityPlugin
{
    PlayerState playerState;

    private readonly object stateLock = new object();

    private bool isPlayerInScene = false;

    // Controle da nossa Thread em Background
    private Thread pipeThread;
    private bool isRunning = false;

    public static DataExtractorMod Instance;

    // Modo de teste: o mod só altera o jogo (morte -> recarrega a cena, velocidade fixa)
    // enquanto um cliente Python (bot, gravação de demos, PPO) está conectado ao pipe.
    // Sem cliente, o jogo se comporta normalmente: inimigos e o jogador morrem.
    private static volatile bool clientConnected = false;
    private ConfigEntry<bool> alwaysActive;
    private ConfigEntry<float> gameSpeed;
    private ConfigEntry<bool> captureScreenshots;
    private ConfigEntry<bool> dumpBossStates;
    private bool wasTestMode = false;

    public static bool TestMode =>
        Instance != null && (clientConnected || Instance.alwaysActive.Value);

    private AutoResetEvent frameReadyEvent = new AutoResetEvent(false);

    // Dump one-shot dos nomes dos estados da FSM do boss
    private bool bossStatesDumped = false;

    // Captura de tela na 1ª ocorrência de cada bossState na sessão
    private readonly HashSet<int> capturedStates = new HashSet<int>();
    private bool capturePending = false;

    private void Awake()
    {
        Instance = this;

        // Editáveis em BepInEx\config\com.victorchristofoletti.dataextractor.cfg
        // ou no jogo pelo Configuration Manager (F1).
        alwaysActive = Config.Bind("Geral", "SempreAtivo", false,
            "true = recarrega a cena na morte e fixa a velocidade mesmo sem o Python " +
            "conectado (comportamento antigo). false = só durante testes/gravações.");
        gameSpeed = Config.Bind("Geral", "VelocidadeDoJogo", 1.0f,
            new ConfigDescription(
                "Velocidade do jogo em modo de teste (1.0 = normal, 0.5 = câmera lenta para DAgger, 3.0 = treino rápido).",
                new AcceptableValueRange<float>(0.25f, 3.0f)));
        captureScreenshots = Config.Bind("Depuracao", "CapturarEstadosDoChefe", false,
            "Salva um print na 1ª ocorrência de cada estado do chefe em " +
            "plugins\\boss_state_shots (só para mapear estados; causa travadas).");
        dumpBossStates = Config.Bind("Depuracao", "SalvarNomesDosEstados", false,
            "Salva os nomes dos estados da FSM do chefe em plugins\\boss_states_dump.txt.");

        var harmony = new Harmony("com.victorchristofoletti.dataextractor");
        harmony.PatchAll();
    }

    void Start()
    {
        // Initialize state object once to avoid Garbage Collection
        playerState = new PlayerState();

        isRunning = true;
        pipeThread = new Thread(PipeThreadLoop);

        pipeThread.IsBackground = true; // background process
        pipeThread.Start(); // initiating thread process here
    }

    private void FixedUpdate()
    {
        // jogo normal (sem Python): o mod não lê nem aloca nada
        if (!TestMode)
            return;

        isPlayerInScene = (GameManager.instance != null && GameManager.instance.IsGameplayScene());

        // Safeguard: Ensure player is actually in the game
        if (HeroController.instance == null || PlayerData.instance == null || !isPlayerInScene)
            return;

        lock (stateLock)
        {
            ExtractPlayerData();
        }

        frameReadyEvent.Set();
    }

    public void StartDeathReload()
    {
        StartCoroutine(WaitAndReloadRoutine());
    }

    private IEnumerator WaitAndReloadRoutine()
    {
        yield return new WaitForSeconds(0.1f);

        PlayerData.instance.health = PlayerData.instance.maxHealth;
        PlayerData.instance.healthBlue = 0;

        string currentScene = GameManager.instance.sceneName;
        string entryGate = GameManager.instance.entryGateName;

        if (string.IsNullOrEmpty(entryGate)) entryGate = "door1";

        GameManager.instance.BeginSceneTransition(new GameManager.SceneLoadInfo
        {
            SceneName = currentScene,
            EntryGateName = GameManager.instance.entryGateName,
            EntryDelay = 0f,
            Visualization = GameManager.SceneLoadVisualizations.GodsAndGlory,
            PreventCameraFadeOut = true,
            AlwaysUnloadUnusedAssets = true
        });
    }

    // Thread Process...
    private void PipeThreadLoop()
    {
        while (isRunning)
        {
            try
            {
                // creating a name pipe called HK_RL_Pipe
                using (var pipeServer = new NamedPipeServerStream("HK_RL_Pipe", PipeDirection.Out))
                {
                    // waiting to be connected
                    pipeServer.WaitForConnection();
                    frameReadyEvent.Reset();
                    clientConnected = true;
                    Logger.LogInfo("Cliente conectado ao pipe: modo de teste ativo.");

                    try
                    {
                    // creating a binary byte writer for the named pipe
                    using (var writer = new BinaryWriter(pipeServer))
                    {
                        while (isRunning && pipeServer.IsConnected) // if the process is running and // if the pipe is connected
                        {
                            frameReadyEvent.WaitOne(); // espera o próximo quadro de física
                            if (isPlayerInScene) // if the player is in a scene
                            {
                                lock (stateLock)
                                {
                                    // writing and sending through the pipe

                                    // Position flags
                                    writer.Write(playerState.px); // player x pos
                                    writer.Write(playerState.py); // player y pos
                                    writer.Write(playerState.pvx); // player x velocity
                                    writer.Write(playerState.pvy); // player y velocity

                                    // Resources flags
                                    writer.Write(playerState.hp);
                                    writer.Write(playerState.maxHp);

                                    writer.Write(playerState.soul);
                                    writer.Write(playerState.maxSoul);
                                    //writer.Write(playerState.dead);

                                    // Facing flags
                                    writer.Write(playerState.facingRight);

                                    // Movement flags
                                    writer.Write(playerState.onGround);
                                    writer.Write(playerState.falling);
                                    writer.Write(playerState.wallJumping);
                                    writer.Write(playerState.jumping);
                                    writer.Write(playerState.doubleJumping);

                                    writer.Write(playerState.dashing);
                                    writer.Write(playerState.dashCooldown);

                                    writer.Write(playerState.shadowDashing);
                                    writer.Write(playerState.shadowDashCoolDown);

                                    // Behavior flags
                                    writer.Write(playerState.canFocus);
                                    writer.Write(playerState.focusing);
                                    writer.Write(playerState.invulnerable);

                                    // Attack flags
                                    writer.Write(playerState.isAttacking);
                                    writer.Write(playerState.attackDuration);
                                    writer.Write(playerState.attackRecoveryTime);
                                    writer.Write(playerState.attackCooldownTime);
                                    writer.Write(playerState.attackForward);
                                    writer.Write(playerState.attackUp);
                                    writer.Write(playerState.attackDown);
                                    writer.Write(playerState.canCast);
                                    writer.Write(playerState.casting);

                                    // Boss Data:

                                    // Positions flags
                                    writer.Write(playerState.bx);
                                    writer.Write(playerState.by);
                                    writer.Write(playerState.bvx);
                                    writer.Write(playerState.bvy);

                                    // Resources flags
                                    writer.Write(playerState.bossHp);
                                    writer.Write(playerState.bossMaxHp);

                                    // Current boss flag
                                    //writer.Write(playerState.bossSceneHash);

                                    // Behavior flags
                                    //writer.Write(playerState.bossIsDead);
                                    writer.Write(playerState.bossState);
                                    writer.Write(playerState.bossStateAmount);
                                    writer.Write(playerState.bossSceneHash);
                                }

                                writer.Flush();
                            }
                        }
                    }
                    }
                    finally
                    {
                        // cliente saiu (ou a escrita falhou): o jogo volta ao normal
                        if (clientConnected)
                            Logger.LogInfo("Cliente desconectado: modo de teste desligado.");
                        clientConnected = false;
                    }
                }
            }
            catch (Exception)
            {
                Thread.Sleep(1000);
            }
        }
    }

    private void ExtractPlayerData()
    {
        // Position 
        playerState.px = HeroController.instance.transform.position.x;
        playerState.py = HeroController.instance.transform.position.y;
        playerState.pvx = HeroController.instance.current_velocity.x;
        playerState.pvy = HeroController.instance.current_velocity.y;

        // Resources
        playerState.hp = PlayerData.instance.health;
        playerState.maxHp = PlayerData.instance.maxHealth;
        playerState.soul = PlayerData.instance.MPCharge;
        playerState.maxSoul = PlayerData.instance.maxMP;
        //playerState.dead = HeroController.instance.cState.dead;

        // Facing flags
        playerState.facingRight = HeroController.instance.cState.facingRight;

        // Machine States
        playerState.onGround = HeroController.instance.cState.onGround;
        playerState.falling = HeroController.instance.cState.falling;
        playerState.wallJumping = HeroController.instance.cState.wallJumping;
        playerState.jumping = HeroController.instance.cState.jumping;
        playerState.doubleJumping = HeroController.instance.cState.doubleJumping;


        playerState.dashing = HeroController.instance.cState.dashing;
        playerState.dashCooldown = HeroController.instance.DASH_COOLDOWN;

        playerState.shadowDashing = HeroController.instance.cState.shadowDashing;
        playerState.shadowDashCoolDown = HeroController.instance.SHADOW_DASH_COOLDOWN;

        // Behavior flags
        playerState.canFocus = HeroController.instance.CanFocus();
        playerState.focusing = HeroController.instance.cState.focusing;
        playerState.invulnerable = HeroController.instance.cState.invulnerable;

        // Attack States
        playerState.isAttacking = HeroController.instance.cState.attacking;
        playerState.attackDuration = HeroController.instance.ATTACK_DURATION;
        playerState.attackRecoveryTime = HeroController.instance.ATTACK_RECOVERY_TIME;
        playerState.attackCooldownTime = HeroController.instance.ATTACK_COOLDOWN_TIME;

        if (!HeroController.instance.cState.upAttacking &&
            !HeroController.instance.cState.downAttacking
        )
        {
            playerState.attackForward = HeroController.instance.cState.attacking;
        }

        playerState.attackUp = HeroController.instance.cState.upAttacking;
        playerState.attackDown = HeroController.instance.cState.downAttacking;


        playerState.canCast = HeroController.instance.CanCast();
        playerState.casting = HeroController.instance.cState.casting;

        // Boss Data:
        ExtractBossData();
    }

    private void ExtractBossData()
    {
        if (GameManager.instance != null)
            playerState.bossSceneHash = GameManager.instance.sceneName.GetHashCode();

        if (BossSceneController.IsBossScene && BossSceneController.Instance.bosses != null)
        {
            for (int i = 0; i < BossSceneController.Instance.bosses.Length; i++)
            {
                HealthManager boss = BossSceneController.Instance.bosses[i];

                if (boss != null)
                {
                    PlayMakerFSM[] fsms = boss.gameObject.GetComponents<PlayMakerFSM>();
                    var bossRb = boss.GetComponent<Rigidbody2D>();

                    foreach (PlayMakerFSM fsm in fsms)
                    {
                        if (fsm.FsmName == "Control")
                        {
                            string stateName = fsm.ActiveStateName;

                            DumpBossStates(fsm);

                            int stateInt = -1;
                            for (int j = 0; j < fsm.FsmStates.Length; j++)
                            {
                                if (fsm.FsmStates[j].Name == stateName)
                                {
                                    stateInt = j;
                                    break;
                                }
                            }

                            if (TestMode)
                                Time.timeScale = gameSpeed.Value;

                            // Position flags
                            playerState.bx = boss.transform.position.x;
                            playerState.by = boss.transform.position.y;

                            playerState.bvx = bossRb ? bossRb.linearVelocityX : 0;
                            playerState.bvy = bossRb ? bossRb.linearVelocityY : 0;

                            // Resource flags
                            playerState.bossHp = boss.hp;

                            if (playerState.bossHp > playerState.bossMaxHp)
                                playerState.bossMaxHp = playerState.bossHp;

                            //playerState.bossIsDead = boss.isDead;

                            // Behavior flags
                            playerState.bossState = stateInt;
                            playerState.bossStateAmount = fsm.FsmStates.Length;

                            if (stateInt >= 0 && captureScreenshots.Value)
                                QueueStateScreenshot(stateInt);
                        }
                    }
                }
            }
        }
    }

    // Dumpa uma única vez por sessão os nomes FsmStates da FSM "Control" ao
    // lado da DLL. Apague boss_states_dump.txt para forçar um re-dump na
    // próxima sessão.
    private void DumpBossStates(PlayMakerFSM fsm)
    {
        if (bossStatesDumped || !dumpBossStates.Value) return;
        bossStatesDumped = true;

        try
        {
            string dllDir = Path.GetDirectoryName(
                System.Reflection.Assembly.GetExecutingAssembly().Location);
            if (string.IsNullOrEmpty(dllDir))
                dllDir = Directory.GetParent(Application.dataPath).FullName;

            string path = Path.Combine(dllDir, "boss_states_dump.txt");
            if (File.Exists(path)) return; // nomes são estáticos; não re-dumpa

            var sb = new StringBuilder();
            sb.AppendLine($"scene={GameManager.instance?.sceneName} "
                          + $"fsm={fsm.FsmName} states={fsm.FsmStates.Length}");
            for (int j = 0; j < fsm.FsmStates.Length; j++)
                sb.AppendLine($"{j}\t{fsm.FsmStates[j].Name}");

            File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
        }
        catch (Exception)
        {
            // dump é best-effort: nunca interrompe a telemetria
        }
    }

    // Captura de tela na primeira ocorrência de cada bossState dentro da
    // sessão. As imagens vão para <pasta da DLL>\boss_state_shots\ e o
    // captures_log.txt registra id -> arquivo (para conferência posterior).
    // Apague a pasta boss_state_shots para recomeçar numa nova rodada.
    private void QueueStateScreenshot(int stateId)
    {
        if (capturePending || !capturedStates.Add(stateId)) return;
        capturePending = true;

        try
        {
            string dllDir = Path.GetDirectoryName(
                System.Reflection.Assembly.GetExecutingAssembly().Location);
            if (string.IsNullOrEmpty(dllDir))
                dllDir = Directory.GetParent(Application.dataPath).FullName;

            string dir = Path.Combine(dllDir, "boss_state_shots");
            Directory.CreateDirectory(dir);

            string file = Path.Combine(dir,
                $"state_{stateId:D2}.png");
            ScreenCapture.CaptureScreenshot(file, 1);

            string logPath = Path.Combine(dir, "captures_log.txt");
            if (!File.Exists(logPath))
                File.AppendAllText(logPath,
                    $"sessao iniciada em {DateTime.Now:yyyy-MM-dd HH:mm:ss}\n",
                    Encoding.UTF8);
            File.AppendAllText(logPath,
                $"{DateTime.Now:yyyy-MM-dd HH:mm:ss}\tstate={stateId}\t{file}\n",
                Encoding.UTF8);
        }
        catch (Exception)
        {
            // captura é best-effort: nunca interrompe a telemetria
        }
    }

    void Update()
    {
        bool active = TestMode;
        if (wasTestMode && !active && Time.timeScale > 0f && Time.timeScale != 1f)
            Time.timeScale = 1f;
        wasTestMode = active;

        // ScreenCapture aplica ao fim do frame: libera o flag no frame seguinte
        if (capturePending)
            capturePending = false;
    }

    void OnDestroy()
    {
        // Clean up the port when the game closes or mod is disabled
        isRunning = false;
        clientConnected = false;
        frameReadyEvent.Set();
    }
}

// Morte do jogador e de inimigos/chefes: em modo de teste, em vez de morrer, a cena é
// recarregada (o que mantém os episódios curtos). Fora dele, o jogo segue normal.
[HarmonyPatch(typeof(HeroController), "Die")]
public class HeroControllerDiePatch
{
    [HarmonyPrefix]
    public static bool Prefix()
    {
        if (!DataExtractorMod.TestMode)
            return true;

        DataExtractorMod.Instance.StartDeathReload();
        return false;
    }
}

[HarmonyPatch(typeof(HealthManager), "Die")]
public class HealthManagerDiePatch
{
    [HarmonyPrefix]
    public static bool Prefix()
    {
        if (!DataExtractorMod.TestMode)
            return true;

        DataExtractorMod.Instance.StartDeathReload();
        return false;
    }
}

