/* global CSInterface, SystemPath, EscalaCutUpdater */
/**
 * Lógica do Painel CEP (Node.js + CSInterface) para o EscalaCut 2.2 no Adobe Premiere Pro.
 * Decupagem in-place na sequência atual, transcrição isolada por ilha,
 * corte de silêncios, marcadores vermelhos e atualizador via GitHub Releases.
 */

(function () {
    var csInterface = new CSInterface();
    var updaterLib = (typeof EscalaCutUpdater !== "undefined") ? EscalaCutUpdater : null;
    var lastCreatedSequenceId = "";

    var scriptInput = document.getElementById("scriptInput");
    var sentenceCounter = document.getElementById("sentenceCounter");
    var btnLoadTxt = document.getElementById("btnLoadTxt");
    var btnClearScript = document.getElementById("btnClearScript");
    var fileInputTxt = document.getElementById("fileInputTxt");

    var whisperModel = document.getElementById("whisperModel");
    var lblWhisperDesc = document.getElementById("lblWhisperDesc");
    var languageSelect = document.getElementById("languageSelect");
    var silenceThreshold = document.getElementById("silenceThreshold");
    var lblSilence = document.getElementById("lblSilence");
    var minSilenceSec = document.getElementById("minSilenceSec");
    var lblMinSilence = document.getElementById("lblMinSilence");
    var lowVoiceDrop = document.getElementById("lowVoiceDrop");
    var lblLowVoice = document.getElementById("lblLowVoice");
    var divergenceThreshold = document.getElementById("divergenceThreshold");
    var lblDivergence = document.getElementById("lblDivergence");
    var headerSubtitle = document.getElementById("headerSubtitle");
    var scriptCard = document.getElementById("scriptCard");
    var useScriptMode = document.getElementById("useScriptMode");
    var lblScriptModeHint = document.getElementById("lblScriptModeHint");
    var cutInternalSilences = document.getElementById("cutInternalSilences");
    var organizeByScript = document.getElementById("organizeByScript");

    var btnRunDecupagem = document.getElementById("btnRunDecupagem");
    var btnRunLabel = document.getElementById("btnRunLabel");
    var btnCancelDecupagem = document.getElementById("btnCancelDecupagem");
    var btnSelectFfmpeg = document.getElementById("btnSelectFfmpeg");
    var btnClearFfmpeg = document.getElementById("btnClearFfmpeg");
    var lblFfmpegPath = document.getElementById("lblFfmpegPath");
    var fileInputFfmpeg = document.getElementById("fileInputFfmpeg");
    var configuredFfmpegPath = "";
    var activePythonProc = null;
    var wasCancelledByUser = false;
    var progressContainer = document.getElementById("progressContainer");
    var progressMessage = document.getElementById("progressMessage");
    var progressPercent = document.getElementById("progressPercent");
    var progressBarFill = document.getElementById("progressBarFill");

    var resultsSection = document.getElementById("resultsSection");
    var summaryBanner = document.getElementById("summaryBanner");
    var countWarnings = document.getElementById("countWarnings");
    var countSelected = document.getElementById("countSelected");
    var countDiscarded = document.getElementById("countDiscarded");
    var warningsList = document.getElementById("warningsList");
    var selectedList = document.getElementById("selectedList");
    var discardedList = document.getElementById("discardedList");

    var setupCard = document.getElementById("setupCard");
    var setupSubtitle = document.getElementById("setupSubtitle");
    var btnInstallRuntime = document.getElementById("btnInstallRuntime");
    var setupProgressWrap = document.getElementById("setupProgressWrap");
    var setupProgressMsg = document.getElementById("setupProgressMsg");
    var setupProgressPct = document.getElementById("setupProgressPct");
    var setupProgressFill = document.getElementById("setupProgressFill");
    var isInstallingRuntime = false;

    var btnCheckUpdate = document.getElementById("btnCheckUpdate");
    var updateCard = document.getElementById("updateCard");
    var updateTitle = document.getElementById("updateTitle");
    var updateMessage = document.getElementById("updateMessage");
    var updateProgressWrap = document.getElementById("updateProgressWrap");
    var updateProgressMsg = document.getElementById("updateProgressMsg");
    var updateProgressPct = document.getElementById("updateProgressPct");
    var updateProgressFill = document.getElementById("updateProgressFill");
    var updateActionsRow = document.getElementById("updateActionsRow");
    var btnOpenDownloadedUpdate = document.getElementById("btnOpenDownloadedUpdate");
    var btnReloadPanel = document.getElementById("btnReloadPanel");
    var btnCloseUpdateCard = document.getElementById("btnCloseUpdateCard");
    var isCheckingUpdate = false;
    var lastDownloadedUpdatePath = "";

    var GITHUB_REPO_OWNER = "SimplesmenteSimples";
    var GITHUB_REPO_NAME = "EscalaCut";
    var FALLBACK_APP_VERSION = "2.2.0";
    var appVersionPill = document.getElementById("appVersionPill");
    var SETTINGS_STORAGE_KEY = "escalacut_user_settings_v1";
    var pythonProbeCache = {};

    var helpPopover = document.getElementById("helpPopover");
    var helpPopoverTitle = document.getElementById("helpPopoverTitle");
    var helpPopoverBody = document.getElementById("helpPopoverBody");
    var helpPopoverClose = document.getElementById("helpPopoverClose");
    var activeHelpBtn = null;

    // Conteúdo explicativo de cada botão e opção do EscalaCut 2.2
    var HELP_CONTENT = {
        setupRuntime: {
            title: "Configuração Inicial do Motor IA",
            html:
                "<p>Este botão aparece apenas na <strong>primeira vez</strong> que o EscalaCut 2.2 é aberto em um computador novo (ou se precisar reparar o Python).</p>" +
                "<ul>" +
                    "<li>Usa ou instala o <strong>Python 3.12 oficial assinado (Python.org)</strong> na pasta local do usuário — compatível com o Controle Inteligente de Aplicativos do Windows 11, sem precisar de Admin.</li>" +
                    "<li>Detecta automaticamente placa <strong>NVIDIA</strong> para ativar aceleração CUDA (ou configura modo CPU).</li>" +
                    "<li>Configura o decodificador integrado <strong>PyAV</strong> e valida o modelo <strong>Whisper Large-v3-Turbo</strong> sem baixar executáveis sem verificação.</li>" +
                "</ul>" +
                "<div class='help-tip'>Depois de concluído uma única vez, este card desaparece automaticamente.</div>"
        },
        overview: {
            title: "Como usar o EscalaCut 2.2",
            html:
                "<p>O EscalaCut decupa automaticamente o vídeo bruto na sua <strong>sequência atual</strong> — com ou sem roteiro:</p>" +
                "<ul>" +
                    "<li><strong>Corte por Roteiro Ativo:</strong> cole o roteiro, mantenha sempre a última repetição correta, organize vários takes na ordem certa e corte silêncios.</li>" +
                    "<li><strong>Corte por Roteiro Desligado:</strong> corta somente os silêncios em poucos segundos, sem precisar de roteiro nem transcrição.</li>" +
                "</ul>" +
                "<div class='help-tip'>Suas configurações ficam salvas automaticamente entre todos os projetos. Clique em qualquer <strong>?</strong> para ver detalhes.</div>"
        },
        btnCheckUpdate: {
            title: "Buscar e Baixar Atualizações",
            html:
                "<p>Verifica se existe uma versão mais recente do EscalaCut publicada no repositório oficial no GitHub (<strong>SimplesmenteSimples/EscalaCut</strong>).</p>" +
                "<ul>" +
                    "<li>Se houver uma versão nova, o download começa automaticamente para a sua pasta <strong>Downloads</strong>.</li>" +
                    "<li>Em instalações editáveis, aplica a atualização direto no painel; em instalações via ZXP, abre a pasta com o arquivo pronto para o ZXP Installer.</li>" +
                "</ul>"
        },
        useScriptMode: {
            title: "Corte Guiado por Roteiro",
            html:
                "<p>Escolhe entre decupar usando o roteiro com IA ou cortar apenas os silêncios:</p>" +
                "<ul>" +
                    "<li><strong>Ativo:</strong> usa o Whisper para ler o vídeo, descartar repetições/erros, organizar os takes pelo roteiro e marcar divergências.</li>" +
                    "<li><strong>Desligado (Sem Roteiro):</strong> ignora o roteiro e a transcrição, executando apenas o corte ultrarrápido de silêncios pela forma de onda nos clipes selecionados (ou na faixa V1).</li>" +
                "</ul>"
        },
        script: {
            title: "Roteiro do Vídeo",
            html:
                "<p>Cole aqui o texto exato que o ator seguiu na gravação, dividido em frases ou parágrafos.</p>" +
                "<p>A IA usa este roteiro para descartar erros, treinos e repetições anteriores — mantendo sempre a <strong>última versão correta</strong> de cada frase.</p>" +
                "<div class='help-tip'>Anotações entre colchetes como <strong>[pausa]</strong> ou <strong>[cena 2]</strong> são ignoradas automaticamente.</div>"
        },
        btnLoadTxt: {
            title: "Importar arquivo .TXT",
            html:
                "<p>Abre o explorador de arquivos do Windows para carregar um roteiro salvo em formato <strong>.txt</strong> diretamente no campo de texto.</p>" +
                "<div class='help-tip'>Útil quando o roteiro veio pronto em um arquivo de texto e você não quer copiar e colar manualmente.</div>"
        },
        btnClearScript: {
            title: "Limpar Roteiro",
            html:
                "<p>Apaga todo o texto digitado ou importado no campo de roteiro para você iniciar um novo vídeo rapidamente.</p>" +
                "<p>Esta ação limpa apenas o texto no painel — não altera nada na sua timeline do Premiere.</p>"
        },
        whisperModel: {
            title: "Modelo IA (Whisper Local)",
            html:
                "<p>Define qual versão da inteligência artificial fará a transcrição do áudio no seu computador:</p>" +
                "<ul>" +
                    "<li><strong>Turbo (Large-v3-Turbo):</strong> recomendado — altíssima precisão com velocidade máxima em GPU NVIDIA.</li>" +
                    "<li><strong>V3 (Large-v3):</strong> precisão máxima, porém mais lento.</li>" +
                    "<li><strong>Med (Medium):</strong> equilíbrio entre velocidade e precisão.</li>" +
                    "<li><strong>Small:</strong> mais leve, indicado para PCs sem placa de vídeo dedicada.</li>" +
                "</ul>"
        },
        languageSelect: {
            title: "Idioma da Fala",
            html:
                "<p>Informa para a IA em qual idioma o ator está falando no vídeo:</p>" +
                "<ul>" +
                    "<li><strong>PT / EN / ES:</strong> fixa o idioma (recomendado — evita trocas de palavras e aumenta a precisão).</li>" +
                    "<li><strong>Auto:</strong> detecta o idioma automaticamente, útil se o vídeo misturar idiomas.</li>" +
                "</ul>"
        },
        cutInternalSilences: {
            title: "Silêncio Interno",
            html:
                "<p>Controla se pausas silenciosas <strong>no meio de uma mesma fala</strong> serão removidas ou mantidas:</p>" +
                "<ul>" +
                    "<li><strong>Tesoura (Ativo):</strong> corta obrigatoriamente toda pausa abaixo do limite de dB e maior que o tempo mínimo configurado.</li>" +
                    "<li><strong>Círculo cortado (Manter):</strong> preserva as pausas naturais dentro da fala.</li>" +
                "</ul>"
        },
        organizeByScript: {
            title: "Ordem dos Takes (Organizar pelo Roteiro)",
            html:
                "<p>Define como o EscalaCut organiza vídeos com <strong>múltiplos takes/clipes</strong> ou cenas gravadas fora de ordem:</p>" +
                "<ul>" +
                    "<li><strong>Roteiro (Recomendado):</strong> analisa todos os clipes selecionados (ou todos os clipes da faixa V1), escolhe sempre a <strong>última fala válida</strong> de cada frase e monta tudo na <strong>ordem exata do roteiro</strong>.</li>" +
                    "<li><strong>Original:</strong> mantém a ordem cronológica da gravação (ideal quando você quer decupar apenas 1 clipe contínuo em ordem).</li>" +
                "</ul>" +
                "<div class='help-tip'>Você pode jogar vários takes brutos na V1 ou selecionar exatamente os clipes que deseja organizar.</div>"
        },
        silenceThreshold: {
            title: "Corte Silêncio (dB)",
            html:
                "<p>Define o nível de volume abaixo do qual o áudio passa a ser tratado como <strong>silêncio</strong>.</p>" +
                "<ul>" +
                    "<li><strong>Mais próximo de 0 (ex: -32 dB):</strong> corta de forma mais agressiva (pode cortar respirações ou finais baixos).</li>" +
                    "<li><strong>Mais negativo (ex: -45 dB):</strong> só corta silêncio bem profundo, preservando ruído de fundo e falas suaves.</li>" +
                "</ul>" +
                "<div class='help-tip'>Padrão recomendado: <strong>-38 dB</strong>.</div>"
        },
        minSilenceSec: {
            title: "Silêncio Mínimo (segundos)",
            html:
                "<p>Define quanto tempo uma pausa precisa durar para ser cortada pela ferramenta.</p>" +
                "<p>Pausas mais curtas que este valor são preservadas para evitar cortes secos demais entre palavras.</p>" +
                "<div class='help-tip'>Padrão recomendado: <strong>0.30s</strong> (corte dinâmico mantendo a naturalidade).</div>"
        },
        lowVoiceDrop: {
            title: "Filtro Fala Baixa (Treino)",
            html:
                "<p>Detecta e descarta automaticamente momentos em que o ator lê ou treina a frase em voz mais baixa antes de gravar valendo.</p>" +
                "<p>O valor indica quantos decibéis abaixo do volume normal do ator uma fala precisa estar para ser descartada como treino.</p>" +
                "<div class='help-tip'>Padrão recomendado: <strong>-6.0 dB</strong>.</div>"
        },
        divergenceThreshold: {
            title: "Aviso Roteiro (%)",
            html:
                "<p>Define o nível de rigor ao comparar o que o ator realmente falou com o texto do roteiro.</p>" +
                "<p>Se a semelhança ficar abaixo dessa porcentagem, o plugin adiciona um <strong>Marcador Vermelho</strong> na timeline e lista o trecho na aba <strong>Avisos</strong>.</p>" +
                "<div class='help-tip'>Valores maiores (ex: 90%) avisam até pequenas trocas de palavras; <strong>85%</strong> é o equilíbrio ideal.</div>"
        },
        ffmpegPath: {
            title: "Decodificador de Áudio / FFmpeg",
            html:
                "<p>Controla como o EscalaCut extrai o áudio dos vídeos antes da transcrição:</p>" +
                "<ul>" +
                    "<li><strong>Automático (PyAV integrado — Recomendado):</strong> decodifica áudio dentro do próprio Python oficial assinado, evitando bloqueios do Controle Inteligente de Aplicativos do Windows em builds Shared do WinGet.</li>" +
                    "<li><strong>Selecionar ffmpeg.exe:</strong> permite indicar manualmente um <strong>ffmpeg.exe</strong> confiável em pasta fixa (ex.: <code>C:\\ffmpeg\\bin\\ffmpeg.exe</code>). O plugin valida o arquivo e calcula o hash SHA-256 antes de salvar.</li>" +
                "</ul>" +
                "<div class='help-tip'>O EscalaCut nunca baixa nem substitui executáveis FFmpeg silenciosamente.</div>"
        },
        btnRunDecupagem: {
            title: "Transcrever & Decupar",
            html:
                "<p>Inicia o processamento completo diretamente na sua <strong>sequência ativa do Premiere Pro</strong>:</p>" +
                "<ul>" +
                    "<li>Lê o clipe selecionado (ou o clipe principal da timeline).</li>" +
                    "<li>Transcreve o áudio localmente e escolhe sempre a última repetição correta.</li>" +
                    "<li>Corta silêncios obrigatórios e aplica os cortes na sequência atual, mantendo suas demais camadas intactas.</li>" +
                    "<li>Insere Marcadores Vermelhos caso alguma fala divirja do roteiro.</li>" +
                "</ul>"
        },
        tabWarnings: {
            title: "Aba Avisos",
            html:
                "<p>Mostra apenas as frases em que a fala final do ator ficou diferente do roteiro (palavras trocadas, faltando ou frase ausente).</p>" +
                "<div class='help-tip'>Clique em qualquer aviso para levar a agulha da timeline exatamente para aquele segundo.</div>"
        },
        tabSelected: {
            title: "Aba Cortes",
            html:
                "<p>Lista todos os takes finais aprovados e inseridos na timeline, mostrando qual repetição foi escolhida e o volume médio em dB.</p>" +
                "<div class='help-tip'>Clique em qualquer corte para pular direto para o início dele na sequência.</div>"
        },
        tabDiscarded: {
            title: "Aba Cortados",
            html:
                "<p>Mostra tudo o que foi removido automaticamente (repetições antigas, erros no meio da frase e falas baixas de treino), junto com o motivo do descarte e o tempo no vídeo bruto.</p>"
        }
    };

    // Ícones SVG minimalistas (zero emojis)
    var ICONS = {
        alert: "<svg class='svg-icon item-icon-warn' viewBox='0 0 24 24' aria-hidden='true'><path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/><line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/></svg>",
        check: "<svg class='svg-icon item-icon-ok' viewBox='0 0 24 24' aria-hidden='true'><path d='M22 11.08V12a10 10 0 1 1-5.93-9.14'/><polyline points='22 4 12 14.01 9 11.01'/></svg>",
        clock: "<svg class='svg-icon svg-xs' viewBox='0 0 24 24' aria-hidden='true'><circle cx='12' cy='12' r='9'/><polyline points='12 7 12 12 15.5 14'/></svg>",
        trash: "<svg class='svg-icon item-icon-muted' viewBox='0 0 24 24' aria-hidden='true'><polyline points='3 6 5 6 21 6'/><path d='M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6'/><path d='M10 11v6'/><path d='M14 11v6'/></svg>"
    };

    function closeHelpPopover() {
        if (helpPopover) {
            helpPopover.classList.add("hidden");
        }
        if (activeHelpBtn) {
            activeHelpBtn.classList.remove("active");
            activeHelpBtn = null;
        }
    }

    function openHelpPopover(btn) {
        var key = btn.getAttribute("data-help");
        var info = HELP_CONTENT[key];
        if (!info || !helpPopover) return;

        if (activeHelpBtn === btn && !helpPopover.classList.contains("hidden")) {
            closeHelpPopover();
            return;
        }

        if (activeHelpBtn) {
            activeHelpBtn.classList.remove("active");
        }
        activeHelpBtn = btn;
        activeHelpBtn.classList.add("active");

        helpPopoverTitle.textContent = info.title;
        helpPopoverBody.innerHTML = info.html;

        helpPopover.classList.remove("hidden");
        helpPopover.style.top = "0px";
        helpPopover.style.left = "0px";

        var rect = btn.getBoundingClientRect();
        var popRect = helpPopover.getBoundingClientRect();
        var vw = window.innerWidth;
        var vh = window.innerHeight;
        var margin = 10;

        // Posiciona abaixo do botão por padrão; se não couber, posiciona acima
        var top = rect.bottom + 8;
        if (top + popRect.height > vh - margin) {
            top = rect.top - popRect.height - 8;
        }
        if (top < margin) {
            top = margin;
        }

        // Centraliza próximo ao botão mantendo margem segura dentro do painel
        var left = rect.left + (rect.width / 2) - (popRect.width / 2);
        if (left < margin) {
            left = margin;
        }
        if (left + popRect.width > vw - margin) {
            left = vw - popRect.width - margin;
        }

        helpPopover.style.top = Math.round(top) + "px";
        helpPopover.style.left = Math.round(left) + "px";
    }

    function initHelpPopovers() {
        var helpButtons = document.querySelectorAll(".help-btn[data-help]");
        helpButtons.forEach(function (btn) {
            btn.addEventListener("click", function (e) {
                e.stopPropagation();
                openHelpPopover(btn);
            });
        });

        if (helpPopoverClose) {
            helpPopoverClose.addEventListener("click", function (e) {
                e.stopPropagation();
                closeHelpPopover();
            });
        }

        document.addEventListener("click", function (e) {
            if (!helpPopover || helpPopover.classList.contains("hidden")) return;
            if (!helpPopover.contains(e.target)) {
                closeHelpPopover();
            }
        });

        document.addEventListener("keydown", function (e) {
            if (e.key === "Escape") {
                closeHelpPopover();
            }
        });

        window.addEventListener("resize", closeHelpPopover);
        window.addEventListener("scroll", closeHelpPopover, true);
    }

    initHelpPopovers();

    function escapeHtml(str) {
        return String(str || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function formatTimecode(sec) {
        var s = Math.max(0, Number(sec) || 0);
        var mins = Math.floor(s / 60);
        var secs = (s % 60).toFixed(2);
        return (mins < 10 ? "0" + mins : mins) + ":" + (secs < 10 ? "0" + secs : secs);
    }

    function getUserSettingsFilePath() {
        if (typeof require === "undefined") return null;
        try {
            var path = require("path");
            var os = require("os");
            var base = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
            return path.join(base, "EscalaCut", "settings.json");
        } catch (e) {
            return null;
        }
    }

    function collectCurrentSettings() {
        return {
            useScriptMode: useScriptMode ? Boolean(useScriptMode.checked) : true,
            whisperModel: whisperModel ? whisperModel.value : "large-v3-turbo",
            languageSelect: languageSelect ? languageSelect.value : "pt",
            cutInternalSilences: cutInternalSilences ? Boolean(cutInternalSilences.checked) : true,
            organizeByScript: organizeByScript ? Boolean(organizeByScript.checked) : true,
            silenceThreshold: silenceThreshold ? Number(silenceThreshold.value) : -38,
            minSilenceSec: minSilenceSec ? Number(minSilenceSec.value) : 0.30,
            lowVoiceDrop: lowVoiceDrop ? Number(lowVoiceDrop.value) : 6.0,
            divergenceThreshold: divergenceThreshold ? Number(divergenceThreshold.value) : 85,
            ffmpegPath: configuredFfmpegPath || ""
        };
    }

    function saveUserSettings() {
        var data = collectCurrentSettings();
        var serialized = JSON.stringify(data, null, 2);
        try {
            if (window.localStorage) {
                window.localStorage.setItem(SETTINGS_STORAGE_KEY, serialized);
            }
        } catch (eLS) {}
        try {
            var filePath = getUserSettingsFilePath();
            if (filePath && typeof require !== "undefined") {
                var fs = require("fs");
                var path = require("path");
                fs.mkdirSync(path.dirname(filePath), { recursive: true });
                fs.writeFileSync(filePath, serialized, "utf8");
            }
        } catch (eFS) {}
    }

    function readPersistedSettings() {
        var raw = null;
        try {
            var filePath = getUserSettingsFilePath();
            if (filePath && typeof require !== "undefined") {
                var fs = require("fs");
                if (fs.existsSync(filePath)) {
                    raw = fs.readFileSync(filePath, "utf8");
                }
            }
        } catch (eFS) {}
        if (!raw) {
            try {
                if (window.localStorage) {
                    raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
                }
            } catch (eLS) {}
        }
        if (!raw) return null;
        try {
            return JSON.parse(raw);
        } catch (eParse) {
            return null;
        }
    }

    function syncSegmentedGroupUI(attrName, targetId, valueStr) {
        var group = document.querySelector(".segmented-control[" + attrName + "='" + targetId + "']");
        if (!group) return;
        var buttons = group.querySelectorAll(".seg-btn");
        buttons.forEach(function (btn) {
            var isMatch = btn.getAttribute("data-value") === String(valueStr);
            if (isMatch) {
                btn.classList.add("active");
                if (targetId === "whisperModel" && lblWhisperDesc) {
                    lblWhisperDesc.textContent = btn.getAttribute("data-desc") || btn.textContent;
                }
            } else {
                btn.classList.remove("active");
            }
        });
    }

    function applyRangeSetting(inputEl, val, minVal, maxVal) {
        if (!inputEl || typeof val === "undefined" || val === null || isNaN(Number(val))) return;
        var clamped = Math.max(minVal, Math.min(maxVal, Number(val)));
        inputEl.value = String(clamped);
    }

    function loadSavedSettings() {
        var saved = readPersistedSettings();
        if (!saved || typeof saved !== "object") return;

        if (typeof saved.useScriptMode === "boolean" && useScriptMode) {
            useScriptMode.checked = saved.useScriptMode;
            syncSegmentedGroupUI("data-sync-checkbox", "useScriptMode", saved.useScriptMode ? "true" : "false");
        }
        if (typeof saved.whisperModel === "string" && whisperModel) {
            var validModels = ["large-v3-turbo", "large-v3", "medium", "small"];
            if (validModels.indexOf(saved.whisperModel) !== -1) {
                whisperModel.value = saved.whisperModel;
                syncSegmentedGroupUI("data-sync-select", "whisperModel", saved.whisperModel);
            }
        }
        if (typeof saved.languageSelect === "string" && languageSelect) {
            var validLangs = ["pt", "en", "es", "auto"];
            if (validLangs.indexOf(saved.languageSelect) !== -1) {
                languageSelect.value = saved.languageSelect;
                syncSegmentedGroupUI("data-sync-select", "languageSelect", saved.languageSelect);
            }
        }
        if (typeof saved.cutInternalSilences === "boolean" && cutInternalSilences) {
            cutInternalSilences.checked = saved.cutInternalSilences;
            syncSegmentedGroupUI("data-sync-checkbox", "cutInternalSilences", saved.cutInternalSilences ? "true" : "false");
        }
        if (typeof saved.organizeByScript === "boolean" && organizeByScript) {
            organizeByScript.checked = saved.organizeByScript;
            syncSegmentedGroupUI("data-sync-checkbox", "organizeByScript", saved.organizeByScript ? "true" : "false");
        }

        applyRangeSetting(silenceThreshold, saved.silenceThreshold, -55, -22);
        applyRangeSetting(minSilenceSec, saved.minSilenceSec, 0.15, 1.00);
        applyRangeSetting(lowVoiceDrop, saved.lowVoiceDrop, 3.5, 14.0);
        applyRangeSetting(divergenceThreshold, saved.divergenceThreshold, 70, 96);

        if (lblSilence && silenceThreshold) lblSilence.textContent = silenceThreshold.value + " dB";
        if (lblMinSilence && minSilenceSec) lblMinSilence.textContent = Number(minSilenceSec.value).toFixed(2) + "s";
        if (lblLowVoice && lowVoiceDrop) lblLowVoice.textContent = "-" + Number(lowVoiceDrop.value).toFixed(1) + " dB";
        if (lblDivergence && divergenceThreshold) lblDivergence.textContent = divergenceThreshold.value + "%";
        if (typeof saved.ffmpegPath === "string") {
            configuredFfmpegPath = saved.ffmpegPath.trim();
        }
        updateFfmpegDisplayUI();
    }

    function updateFfmpegDisplayUI() {
        if (!lblFfmpegPath) return;
        if (configuredFfmpegPath) {
            lblFfmpegPath.textContent = configuredFfmpegPath;
            lblFfmpegPath.title = configuredFfmpegPath;
            if (btnClearFfmpeg) btnClearFfmpeg.classList.remove("hidden");
        } else {
            lblFfmpegPath.textContent = "Automático (PyAV integrado)";
            lblFfmpegPath.title = "Automático (PyAV integrado — evita bloqueio de FFmpeg externo)";
            if (btnClearFfmpeg) btnClearFfmpeg.classList.add("hidden");
        }
    }

    function validateAndSetFfmpegPath(rawPath) {
        var cleaned = String(rawPath || "").trim().replace(/^["']|["']$/g, "");
        if (!cleaned) {
            configuredFfmpegPath = "";
            updateFfmpegDisplayUI();
            saveUserSettings();
            return true;
        }
        if (typeof require === "undefined") {
            alert("O ambiente Node.js do CEP não está disponível para validar o FFmpeg.");
            return false;
        }
        var fs = require("fs");
        var path = require("path");
        var os = require("os");
        var crypto = require("crypto");

        var absPath = path.resolve(cleaned);
        var baseLower = path.basename(absPath).toLowerCase();
        if (baseLower !== "ffmpeg.exe" && baseLower !== "ffmpeg") {
            alert("Arquivo inválido: selecione exatamente o executável 'ffmpeg.exe'.");
            return false;
        }
        var lowNorm = absPath.replace(/\//g, "\\").toLowerCase();
        var tmpNorm = os.tmpdir().replace(/\//g, "\\").toLowerCase();
        if (lowNorm.indexOf(tmpNorm) === 0 || lowNorm.indexOf("\\temp\\") !== -1) {
            alert("Por segurança, não selecione um FFmpeg dentro da pasta Temp. Instale o FFmpeg em uma pasta fixa (ex.: C:\\ffmpeg\\bin\\ffmpeg.exe).");
            return false;
        }
        if (lowNorm.indexOf("\\microsoft\\winget\\packages\\") !== -1 && lowNorm.indexOf("shared") !== -1) {
            alert("O pacote Gyan.FFmpeg.Shared do WinGet usa DLLs externas sem assinatura bloqueadas pelo Controle Inteligente de Aplicativos do Windows.\n\nUse uma build estática em pasta fixa (ex.: C:\\ffmpeg\\bin\\ffmpeg.exe) ou deixe no modo Automático (PyAV integrado).");
            return false;
        }
        if (!fs.existsSync(absPath) || !fs.statSync(absPath).isFile()) {
            alert("Arquivo não encontrado: " + absPath);
            return false;
        }
        try {
            var hash = crypto.createHash("sha256").update(fs.readFileSync(absPath)).digest("hex").toUpperCase();
            configuredFfmpegPath = absPath;
            updateFfmpegDisplayUI();
            saveUserSettings();
            if (lblFfmpegPath) {
                lblFfmpegPath.title = absPath + " (SHA-256: " + hash + ")";
            }
            return true;
        } catch (err) {
            alert("Sem permissão para ler o arquivo selecionado (" + absPath + "): " + err.message);
            return false;
        }
    }

    if (btnSelectFfmpeg) {
        btnSelectFfmpeg.addEventListener("click", function () {
            if (window.cep && window.cep.fs && typeof window.cep.fs.showOpenDialog === "function") {
                try {
                    var dlg = window.cep.fs.showOpenDialog(false, false, "Selecionar ffmpeg.exe confiável", "", ["exe"]);
                    if (dlg && dlg.err === 0 && dlg.data && dlg.data.length > 0) {
                        validateAndSetFfmpegPath(dlg.data[0]);
                        return;
                    }
                } catch (eDlg) {}
            }
            if (fileInputFfmpeg) {
                fileInputFfmpeg.value = "";
                fileInputFfmpeg.click();
            }
        });
    }
    if (fileInputFfmpeg) {
        fileInputFfmpeg.addEventListener("change", function (e) {
            var file = e.target.files && e.target.files[0];
            if (!file) return;
            var filePath = file.path || "";
            if (!filePath) {
                alert("Não foi possível ler o caminho completo do arquivo neste ambiente.");
                return;
            }
            validateAndSetFfmpegPath(filePath);
        });
    }
    if (btnClearFfmpeg) {
        btnClearFfmpeg.addEventListener("click", function () {
            configuredFfmpegPath = "";
            updateFfmpegDisplayUI();
            saveUserSettings();
        });
    }

    function updateScriptModeUI() {
        var useScript = useScriptMode ? Boolean(useScriptMode.checked) : true;
        if (scriptCard) {
            if (useScript) {
                scriptCard.classList.remove("hidden");
            } else {
                scriptCard.classList.add("hidden");
            }
        }
        var scriptOnlyRows = document.querySelectorAll("[data-script-only='true']");
        scriptOnlyRows.forEach(function (row) {
            if (useScript) {
                row.classList.remove("hidden");
            } else {
                row.classList.add("hidden");
            }
        });
        if (lblScriptModeHint) {
            lblScriptModeHint.textContent = useScript ? "IA + Roteiro + Silêncios" : "Somente corte de silêncios";
        }
        if (headerSubtitle) {
            headerSubtitle.textContent = useScript ? "Decupagem guiada por roteiro" : "Corte automático de silêncios";
        }
        if (btnRunLabel) {
            btnRunLabel.textContent = useScript ? "Transcrever & Decupar" : "Cortar Silêncios";
        }
    }

    // Sincronização dos controles segmentados (pílulas) com os inputs nativos + salvamento automático
    function initSegmentedControls() {
        var selectGroups = document.querySelectorAll(".segmented-control[data-sync-select]");
        selectGroups.forEach(function (group) {
            var targetId = group.getAttribute("data-sync-select");
            var selectEl = document.getElementById(targetId);
            if (!selectEl) return;

            var buttons = group.querySelectorAll(".seg-btn");
            buttons.forEach(function (btn) {
                btn.addEventListener("click", function () {
                    var val = btn.getAttribute("data-value");
                    selectEl.value = val;
                    buttons.forEach(function (b) { b.classList.remove("active"); });
                    btn.classList.add("active");
                    if (targetId === "whisperModel" && lblWhisperDesc) {
                        lblWhisperDesc.textContent = btn.getAttribute("data-desc") || btn.textContent;
                    }
                    saveUserSettings();
                });
            });
        });

        var checkGroups = document.querySelectorAll(".segmented-control[data-sync-checkbox]");
        checkGroups.forEach(function (group) {
            var targetId = group.getAttribute("data-sync-checkbox");
            var checkEl = document.getElementById(targetId);
            if (!checkEl) return;

            var buttons = group.querySelectorAll(".seg-btn");
            buttons.forEach(function (btn) {
                btn.addEventListener("click", function () {
                    var isTrue = btn.getAttribute("data-value") === "true";
                    checkEl.checked = isTrue;
                    buttons.forEach(function (b) { b.classList.remove("active"); });
                    btn.classList.add("active");
                    if (targetId === "useScriptMode") {
                        updateScriptModeUI();
                    }
                    saveUserSettings();
                });
            });
        });
    }

    initSegmentedControls();
    loadSavedSettings();
    updateScriptModeUI();

    // Compatível com CEF antigo (sem regex lookbehind)
    function updateSentenceCount() {
        var text = scriptInput.value.trim();
        if (!text) {
            sentenceCounter.textContent = "0 frases detectadas no roteiro";
            return;
        }
        var lines = text.split(/\r?\n/);
        var count = 0;
        for (var i = 0; i < lines.length; i++) {
            var cleaned = lines[i].replace(/\[[^\]]*\]/g, "").trim();
            if (!cleaned) continue;
            var parts = cleaned.replace(/([.!?])\s+/g, "$1\n").split("\n");
            for (var j = 0; j < parts.length; j++) {
                if (parts[j].trim()) count++;
            }
        }
        sentenceCounter.textContent = count + (count === 1 ? " frase detectada no roteiro" : " frases detectadas no roteiro");
    }

    scriptInput.addEventListener("input", updateSentenceCount);

    silenceThreshold.addEventListener("input", function () {
        lblSilence.textContent = silenceThreshold.value + " dB";
        saveUserSettings();
    });
    if (minSilenceSec) {
        minSilenceSec.addEventListener("input", function () {
            lblMinSilence.textContent = Number(minSilenceSec.value).toFixed(2) + "s";
            saveUserSettings();
        });
    }
    lowVoiceDrop.addEventListener("input", function () {
        lblLowVoice.textContent = "-" + Number(lowVoiceDrop.value).toFixed(1) + " dB";
        saveUserSettings();
    });
    divergenceThreshold.addEventListener("input", function () {
        lblDivergence.textContent = divergenceThreshold.value + "%";
        saveUserSettings();
    });

    btnLoadTxt.addEventListener("click", function () {
        fileInputTxt.click();
    });
    fileInputTxt.addEventListener("change", function (e) {
        var file = e.target.files[0];
        if (!file) return;
        var reader = new FileReader();
        reader.onload = function (evt) {
            scriptInput.value = evt.target.result;
            updateSentenceCount();
        };
        reader.readAsText(file, "UTF-8");
    });

    btnClearScript.addEventListener("click", function () {
        scriptInput.value = "";
        updateSentenceCount();
    });

    var tabButtons = document.querySelectorAll(".tab-btn");
    tabButtons.forEach(function (btn) {
        btn.addEventListener("click", function () {
            tabButtons.forEach(function (b) { b.classList.remove("active"); });
            document.querySelectorAll(".tab-content").forEach(function (tc) { tc.classList.remove("active"); });
            btn.classList.add("active");
            var targetId = btn.getAttribute("data-tab");
            document.getElementById(targetId).classList.add("active");
        });
    });

    function setProgress(percent, msg) {
        progressContainer.classList.remove("hidden");
        progressPercent.textContent = percent + "%";
        progressMessage.textContent = msg;
        progressBarFill.style.width = Math.min(100, Math.max(0, percent)) + "%";
    }

    function jumpPlayheadTo(seconds) {
        var seqArg = lastCreatedSequenceId ? JSON.stringify(lastCreatedSequenceId) : '""';
        csInterface.evalScript("Decupador_jumpToSeconds(" + Number(seconds) + ", " + seqArg + ")");
    }

    function getExtensionRootPath(os) {
        var extensionRoot = csInterface.getSystemPath(SystemPath.EXTENSION);
        if (os.platform() === "win32" && extensionRoot.indexOf("/") !== -1) {
            extensionRoot = extensionRoot.replace(/\//g, "\\");
        }
        return extensionRoot;
    }

    function getUserRuntimeDir(os, path) {
        var base = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
        return path.join(base, "EscalaCut", "runtime");
    }

    function probePythonHealth(pythonExePath, childProcess, requireFasterWhisper) {
        if (!pythonExePath) return false;
        var cacheKey = pythonExePath.toLowerCase() + "|" + (requireFasterWhisper ? "fw" : "ssl");
        if (typeof pythonProbeCache[cacheKey] === "boolean") {
            return pythonProbeCache[cacheKey];
        }
        try {
            var code = requireFasterWhisper
                ? "import _ssl, faster_whisper; print('EC_OK')"
                : "import _ssl, sys; assert sys.version_info >= (3, 10); print('EC_OK')";
            var res = childProcess.spawnSync(pythonExePath, ["-c", code], {
                encoding: "utf8",
                windowsHide: true,
                timeout: 12000
            });
            var ok = Boolean(res && res.status === 0 && res.stdout && res.stdout.indexOf("EC_OK") !== -1);
            pythonProbeCache[cacheKey] = ok;
            return ok;
        } catch (e) {
            pythonProbeCache[cacheKey] = false;
            return false;
        }
    }

    function getOfficialPythonCandidates(fs, path, os) {
        var runtimeDir = getUserRuntimeDir(os, path);
        var localApp = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
        var progFiles = process.env.ProgramFiles || "C:\\Program Files";
        var candidates = [
            path.join(runtimeDir, "python312-official", "python.exe"),
            path.join(localApp, "Programs", "Python", "Python312", "python.exe"),
            path.join(localApp, "Programs", "Python", "Python311", "python.exe"),
            path.join(localApp, "Programs", "Python", "Python313", "python.exe"),
            path.join(localApp, "Programs", "Python", "Python310", "python.exe"),
            path.join(progFiles, "Python312", "python.exe"),
            path.join(progFiles, "Python311", "python.exe"),
            path.join(progFiles, "Python313", "python.exe"),
            path.join(progFiles, "Python310", "python.exe"),
            "C:\\Python312\\python.exe",
            "C:\\Python311\\python.exe"
        ];
        var existing = [];
        for (var i = 0; i < candidates.length; i++) {
            try {
                if (fs.existsSync(candidates[i])) {
                    existing.push(candidates[i]);
                }
            } catch (e) {}
        }
        return existing;
    }

    function findOfficialSignedPython(fs, path, os, childProcess) {
        var cands = getOfficialPythonCandidates(fs, path, os);
        for (var i = 0; i < cands.length; i++) {
            if (probePythonHealth(cands[i], childProcess, false)) {
                return cands[i];
            }
        }
        // Fallback: verifica `python` no PATH (se assinado/saudável e Python >= 3.10)
        try {
            var res = childProcess.spawnSync("python", ["-c", "import _ssl, sys; assert sys.version_info >= (3, 10); print(sys.executable)"], {
                encoding: "utf8",
                windowsHide: true,
                timeout: 8000
            });
            if (res && res.status === 0 && res.stdout) {
                var exePath = res.stdout.trim().split(/\r?\n/)[0].trim();
                if (exePath && fs.existsSync(exePath) && exePath.toLowerCase().indexOf("python-build-standalone") === -1) {
                    return exePath;
                }
            }
        } catch (e) {}
        return null;
    }

    function hasFasterWhisperInVenv(pythonExePath, fs, path) {
        if (!pythonExePath || !fs.existsSync(pythonExePath)) return false;
        var venvRoot = path.dirname(path.dirname(pythonExePath));
        var fwDir = path.join(venvRoot, "Lib", "site-packages", "faster_whisper");
        return fs.existsSync(fwDir);
    }

    function findReadyPythonExecutable(extensionRoot, fs, path, os) {
        var childProcess = require("child_process");
        var runtimeDir = getUserRuntimeDir(os, path);
        var venvCandidates = [
            path.join(runtimeDir, ".venv", "Scripts", "python.exe"),
            path.join(extensionRoot, "backend", ".venv", "Scripts", "python.exe"),
            path.join(extensionRoot, ".venv", "Scripts", "python.exe")
        ];
        for (var i = 0; i < venvCandidates.length; i++) {
            if (hasFasterWhisperInVenv(venvCandidates[i], fs, path) && probePythonHealth(venvCandidates[i], childProcess, true)) {
                return venvCandidates[i];
            }
        }

        // Fallback inteligente: Python oficial assinado (Python.org) já instalado no PC com faster-whisper + _ssl OK
        var officialCands = getOfficialPythonCandidates(fs, path, os);
        for (var j = 0; j < officialCands.length; j++) {
            if (probePythonHealth(officialCands[j], childProcess, true)) {
                return officialCands[j];
            }
        }
        return null;
    }

    function resolvePythonExecutable(extensionRoot, fs, path, os) {
        var ready = findReadyPythonExecutable(extensionRoot, fs, path, os);
        if (ready) return ready;
        var childProcess = require("child_process");
        var official = findOfficialSignedPython(fs, path, os, childProcess);
        if (official) return official;
        var runtimeDir = getUserRuntimeDir(os, path);
        var fallbackCandidates = [
            path.join(runtimeDir, ".venv", "Scripts", "python.exe"),
            path.join(extensionRoot, "backend", ".venv", "Scripts", "python.exe"),
            path.join(extensionRoot, ".venv", "Scripts", "python.exe")
        ];
        for (var i = 0; i < fallbackCandidates.length; i++) {
            if (fs.existsSync(fallbackCandidates[i])) {
                return fallbackCandidates[i];
            }
        }
        return "python";
    }

    function setSetupProgress(percent, msg) {
        if (setupProgressWrap) setupProgressWrap.classList.remove("hidden");
        if (setupProgressPct) setupProgressPct.textContent = Math.round(percent) + "%";
        if (setupProgressMsg) setupProgressMsg.textContent = msg;
        if (setupProgressFill) setupProgressFill.style.width = Math.min(100, Math.max(0, percent)) + "%";
    }

    function checkRuntimeOnStartup() {
        if (typeof require === "undefined" || !setupCard) return;
        try {
            var fs = require("fs");
            var path = require("path");
            var os = require("os");
            var childProcess = require("child_process");
            var extRoot = getExtensionRootPath(os);
            var readyPy = findReadyPythonExecutable(extRoot, fs, path, os);
            if (!readyPy) {
                setupCard.classList.remove("hidden");
                var oldVenvPy = path.join(getUserRuntimeDir(os, path), ".venv", "Scripts", "python.exe");
                if (fs.existsSync(oldVenvPy) && !probePythonHealth(oldVenvPy, childProcess, false)) {
                    if (setupSubtitle) {
                        setupSubtitle.textContent = "O Controle de Aplicativos do Windows bloqueou o Python não assinado anterior. Clique abaixo para migrar para o Python oficial assinado (Python.org).";
                    }
                }
            } else {
                setupCard.classList.add("hidden");
            }
        } catch (e) {}
    }

    function downloadFileNode(urlStr, destPath, onProgress, callback) {
        var https = require("https");
        var http = require("http");
        var fs = require("fs");

        function doRequest(currentUrl, redirectsLeft) {
            if (redirectsLeft <= 0) {
                callback(new Error("Muitos redirecionamentos ao baixar: " + urlStr));
                return;
            }
            var client = currentUrl.indexOf("https://") === 0 ? https : http;
            var req = client.get(currentUrl, {
                headers: {
                    "User-Agent": "EscalaCut/2.2",
                    "Cache-Control": "no-cache"
                }
            }, function (res) {
                if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
                    res.resume();
                    doRequest(res.headers.location, redirectsLeft - 1);
                    return;
                }
                if (res.statusCode !== 200) {
                    res.resume();
                    callback(new Error("Falha HTTP " + res.statusCode + " ao baixar " + currentUrl));
                    return;
                }
                var totalBytes = parseInt(res.headers["content-length"] || "0", 10);
                var downloaded = 0;
                var file = fs.createWriteStream(destPath);
                res.on("data", function (chunk) {
                    downloaded += chunk.length;
                    if (onProgress) onProgress(downloaded, totalBytes);
                });
                res.pipe(file);
                file.on("finish", function () {
                    file.close(function () { callback(null); });
                });
                file.on("error", function (err) {
                    try { fs.unlinkSync(destPath); } catch (e) {}
                    callback(err);
                });
            });
            req.setTimeout(30000, function () {
                req.destroy(new Error("Tempo limite excedido ao baixar o arquivo."));
            });
            req.on("error", function (err) {
                callback(err);
            });
        }

        doRequest(urlStr, 8);
    }

    function spawnAsync(cmd, args, envExtra, callback) {
        var childProcess = require("child_process");
        var envObj = Object.assign({}, process.env, envExtra || {});
        var proc = childProcess.spawn(cmd, args, { env: envObj, windowsHide: true });
        var stdout = "";
        var stderr = "";
        proc.stdout.on("data", function (d) { stdout += d.toString("utf8"); });
        proc.stderr.on("data", function (d) { stderr += d.toString("utf8"); });
        proc.on("error", function (err) { callback(err, stdout, stderr); });
        proc.on("close", function (code) {
            if (code !== 0) {
                callback(new Error((stderr || stdout || ("Código " + code)).trim()), stdout, stderr);
            } else {
                callback(null, stdout, stderr);
            }
        });
    }

    function detectNvidiaGpu(fs, childProcess) {
        var candidates = [
            "C:\\Windows\\System32\\nvidia-smi.exe",
            "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe",
            "nvidia-smi"
        ];
        for (var i = 0; i < candidates.length; i++) {
            var bin = candidates[i];
            if (bin.indexOf("\\") !== -1 && !fs.existsSync(bin)) continue;
            try {
                var res = childProcess.spawnSync(bin, ["-L"], { encoding: "utf8", windowsHide: true, timeout: 6000 });
                if (res && res.status === 0 && res.stdout && res.stdout.indexOf("GPU") !== -1) {
                    return true;
                }
            } catch (e) {}
        }
        return false;
    }

    function findFileRecursive(dir, targetNameLower, fs, path) {
        var entries = fs.readdirSync(dir);
        for (var i = 0; i < entries.length; i++) {
            var full = path.join(dir, entries[i]);
            var stat;
            try { stat = fs.statSync(full); } catch (e) { continue; }
            if (stat.isDirectory()) {
                var found = findFileRecursive(full, targetNameLower, fs, path);
                if (found) return found;
            } else if (entries[i].toLowerCase() === targetNameLower) {
                return full;
            }
        }
        return null;
    }

    function runInPanelRuntimeSetup() {
        if (isInstallingRuntime) return;
        if (typeof require === "undefined") {
            alert("O ambiente Node.js do CEP não está habilitado.");
            return;
        }

        var fs = require("fs");
        var path = require("path");
        var os = require("os");
        var childProcess = require("child_process");

        isInstallingRuntime = true;
        btnInstallRuntime.disabled = true;
        btnRunDecupagem.disabled = true;

        var extRoot = getExtensionRootPath(os);
        var runtimeDir = getUserRuntimeDir(os, path);
        var toolsDir = path.join(runtimeDir, "tools");
        var binDir = path.join(runtimeDir, "bin");
        var venvDir = path.join(runtimeDir, ".venv");
        var venvPython = path.join(venvDir, "Scripts", "python.exe");
        var uvExe = path.join(toolsDir, "uv.exe");
        var uvEnv = {
            UV_PYTHON_INSTALL_DIR: path.join(runtimeDir, "python"),
            UV_CACHE_DIR: path.join(runtimeDir, "uv-cache"),
            PYTHONIOENCODING: "utf-8",
            HF_HUB_DISABLE_SYMLINKS_WARNING: "1"
        };

        function failSetup(errMsg) {
            isInstallingRuntime = false;
            btnInstallRuntime.disabled = false;
            btnRunDecupagem.disabled = false;
            setSetupProgress(0, "Erro na configuração.");
            alert("Não foi possível concluir a configuração automática:\n\n" + errMsg);
        }

        try {
            fs.mkdirSync(toolsDir, { recursive: true });
            fs.mkdirSync(binDir, { recursive: true });
        } catch (mkErr) {
            failSetup(mkErr.toString());
            return;
        }

        function step5ValidateModel() {
            setSetupProgress(86, "5/5 Baixando e validando Whisper Large-v3-Turbo...");
            var backendDir = path.join(extRoot, "backend");
            var pyCode = [
                "import sys",
                "sys.path.insert(0, " + JSON.stringify(backendDir) + ")",
                "import decupador_engine, ctranslate2",
                "from faster_whisper import WhisperModel",
                "dev = 'cuda' if ctranslate2.get_cuda_device_count() > 0 else 'cpu'",
                "ctype = 'float16' if dev == 'cuda' else 'int8'",
                "try:",
                "    WhisperModel('large-v3-turbo', device=dev, compute_type=ctype)",
                "except Exception:",
                "    WhisperModel('large-v3-turbo', device='cpu', compute_type='int8')",
                "print('OK')"
            ].join("\n");

            spawnAsync(venvPython, ["-c", pyCode], uvEnv, function (valErr) {
                pythonProbeCache = {};
                if (valErr) {
                    failSetup("Falha ao validar o motor Whisper/SSL: " + valErr.message);
                    return;
                }
                isInstallingRuntime = false;
                btnRunDecupagem.disabled = false;
                setSetupProgress(100, "Motor IA configurado e pronto para uso!");
                if (setupSubtitle) {
                    setupSubtitle.textContent = "Tudo pronto! Você já pode colar o roteiro e decupar.";
                }
                setTimeout(function () {
                    if (setupCard) setupCard.classList.add("hidden");
                }, 2200);
            });
        }

        function step4CheckAudioBackend() {
            setSetupProgress(74, "4/5 Validando decodificador de áudio integrado (PyAV)...");
            spawnAsync(venvPython, ["-c", "import av; print('PYAV_OK')"], uvEnv, function (avErr) {
                if (avErr) {
                    failSetup("Falha ao validar o decodificador PyAV: " + avErr.message);
                    return;
                }
                step5ValidateModel();
            });
        }

        function step3InstallPackages() {
            var hasGpu = detectNvidiaGpu(fs, childProcess);
            var pkgs = ["faster-whisper>=1.1.0", "numpy>=1.24.0"];
            if (hasGpu) {
                pkgs.push("nvidia-cublas-cu12", "nvidia-cudnn-cu12");
                setSetupProgress(42, "3/5 GPU NVIDIA detectada! Instalando Whisper + CUDA 12...");
            } else {
                setSetupProgress(42, "3/5 Instalando Whisper (modo CPU otimizado)...");
            }
            if (fs.existsSync(uvExe)) {
                var args = ["pip", "install", "--python", venvPython].concat(pkgs);
                spawnAsync(uvExe, args, uvEnv, function (err) {
                    if (err) {
                        // Fallback seguro usando pip nativo do próprio Python oficial assinado
                        var pipArgs = ["-m", "pip", "install", "--upgrade"].concat(pkgs);
                        spawnAsync(venvPython, pipArgs, uvEnv, function (pipErr) {
                            if (pipErr) {
                                failSetup("Falha ao instalar pacotes de IA: " + pipErr.message);
                                return;
                            }
                            step4CheckAudioBackend();
                        });
                        return;
                    }
                    step4CheckAudioBackend();
                });
            } else {
                var pipArgs2 = ["-m", "pip", "install", "--upgrade"].concat(pkgs);
                spawnAsync(venvPython, pipArgs2, uvEnv, function (pipErr2) {
                    if (pipErr2) {
                        failSetup("Falha ao instalar pacotes de IA: " + pipErr2.message);
                        return;
                    }
                    step4CheckAudioBackend();
                });
            }
        }

        function createVenvFromSignedPython(basePythonExe) {
            setSetupProgress(34, "2/5 Criando ambiente virtual com Python oficial assinado...");
            spawnAsync(basePythonExe, ["-m", "venv", venvDir], uvEnv, function (errVenv) {
                if (errVenv) {
                    failSetup("Falha ao criar ambiente virtual com Python oficial: " + errVenv.message);
                    return;
                }
                pythonProbeCache = {};
                if (!probePythonHealth(venvPython, childProcess, false)) {
                    failSetup("O ambiente virtual criado não conseguiu carregar _ssl. Verifique as permissões de Controle de Aplicativos do Windows.");
                    return;
                }
                step3InstallPackages();
            });
        }

        function step2CreatePythonVenv() {
            // Se o .venv já existe E passa no teste real de _ssl (assinatura válida), reutiliza
            if (fs.existsSync(venvPython) && probePythonHealth(venvPython, childProcess, false)) {
                step3InstallPackages();
                return;
            }

            // Se existir um .venv antigo criado com Python não assinado (bloqueado pelo Smart App Control), remove antes de recriar
            if (fs.existsSync(venvDir)) {
                setSetupProgress(20, "2/5 Removendo ambiente antigo não assinado...");
                try {
                    if (fs.rmSync) {
                        fs.rmSync(venvDir, { recursive: true, force: true });
                    }
                } catch (rmErr) {}
            }

            // 1. Prioriza Python 3.10+ oficial assinado (Python.org) já instalado no computador
            var existingOfficial = findOfficialSignedPython(fs, path, os, childProcess);
            if (existingOfficial) {
                createVenvFromSignedPython(existingOfficial);
                return;
            }

            // 2. Caso não haja Python oficial instalado: baixa o instalador oficial assinado da Python Software Foundation (Python.org)
            var officialDir = path.join(runtimeDir, "python312-official");
            var officialExe = path.join(officialDir, "python.exe");
            var pyInstaller = path.join(os.tmpdir(), "escalacut_python_3_12_10_amd64.exe");
            setSetupProgress(22, "2/5 Baixando Python 3.12 oficial assinado (Python.org)...");
            downloadFileNode(
                "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe",
                pyInstaller,
                function (dl, tot) {
                    if (tot > 0) {
                        var pct = 22 + Math.round((dl / tot) * 8);
                        setSetupProgress(pct, "2/5 Baixando Python 3.12 oficial (" + Math.round((dl / tot) * 100) + "%)...");
                    }
                },
                function (dlErr) {
                    if (dlErr) {
                        failSetup("Falha ao baixar o Python 3.12 oficial da Python.org: " + dlErr.message);
                        return;
                    }
                    setSetupProgress(31, "2/5 Instalando Python 3.12 oficial isolado (assinado)...");
                    var installArgs = [
                        "/quiet",
                        "InstallAllUsers=0",
                        "PrependPath=0",
                        "Include_test=0",
                        "Include_doc=0",
                        "Include_tcltk=0",
                        "Include_launcher=0",
                        "Shortcuts=0",
                        "TargetDir=" + officialDir
                    ];
                    spawnAsync(pyInstaller, installArgs, null, function (instErr) {
                        try { fs.unlinkSync(pyInstaller); } catch (e) {}
                        if (instErr || !fs.existsSync(officialExe)) {
                            failSetup("Falha ao instalar Python 3.12 oficial: " + (instErr ? instErr.message : "python.exe não encontrado."));
                            return;
                        }
                        createVenvFromSignedPython(officialExe);
                    });
                }
            );
        }

        function step1InstallUv() {
            if (fs.existsSync(uvExe)) {
                step2CreatePythonVenv();
                return;
            }
            setSetupProgress(6, "1/5 Baixando gerenciador Python portátil (uv)...");
            var uvZip = path.join(os.tmpdir(), "escalacut_uv.zip");
            var uvExtract = path.join(os.tmpdir(), "escalacut_uv_extract_" + Date.now());
            downloadFileNode(
                "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
                uvZip,
                function (dl, tot) {
                    if (tot > 0) {
                        var pct = 6 + Math.round((dl / tot) * 10);
                        setSetupProgress(pct, "1/5 Baixando gerenciador Python (" + Math.round((dl / tot) * 100) + "%)...");
                    }
                },
                function (dlErr) {
                    if (dlErr) {
                        failSetup("Falha ao baixar uv (verifique sua conexão com a internet): " + dlErr.message);
                        return;
                    }
                    setSetupProgress(18, "1/5 Extraindo gerenciador Python...");
                    try { fs.mkdirSync(uvExtract, { recursive: true }); } catch (e) {}
                    var tarBin = fs.existsSync("C:\\Windows\\System32\\tar.exe") ? "C:\\Windows\\System32\\tar.exe" : "tar";
                    spawnAsync(tarBin, ["-xf", uvZip, "-C", uvExtract], null, function (tarErr) {
                        try { fs.unlinkSync(uvZip); } catch (e) {}
                        if (tarErr) {
                            failSetup("Falha ao extrair uv.zip: " + tarErr.message);
                            return;
                        }
                        var foundUv = findFileRecursive(uvExtract, "uv.exe", fs, path);
                        if (!foundUv) {
                            failSetup("uv.exe não encontrado após extração.");
                            return;
                        }
                        try {
                            fs.copyFileSync(foundUv, uvExe);
                        } catch (cpErr) {
                            failSetup("Falha ao copiar uv.exe: " + cpErr.message);
                            return;
                        }
                        step2CreatePythonVenv();
                    });
                }
            );
        }

        step1InstallUv();
    }

    if (btnInstallRuntime) {
        btnInstallRuntime.addEventListener("click", runInPanelRuntimeSetup);
    }

    checkRuntimeOnStartup();

    // =========================================================================
    // Atualizador GitHub (https://github.com/SimplesmenteSimples/EscalaCut)
    // =========================================================================

    function getUpdaterLib() {
        if (updaterLib) return updaterLib;
        if (typeof window !== "undefined" && window.EscalaCutUpdater) {
            updaterLib = window.EscalaCutUpdater;
            return updaterLib;
        }
        try {
            if (typeof require !== "undefined") {
                var path = require("path");
                var os = require("os");
                updaterLib = require(path.join(getExtensionRootPath(os), "client", "updater.js"));
                return updaterLib;
            }
        } catch (e) {}
        return null;
    }

    function getInstalledAppVersion(fs, path, os) {
        var upd = getUpdaterLib();
        try {
            var extRoot = getExtensionRootPath(os);
            var manifestPath = path.join(extRoot, "CSXS", "manifest.xml");
            if (fs.existsSync(manifestPath)) {
                var xml = fs.readFileSync(manifestPath, "utf8");
                var mBundle = xml.match(/ExtensionBundleVersion="([^"]+)"/);
                var rawVer = (mBundle && mBundle[1]) ? mBundle[1] : "";
                if (!rawVer) {
                    var mExt = xml.match(/<Extension\b[^>]*\bVersion="([^"]+)"/);
                    if (mExt && mExt[1]) rawVer = mExt[1];
                }
                if (rawVer) {
                    if (upd) {
                        var normalized = upd.normalizeVersionTag(rawVer);
                        if (normalized) return normalized;
                    } else {
                        return rawVer.replace(/\.0$/, "");
                    }
                }
            }
        } catch (e) {}
        return upd ? (upd.normalizeVersionTag(FALLBACK_APP_VERSION) || "2.0") : "2.0";
    }

    function syncVersionBadgeFromManifest() {
        if (typeof require === "undefined" || !appVersionPill) return;
        try {
            var fs = require("fs");
            var path = require("path");
            var os = require("os");
            var installed = getInstalledAppVersion(fs, path, os);
            if (installed) {
                appVersionPill.textContent = installed;
            }
        } catch (e) {}
    }

    syncVersionBadgeFromManifest();

    function fetchTextUrlNode(urlStr, callback) {
        var https = require("https");
        var http = require("http");

        function doReq(curUrl, redirectsLeft) {
            if (redirectsLeft <= 0) {
                callback(new Error("Muitos redirecionamentos."), 0, "", {});
                return;
            }
            var client = curUrl.indexOf("https://") === 0 ? https : http;
            var settled = false;
            function done(err, status, body, headers) {
                if (settled) return;
                settled = true;
                callback(err, status, body, headers || {});
            }

            var req = client.get(curUrl, {
                headers: {
                    "User-Agent": "EscalaCut/2.2",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "Cache-Control": "no-cache, no-store, max-age=0",
                    "Pragma": "no-cache"
                }
            }, function (res) {
                if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
                    res.resume();
                    doReq(res.headers.location, redirectsLeft - 1);
                    return;
                }
                var body = "";
                res.setEncoding("utf8");
                res.on("data", function (chunk) { body += chunk; });
                res.on("end", function () {
                    done(null, res.statusCode, body, res.headers || {});
                });
            });
            req.setTimeout(15000, function () {
                req.destroy(new Error("Tempo limite excedido ao consultar o GitHub."));
            });
            req.on("error", function (err) {
                done(err, 0, "", {});
            });
        }

        doReq(urlStr, 6);
    }

    function isAllowedGitHubUrl(urlStr) {
        var upd = getUpdaterLib();
        if (upd) return upd.isAllowedGitHubUrl(urlStr);
        if (!urlStr || typeof urlStr !== "string") return false;
        return /^https:\/\/([a-z0-9-]+\.)?(github\.com|githubusercontent\.com)\//i.test(urlStr);
    }

    function setUpdateCardState(title, msg, opts) {
        opts = opts || {};
        if (updateCard) updateCard.classList.remove("hidden");
        if (updateTitle) updateTitle.textContent = title;
        if (updateMessage) updateMessage.textContent = msg;

        if (updateProgressWrap) {
            if (opts.showProgress) {
                updateProgressWrap.classList.remove("hidden");
                if (updateProgressPct) updateProgressPct.textContent = Math.round(opts.percent || 0) + "%";
                if (updateProgressMsg) updateProgressMsg.textContent = opts.progressMsg || "Baixando...";
                if (updateProgressFill) updateProgressFill.style.width = Math.min(100, Math.max(0, opts.percent || 0)) + "%";
            } else {
                updateProgressWrap.classList.add("hidden");
            }
        }

        var showOpen = Boolean(opts.showOpenFolder);
        var showReload = Boolean(opts.showReload);
        if (btnOpenDownloadedUpdate) {
            if (showOpen) btnOpenDownloadedUpdate.classList.remove("hidden");
            else btnOpenDownloadedUpdate.classList.add("hidden");
        }
        if (btnReloadPanel) {
            if (showReload) btnReloadPanel.classList.remove("hidden");
            else btnReloadPanel.classList.add("hidden");
        }
        if (updateActionsRow) {
            if (showOpen || showReload) updateActionsRow.classList.remove("hidden");
            else updateActionsRow.classList.add("hidden");
        }
    }

    function copyDirContentsRecursive(srcDir, dstDir, fs, path) {
        if (!fs.existsSync(srcDir)) return;
        fs.mkdirSync(dstDir, { recursive: true });
        var entries = fs.readdirSync(srcDir);
        for (var i = 0; i < entries.length; i++) {
            var name = entries[i];
            var srcPath = path.join(srcDir, name);
            var dstPath = path.join(dstDir, name);
            var stat = fs.statSync(srcPath);
            if (stat.isDirectory()) {
                copyDirContentsRecursive(srcPath, dstPath, fs, path);
            } else {
                fs.copyFileSync(srcPath, dstPath);
            }
        }
    }

    function canApplyInPlaceUpdate(extRoot, fs, path) {
        // Nunca altera diretamente instalações assinadas dentro de Program Files
        if (/program files/i.test(extRoot)) return false;
        try {
            var probe = path.join(extRoot, ".escalacut_write_test_" + Date.now());
            fs.writeFileSync(probe, "ok", "utf8");
            fs.unlinkSync(probe);
            return true;
        } catch (e) {
            return false;
        }
    }

    function findManifestRootDir(baseDir, fs, path) {
        var direct = path.join(baseDir, "CSXS", "manifest.xml");
        if (fs.existsSync(direct)) return baseDir;
        var entries;
        try { entries = fs.readdirSync(baseDir); } catch (e) { return null; }
        for (var i = 0; i < entries.length; i++) {
            var sub = path.join(baseDir, entries[i]);
            try {
                if (fs.statSync(sub).isDirectory()) {
                    var found = findManifestRootDir(sub, fs, path);
                    if (found) return found;
                }
            } catch (e2) {}
        }
        return null;
    }

    function finishUpdateCheck() {
        isCheckingUpdate = false;
        if (btnCheckUpdate) {
            btnCheckUpdate.disabled = false;
            btnCheckUpdate.classList.remove("is-spinning");
        }
    }

    function downloadAndApplyUpdate(updateInfo, currentVer, fs, path, os) {
        if (!isAllowedGitHubUrl(updateInfo.downloadUrl)) {
            setUpdateCardState("Link inválido", "O link de download retornado não pertence ao GitHub.");
            finishUpdateCheck();
            return;
        }

        var downloadsDir = path.join(os.homedir(), "Downloads");
        try { fs.mkdirSync(downloadsDir, { recursive: true }); } catch (e) {}
        var safeFileName = String(updateInfo.fileName || ("EscalaCut_" + updateInfo.version + ".zxp")).replace(/[\\/:*?"<>|]/g, "_");
        var destPath = path.join(downloadsDir, safeFileName);
        lastDownloadedUpdatePath = destPath;

        setUpdateCardState(
            "Nova versão encontrada: " + updateInfo.version,
            "Baixando " + safeFileName + " do GitHub (atual: " + currentVer + ")...",
            { showProgress: true, percent: 8, progressMsg: "Conectando ao GitHub..." }
        );

        downloadFileNode(
            updateInfo.downloadUrl,
            destPath,
            function (dl, tot) {
                var pct = tot > 0 ? Math.max(10, Math.min(88, Math.round((dl / tot) * 80) + 8)) : 50;
                var kb = Math.round(dl / 1024);
                var pMsg = tot > 0 ? ("Baixando " + safeFileName + " (" + Math.round((dl / tot) * 100) + "%)...") : ("Baixando " + kb + " KB...");
                setUpdateCardState(
                    "Nova versão encontrada: " + updateInfo.version,
                    "Baixando atualização de SimplesmenteSimples/EscalaCut...",
                    { showProgress: true, percent: pct, progressMsg: pMsg }
                );
            },
            function (dlErr) {
                if (dlErr) {
                    setUpdateCardState("Erro ao baixar atualização", "Não foi possível baixar do GitHub: " + dlErr.message);
                    finishUpdateCheck();
                    return;
                }

                var extRoot = getExtensionRootPath(os);
                var isArchive = /\.(zxp|zip)$/i.test(safeFileName);
                var canInPlace = isArchive && canApplyInPlaceUpdate(extRoot, fs, path);

                if (!canInPlace) {
                    setUpdateCardState(
                        "Atualização " + updateInfo.version + " baixada!",
                        "Salva em Downloads (" + safeFileName + "). Clique em 'Abrir na Pasta' e arraste o arquivo .zxp para o ZXP Installer.",
                        { showProgress: true, percent: 100, progressMsg: "Download concluído!", showOpenFolder: true, showReload: false }
                    );
                    finishUpdateCheck();
                    return;
                }

                setUpdateCardState(
                    "Aplicando atualização " + updateInfo.version + "...",
                    "Extraindo arquivos atualizados (preservando seu motor IA e Python)...",
                    { showProgress: true, percent: 92, progressMsg: "Instalando arquivos do painel..." }
                );

                var extractDir = path.join(os.tmpdir(), "escalacut_upd_" + Date.now());
                try { fs.mkdirSync(extractDir, { recursive: true }); } catch (eMk) {}
                var tarBin = fs.existsSync("C:\\Windows\\System32\\tar.exe") ? "C:\\Windows\\System32\\tar.exe" : "tar";

                spawnAsync(tarBin, ["-xf", destPath, "-C", extractDir], null, function (tarErr) {
                    if (tarErr) {
                        setUpdateCardState(
                            "Atualização " + updateInfo.version + " baixada!",
                            "O arquivo foi salvo em Downloads (" + safeFileName + "). Clique em 'Abrir na Pasta' para instalar.",
                            { showProgress: true, percent: 100, progressMsg: "Download concluído!", showOpenFolder: true, showReload: false }
                        );
                        finishUpdateCheck();
                        return;
                    }

                    var srcRoot = findManifestRootDir(extractDir, fs, path);
                    if (!srcRoot) {
                        setUpdateCardState(
                            "Atualização " + updateInfo.version + " baixada!",
                            "Arquivo salvo em Downloads (" + safeFileName + "). Clique em 'Abrir na Pasta' para instalar.",
                            { showProgress: true, percent: 100, progressMsg: "Download concluído!", showOpenFolder: true, showReload: false }
                        );
                        finishUpdateCheck();
                        return;
                    }

                    try {
                        copyDirContentsRecursive(path.join(srcRoot, "CSXS"), path.join(extRoot, "CSXS"), fs, path);
                        copyDirContentsRecursive(path.join(srcRoot, "client"), path.join(extRoot, "client"), fs, path);
                        copyDirContentsRecursive(path.join(srcRoot, "host"), path.join(extRoot, "host"), fs, path);
                        var srcEngine = path.join(srcRoot, "backend", "decupador_engine.py");
                        var srcReq = path.join(srcRoot, "backend", "requirements.txt");
                        if (fs.existsSync(srcEngine)) {
                            fs.mkdirSync(path.join(extRoot, "backend"), { recursive: true });
                            fs.copyFileSync(srcEngine, path.join(extRoot, "backend", "decupador_engine.py"));
                        }
                        if (fs.existsSync(srcReq)) {
                            fs.copyFileSync(srcReq, path.join(extRoot, "backend", "requirements.txt"));
                        }
                        setUpdateCardState(
                            "Atualizado para " + updateInfo.version + "!",
                            "Os arquivos foram atualizados e uma cópia ficou em Downloads. Clique em 'Recarregar Painel' (ou reinicie o Premiere).",
                            { showProgress: true, percent: 100, progressMsg: "Atualização concluída!", showOpenFolder: true, showReload: true }
                        );
                    } catch (cpErr) {
                        setUpdateCardState(
                            "Atualização " + updateInfo.version + " baixada!",
                            "Salva em Downloads (" + safeFileName + "). Clique em 'Abrir na Pasta' para instalar.",
                            { showProgress: true, percent: 100, progressMsg: "Download concluído!", showOpenFolder: true, showReload: false }
                        );
                    }
                    finishUpdateCheck();
                });
            }
        );
    }

    function checkAndDownloadGitHubUpdate() {
        if (isCheckingUpdate) return;
        if (typeof require === "undefined") {
            alert("O ambiente Node.js do CEP não está habilitado para buscar atualizações.");
            return;
        }

        var upd = getUpdaterLib();
        if (!upd) {
            alert("Módulo de atualização (updater.js) não encontrado.");
            return;
        }

        closeHelpPopover();
        isCheckingUpdate = true;
        if (btnCheckUpdate) {
            btnCheckUpdate.disabled = true;
            btnCheckUpdate.classList.add("is-spinning");
        }

        var fs = require("fs");
        var path = require("path");
        var os = require("os");
        var currentVer = getInstalledAppVersion(fs, path, os);

        setUpdateCardState(
            "Verificando atualizações...",
            "Consultando Release Latest em github.com/" + GITHUB_REPO_OWNER + "/" + GITHUB_REPO_NAME + " (versão atual: " + currentVer + ")...",
            { showProgress: false }
        );

        var latestRelUrl = upd.LATEST_RELEASE_API_URL;
        fetchTextUrlNode(latestRelUrl, function (err, status, body, headers) {
            if (err) {
                setUpdateCardState(
                    "Sem conexão com o GitHub",
                    "Não foi possível conectar ao GitHub: " + err.message
                );
                finishUpdateCheck();
                return;
            }

            if (status !== 200) {
                var httpErr = upd.classifyGitHubHttpError(status, headers, body);
                setUpdateCardState(httpErr.title, httpErr.message);
                finishUpdateCheck();
                return;
            }

            var rel;
            try {
                rel = JSON.parse(body);
            } catch (parseErr) {
                setUpdateCardState(
                    "Resposta inválida do GitHub",
                    "Não foi possível interpretar o JSON retornado pela API de Releases do GitHub."
                );
                finishUpdateCheck();
                return;
            }

            var evalResult = upd.evaluateGitHubRelease(currentVer, rel);
            if (evalResult.status !== "update_available") {
                setUpdateCardState(evalResult.title, evalResult.message);
                finishUpdateCheck();
                return;
            }

            downloadAndApplyUpdate({
                version: evalResult.remoteVersion,
                rawTag: evalResult.rawTag,
                fileName: evalResult.fileName,
                downloadUrl: evalResult.downloadUrl
            }, currentVer, fs, path, os);
        });
    }

    if (btnCheckUpdate) {
        btnCheckUpdate.addEventListener("click", checkAndDownloadGitHubUpdate);
    }
    if (btnCloseUpdateCard) {
        btnCloseUpdateCard.addEventListener("click", function () {
            if (updateCard) updateCard.classList.add("hidden");
        });
    }
    if (btnOpenDownloadedUpdate) {
        btnOpenDownloadedUpdate.addEventListener("click", function () {
            if (!lastDownloadedUpdatePath || typeof require === "undefined") return;
            try {
                var childProcess = require("child_process");
                childProcess.spawn("explorer.exe", ["/select," + lastDownloadedUpdatePath], { detached: true, stdio: "ignore" });
            } catch (e) {}
        });
    }
    if (btnReloadPanel) {
        btnReloadPanel.addEventListener("click", function () {
            window.location.reload();
        });
    }

    if (btnCancelDecupagem) {
        btnCancelDecupagem.addEventListener("click", function () {
            if (!activePythonProc) return;
            wasCancelledByUser = true;
            setProgress(0, "Cancelando transcrição...");
            try {
                activePythonProc.kill();
            } catch (eKill) {}
        });
    }

    btnRunDecupagem.addEventListener("click", function () {
        var useScript = useScriptMode ? Boolean(useScriptMode.checked) : true;
        var scriptText = scriptInput.value.trim();
        if (useScript && !scriptText) {
            alert("Por favor, cole ou importe o roteiro do vídeo (ou desative 'Corte por Roteiro' para cortar apenas silêncios).");
            return;
        }

        closeHelpPopover();
        btnRunDecupagem.disabled = true;
        var isOrganize = useScript && organizeByScript ? Boolean(organizeByScript.checked) : false;
        var collectAllClips = isOrganize || !useScript;
        setProgress(2, collectAllClips ? "Lendo os clipes na sequência ativa do Premiere Pro..." : "Lendo sequência e clipe ativo no Premiere Pro...");

        csInterface.evalScript("Decupador_getActiveClipInfo(" + (collectAllClips ? "true" : "false") + ")", function (rawResp) {
            var clipInfo;
            try {
                clipInfo = JSON.parse(rawResp);
            } catch (err) {
                btnRunDecupagem.disabled = false;
                setProgress(0, "Erro ao comunicar com o Premiere Pro.");
                alert("Falha ao ler resposta do ExtendScript: " + rawResp);
                return;
            }

            if (!clipInfo || clipInfo.status !== "success") {
                btnRunDecupagem.disabled = false;
                progressContainer.classList.add("hidden");
                alert((clipInfo && clipInfo.error) ? clipInfo.error : "Nenhum clipe ativo encontrado.");
                return;
            }

            runPythonDecupador(clipInfo, scriptText);
        });
    });

    function runPythonDecupador(clipInfo, scriptText) {
        if (typeof require === "undefined") {
            btnRunDecupagem.disabled = false;
            alert("O ambiente Node.js do CEP não está habilitado neste painel. Verifique o manifest.xml (--enable-nodejs).");
            return;
        }

        var fs = require("fs");
        var path = require("path");
        var os = require("os");
        var childProcess = require("child_process");

        var extensionRoot = getExtensionRootPath(os);
        var readyPython = findReadyPythonExecutable(extensionRoot, fs, path, os);
        if (!readyPython && setupCard && !setupCard.classList.contains("hidden")) {
            btnRunDecupagem.disabled = false;
            progressContainer.classList.add("hidden");
            alert("Antes da primeira decupagem, clique em 'Instalar Motor IA' no topo do painel para preparar o motor de transcrição.");
            return;
        }
        var pythonExe = readyPython || resolvePythonExecutable(extensionRoot, fs, path, os);
        var engineScript = path.join(extensionRoot, "backend", "decupador_engine.py");

        var jobId = Date.now();
        var jobJsonPath = path.join(os.tmpdir(), "ppro_decupador_job_" + jobId + ".json");
        var outJsonPath = path.join(os.tmpdir(), "ppro_decupador_out_" + jobId + ".json");

        var jobPayload = {
            sequence_name: clipInfo.sequence_name,
            target_sequence_id: clipInfo.sequence_id || "",
            clips: (clipInfo.clips && clipInfo.clips.length > 0) ? clipInfo.clips : null,
            clip_name: clipInfo.clip_name,
            media_path: clipInfo.media_path,
            project_item_node_id: clipInfo.project_item_node_id,
            media_start_sec: clipInfo.media_start_sec || 0.0,
            clip_in_point_sec: clipInfo.clip_in_point_sec || 0.0,
            premiere_source_base_sec: clipInfo.clip_in_point_sec || 0.0,
            clip_duration_sec: clipInfo.clip_duration_sec || null,
            timeline_start_sec: clipInfo.timeline_start_sec || 0.0,
            timeline_end_sec: clipInfo.timeline_end_sec || 0.0,
            video_track_index: clipInfo.video_track_index || 0,
            audio_track_index: clipInfo.audio_track_index || 0,
            is_audio_only: Boolean(clipInfo.is_audio_only),
            is_nested_sequence: Boolean(clipInfo.is_nested_sequence),
            audio_media_path: clipInfo.audio_media_path || "",
            audio_project_item_node_id: clipInfo.audio_project_item_node_id || "",
            audio_premiere_base_sec: clipInfo.audio_premiere_base_sec || 0.0,
            audio_file_seek_sec: clipInfo.audio_file_seek_sec || 0.0,
            script_text: scriptText,
            config: {
                use_script: useScriptMode ? Boolean(useScriptMode.checked) : true,
                whisper_model: whisperModel.value,
                language: languageSelect.value,
                silence_threshold_db: Number(silenceThreshold.value),
                low_voice_drop_db: Number(lowVoiceDrop.value),
                divergence_similarity_threshold: Number(divergenceThreshold.value) / 100.0,
                cut_internal_silences: Boolean(cutInternalSilences.checked),
                organize_by_script: (useScriptMode && !useScriptMode.checked) ? false : (organizeByScript ? Boolean(organizeByScript.checked) : false),
                padding_start_sec: 0.09,
                padding_end_sec: 0.12,
                min_internal_silence_sec: minSilenceSec ? Number(minSilenceSec.value) : 0.30,
                ffmpeg_path: configuredFfmpegPath || ""
            }
        };

        if (typeof clipInfo.media_start_offset_sec === "number") {
            jobPayload.media_start_offset_sec = clipInfo.media_start_offset_sec;
        }

        fs.writeFileSync(jobJsonPath, JSON.stringify(jobPayload, null, 2), "utf8");

        var extAudioMsg = clipInfo.audio_media_path ? " (+ áudio externo A1)" : "";
        setProgress(5, "Clipe: " + clipInfo.clip_name + " (" + formatTimecode(clipInfo.clip_duration_sec) + ")" + extAudioMsg);

        wasCancelledByUser = false;
        if (btnCancelDecupagem) btnCancelDecupagem.classList.remove("hidden");

        var proc = childProcess.spawn(pythonExe, [
            engineScript,
            "--job", jobJsonPath,
            "--output", outJsonPath
        ], {
            env: Object.assign({}, process.env, { PYTHONIOENCODING: "utf-8" }),
            windowsHide: true
        });
        activePythonProc = proc;

        var stderrLog = "";

        proc.on("error", function (spawnErr) {
            activePythonProc = null;
            if (btnCancelDecupagem) btnCancelDecupagem.classList.add("hidden");
            btnRunDecupagem.disabled = false;
            try { fs.unlinkSync(jobJsonPath); } catch (e) {}
            setProgress(0, "Falha ao iniciar motor Python.");
            alert("Não foi possível iniciar o motor Python (" + pythonExe + "):\n" + spawnErr.message);
        });

        proc.stdout.on("data", function (data) {
            var lines = data.toString("utf8").split(/\r?\n/);
            lines.forEach(function (line) {
                var idx = line.indexOf("PROGRESS_JSON:");
                if (idx !== -1) {
                    try {
                        var pObj = JSON.parse(line.substring(idx + 14));
                        setProgress(pObj.percent, pObj.message);
                    } catch (e) {}
                }
            });
        });

        proc.stderr.on("data", function (data) {
            stderrLog += data.toString("utf8");
        });

        proc.on("close", function (code, sig) {
            activePythonProc = null;
            if (btnCancelDecupagem) btnCancelDecupagem.classList.add("hidden");
            try { fs.unlinkSync(jobJsonPath); } catch (e) {}

            if (wasCancelledByUser) {
                try { fs.unlinkSync(outJsonPath); } catch (eC) {}
                btnRunDecupagem.disabled = false;
                setProgress(0, "Transcrição cancelada pelo usuário.");
                return;
            }

            if (!fs.existsSync(outJsonPath)) {
                btnRunDecupagem.disabled = false;
                setProgress(0, "Processo encerrado inesperadamente.");
                var reasonText = sig
                    ? ("Processo encerrado inesperadamente pelo sinal " + sig + ".")
                    : ("Processo encerrado inesperadamente (código " + code + ").");
                alert(reasonText + (stderrLog ? ("\n\nDetalhes:\n" + stderrLog.slice(0, 600)) : ""));
                return;
            }

            var resultObj;
            try {
                resultObj = JSON.parse(fs.readFileSync(outJsonPath, "utf8"));
            } catch (readErr) {
                try { fs.unlinkSync(outJsonPath); } catch (e2) {}
                btnRunDecupagem.disabled = false;
                alert("Erro ao ler resultado da decupagem: " + readErr.toString());
                return;
            }

            if (resultObj.status !== "success") {
                try { fs.unlinkSync(outJsonPath); } catch (e3) {}
                btnRunDecupagem.disabled = false;
                if (resultObj.error_code === "cancelled") {
                    setProgress(0, "Transcrição cancelada pelo usuário.");
                    return;
                }
                setProgress(0, "Erro durante a decupagem.");
                var logNote = resultObj.log_path ? ("\n\nLog técnico: " + resultObj.log_path) : "";
                alert("Erro no motor de decupagem:\n" + (resultObj.error || stderrLog) + logNote);
                return;
            }

            setProgress(95, "Aplicando cortes e Marcadores na sequência atual do Premiere...");

            var safeOutPath = outJsonPath.replace(/\\/g, "/");
            csInterface.evalScript("Decupador_applyDecupagemInPlaceFromFile(" + JSON.stringify(safeOutPath) + ")", function (buildRespRaw) {
                try { fs.unlinkSync(outJsonPath); } catch (e4) {}
                btnRunDecupagem.disabled = false;

                var buildResp;
                try {
                    buildResp = JSON.parse(buildRespRaw);
                } catch (e) {
                    buildResp = { status: "error", error: buildRespRaw };
                }

                if (buildResp.status !== "success") {
                    setProgress(0, "Erro ao decupar sequência.");
                    alert(buildResp.error || "Erro desconhecido ao aplicar cortes na sequência.");
                    return;
                }

                lastCreatedSequenceId = buildResp.sequence_id || clipInfo.sequence_id || "";
                setProgress(100, "Concluído! " + buildResp.clips_inserted + " cortes aplicados em '" + buildResp.sequence_name + "'.");
                renderResultsUI(resultObj, buildResp, clipInfo);
            });
        });
    }

    function renderResultsUI(resultObj, buildResp, clipInfo) {
        resultsSection.classList.remove("hidden");

        var warnings = resultObj.warnings || [];
        var selected = resultObj.selected_clips || [];
        var discarded = resultObj.discarded_takes || [];

        countWarnings.textContent = warnings.length;
        countSelected.textContent = selected.length;
        countDiscarded.textContent = discarded.length;

        var deviceBadge = (resultObj.whisper_device || "cpu").toUpperCase();
        var elapsedStr = resultObj.transcribe_elapsed_sec ? (" em " + resultObj.transcribe_elapsed_sec + "s") : "";
        var finalDur = buildResp.actual_total_duration_sec || resultObj.total_duration_sec;
        var baseTlStart = Number(buildResp.timeline_start_sec || 0);

        var multiClip = (resultObj.clips_processed_count && resultObj.clips_processed_count > 1);
        var modeTag = (resultObj.use_script === false)
            ? "Somente Silêncios"
            : (resultObj.organize_by_script ? "Ordem do Roteiro" : "Ordem Original");

        summaryBanner.innerHTML =
            "<strong>Sequência:</strong> " + escapeHtml(buildResp.sequence_name || clipInfo.sequence_name) + " &middot; <strong>Modo:</strong> " + modeTag + "<br>" +
            "<strong>Origem:</strong> " + escapeHtml(clipInfo.clip_name) + " (" + buildResp.clips_inserted + " cortes) &middot; " +
            "<strong>Duração:</strong> " + formatTimecode(finalDur) + "<br>" +
            "<strong>Motor:</strong> " + escapeHtml(deviceBadge + elapsedStr) +
            " &middot; <strong>Voz:</strong> " + escapeHtml(resultObj.normal_speech_level_db) + " dBFS" +
            " &middot; <strong>Avisos:</strong> " + warnings.length;

        warningsList.innerHTML = "";
        if (warnings.length === 0) {
            var emptyWarnMsg = (resultObj.use_script === false)
                ? "Modo Somente Silêncios: nenhum roteiro foi usado para comparação."
                : "Nenhuma divergência! Todas as falas finais bateram com o roteiro.";
            warningsList.innerHTML =
                "<div class='item-box selected-item empty-state'>" +
                    ICONS.check +
                    "<span>" + emptyWarnMsg + "</span>" +
                "</div>";
        } else {
            warnings.forEach(function (w) {
                var div = document.createElement("div");
                div.className = "item-box warning-item";
                div.title = "Clique para pular a agulha da timeline para o momento exato desta divergência";
                div.innerHTML =
                    "<div class='item-top'>" +
                        "<span class='item-title-wrap'>" + ICONS.alert + "<span>Frase #" + escapeHtml(w.sentence_index) + " (" + (w.similarity_percent ? escapeHtml(w.similarity_percent) + "% similar" : "Ausente") + ")</span></span>" +
                        "<span class='time-pill'>" + ICONS.clock + "<span>" + formatTimecode(w.timeline_time_sec) + "</span></span>" +
                    "</div>" +
                    (w.details ? "<div class='diff-detail'>" + escapeHtml(w.details) + "</div>" : "<div class='diff-detail'>" + escapeHtml(w.message) + "</div>") +
                    "<div class='compare-block'>" +
                        "<div><span class='lbl'>Roteiro:</span> \"" + escapeHtml(w.script_text) + "\"</div>" +
                        (w.spoken_text ? "<div><span class='lbl'>Falado:</span> \"" + escapeHtml(w.spoken_text) + "\"</div>" : "") +
                    "</div>";
                div.addEventListener("click", function () {
                    jumpPlayheadTo(baseTlStart + Number(w.timeline_time_sec || 0));
                });
                warningsList.appendChild(div);
            });
        }

        selectedList.innerHTML = "";
        selected.forEach(function (c) {
            var div = document.createElement("div");
            div.className = "item-box selected-item";
            div.title = "Clique para posicionar a agulha neste take na sequência decupada";
            var clipBadge = (multiClip && c.clip_name) ? (" &middot; " + escapeHtml(c.clip_name)) : "";
            div.innerHTML =
                "<div class='item-top'>" +
                    "<span class='item-title-wrap'>" + ICONS.check + "<span>Frase #" + escapeHtml(c.sentence_index) + " (" + escapeHtml(c.mean_db) + " dB" + clipBadge + ")</span></span>" +
                    "<span class='time-pill'>" + formatTimecode(c.timeline_in_sec) + " - " + formatTimecode(c.timeline_out_sec) + "</span>" +
                "</div>" +
                "<div class='compare-block'>" +
                    "<div><span class='lbl'>Falado:</span> \"" + escapeHtml(c.spoken_text) + "\"</div>" +
                "</div>";
            div.addEventListener("click", function () {
                jumpPlayheadTo(baseTlStart + Number(c.timeline_in_sec || 0));
            });
            selectedList.appendChild(div);
        });

        discardedList.innerHTML = "";
        if (discarded.length === 0) {
            discardedList.innerHTML = "<div class='item-box empty-state'>Nenhuma repetição ou fala baixa precisou ser descartada.</div>";
        } else {
            discarded.forEach(function (d) {
                var div = document.createElement("div");
                div.className = "item-box discarded-item";
                div.innerHTML =
                    "<div class='item-top'>" +
                        "<span class='item-title-wrap'>" + ICONS.trash + "<span>" + escapeHtml(d.reason) + "</span></span>" +
                        "<span class='time-pill'>Bruto: " + formatTimecode(d.start) + "</span>" +
                    "</div>" +
                    "<div class='compare-block'>" +
                        "<div><span class='lbl'>Trecho cortado:</span> \"" + escapeHtml(d.text) + "\"</div>" +
                    "</div>";
                discardedList.appendChild(div);
            });
        }

        // No modo Somente Silêncios (ou quando não há avisos), abre diretamente a aba Cortes
        var targetTabId = (resultObj.use_script === false || (warnings.length === 0 && selected.length > 0))
            ? "tabSelected"
            : "tabWarnings";
        tabButtons.forEach(function (b) {
            if (b.getAttribute("data-tab") === targetTabId) {
                b.classList.add("active");
            } else {
                b.classList.remove("active");
            }
        });
        document.querySelectorAll(".tab-content").forEach(function (tc) {
            if (tc.id === targetTabId) {
                tc.classList.add("active");
            } else {
                tc.classList.remove("active");
            }
        });
    }
})();
