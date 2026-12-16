/* eslint-disable */
/**
 * Host ExtendScript (JSX) para Adobe Premiere Pro — EscalaCut 2.2
 * Decupagem Direta na Sequência Atual + Suporte Multi-Clipe, Sequências Aninhadas/Multicâmera e Modo Sem Roteiro.
 *
 * Comportamento:
 * 1. Lê 1 ou vários clipes na sequência ativa (clipes selecionados, todos os clipes da faixa principal ou
 *    Sequências Aninhadas/Multicâmera com mídia interna resolvida automaticamente).
 * 2. Decupa DIRETAMENTE NA SEQUÊNCIA ATUAL (sem clonar nem criar sequência nova), mantendo intactas
 *    todas as demais tracks padronizadas do projeto (V2/V3 templates, adjustment layers, trilhas A2/A3, vinhetas).
 * 3. Remove somente os clipes brutos alvo e insere todos os cortes finais em sequência a partir do
 *    `timeline_start_sec` original, restaurando In/Out originais de cada ProjectItem e aplicando
 *    Marcadores Vermelhos nos trechos divergentes.
 */

var TICKS_PER_SECOND = 254016000000;

function secondsToTicks(sec) {
    var val = Math.round(Number(sec) * TICKS_PER_SECOND);
    return String(val);
}

function escapeJsonString(str) {
    return String(str)
        .replace(/\\/g, "\\\\")
        .replace(/"/g, '\\"')
        .replace(/\n/g, "\\n")
        .replace(/\r/g, "\\r")
        .replace(/\t/g, "\\t")
        .replace(/\u2028/g, "\\u2028")
        .replace(/\u2029/g, "\\u2029");
}

function jsonStringify(obj) {
    if (obj === null || typeof obj === "undefined") {
        return "null";
    }
    var t = typeof obj;
    if (t === "boolean") {
        return obj ? "true" : "false";
    }
    if (t === "number") {
        return (isNaN(obj) || !isFinite(obj)) ? "0" : String(obj);
    }
    if (t === "string") {
        return '"' + escapeJsonString(obj) + '"';
    }
    if (obj instanceof Array) {
        var arrItems = [];
        for (var i = 0; i < obj.length; i++) {
            arrItems.push(jsonStringify(obj[i]));
        }
        return "[" + arrItems.join(",") + "]";
    }
    var pairs = [];
    for (var k in obj) {
        if (obj.hasOwnProperty(k) && typeof obj[k] !== "undefined" && typeof obj[k] !== "function") {
            pairs.push('"' + escapeJsonString(k) + '":' + jsonStringify(obj[k]));
        }
    }
    return "{" + pairs.join(",") + "}";
}

function jsonParse(str) {
    if (typeof JSON !== "undefined" && JSON && typeof JSON.parse === "function") {
        return JSON.parse(str);
    }
    var src = String(str || "").replace(/^\uFEFF/, "");
    var idx = 0;
    var len = src.length;

    function skipWs() {
        while (idx < len) {
            var ch = src.charAt(idx);
            if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n") {
                idx++;
            } else {
                break;
            }
        }
    }

    function parseString() {
        idx++; // skip opening '"'
        var out = "";
        while (idx < len) {
            var c = src.charAt(idx++);
            if (c === '"') return out;
            if (c === "\\") {
                var esc = src.charAt(idx++);
                if (esc === '"' || esc === "\\" || esc === "/") out += esc;
                else if (esc === "b") out += "\b";
                else if (esc === "f") out += "\f";
                else if (esc === "n") out += "\n";
                else if (esc === "r") out += "\r";
                else if (esc === "t") out += "\t";
                else if (esc === "u") {
                    var hex = src.substr(idx, 4);
                    idx += 4;
                    out += String.fromCharCode(parseInt(hex, 16));
                } else {
                    out += esc;
                }
            } else {
                out += c;
            }
        }
        throw new Error("JSON string não terminada");
    }

    function parseNumber() {
        var start = idx;
        if (src.charAt(idx) === "-") idx++;
        while (idx < len && src.charAt(idx) >= "0" && src.charAt(idx) <= "9") idx++;
        if (idx < len && src.charAt(idx) === ".") {
            idx++;
            while (idx < len && src.charAt(idx) >= "0" && src.charAt(idx) <= "9") idx++;
        }
        if (idx < len && (src.charAt(idx) === "e" || src.charAt(idx) === "E")) {
            idx++;
            if (idx < len && (src.charAt(idx) === "+" || src.charAt(idx) === "-")) idx++;
            while (idx < len && src.charAt(idx) >= "0" && src.charAt(idx) <= "9") idx++;
        }
        return Number(src.substring(start, idx));
    }

    function parseValue() {
        skipWs();
        if (idx >= len) throw new Error("Fim inesperado do JSON");
        var ch = src.charAt(idx);
        if (ch === '"') return parseString();
        if (ch === "{") return parseObject();
        if (ch === "[") return parseArray();
        if (ch === "t" && src.substr(idx, 4) === "true") { idx += 4; return true; }
        if (ch === "f" && src.substr(idx, 5) === "false") { idx += 5; return false; }
        if (ch === "n" && src.substr(idx, 4) === "null") { idx += 4; return null; }
        if (ch === "-" || (ch >= "0" && ch <= "9")) return parseNumber();
        throw new Error("Caractere inesperado no JSON na posição " + idx + ": " + ch);
    }

    function parseArray() {
        idx++; // skip '['
        var arr = [];
        skipWs();
        if (idx < len && src.charAt(idx) === "]") {
            idx++;
            return arr;
        }
        while (idx < len) {
            arr.push(parseValue());
            skipWs();
            var ch = src.charAt(idx);
            if (ch === "]") {
                idx++;
                return arr;
            }
            if (ch !== ",") throw new Error("Esperado ',' ou ']' no array JSON");
            idx++;
        }
        throw new Error("Array JSON não fechado");
    }

    function parseObject() {
        idx++; // skip '{'
        var obj = {};
        skipWs();
        if (idx < len && src.charAt(idx) === "}") {
            idx++;
            return obj;
        }
        while (idx < len) {
            skipWs();
            if (src.charAt(idx) !== '"') throw new Error("Chave esperada no objeto JSON");
            var key = parseString();
            skipWs();
            if (src.charAt(idx) !== ":") throw new Error("Esperado ':' no objeto JSON");
            idx++;
            obj[key] = parseValue();
            skipWs();
            var ch = src.charAt(idx);
            if (ch === "}") {
                idx++;
                return obj;
            }
            if (ch !== ",") throw new Error("Esperado ',' ou '}' no objeto JSON");
            idx++;
        }
        throw new Error("Objeto JSON não fechado");
    }

    return parseValue();
}

function parseTimecodeToSeconds(tcStr, fps) {
    if (!tcStr || typeof tcStr !== "string") return 0.0;
    var parts = tcStr.replace(/;/g, ":").split(":");
    if (parts.length !== 4) return 0.0;
    var hh = parseInt(parts[0], 10) || 0;
    var mm = parseInt(parts[1], 10) || 0;
    var ss = parseInt(parts[2], 10) || 0;
    var ff = parseInt(parts[3], 10) || 0;
    var rate = (fps && fps > 0) ? fps : 30.0;
    return (hh * 3600) + (mm * 60) + ss + (ff / rate);
}

function getProjectItemMediaStartSec(projItem) {
    try {
        if (!projItem || !projItem.getProjectMetadata) return 0.0;
        var metaXml = projItem.getProjectMetadata();
        if (!metaXml || typeof metaXml !== "string") return 0.0;
        var mStart = metaXml.match(/<Column\.Intrinsic\.MediaStart>([^<]+)<\/Column\.Intrinsic\.MediaStart>/);
        if (!mStart || !mStart[1]) return 0.0;
        var tc = mStart[1];
        if (tc === "00:00:00:00" || tc === "00;00;00;00") return 0.0;

        var fps = 30.0;
        try {
            var interp = projItem.getFootageInterpretation();
            if (interp && interp.frameRate && interp.frameRate > 0) {
                fps = interp.frameRate;
            }
        } catch (eFps) {}
        return parseTimecodeToSeconds(tc, fps);
    } catch (e) {
        return 0.0;
    }
}

function findTrackIndexOfClip(tracks, clipItem) {
    if (!tracks || !clipItem) return 0;
    var targetStartTicks = clipItem.start ? String(clipItem.start.ticks) : "";
    var targetNodeId = (clipItem.projectItem && clipItem.projectItem.nodeId) ? clipItem.projectItem.nodeId : "";
    for (var t = 0; t < tracks.numTracks; t++) {
        var trk = tracks[t];
        for (var c = 0; c < trk.clips.numItems; c++) {
            var cand = trk.clips[c];
            var candStart = cand.start ? String(cand.start.ticks) : "";
            var candNode = (cand.projectItem && cand.projectItem.nodeId) ? cand.projectItem.nodeId : "";
            if (candStart === targetStartTicks && candNode === targetNodeId) {
                return t;
            }
        }
    }
    return 0;
}

function decodeXmlEntities(str) {
    if (!str || typeof str !== "string") return "";
    return str
        .replace(/&amp;/g, "&")
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"')
        .replace(/&apos;/g, "'");
}

function isStillImagePath(filePath) {
    if (!filePath || typeof filePath !== "string") return false;
    return /\.(png|jpe?g|webp|bmp|tiff?|psd|ai|eps|svg|gif|tga|heic|avif)$/i.test(filePath);
}

function safeResolveDirectMediaPath(projItem) {
    if (!projItem) return "";

    // 1. Método padrão do Premiere Pro
    try {
        if (projItem.getMediaPath) {
            var mp = projItem.getMediaPath();
            if (mp && typeof mp === "string" && mp.length > 0) {
                return mp;
            }
        }
    } catch (e1) {}

    // 2. Fallback: metadados internos do projeto (útil para alguns subclipes e formatos especiais)
    try {
        if (projItem.getProjectMetadata) {
            var metaXml = projItem.getProjectMetadata();
            if (metaXml && typeof metaXml === "string") {
                var mPath = metaXml.match(/<[^>]*Column\.Intrinsic\.FilePath>([^<]+)<\//i);
                if (mPath && mPath[1]) {
                    var decoded = decodeXmlEntities(mPath[1]).replace(/^\s+|\s+$/g, "");
                    if (decoded.length > 2 && (decoded.indexOf("\\") !== -1 || decoded.indexOf("/") !== -1)) {
                        return decoded;
                    }
                }
            }
        }
    } catch (e2) {}

    // 3. Fallback: metadados XMP
    try {
        if (projItem.getXMPMetadata) {
            var xmpXml = projItem.getXMPMetadata();
            if (xmpXml && typeof xmpXml === "string") {
                var xPath = xmpXml.match(/<[^>]*Column\.Intrinsic\.FilePath>([^<]+)<\//i);
                if (xPath && xPath[1]) {
                    var xDecoded = decodeXmlEntities(xPath[1]).replace(/^\s+|\s+$/g, "");
                    if (xDecoded.length > 2 && (xDecoded.indexOf("\\") !== -1 || xDecoded.indexOf("/") !== -1)) {
                        return xDecoded;
                    }
                }
            }
        }
    } catch (e3) {}

    // 4. Último fallback: caminho de proxy (se houver proxy anexado)
    try {
        if (projItem.hasProxy && projItem.hasProxy() && projItem.getProxyPath) {
            var px = projItem.getProxyPath();
            if (px && typeof px === "string" && px.length > 0) {
                return px;
            }
        }
    } catch (e4) {}

    return "";
}

function isProjectItemSequenceLike(projItem) {
    if (!projItem) return false;
    try { if (projItem.isSequence && projItem.isSequence()) return true; } catch (e1) {}
    try { if (projItem.isMulticamClip && projItem.isMulticamClip()) return true; } catch (e2) {}
    return false;
}

function isProjectItemMergedLike(projItem) {
    if (!projItem) return false;
    try { if (projItem.isMergedClip && projItem.isMergedClip()) return true; } catch (e1) {}
    return false;
}

function isProjectItemOffline(projItem) {
    if (!projItem) return false;
    try { if (projItem.isOffline && projItem.isOffline()) return true; } catch (e1) {}
    return false;
}

function findInnerSequenceForProjectItem(projItem) {
    if (!projItem || !app.project || !app.project.sequences) return null;
    var pNodeId = "";
    var pName = "";
    try { pNodeId = projItem.nodeId || ""; } catch (e1) {}
    try { pName = projItem.name || ""; } catch (e2) {}

    for (var i = 0; i < app.project.sequences.numSequences; i++) {
        var s = app.project.sequences[i];
        try {
            if (s && s.projectItem && pNodeId && s.projectItem.nodeId === pNodeId) {
                return s;
            }
        } catch (e3) {}
    }

    if (isProjectItemSequenceLike(projItem) && pName) {
        for (var j = 0; j < app.project.sequences.numSequences; j++) {
            var s2 = app.project.sequences[j];
            try {
                if (s2 && s2.name === pName) {
                    return s2;
                }
            } catch (e4) {}
        }
    }
    return null;
}

function resolveInnerSequenceMedia(innerSeq, nestInSec, nestDurSec, depth) {
    if (!innerSeq || depth > 3) return null;

    var nestZeroSec = 0.0;
    try {
        if (innerSeq.zeroPoint) {
            nestZeroSec = Number(innerSeq.zeroPoint) / TICKS_PER_SECOND;
        }
    } catch (eZp) {}

    var nestInRel = nestInSec;
    if (nestZeroSec > 0.5 && nestInSec >= nestZeroSec - 0.05) {
        nestInRel = nestInSec - nestZeroSec;
    }
    if (nestInRel < 0) nestInRel = 0.0;
    var nestOutRel = nestInRel + Math.max(0.05, nestDurSec);

    // Helper para procurar 1 clipe contínuo cobrindo [nestInRel, nestOutRel] em uma lista de tracks
    function scanTrackList(tracks, isAudioTracks) {
        if (!tracks) return null;
        var sawMulti = false;

        for (var t = 0; t < tracks.numTracks; t++) {
            var trk = tracks[t];
            if (!trk || !trk.clips || trk.clips.numItems === 0) continue;
            if (isAudioTracks) {
                var muted = false;
                try { muted = trk.isMuted(); } catch (eM) {}
                if (muted) continue;
            }

            var overlapping = [];
            for (var c = 0; c < trk.clips.numItems; c++) {
                var ic = trk.clips[c];
                if (!ic || !ic.projectItem) continue;
                var icStart = ic.start ? ic.start.seconds : 0.0;
                var icEnd = ic.end ? ic.end.seconds : 0.0;
                var ov = Math.min(nestOutRel, icEnd) - Math.max(nestInRel, icStart);
                if (ov <= 0.08) continue;

                var icPath = safeResolveDirectMediaPath(ic.projectItem);
                if (icPath && (!isAudioTracks && isStillImagePath(icPath))) {
                    continue;
                }

                if (icPath) {
                    overlapping.push({
                        clip: ic,
                        path: icPath,
                        start: icStart,
                        end: icEnd,
                        inSec: ic.inPoint ? ic.inPoint.seconds : 0.0,
                        mediaStart: getProjectItemMediaStartSec(ic.projectItem),
                        nestedSeek: -1
                    });
                } else {
                    var subSeq = findInnerSequenceForProjectItem(ic.projectItem);
                    if (subSeq) {
                        var subIn = ic.inPoint ? ic.inPoint.seconds : 0.0;
                        var subOut = ic.outPoint ? ic.outPoint.seconds : 0.0;
                        var subDur = (subOut > subIn) ? (subOut - subIn) : Math.max(0.05, icEnd - icStart);
                        var subRes = resolveInnerSequenceMedia(subSeq, subIn, subDur, depth + 1);
                        if (subRes && subRes.mediaPath) {
                            overlapping.push({
                                clip: ic,
                                path: subRes.mediaPath,
                                start: icStart,
                                end: icEnd,
                                inSec: 0.0,
                                mediaStart: 0.0,
                                nestedSeek: subRes.fileSeekSec
                            });
                        } else if (subRes && subRes.reason === "nested_multi") {
                            sawMulti = true;
                        }
                    }
                }
            }

            if (overlapping.length === 1) {
                var only = overlapping[0];
                var coversStart = (only.start <= nestInRel + 0.5);
                var coversEnd = (only.end >= nestOutRel - 0.5);
                if (coversStart && coversEnd) {
                    var seekSec;
                    if (only.nestedSeek >= 0) {
                        seekSec = only.nestedSeek + (nestInRel - only.start);
                    } else {
                        var rawBase = only.inSec;
                        if (only.mediaStart > 0.0 && only.inSec >= only.mediaStart - 0.05) {
                            rawBase = only.inSec - only.mediaStart;
                        }
                        seekSec = rawBase + (nestInRel - only.start);
                    }
                    if (seekSec < 0) seekSec = 0.0;
                    return {
                        mediaPath: only.path,
                        fileSeekSec: seekSec,
                        isNested: true
                    };
                }
                // 1 clipe mas deslocado significativamente dentro do nest -> melhor abrir o nest
                sawMulti = true;
            } else if (overlapping.length > 1) {
                sawMulti = true;
            }
        }

        if (sawMulti) {
            return { reason: "nested_multi", name: innerSeq.name || "" };
        }
        return null;
    }

    // Prioriza áudio interno (ex.: câmera + microfone sincronizado dentro da sequência aninhada)
    var audRes = scanTrackList(innerSeq.audioTracks, true);
    if (audRes && audRes.mediaPath) return audRes;

    var vidRes = scanTrackList(innerSeq.videoTracks, false);
    if (vidRes && vidRes.mediaPath) return vidRes;

    if (audRes && audRes.reason === "nested_multi") return audRes;
    if (vidRes && vidRes.reason === "nested_multi") return vidRes;
    return null;
}

function resolveTrackItemMedia(trackItem, diagnostics, allowStillImages) {
    if (!trackItem || !trackItem.projectItem) return null;
    var projItem = trackItem.projectItem;
    var itemName = "";
    try { itemName = trackItem.name || projItem.name || "Clipe sem nome"; } catch (eN) {}

    if (isProjectItemOffline(projItem)) {
        if (diagnostics) diagnostics.skippedOffline.push(itemName);
        return null;
    }

    var directPath = safeResolveDirectMediaPath(projItem);
    if (directPath) {
        var still = isStillImagePath(directPath);
        if (still && !allowStillImages) {
            if (diagnostics) diagnostics.skippedImages.push(itemName);
            return null;
        }
        return {
            mediaPath: directPath,
            fileSeekSec: null,
            isNested: false,
            isStill: still
        };
    }

    // Sequência Aninhada / Multicâmera: tenta resolver mídia interna contínua automaticamente
    var innerSeq = findInnerSequenceForProjectItem(projItem);
    if (innerSeq) {
        var inSec = trackItem.inPoint ? trackItem.inPoint.seconds : 0.0;
        var outSec = trackItem.outPoint ? trackItem.outPoint.seconds : 0.0;
        var durSec = (outSec > inSec) ? (outSec - inSec) : ((trackItem.duration && trackItem.duration.seconds) ? trackItem.duration.seconds : 0.0);
        var nestRes = resolveInnerSequenceMedia(innerSeq, inSec, durSec, 0);
        if (nestRes && nestRes.mediaPath) {
            return {
                mediaPath: nestRes.mediaPath,
                fileSeekSec: nestRes.fileSeekSec,
                isNested: true,
                isStill: false
            };
        }
        if (diagnostics) diagnostics.skippedNestedMulti.push(itemName);
        return null;
    }

    if (isProjectItemMergedLike(projItem)) {
        if (diagnostics) diagnostics.skippedMerged.push(itemName);
        return null;
    }

    if (diagnostics) diagnostics.skippedOther.push(itemName);
    return null;
}

function buildClipDescriptor(seq, trackItem, resolvedMedia, isAudioOnly, vTrackIdx, aTrackIdx) {
    var projItem = trackItem.projectItem;
    var mediaPath = resolvedMedia.mediaPath;
    var isNested = Boolean(resolvedMedia.isNested);
    var mediaStartSec = isNested ? 0.0 : getProjectItemMediaStartSec(projItem);
    var inPointSec = trackItem.inPoint ? trackItem.inPoint.seconds : 0.0;
    var outPointSec = trackItem.outPoint ? trackItem.outPoint.seconds : 0.0;
    var durSec = (outPointSec > inPointSec) ? (outPointSec - inPointSec) : 0.0;
    var timelineStartSec = trackItem.start ? trackItem.start.seconds : 0.0;
    var timelineEndSec = trackItem.end ? trackItem.end.seconds : (timelineStartSec + durSec);
    var projNodeId = "";
    try { projNodeId = projItem.nodeId || ""; } catch (eId) {}

    var targetAudioTrackIdx = aTrackIdx;
    var extAudioPath = "";
    var extAudioNodeId = "";
    var extAudioInSec = 0.0;
    var extAudioMediaStartSec = 0.0;

    if (!isAudioOnly) {
        for (var atIdx = 0; atIdx < seq.audioTracks.numTracks; atIdx++) {
            var audTrk = seq.audioTracks[atIdx];
            var trkMuted = false;
            try { trkMuted = audTrk.isMuted(); } catch (eM) {}
            if (trkMuted) continue;

            for (var ci = 0; ci < audTrk.clips.numItems; ci++) {
                var acItem = audTrk.clips[ci];
                if (!acItem || !acItem.projectItem) continue;
                var acStart = acItem.start ? acItem.start.seconds : 0.0;
                var acEnd = acItem.end ? acItem.end.seconds : 0.0;
                var overlap = Math.min(timelineEndSec, acEnd) - Math.max(timelineStartSec, acStart);
                if (overlap <= durSec * 0.5) continue;

                var acNodeId = "";
                try { acNodeId = acItem.projectItem.nodeId || ""; } catch (eAN) {}

                // Áudio vinculado do próprio clipe ou da própria sequência aninhada
                if (projNodeId && acNodeId === projNodeId) {
                    targetAudioTrackIdx = atIdx;
                    break;
                }

                var acPath = safeResolveDirectMediaPath(acItem.projectItem);
                if (!acPath) continue;

                targetAudioTrackIdx = atIdx;
                if (!isNested && acPath.toLowerCase() !== mediaPath.toLowerCase()) {
                    extAudioPath = acPath;
                    extAudioNodeId = acNodeId;
                    var offsetFromVideoStart = timelineStartSec - acStart;
                    extAudioInSec = (acItem.inPoint ? acItem.inPoint.seconds : 0.0) + offsetFromVideoStart;
                    extAudioMediaStartSec = getProjectItemMediaStartSec(acItem.projectItem);
                }
                break;
            }
            if (extAudioPath) break;
        }
    }

    var desc = {
        clip_name: trackItem.name || projItem.name,
        media_path: mediaPath,
        project_item_node_id: projNodeId,
        media_start_sec: mediaStartSec,
        clip_in_point_sec: inPointSec,
        clip_out_point_sec: outPointSec,
        premiere_source_base_sec: inPointSec,
        clip_duration_sec: durSec,
        timeline_start_sec: timelineStartSec,
        timeline_end_sec: timelineEndSec,
        video_track_index: vTrackIdx,
        audio_track_index: targetAudioTrackIdx,
        is_audio_only: isAudioOnly,
        is_nested_sequence: isNested,
        audio_media_path: extAudioPath,
        audio_project_item_node_id: extAudioNodeId,
        audio_premiere_base_sec: extAudioInSec,
        audio_file_seek_sec: Math.max(0.0, extAudioInSec - extAudioMediaStartSec)
    };
    if (isNested && resolvedMedia.fileSeekSec !== null && typeof resolvedMedia.fileSeekSec === "number") {
        desc.media_start_offset_sec = Math.max(0.0, resolvedMedia.fileSeekSec);
    }
    return desc;
}

/**
 * Inspeciona a sequência ativa e retorna 1 ou vários clipes alvo (ordenados cronologicamente na timeline).
 * - Se o usuário selecionou clipes: retorna TODOS os clipes selecionados válidos.
 * - Se nada selecionado e `includeAllOnTrack == true`: retorna TODOS os clipes da track principal (V1 ou A1).
 * - Se nada selecionado e `includeAllOnTrack == false`: retorna o clipe mais longo da track principal.
 * - Suporta clipes normais, subclipes, áudio puro e Sequências Aninhadas/Multicâmera com mídia contínua.
 */
function Decupador_getActiveClipInfo(includeAllOnTrack) {
    try {
        var seq = app.project.activeSequence;
        if (!seq) {
            return jsonStringify({
                status: "error",
                error: "Nenhuma sequência ativa aberta no Premiere Pro. Abra uma sequência com o vídeo bruto."
            });
        }

        var collectAll = Boolean(includeAllOnTrack);
        var collected = [];
        var isAudioOnly = false;
        var diagnostics = {
            totalVideoClips: 0,
            totalAudioClips: 0,
            skippedNestedMulti: [],
            skippedMerged: [],
            skippedOffline: [],
            skippedImages: [],
            skippedOther: []
        };

        // 1. Prioriza clipes selecionados pelo usuário (1 ou múltiplos takes!)
        var selection = null;
        try { selection = seq.getSelection(); } catch (eSel) {}
        if (selection && selection.length > 0) {
            var selVideos = [];
            var selAudios = [];
            for (var i = 0; i < selection.length; i++) {
                var item = selection[i];
                if (!item || !item.projectItem) continue;
                var resSel = resolveTrackItemMedia(item, diagnostics, false);
                if (resSel && resSel.mediaPath) {
                    if (item.mediaType === "Video") {
                        selVideos.push({ item: item, media: resSel });
                    } else {
                        selAudios.push({ item: item, media: resSel });
                    }
                }
            }
            if (selVideos.length > 0) {
                for (var sv = 0; sv < selVideos.length; sv++) {
                    var vIdx = findTrackIndexOfClip(seq.videoTracks, selVideos[sv].item);
                    collected.push(buildClipDescriptor(seq, selVideos[sv].item, selVideos[sv].media, false, vIdx, 0));
                }
            } else if (selAudios.length > 0) {
                isAudioOnly = true;
                for (var sa = 0; sa < selAudios.length; sa++) {
                    var aIdx = findTrackIndexOfClip(seq.audioTracks, selAudios[sa].item);
                    collected.push(buildClipDescriptor(seq, selAudios[sa].item, selAudios[sa].media, true, 0, aIdx));
                }
            }
        }

        // 2. Se nada selecionado, varre a primeira track de vídeo que tiver clipes de vídeo válidos (ignora imagens estáticas/gráficos)
        if (collected.length === 0) {
            for (var v = 0; v < seq.videoTracks.numTracks; v++) {
                var vTrack = seq.videoTracks[v];
                if (vTrack.clips && vTrack.clips.numItems > 0) {
                    diagnostics.totalVideoClips += vTrack.clips.numItems;
                    var trackValid = [];
                    for (var c = 0; c < vTrack.clips.numItems; c++) {
                        var clip = vTrack.clips[c];
                        var resV = resolveTrackItemMedia(clip, diagnostics, false);
                        if (resV && resV.mediaPath) {
                            trackValid.push({ item: clip, media: resV });
                        }
                    }
                    if (trackValid.length > 0) {
                        if (collectAll) {
                            for (var tv = 0; tv < trackValid.length; tv++) {
                                collected.push(buildClipDescriptor(seq, trackValid[tv].item, trackValid[tv].media, false, v, 0));
                            }
                        } else {
                            var bestEntry = trackValid[0];
                            var bestDur = (bestEntry.item.duration && bestEntry.item.duration.seconds) ? bestEntry.item.duration.seconds : 0;
                            for (var k = 1; k < trackValid.length; k++) {
                                var cd = (trackValid[k].item.duration && trackValid[k].item.duration.seconds) ? trackValid[k].item.duration.seconds : 0;
                                if (cd > bestDur) {
                                    bestDur = cd;
                                    bestEntry = trackValid[k];
                                }
                            }
                            collected.push(buildClipDescriptor(seq, bestEntry.item, bestEntry.media, false, v, 0));
                        }
                        break;
                    }
                }
            }
        }

        // 3. Fallback: sequência só de áudio (ou vídeo apenas com imagem estática + narração em áudio)
        if (collected.length === 0) {
            for (var a = 0; a < seq.audioTracks.numTracks; a++) {
                var aTrack = seq.audioTracks[a];
                if (aTrack.clips && aTrack.clips.numItems > 0) {
                    diagnostics.totalAudioClips += aTrack.clips.numItems;
                    var aValid = [];
                    for (var ac = 0; ac < aTrack.clips.numItems; ac++) {
                        var aClip = aTrack.clips[ac];
                        var resA = resolveTrackItemMedia(aClip, diagnostics, false);
                        if (resA && resA.mediaPath) {
                            aValid.push({ item: aClip, media: resA });
                        }
                    }
                    if (aValid.length > 0) {
                        isAudioOnly = true;
                        if (collectAll) {
                            for (var ta = 0; ta < aValid.length; ta++) {
                                collected.push(buildClipDescriptor(seq, aValid[ta].item, aValid[ta].media, true, 0, a));
                            }
                        } else {
                            var bestAEntry = aValid[0];
                            var bestADur = (bestAEntry.item.duration && bestAEntry.item.duration.seconds) ? bestAEntry.item.duration.seconds : 0;
                            for (var ka = 1; ka < aValid.length; ka++) {
                                var acd = (aValid[ka].item.duration && aValid[ka].item.duration.seconds) ? aValid[ka].item.duration.seconds : 0;
                                if (acd > bestADur) {
                                    bestADur = acd;
                                    bestAEntry = aValid[ka];
                                }
                            }
                            collected.push(buildClipDescriptor(seq, bestAEntry.item, bestAEntry.media, true, 0, a));
                        }
                        break;
                    }
                }
            }
        }

        if (collected.length === 0) {
            var errMsg = "Nenhum clipe de vídeo ou áudio encontrado na sequência ativa ('" + seq.name + "').";
            if (diagnostics.skippedNestedMulti.length > 0) {
                errMsg = "Sequência Aninhada/Multicâmera detectada ('" + diagnostics.skippedNestedMulti[0] + "') com múltiplos clipes internos. Dê um clique duplo nela para abrir a sequência interna e execute o EscalaCut lá dentro.";
            } else if (diagnostics.skippedOffline.length > 0) {
                errMsg = "A mídia '" + diagnostics.skippedOffline[0] + "' está Offline (desconectada) no Premiere Pro. Reconecte o arquivo de mídia (Link Media) antes de decupar.";
            } else if (diagnostics.skippedMerged.length > 0) {
                errMsg = "Clipe Mesclado detectado ('" + diagnostics.skippedMerged[0] + "'). O Premiere não expõe o arquivo de áudio de clipes mesclados diretamente — use o clipe original de vídeo/áudio na timeline.";
            } else if (diagnostics.totalVideoClips === 0 && diagnostics.totalAudioClips === 0) {
                errMsg = "Nenhum clipe encontrado na sequência ativa ('" + seq.name + "'). Clique na aba da timeline que contém o vídeo/áudio para ativá-la e tente novamente.";
            } else if (diagnostics.skippedImages.length > 0 && diagnostics.totalAudioClips === 0) {
                errMsg = "Apenas imagens estáticas foram encontradas na sequência ativa ('" + seq.name + "'), sem trilha de áudio ou vídeo falado.";
            } else if (diagnostics.skippedOther.length > 0) {
                var sampleSkipped = [];
                for (var sk = 0; sk < diagnostics.skippedOther.length && sk < 3; sk++) {
                    sampleSkipped.push(diagnostics.skippedOther[sk]);
                }
                errMsg = "Nenhum clipe com mídia de vídeo/áudio válida na sequência ativa ('" + seq.name + "'). Itens encontrados sem arquivo direto: " + sampleSkipped.join(", ") + ".";
            }
            return jsonStringify({
                status: "error",
                error: errMsg
            });
        }

        // Ordena clipes da esquerda para a direita na timeline
        collected.sort(function (x, y) {
            return x.timeline_start_sec - y.timeline_start_sec;
        });

        var first = collected[0];
        var minStart = first.timeline_start_sec;
        var maxEnd = first.timeline_end_sec;
        var totalDur = 0.0;
        for (var ci2 = 0; ci2 < collected.length; ci2++) {
            if (collected[ci2].timeline_start_sec < minStart) minStart = collected[ci2].timeline_start_sec;
            if (collected[ci2].timeline_end_sec > maxEnd) maxEnd = collected[ci2].timeline_end_sec;
            totalDur += collected[ci2].clip_duration_sec;
        }

        var responseObj = {
            status: "success",
            sequence_name: seq.name,
            sequence_id: seq.sequenceID,
            clips_count: collected.length,
            clips: collected,
            clip_name: collected.length > 1 ? (collected.length + " clipes/takes") : first.clip_name,
            media_path: first.media_path,
            project_item_node_id: first.project_item_node_id,
            media_start_sec: first.media_start_sec,
            clip_in_point_sec: first.clip_in_point_sec,
            clip_out_point_sec: first.clip_out_point_sec,
            clip_duration_sec: totalDur,
            timeline_start_sec: minStart,
            timeline_end_sec: maxEnd,
            video_track_index: first.video_track_index,
            audio_track_index: first.audio_track_index,
            is_audio_only: isAudioOnly,
            is_nested_sequence: Boolean(first.is_nested_sequence),
            audio_media_path: first.audio_media_path,
            audio_project_item_node_id: first.audio_project_item_node_id,
            audio_premiere_base_sec: first.audio_premiere_base_sec,
            audio_file_seek_sec: first.audio_file_seek_sec
        };
        if (typeof first.media_start_offset_sec === "number") {
            responseObj.media_start_offset_sec = first.media_start_offset_sec;
        }
        return jsonStringify(responseObj);
    } catch (e) {
        return jsonStringify({
            status: "error",
            error: "Erro ao inspecionar sequência no Premiere: " + e.toString()
        });
    }
}

function normalizePathForCompare(p) {
    if (!p || typeof p !== "string") return "";
    return p.replace(/\//g, "\\").toLowerCase();
}

function findProjectItemByNodeId(rootItem, nodeId) {
    if (!rootItem || !nodeId) return null;
    var targetId = String(nodeId);
    try {
        if (typeof rootItem.nodeId !== "undefined" && String(rootItem.nodeId) === targetId) {
            return rootItem;
        }
    } catch (e1) {}
    if (rootItem.children && rootItem.children.numItems > 0) {
        for (var i = 0; i < rootItem.children.numItems; i++) {
            var found = findProjectItemByNodeId(rootItem.children[i], targetId);
            if (found) return found;
        }
    }
    return null;
}

function findProjectItemByMediaPath(rootItem, mediaPath) {
    if (!rootItem || !mediaPath) return null;
    var targetNorm = normalizePathForCompare(mediaPath);
    var p = safeResolveDirectMediaPath(rootItem);
    if (p && normalizePathForCompare(p) === targetNorm) {
        return rootItem;
    }
    if (rootItem.children && rootItem.children.numItems > 0) {
        for (var i = 0; i < rootItem.children.numItems; i++) {
            var found = findProjectItemByMediaPath(rootItem.children[i], mediaPath);
            if (found) return found;
        }
    }
    return null;
}

function findProjectItemByName(rootItem, clipName, requireSeqLike) {
    if (!rootItem || !clipName) return null;
    var targetLower = String(clipName).toLowerCase();
    try {
        if (rootItem.name && String(rootItem.name).toLowerCase() === targetLower) {
            if (!requireSeqLike || isProjectItemSequenceLike(rootItem)) {
                return rootItem;
            }
        }
    } catch (e1) {}
    if (rootItem.children && rootItem.children.numItems > 0) {
        for (var i = 0; i < rootItem.children.numItems; i++) {
            var found = findProjectItemByName(rootItem.children[i], clipName, requireSeqLike);
            if (found) return found;
        }
    }
    return null;
}

function findProjectItemInSequences(nodeId, clipName) {
    if (!app.project || !app.project.sequences) return null;
    var targetId = nodeId ? String(nodeId) : "";
    var targetName = clipName ? String(clipName).toLowerCase() : "";
    for (var i = 0; i < app.project.sequences.numSequences; i++) {
        var s = app.project.sequences[i];
        try {
            if (s && s.projectItem && targetId && String(s.projectItem.nodeId) === targetId) {
                return s.projectItem;
            }
        } catch (e1) {}
    }
    if (targetName) {
        for (var j = 0; j < app.project.sequences.numSequences; j++) {
            var s2 = app.project.sequences[j];
            try {
                if (s2 && s2.projectItem && s2.name && String(s2.name).toLowerCase() === targetName) {
                    return s2.projectItem;
                }
            } catch (e2) {}
        }
    }
    return null;
}

function findProjectItem(rootItem, nodeId, mediaPath, isNested, clipName) {
    var roots = [];
    if (rootItem) roots.push(rootItem);
    // Suporte a Premiere Pro Productions (múltiplos projetos abertos simultaneamente)
    try {
        if (app.projects && app.projects.numProjects > 0) {
            for (var pi = 0; pi < app.projects.numProjects; pi++) {
                var prj = app.projects[pi];
                if (prj && prj.rootItem && prj.rootItem !== rootItem) {
                    roots.push(prj.rootItem);
                }
            }
        }
    } catch (ePrj) {}

    // Passo 1: sempre prioriza nodeId na árvore inteira
    if (nodeId) {
        for (var r1 = 0; r1 < roots.length; r1++) {
            var byId = findProjectItemByNodeId(roots[r1], nodeId);
            if (byId) return byId;
        }
    }

    // Passo 2: para Sequências Aninhadas/Multicâmera, procura também em app.project.sequences
    if (isNested) {
        var bySeq = findProjectItemInSequences(nodeId, clipName);
        if (bySeq) return bySeq;
        if (clipName) {
            for (var r2 = 0; r2 < roots.length; r2++) {
                var bySeqName = findProjectItemByName(roots[r2], clipName, true);
                if (bySeqName) return bySeqName;
            }
        }
    }

    // Passo 3: fallback por caminho de mídia (para clipes normais / subclipes)
    if (!isNested && mediaPath) {
        for (var r3 = 0; r3 < roots.length; r3++) {
            var byPath = findProjectItemByMediaPath(roots[r3], mediaPath);
            if (byPath) return byPath;
        }
    }

    // Passo 4: último fallback por nome exato do item no painel Project
    if (clipName) {
        for (var r4 = 0; r4 < roots.length; r4++) {
            var byName = findProjectItemByName(roots[r4], clipName, false);
            if (byName) return byName;
        }
    }

    return null;
}

function makeTimeFromSeconds(sec) {
    var t = new Time();
    t.seconds = Number(sec);
    return t;
}

function removeTargetClipOnly(track, nodeId, mediaPath, startSec, endSec, isNested, clipName) {
    if (!track || !track.clips) return;
    var wasLocked = false;
    try {
        wasLocked = track.isLocked();
        if (wasLocked) track.setLocked(false);
    } catch (eL) {}

    var targetNode = nodeId ? String(nodeId) : "";
    var targetPathNorm = normalizePathForCompare(mediaPath);
    var targetNameLower = clipName ? String(clipName).toLowerCase() : "";

    for (var i = track.clips.numItems - 1; i >= 0; i--) {
        var cl = track.clips[i];
        if (!cl) continue;
        var clStart = cl.start ? cl.start.seconds : 0.0;
        var clEnd = cl.end ? cl.end.seconds : 0.0;
        var overlap = Math.min(endSec, clEnd) - Math.max(startSec, clStart);
        var clNode = (cl.projectItem && typeof cl.projectItem.nodeId !== "undefined") ? String(cl.projectItem.nodeId) : "";
        var clPathNorm = normalizePathForCompare(safeResolveDirectMediaPath(cl.projectItem));
        var clNameLower = "";
        try { clNameLower = String(cl.name || (cl.projectItem ? cl.projectItem.name : "") || "").toLowerCase(); } catch (eCN) {}

        var sameItem = false;
        if (targetNode && clNode) {
            sameItem = (clNode === targetNode);
        }
        if (!sameItem && !isNested && targetPathNorm && clPathNorm) {
            sameItem = (clPathNorm === targetPathNorm);
        }
        if (!sameItem && targetNameLower && clNameLower === targetNameLower && Math.abs(clStart - startSec) < 0.35 && Math.abs(clEnd - endSec) < 0.35) {
            sameItem = true;
        }
        if (sameItem && overlap > 0.08) {
            try {
                cl.remove(false, false);
            } catch (eRem) {}
        }
    }
}

function harvestTimelineProjectItems(seq) {
    var cache = {
        byNodeId: {},
        byPath: {},
        byName: {},
        entries: []
    };
    if (!seq) return cache;

    function scanTracks(tracks, isVideo) {
        if (!tracks) return;
        for (var t = 0; t < tracks.numTracks; t++) {
            var trk = tracks[t];
            if (!trk || !trk.clips) continue;
            for (var c = 0; c < trk.clips.numItems; c++) {
                var cl = trk.clips[c];
                if (!cl || !cl.projectItem) continue;
                var pi = cl.projectItem;
                var nId = "";
                try { if (typeof pi.nodeId !== "undefined") nId = String(pi.nodeId); } catch (e1) {}
                var pNorm = normalizePathForCompare(safeResolveDirectMediaPath(pi));
                var cName = "";
                var pName = "";
                try { cName = String(cl.name || "").toLowerCase(); } catch (e2) {}
                try { pName = String(pi.name || "").toLowerCase(); } catch (e3) {}
                var st = cl.start ? cl.start.seconds : 0.0;
                var en = cl.end ? cl.end.seconds : 0.0;

                if (nId && !cache.byNodeId[nId]) cache.byNodeId[nId] = pi;
                if (pNorm && !cache.byPath[pNorm]) cache.byPath[pNorm] = pi;
                if (cName && !cache.byName[cName]) cache.byName[cName] = pi;
                if (pName && !cache.byName[pName]) cache.byName[pName] = pi;

                cache.entries.push({
                    item: pi,
                    isVideo: isVideo,
                    trackIdx: t,
                    startSec: st,
                    endSec: en,
                    nodeId: nId,
                    pathNorm: pNorm,
                    clipName: cName,
                    projName: pName
                });
            }
        }
    }

    scanTracks(seq.videoTracks, true);
    scanTracks(seq.audioTracks, false);
    return cache;
}

/**
 * Aplica os cortes DIRETAMENTE NA SEQUÊNCIA ATUAL (1 ou múltiplos clipes na ordem exata do roteiro!),
 * preservando todas as demais tracks padronizadas do projeto.
 */
function Decupador_applyDecupagemInPlaceFromFile(jsonFilePath) {
    var touchedItems = [];
    var touchedMap = {};
    var timelineCache = null;

    function lookupFromTimelineCache(nodeId, mediaPath, isNested, clipName, sourceHint) {
        if (!timelineCache) return null;
        var nId = nodeId ? String(nodeId) : "";
        if (nId && timelineCache.byNodeId[nId]) {
            return timelineCache.byNodeId[nId];
        }
        if (sourceHint) {
            var hStart = (typeof sourceHint.timeline_start_sec === "number") ? sourceHint.timeline_start_sec : null;
            var hEnd = (typeof sourceHint.timeline_end_sec === "number") ? sourceHint.timeline_end_sec : null;
            if (hStart !== null && hEnd !== null && hEnd > hStart) {
                for (var eIdx = 0; eIdx < timelineCache.entries.length; eIdx++) {
                    var ent = timelineCache.entries[eIdx];
                    if (Math.abs(ent.startSec - hStart) < 0.35 && Math.abs(ent.endSec - hEnd) < 0.35) {
                        var trackMatches = ent.isVideo
                            ? (typeof sourceHint.video_track_index !== "number" || ent.trackIdx === sourceHint.video_track_index)
                            : (typeof sourceHint.audio_track_index !== "number" || ent.trackIdx === sourceHint.audio_track_index);
                        if (trackMatches) {
                            return ent.item;
                        }
                    }
                }
            }
        }
        if (!isNested && mediaPath) {
            var pNorm = normalizePathForCompare(mediaPath);
            if (pNorm && timelineCache.byPath[pNorm]) {
                return timelineCache.byPath[pNorm];
            }
        }
        if (clipName) {
            var nameLower = String(clipName).toLowerCase();
            if (nameLower && timelineCache.byName[nameLower]) {
                return timelineCache.byName[nameLower];
            }
        }
        return null;
    }

    function getCachedProjectItem(nodeId, mediaPath, isNested, clipName, sourceHint) {
        var key = (nodeId ? String(nodeId) : "") + "||" + (isNested ? ("nested:" + String(clipName || "").toLowerCase()) : normalizePathForCompare(mediaPath));
        if (touchedMap[key]) {
            return touchedMap[key].item;
        }
        // 1. Prioriza referência viva coletada diretamente da timeline antes da remoção dos clipes originais
        var found = lookupFromTimelineCache(nodeId, mediaPath, Boolean(isNested), clipName, sourceHint);
        // 2. Fallback: busca no painel Project, Sequences e demais projetos abertos (Productions)
        if (!found) {
            found = findProjectItem(app.project.rootItem, nodeId, mediaPath, Boolean(isNested), clipName);
        }
        if (!found) return null;

        var origIn = null;
        var origOut = null;
        try {
            origIn = found.getInPoint(4);
            origOut = found.getOutPoint(4);
        } catch (eIO) {}

        var entry = { item: found, origIn: origIn, origOut: origOut };
        touchedMap[key] = entry;
        touchedItems.push(entry);
        return found;
    }

    try {
        var f = new File(jsonFilePath);
        if (!f.exists) {
            return jsonStringify({
                status: "error",
                error: "Arquivo JSON do plano de cortes não encontrado: " + jsonFilePath
            });
        }
        f.encoding = "UTF-8";
        f.open("r");
        var rawJson = f.read();
        f.close();

        var plan = jsonParse(rawJson);
        var clips = plan.selected_clips || [];
        var warnings = plan.warnings || [];
        var sourceClips = plan.source_clips || [];

        if (clips.length === 0) {
            return jsonStringify({
                status: "error",
                error: "Nenhum take válido foi selecionado para decupar."
            });
        }

        var targetSeq = app.project.activeSequence;
        if (plan.target_sequence_id) {
            for (var si = 0; si < app.project.sequences.numSequences; si++) {
                if (app.project.sequences[si].sequenceID === plan.target_sequence_id) {
                    targetSeq = app.project.sequences[si];
                    app.project.activeSequence = targetSeq;
                    break;
                }
            }
        }
        if (!targetSeq) {
            return jsonStringify({
                status: "error",
                error: "Nenhuma sequência ativa encontrada no Premiere Pro."
            });
        }

        var vIdx = (typeof plan.video_track_index === "number") ? plan.video_track_index : 0;
        var aIdx = (typeof plan.audio_track_index === "number") ? plan.audio_track_index : 0;
        var isAudioOnly = Boolean(plan.is_audio_only);
        var baseTimelineStartSec = (typeof plan.timeline_start_sec === "number") ? plan.timeline_start_sec : 0.0;
        var origTimelineEndSec = (typeof plan.timeline_end_sec === "number" && plan.timeline_end_sec > baseTimelineStartSec)
            ? plan.timeline_end_sec
            : (baseTimelineStartSec + 99999.0);

        var targetVTrack = (!isAudioOnly && vIdx < targetSeq.videoTracks.numTracks) ? targetSeq.videoTracks[vIdx] : null;
        var targetATrack = (aIdx < targetSeq.audioTracks.numTracks) ? targetSeq.audioTracks[aIdx] : null;

        // Coleta TODAS as referências vivas de ProjectItem da timeline ANTES de remover os brutos
        timelineCache = harvestTimelineProjectItems(targetSeq);

        // Pré-aquece o cache para todos os sourceClips antes da remoção na timeline
        for (var preIdx = 0; preIdx < sourceClips.length; preIdx++) {
            var psc = sourceClips[preIdx];
            getCachedProjectItem(psc.project_item_node_id, psc.media_path, Boolean(psc.is_nested_sequence), psc.clip_name, psc);
            if (psc.has_external_audio && psc.audio_media_path) {
                getCachedProjectItem(psc.audio_project_item_node_id, psc.audio_media_path, false, "", psc);
            }
        }

        // Valida que pelo menos o primeiro ProjectItem existe antes de remover os brutos
        var firstHint = (sourceClips.length > 0) ? sourceClips[clips[0].clip_idx || 0] : null;
        var firstItemCheck = getCachedProjectItem(clips[0].project_item_node_id, clips[0].media_path, Boolean(clips[0].is_nested_sequence), clips[0].clip_name, firstHint);
        if (!firstItemCheck) {
            return jsonStringify({
                status: "error",
                error: "Item de mídia original não encontrado no painel Project nem na timeline ('" + (clips[0].clip_name || clips[0].media_path || "sem nome") + "')."
            });
        }

        // 1. Remove SOMENTE os clipes brutos originais alvo (1 ou vários takes), preservando demais tracks!
        if (sourceClips.length > 0) {
            for (var scIdx = 0; scIdx < sourceClips.length; scIdx++) {
                var sc = sourceClips[scIdx];
                var scVIdx = (typeof sc.video_track_index === "number") ? sc.video_track_index : vIdx;
                var scAIdx = (typeof sc.audio_track_index === "number") ? sc.audio_track_index : aIdx;
                var scStart = (typeof sc.timeline_start_sec === "number") ? sc.timeline_start_sec : baseTimelineStartSec;
                var scEnd = (typeof sc.timeline_end_sec === "number" && sc.timeline_end_sec > scStart) ? sc.timeline_end_sec : origTimelineEndSec;
                var scNested = Boolean(sc.is_nested_sequence);

                if (!isAudioOnly && scVIdx < targetSeq.videoTracks.numTracks) {
                    removeTargetClipOnly(targetSeq.videoTracks[scVIdx], sc.project_item_node_id, sc.media_path, scStart, scEnd, scNested, sc.clip_name);
                }
                if (scAIdx < targetSeq.audioTracks.numTracks) {
                    if (sc.has_external_audio && sc.audio_media_path) {
                        removeTargetClipOnly(targetSeq.audioTracks[scAIdx], sc.audio_project_item_node_id, sc.audio_media_path, scStart, scEnd, false, "");
                    } else {
                        removeTargetClipOnly(targetSeq.audioTracks[scAIdx], sc.project_item_node_id, sc.media_path, scStart, scEnd, scNested, sc.clip_name);
                    }
                }
            }
        } else {
            var firstClipInfo = clips[0];
            var firstNested = Boolean(firstClipInfo.is_nested_sequence);
            if (targetVTrack) {
                removeTargetClipOnly(targetVTrack, firstClipInfo.project_item_node_id, firstClipInfo.media_path, baseTimelineStartSec, origTimelineEndSec, firstNested, firstClipInfo.clip_name);
            }
            if (targetATrack) {
                if (firstClipInfo.has_external_audio && firstClipInfo.audio_media_path) {
                    removeTargetClipOnly(targetATrack, firstClipInfo.audio_project_item_node_id, firstClipInfo.audio_media_path, baseTimelineStartSec, origTimelineEndSec, false, "");
                } else {
                    removeTargetClipOnly(targetATrack, firstClipInfo.project_item_node_id, firstClipInfo.media_path, baseTimelineStartSec, origTimelineEndSec, firstNested, firstClipInfo.clip_name);
                }
            }
        }

        // 2. Remove marcadores antigos criados pelo próprio EscalaCut
        var seqMarkers = targetSeq.markers;
        if (seqMarkers) {
            var existingMarker = seqMarkers.getFirstMarker();
            while (existingMarker) {
                var nextM = seqMarkers.getNextMarker(existingMarker);
                var mName = existingMarker.name || "";
                if (mName.indexOf("DIVERGÊNCIA ROTEIRO") === 0 || mName.indexOf("FALTOU FRASE #") === 0) {
                    seqMarkers.deleteMarker(existingMarker);
                }
                existingMarker = nextM;
            }
        }

        // 3. Insere os cortes decupados na SEQUÊNCIA ATUAL na ordem do roteiro (suportando múltiplos clipes!)
        var cursorSec = baseTimelineStartSec;
        var insertedCount = 0;
        var actualClipsPlacement = [];

        for (var c = 0; c < clips.length; c++) {
            var clipData = clips[c];
            var srcIn = Number(clipData.source_in_sec);
            var srcOut = Number(clipData.source_out_sec);
            if (!(srcOut > srcIn + 0.02)) {
                continue;
            }

            var clipHint = (sourceClips.length > 0 && typeof clipData.clip_idx === "number") ? sourceClips[clipData.clip_idx] : null;
            var projItem = getCachedProjectItem(clipData.project_item_node_id, clipData.media_path, Boolean(clipData.is_nested_sequence), clipData.clip_name, clipHint);
            if (!projItem) {
                continue;
            }

            var extAudItem = null;
            var useExtAud = Boolean(clipData.has_external_audio && clipData.audio_media_path);
            if (useExtAud) {
                extAudItem = getCachedProjectItem(clipData.audio_project_item_node_id, clipData.audio_media_path, false, "", clipHint);
                if (!extAudItem) useExtAud = false;
            }

            try { projItem.clearInPoint(); } catch (eCI) {}
            try { projItem.clearOutPoint(); } catch (eCO) {}

            var setIoOk = false;
            try {
                projItem.setInPoint(secondsToTicks(srcIn), 4);
                projItem.setOutPoint(secondsToTicks(srcOut), 4);
                setIoOk = true;
            } catch (eSetIO) {}
            if ((!setIoOk || Boolean(clipData.is_nested_sequence)) && isProjectItemSequenceLike(projItem)) {
                var innerSeqForIo = findInnerSequenceForProjectItem(projItem);
                if (innerSeqForIo) {
                    try {
                        var curInCheck = projItem.getInPoint ? projItem.getInPoint(4) : null;
                        if (!setIoOk || !curInCheck || Math.abs(Number(curInCheck.seconds) - srcIn) > 0.25) {
                            if (innerSeqForIo.setInPoint) innerSeqForIo.setInPoint(srcIn);
                            if (innerSeqForIo.setOutPoint) innerSeqForIo.setOutPoint(srcOut);
                        }
                    } catch (eSeqIO) {}
                }
            }

            var insertTimeObj = makeTimeFromSeconds(cursorSec);
            var actualStartSec = cursorSec;
            var actualEndSec = cursorSec + (srcOut - srcIn);

            if (isAudioOnly && targetATrack) {
                targetATrack.overwriteClip(projItem, insertTimeObj);
                if (targetATrack.clips.numItems > 0) {
                    for (var ai = targetATrack.clips.numItems - 1; ai >= 0; ai--) {
                        var ca = targetATrack.clips[ai];
                        if (Math.abs(ca.start.seconds - cursorSec) < 0.15) {
                            actualStartSec = ca.start.seconds;
                            actualEndSec = ca.end.seconds;
                            break;
                        }
                    }
                }
            } else if (useExtAud && extAudItem && targetVTrack && targetATrack) {
                targetVTrack.overwriteClip(projItem, insertTimeObj);

                var aIn = Number(clipData.audio_source_in_sec);
                var aOut = Number(clipData.audio_source_out_sec);
                if (aOut > aIn + 0.02) {
                    try { extAudItem.clearInPoint(); } catch (eACI) {}
                    try { extAudItem.clearOutPoint(); } catch (eACO) {}
                    extAudItem.setInPoint(secondsToTicks(aIn), 4);
                    extAudItem.setOutPoint(secondsToTicks(aOut), 4);
                    targetATrack.overwriteClip(extAudItem, insertTimeObj);
                }

                for (var vi1 = targetVTrack.clips.numItems - 1; vi1 >= 0; vi1--) {
                    var cv1 = targetVTrack.clips[vi1];
                    if (Math.abs(cv1.start.seconds - cursorSec) < 0.15) {
                        actualStartSec = cv1.start.seconds;
                        actualEndSec = cv1.end.seconds;
                        break;
                    }
                }
            } else if (targetSeq.overwriteClip) {
                targetSeq.overwriteClip(projItem, insertTimeObj, vIdx, aIdx);
                var refTrack = targetVTrack || targetATrack;
                if (refTrack && refTrack.clips.numItems > 0) {
                    for (var vi2 = refTrack.clips.numItems - 1; vi2 >= 0; vi2--) {
                        var cv2 = refTrack.clips[vi2];
                        if (Math.abs(cv2.start.seconds - cursorSec) < 0.15) {
                            actualStartSec = cv2.start.seconds;
                            actualEndSec = cv2.end.seconds;
                            break;
                        }
                    }
                }
            } else if (targetVTrack) {
                targetVTrack.overwriteClip(projItem, insertTimeObj);
                for (var vi3 = targetVTrack.clips.numItems - 1; vi3 >= 0; vi3--) {
                    var cv3 = targetVTrack.clips[vi3];
                    if (Math.abs(cv3.start.seconds - cursorSec) < 0.15) {
                        actualStartSec = cv3.start.seconds;
                        actualEndSec = cv3.end.seconds;
                        break;
                    }
                }
            }

            actualClipsPlacement.push({
                sentence_index: clipData.sentence_index,
                clip_idx: clipData.clip_idx || 0,
                source_in_sec: srcIn,
                source_out_sec: srcOut,
                timeline_in_sec: actualStartSec,
                timeline_out_sec: actualEndSec
            });

            cursorSec = actualEndSec;
            insertedCount++;
        }

        // 4. Insere Marcadores Vermelhos na posição real na sequência atual
        var markersCreated = 0;
        var usedMarkerTimes = {};
        if (seqMarkers && warnings.length > 0) {
            for (var w = 0; w < warnings.length; w++) {
                var warn = warnings[w];
                var mTimeSec = baseTimelineStartSec + Number(warn.timeline_time_sec || 0);

                for (var pIdx = 0; pIdx < actualClipsPlacement.length; pIdx++) {
                    var pl = actualClipsPlacement[pIdx];
                    if (pl.sentence_index === warn.sentence_index) {
                        if (warn.source_time_sec && warn.source_time_sec >= pl.source_in_sec && warn.source_time_sec <= pl.source_out_sec) {
                            mTimeSec = pl.timeline_in_sec + (warn.source_time_sec - pl.source_in_sec);
                            break;
                        } else {
                            mTimeSec = pl.timeline_in_sec;
                        }
                    }
                }

                var timeKey = Math.round(mTimeSec * 25);
                while (usedMarkerTimes[timeKey]) {
                    mTimeSec += 0.04;
                    timeKey = Math.round(mTimeSec * 25);
                }
                usedMarkerTimes[timeKey] = true;

                var newMarker = seqMarkers.createMarker(mTimeSec);
                if (newMarker) {
                    if (warn.type === "missing_sentence") {
                        newMarker.name = "FALTOU FRASE #" + warn.sentence_index + " DO ROTEIRO";
                        newMarker.comments = "Esta frase do roteiro não foi encontrada no áudio:\nRoteiro: " + warn.script_text;
                        try { newMarker.setColorByIndex(1); } catch (mc1) {}
                    } else {
                        newMarker.name = "DIVERGÊNCIA ROTEIRO - Frase #" + warn.sentence_index + " (" + warn.similarity_percent + "%)";
                        newMarker.comments =
                            "Diferença detectada: " + (warn.details || "") + "\n\n" +
                            "ROTEIRO: \"" + warn.script_text + "\"\n" +
                            "FALADO: \"" + warn.spoken_text + "\"";
                        try { newMarker.setColorByIndex(1); } catch (mc2) {}
                    }
                    markersCreated++;
                }
            }
        }

        targetSeq.setPlayerPosition(secondsToTicks(baseTimelineStartSec));

        return jsonStringify({
            status: "success",
            sequence_name: targetSeq.name,
            sequence_id: targetSeq.sequenceID,
            clips_inserted: insertedCount,
            markers_created: markersCreated,
            timeline_start_sec: baseTimelineStartSec,
            actual_total_duration_sec: cursorSec - baseTimelineStartSec
        });
    } catch (err) {
        return jsonStringify({
            status: "error",
            error: "Erro ao aplicar decupagem na sequência atual: " + err.toString()
        });
    } finally {
        for (var ti = 0; ti < touchedItems.length; ti++) {
            var tEntry = touchedItems[ti];
            if (!tEntry || !tEntry.item) continue;
            try { tEntry.item.clearInPoint(); } catch (eR1) {}
            try { tEntry.item.clearOutPoint(); } catch (eR2) {}
            try {
                if (tEntry.origIn && tEntry.origIn.ticks && Number(tEntry.origIn.ticks) > 0) {
                    tEntry.item.setInPoint(tEntry.origIn.ticks, 4);
                }
                if (tEntry.origOut && tEntry.origOut.ticks && Number(tEntry.origOut.ticks) > 0) {
                    tEntry.item.setOutPoint(tEntry.origOut.ticks, 4);
                }
            } catch (eR3) {}
        }
    }
}

function Decupador_buildDecupadaSequenceFromFile(jsonFilePath) {
    return Decupador_applyDecupagemInPlaceFromFile(jsonFilePath);
}

function Decupador_jumpToSeconds(secondsVal, targetSeqId) {
    try {
        var seq = app.project.activeSequence;
        if (targetSeqId) {
            for (var i = 0; i < app.project.sequences.numSequences; i++) {
                if (app.project.sequences[i].sequenceID === targetSeqId) {
                    seq = app.project.sequences[i];
                    app.project.activeSequence = seq;
                    break;
                }
            }
        }
        if (!seq) return "false";
        var ticksStr = secondsToTicks(Number(secondsVal));
        seq.setPlayerPosition(ticksStr);
        return "true";
    } catch (e) {
        return "false";
    }
}
