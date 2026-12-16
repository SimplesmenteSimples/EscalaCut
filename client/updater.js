/**
 * Módulo de atualização e comparação semântica de versões do EscalaCut (GitHub Releases API).
 * Compatível com o ambiente CEP (window.EscalaCutUpdater) e Node.js (module.exports) para testes automatizados.
 */
(function (root) {
    "use strict";

    var GITHUB_REPO_OWNER = "SimplesmenteSimples";
    var GITHUB_REPO_NAME = "EscalaCut";
    var LATEST_RELEASE_API_URL =
        "https://api.github.com/repos/" + GITHUB_REPO_OWNER + "/" + GITHUB_REPO_NAME + "/releases/latest";

    /**
     * Extrai e normaliza uma versão numérica (major.minor[.patch]) a partir de tags/nomes diversos.
     * Exemplos aceitos:
     *   "1.8", "v1.8", "V1.8.0", "release-1.8", "EscalaCut_1.8", "EscalaCut 1.10", "2.0.0"
     * Retorna null se a string não contiver uma versão válida (ex.: "latest", "beta", "").
     */
    function parseVersion(rawStr) {
        if (rawStr === null || typeof rawStr === "undefined") return null;
        var s = String(rawStr).trim();
        if (!s) return null;

        // Procura explicitamente um padrão major.minor(.patch)? delimitado corretamente,
        // ignorando prefixos como "v", "release-", "EscalaCut_" ou números isolados anteriores (ex.: ano).
        var m = s.match(/(?:^|[\s_\-/vV])(\d+)\.(\d+)(?:\.(\d+))?(?=$|[\s_\-+a-zA-Z])/);
        if (!m) return null;

        var major = parseInt(m[1], 10);
        var minor = parseInt(m[2], 10);
        var patch = typeof m[3] !== "undefined" ? parseInt(m[3], 10) : 0;

        if (isNaN(major) || isNaN(minor) || isNaN(patch)) return null;

        var display = patch > 0
            ? (major + "." + minor + "." + patch)
            : (major + "." + minor);

        return {
            major: major,
            minor: minor,
            patch: patch,
            parts: [major, minor, patch],
            normalized: display,
            semver: major + "." + minor + "." + patch
        };
    }

    /**
     * Normaliza uma tag de versão para string canônica (ex.: "v1.8" -> "1.8", "release-2.0" -> "2.0").
     * Retorna null se a tag for inválida.
     */
    function normalizeVersionTag(rawStr) {
        var parsed = parseVersion(rawStr);
        return parsed ? parsed.normalized : null;
    }

    /**
     * Compara duas versões numericamente (major, minor, patch).
     * Retorna:
     *   1  se vA > vB
     *  -1  se vA < vB
     *   0  se vA == vB
     *   null se alguma das versões for inválida.
     */
    function compareVersions(vA, vB) {
        var a = (vA && typeof vA === "object" && Array.isArray(vA.parts)) ? vA : parseVersion(vA);
        var b = (vB && typeof vB === "object" && Array.isArray(vB.parts)) ? vB : parseVersion(vB);
        if (!a || !b) return null;

        for (var i = 0; i < 3; i++) {
            if (a.parts[i] > b.parts[i]) return 1;
            if (a.parts[i] < b.parts[i]) return -1;
        }
        return 0;
    }

    /**
     * Valida que o URL pertence oficialmente ao GitHub / GitHub User Content (HTTPS).
     */
    function isAllowedGitHubUrl(urlStr) {
        if (!urlStr || typeof urlStr !== "string") return false;
        return /^https:\/\/([a-z0-9-]+\.)?(github\.com|githubusercontent\.com)\//i.test(urlStr);
    }

    /**
     * Seleciona o asset .zxp da Release (priorizando EscalaCut*.zxp).
     */
    function findZxpAsset(releaseObj) {
        if (!releaseObj || !Array.isArray(releaseObj.assets)) return null;
        var fallbackZxp = null;
        for (var i = 0; i < releaseObj.assets.length; i++) {
            var asset = releaseObj.assets[i];
            if (!asset || typeof asset.name !== "string" || typeof asset.browser_download_url !== "string") {
                continue;
            }
            if (!/\.zxp$/i.test(asset.name)) continue;
            if (!isAllowedGitHubUrl(asset.browser_download_url)) continue;

            if (/escalacut/i.test(asset.name)) {
                return asset;
            }
            if (!fallbackZxp) {
                fallbackZxp = asset;
            }
        }
        return fallbackZxp;
    }

    /**
     * Avalia a resposta JSON de /releases/latest contra a versão local instalada.
     * Trata:
     *  - resposta inválida
     *  - release draft ou pre-release
     *  - tag sem número de versão válido
     *  - versão igual ou superior (nunca faz downgrade)
     *  - release mais nova sem asset .zxp
     *  - atualização disponível com asset .zxp válido
     */
    function evaluateGitHubRelease(localVersionRaw, releaseObj) {
        var localParsed = parseVersion(localVersionRaw);
        if (!localParsed) {
            return {
                status: "invalid_local_version",
                title: "Versão local inválida",
                message: "Não foi possível identificar a versão instalada do plugin (" + String(localVersionRaw || "") + ")."
            };
        }

        if (!releaseObj || typeof releaseObj !== "object" || Array.isArray(releaseObj)) {
            return {
                status: "invalid_response",
                localVersion: localParsed.normalized,
                title: "Resposta inválida do GitHub",
                message: "Os dados retornados pela API de Releases do GitHub não têm o formato esperado."
            };
        }

        if (releaseObj.draft === true) {
            return {
                status: "draft_release",
                localVersion: localParsed.normalized,
                title: "Release ainda em rascunho",
                message: "A release encontrada no GitHub está marcada como Draft (rascunho) e não foi publicada oficialmente."
            };
        }

        if (releaseObj.prerelease === true) {
            return {
                status: "prerelease",
                localVersion: localParsed.normalized,
                title: "Apenas pré-lançamento disponível",
                message: "A release encontrada no GitHub está marcada como Pre-release. Somente versões estáveis são instaladas automaticamente."
            };
        }

        var rawTag = typeof releaseObj.tag_name === "string" ? releaseObj.tag_name.trim() : "";
        var remoteParsed = parseVersion(rawTag);
        if (!remoteParsed) {
            return {
                status: "invalid_tag",
                localVersion: localParsed.normalized,
                rawTag: rawTag,
                title: "Tag de versão inválida no GitHub",
                message: "A Release mais recente usa a tag '" + (rawTag || "(vazia)") + "', que não contém um número de versão válido (ex.: v2.0)."
            };
        }

        var cmp = compareVersions(remoteParsed, localParsed);
        if (cmp === 0) {
            return {
                status: "up_to_date",
                localVersion: localParsed.normalized,
                remoteVersion: remoteParsed.normalized,
                rawTag: rawTag,
                isDowngrade: false,
                title: "EscalaCut " + localParsed.normalized + " já está atualizado!",
                message: "Você já possui a versão mais recente publicada (" + remoteParsed.normalized + " · tag " + rawTag + ")."
            };
        }

        if (cmp < 0) {
            return {
                status: "up_to_date",
                localVersion: localParsed.normalized,
                remoteVersion: remoteParsed.normalized,
                rawTag: rawTag,
                isDowngrade: true,
                title: "EscalaCut " + localParsed.normalized + " já está atualizado!",
                message: "Sua versão instalada (" + localParsed.normalized + ") é mais recente que a Release publicada (" + remoteParsed.normalized + "). Nenhum downgrade será aplicado."
            };
        }

        var zxpAsset = findZxpAsset(releaseObj);
        if (!zxpAsset) {
            return {
                status: "missing_zxp_asset",
                localVersion: localParsed.normalized,
                remoteVersion: remoteParsed.normalized,
                rawTag: rawTag,
                title: "Atualização " + remoteParsed.normalized + " sem arquivo .zxp",
                message: "A Release '" + rawTag + "' foi encontrada no GitHub, mas não possui um arquivo .zxp anexado em Assets."
            };
        }

        return {
            status: "update_available",
            localVersion: localParsed.normalized,
            remoteVersion: remoteParsed.normalized,
            rawTag: rawTag,
            fileName: zxpAsset.name,
            downloadUrl: zxpAsset.browser_download_url,
            releaseUrl: typeof releaseObj.html_url === "string" ? releaseObj.html_url : "",
            title: "Nova versão encontrada: " + remoteParsed.normalized,
            message: "Versão " + remoteParsed.normalized + " disponível (atual: " + localParsed.normalized + ")."
        };
    }

    /**
     * Classifica erros HTTP retornados pela GitHub Releases API (incluindo rate limit 403/429 e 404).
     */
    function classifyGitHubHttpError(statusCode, headers, body) {
        var hdrs = headers || {};
        var remaining = hdrs["x-ratelimit-remaining"];
        var resetEpoch = hdrs["x-ratelimit-reset"];
        var bodyStr = String(body || "");

        var isRateLimited =
            statusCode === 429 ||
            (statusCode === 403 && (remaining === "0" || /rate limit/i.test(bodyStr)));

        if (isRateLimited) {
            var waitMsg = "Aguarde alguns minutos e tente novamente.";
            if (resetEpoch) {
                var resetSec = parseInt(resetEpoch, 10);
                if (!isNaN(resetSec)) {
                    var diffMin = Math.max(1, Math.ceil((resetSec * 1000 - Date.now()) / 60000));
                    waitMsg = "Tente novamente em aproximadamente " + diffMin + (diffMin === 1 ? " minuto." : " minutos.");
                }
            }
            return {
                status: "rate_limited",
                title: "Limite da API do GitHub atingido",
                message: "Muitas consultas recentes à API do GitHub (HTTP " + statusCode + "). " + waitMsg
            };
        }

        if (statusCode === 404) {
            return {
                status: "no_release_found",
                title: "Nenhuma Release publicada",
                message: "Nenhuma Release marcada como 'Latest' foi encontrada em github.com/" + GITHUB_REPO_OWNER + "/" + GITHUB_REPO_NAME + " (verifique se a Release não está como Draft ou Pre-release)."
            };
        }

        return {
            status: "http_error",
            title: "Erro ao consultar o GitHub",
            message: "A API do GitHub retornou HTTP " + statusCode + ". Tente novamente em instantes."
        };
    }

    var api = {
        GITHUB_REPO_OWNER: GITHUB_REPO_OWNER,
        GITHUB_REPO_NAME: GITHUB_REPO_NAME,
        LATEST_RELEASE_API_URL: LATEST_RELEASE_API_URL,
        parseVersion: parseVersion,
        normalizeVersionTag: normalizeVersionTag,
        compareVersions: compareVersions,
        isAllowedGitHubUrl: isAllowedGitHubUrl,
        findZxpAsset: findZxpAsset,
        evaluateGitHubRelease: evaluateGitHubRelease,
        classifyGitHubHttpError: classifyGitHubHttpError
    };

    if (typeof module !== "undefined" && module.exports) {
        module.exports = api;
    }
    if (root) {
        root.EscalaCutUpdater = api;
    }
})(typeof window !== "undefined" ? window : (typeof global !== "undefined" ? global : this));
