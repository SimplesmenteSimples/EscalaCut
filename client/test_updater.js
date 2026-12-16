/**
 * Testes automatizados do atualizador GitHub e da consistência de versões do EscalaCut 2.0.
 * Executar com: node client/test_updater.js
 */
"use strict";

var assert = require("assert");
var fs = require("fs");
var path = require("path");
var updater = require("./updater.js");

var passed = 0;

function runTest(name, fn) {
    fn();
    passed++;
    console.log("  [OK] " + name);
}

console.log("Executando testes do atualizador EscalaCut...\n");

// 1. Normalização de tags
runTest("Normaliza tags: 1.8, v1.8, release-1.8, EscalaCut_1.8, 2.0.0, 1.10", function () {
    assert.strictEqual(updater.normalizeVersionTag("1.8"), "1.8");
    assert.strictEqual(updater.normalizeVersionTag("v1.8"), "1.8");
    assert.strictEqual(updater.normalizeVersionTag("V1.8"), "1.8");
    assert.strictEqual(updater.normalizeVersionTag("release-1.8"), "1.8");
    assert.strictEqual(updater.normalizeVersionTag("EscalaCut_1.8"), "1.8");
    assert.strictEqual(updater.normalizeVersionTag("EscalaCut 1.8"), "1.8");
    assert.strictEqual(updater.normalizeVersionTag("2026-release-1.8"), "1.8");
    assert.strictEqual(updater.normalizeVersionTag("release-2.0"), "2.0");
    assert.strictEqual(updater.normalizeVersionTag("2.0.0"), "2.0");
    assert.strictEqual(updater.normalizeVersionTag("v1.10"), "1.10");
    assert.strictEqual(updater.normalizeVersionTag("v2.0.1"), "2.0.1");
});

runTest("Rejeita tags inválidas sem número de versão", function () {
    assert.strictEqual(updater.normalizeVersionTag(""), null);
    assert.strictEqual(updater.normalizeVersionTag(null), null);
    assert.strictEqual(updater.normalizeVersionTag("latest"), null);
    assert.strictEqual(updater.normalizeVersionTag("release-final"), null);
    assert.strictEqual(updater.normalizeVersionTag("v"), null);
    assert.strictEqual(updater.normalizeVersionTag("2026"), null);
});

// 2. Comparação numérica / semântica
runTest("Compara versões numericamente (nunca lexicograficamente)", function () {
    assert.strictEqual(updater.compareVersions("1.6", "1.8"), -1);
    assert.strictEqual(updater.compareVersions("1.9", "2.0"), -1);
    assert.strictEqual(updater.compareVersions("2.0", "2.0"), 0);
    assert.strictEqual(updater.compareVersions("2.0.0", "v2.0"), 0);
    assert.strictEqual(updater.compareVersions("1.10", "1.9"), 1);
    assert.strictEqual(updater.compareVersions("2.0", "1.9"), 1);
    assert.strictEqual(updater.compareVersions("1.8", "v1.6"), 1);
    assert.strictEqual(updater.compareVersions("latest", "1.6"), null);
});

// 3. Cenários obrigatórios de avaliação de Release do GitHub
function makeRelease(tagName, zxpName, extra) {
    var rel = {
        tag_name: tagName,
        name: "EscalaCut " + tagName,
        draft: false,
        prerelease: false,
        html_url: "https://github.com/SimplesmenteSimples/EscalaCut/releases/tag/" + tagName,
        assets: zxpName ? [{
            name: zxpName,
            browser_download_url: "https://github.com/SimplesmenteSimples/EscalaCut/releases/download/" + tagName + "/" + zxpName
        }] : []
    };
    if (extra) {
        Object.keys(extra).forEach(function (k) { rel[k] = extra[k]; });
    }
    return rel;
}

runTest("Versão local 1.6 e Release remota v1.8 -> deve oferecer atualização", function () {
    var res = updater.evaluateGitHubRelease("1.6.0", makeRelease("v1.8", "EscalaCut_1.8.zxp"));
    assert.strictEqual(res.status, "update_available");
    assert.strictEqual(res.localVersion, "1.6");
    assert.strictEqual(res.remoteVersion, "1.8");
    assert.strictEqual(res.fileName, "EscalaCut_1.8.zxp");
    assert.strictEqual(
        res.downloadUrl,
        "https://github.com/SimplesmenteSimples/EscalaCut/releases/download/v1.8/EscalaCut_1.8.zxp"
    );
});

runTest("Versão local 1.9 e Release remota release-2.0 -> deve oferecer atualização", function () {
    var res = updater.evaluateGitHubRelease("1.9", makeRelease("release-2.0", "EscalaCut_2.0.zxp"));
    assert.strictEqual(res.status, "update_available");
    assert.strictEqual(res.localVersion, "1.9");
    assert.strictEqual(res.remoteVersion, "2.0");
    assert.strictEqual(res.fileName, "EscalaCut_2.0.zxp");
});

runTest("Versão local 2.0 e Release remota v2.0 -> deve informar que está atualizado", function () {
    var res = updater.evaluateGitHubRelease("2.0.0", makeRelease("v2.0", "EscalaCut_2.0.zxp"));
    assert.strictEqual(res.status, "up_to_date");
    assert.strictEqual(res.isDowngrade, false);
    assert(res.title.indexOf("2.0") !== -1);
});

runTest("Versão local 2.0 e Release remota v1.9 -> não deve fazer downgrade", function () {
    var res = updater.evaluateGitHubRelease("2.0.0", makeRelease("v1.9", "EscalaCut_1.9.zxp"));
    assert.strictEqual(res.status, "up_to_date");
    assert.strictEqual(res.isDowngrade, true);
    assert(res.message.indexOf("downgrade") !== -1);
});

runTest("Tag inválida -> deve exibir erro apropriado (nunca 'já está atualizado')", function () {
    var res = updater.evaluateGitHubRelease("1.6.0", makeRelease("latest", "EscalaCut_1.8.zxp"));
    assert.strictEqual(res.status, "invalid_tag");
    assert(res.title.indexOf("inválida") !== -1);
});

runTest("Release sem asset .zxp -> deve exibir erro apropriado", function () {
    var res = updater.evaluateGitHubRelease("1.6.0", makeRelease("v2.0", null));
    assert.strictEqual(res.status, "missing_zxp_asset");
    assert(res.message.indexOf(".zxp") !== -1);
});

runTest("Release Draft e Pre-release -> deve recusar com mensagem clara", function () {
    var draftRes = updater.evaluateGitHubRelease("1.6.0", makeRelease("v2.0", "EscalaCut_2.0.zxp", { draft: true }));
    assert.strictEqual(draftRes.status, "draft_release");

    var preRes = updater.evaluateGitHubRelease("1.6.0", makeRelease("v2.0", "EscalaCut_2.0.zxp", { prerelease: true }));
    assert.strictEqual(preRes.status, "prerelease");
});

runTest("Resposta inválida da API -> deve retornar invalid_response", function () {
    assert.strictEqual(updater.evaluateGitHubRelease("2.0", null).status, "invalid_response");
    assert.strictEqual(updater.evaluateGitHubRelease("2.0", []).status, "invalid_response");
});

runTest("Rate limit da API do GitHub (HTTP 403/429) e HTTP 404", function () {
    var resetEpoch = String(Math.floor(Date.now() / 1000) + 600);
    var rl403 = updater.classifyGitHubHttpError(403, { "x-ratelimit-remaining": "0", "x-ratelimit-reset": resetEpoch }, "API rate limit exceeded");
    assert.strictEqual(rl403.status, "rate_limited");
    assert(rl403.title.indexOf("Limite") !== -1);

    var rl429 = updater.classifyGitHubHttpError(429, {}, "Too Many Requests");
    assert.strictEqual(rl429.status, "rate_limited");

    var nf404 = updater.classifyGitHubHttpError(404, {}, '{"message":"Not Found"}');
    assert.strictEqual(nf404.status, "no_release_found");
});

// 4. Consistência de versões entre todos os arquivos do projeto (2.2 / 2.2.0)
runTest("Consistência de versão 2.2 entre manifest.xml, index.html, main.js, index.jsx, decupador_engine.py e README.md", function () {
    var rootDir = path.resolve(__dirname, "..");
    var manifest = fs.readFileSync(path.join(rootDir, "CSXS", "manifest.xml"), "utf8");
    var html = fs.readFileSync(path.join(rootDir, "client", "index.html"), "utf8");
    var mainJs = fs.readFileSync(path.join(rootDir, "client", "main.js"), "utf8");
    var jsx = fs.readFileSync(path.join(rootDir, "host", "index.jsx"), "utf8");
    var py = fs.readFileSync(path.join(rootDir, "backend", "decupador_engine.py"), "utf8");
    var readme = fs.readFileSync(path.join(rootDir, "README.md"), "utf8");

    assert(manifest.indexOf('ExtensionBundleVersion="2.2.0"') !== -1, "manifest ExtensionBundleVersion");
    assert(manifest.indexOf('ExtensionBundleName="EscalaCut 2.2"') !== -1, "manifest ExtensionBundleName");
    assert(manifest.indexOf('Version="2.2.0"') !== -1, "manifest Extension Version");
    assert(manifest.indexOf('<Menu>EscalaCut 2.2</Menu>') !== -1, "manifest Menu");

    assert(html.indexOf('<title>EscalaCut 2.2</title>') !== -1, "index.html title");
    assert(html.indexOf('id="appVersionPill" class="version-pill">2.2</span>') !== -1, "index.html pill");
    assert(html.indexOf('<script src="updater.js"></script>') !== -1, "index.html loads updater.js");

    assert(mainJs.indexOf('FALLBACK_APP_VERSION = "2.2.0"') !== -1, "main.js FALLBACK_APP_VERSION");
    assert(mainJs.indexOf('"User-Agent": "EscalaCut/2.2"') !== -1, "main.js User-Agent");
    assert(mainJs.indexOf('"User-Agent": "EscalaCut/1.0"') === -1, "main.js no stale 1.0 UA");
    assert(mainJs.indexOf("gyan.dev") === -1, "main.js must not silently download FFmpeg from gyan.dev");

    assert(jsx.indexOf("EscalaCut 2.2") !== -1, "index.jsx header");
    assert(py.indexOf('"engine_version": "2.2"') !== -1, "decupador_engine.py engine_version");
    assert(readme.indexOf("EscalaCut_2.2.zxp") !== -1, "README.md ZXP filename");
});

console.log("\nTODOS OS " + passed + " TESTES DO ATUALIZADOR PASSARAM!");
