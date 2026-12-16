/**
 * Wrapper enxuto e compatível com Adobe CEP (CSInterface v9+)
 * Conecta o painel HTML/JS ao motor ExtendScript (__adobe_cep__.evalScript) do Premiere Pro.
 */
function CSInterface() {}

CSInterface.prototype.evalScript = function (script, callback) {
    if (callback === null || callback === undefined) {
        callback = function () {};
    }
    if (typeof window.__adobe_cep__ !== "undefined" && window.__adobe_cep__.evalScript) {
        window.__adobe_cep__.evalScript(script, callback);
    } else {
        // Modo preview fora do Premiere
        console.warn("[CSInterface Mock] evalScript chamado fora do Premiere:", script);
        callback(JSON.stringify({
            status: "error",
            error: "Execução fora do Adobe Premiere Pro (modo preview)."
        }));
    }
};

CSInterface.prototype.getSystemPath = function (pathType) {
    if (typeof window.__adobe_cep__ !== "undefined" && window.__adobe_cep__.getSystemPath) {
        var path = decodeURI(window.__adobe_cep__.getSystemPath(pathType));
        if (path.indexOf("file:///") === 0) {
            path = path.substring(8);
        }
        return path;
    }
    return "";
};

var SystemPath = {
    EXTENSION: "extension",
    USER_DATA: "userData",
    COMMON_FILES: "commonFiles",
    HOST_APPLICATION: "hostApplication"
};
