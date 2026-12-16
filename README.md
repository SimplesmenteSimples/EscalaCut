# EscalaCut 2.2 — Plugin Adobe Premiere Pro

Plugin profissional para **Adobe Premiere Pro** que realiza a decupagem automática guiada pelo roteiro ou **corte rápido somente de silêncios** **diretamente na sua sequência atual** (preservando projetos com sequências padronizadas, V2/V3, trilhas de áudio, templates e adjustment layers).

---

## Como Instalar em Qualquer PC Windows (Sem Bloqueio do Windows Defender)

O plugin é distribuído no formato oficial da Adobe (**`EscalaCut_2.2.zxp`**) — sem scripts `.bat` nem `.ps1`:

1. Baixe e abra o instalador gratuito de extensões Adobe **[aescripts + aeplugins ZXP Installer](https://aescripts.com/learn/zxp-installer/)** (ou **Anastasiy's Extension Manager**).
2. Arraste o arquivo **`EscalaCut_2.2.zxp`** para dentro do ZXP Installer e aguarde concluir.
3. Feche e abra o **Adobe Premiere Pro** e acesse:
   **Janela (Window) > Extensões (Extensions) > EscalaCut 2.2**.
4. **Apenas na primeira vez em um PC novo**: clique no botão **"Instalar Motor IA"** que aparece no topo do painel.
   - Configura automaticamente **Python 3.12 oficial assinado (Python.org)** (100% compatível com o Controle Inteligente de Aplicativos do Windows 11), decodificador integrado **PyAV**, aceleração **NVIDIA CUDA 12** (quando houver placa NVIDIA) e o modelo **Whisper `large-v3-turbo`** na pasta local do usuário (`%LOCALAPPDATA%\EscalaCut\runtime`), sem precisar de privilégios de Administrador e sem baixar executáveis FFmpeg sem verificação.
   - Opcionalmente, você pode selecionar um **`ffmpeg.exe`** próprio e verificado no campo **Decodificador / FFmpeg** dentro do painel (ex.: `C:\ffmpeg\bin\ffmpeg.exe`).
   - Depois de concluído uma única vez, o card de configuração desaparece automaticamente e o plugin fica pronto para uso imediato.

---

## Principais Recursos

- **Organização Automática de Takes pelo Roteiro (Multi-Clipe + Fora de Ordem)**: analise 1 ou vários clipes/takes de uma vez na timeline, descarte testes e regravações antigas e monte automaticamente todos os cortes na ordem exata do roteiro.
- **Decupagem Direta na Sequência Atual (In-Place)**: substitui apenas os clipes brutos alvo na faixa principal, preservando todas as demais camadas do seu projeto padrão.
- **Transcrição Isolada por Ilha Acústica (`large-v3-turbo` GPU FP16)**: transcreve cada bloco de fala independentemente, eliminando a supressão de repetições finais.
- **Última Repetição Garantida**: descarta testes/treinos, erros no meio de frases, repetições de sub-frases e frases cortadas por silêncio, mantendo sempre a última versão válida.
- **Corte Obrigatório de Silêncios (`< -38 dB` / `>= 0,30s`)**: varredura RMS de alta resolução (`10ms`) diretamente na forma de onda.
- **Marcadores Vermelhos de Divergência do Roteiro**: marca o segundo exato na timeline se a fala final divergir do roteiro (com clique no painel para pular direto ao ponto).
- **Botões Explicativos (`?`)**: todas as opções e botões possuem explicação integrada dentro do próprio painel.
