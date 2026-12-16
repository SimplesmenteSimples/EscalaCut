# -*- coding: utf-8 -*-
"""
Testes automatizados de validação, segurança, bloqueio Smart App Control,
caminhos com espaços, permissões e cancelamento do FFmpeg / Transcrição (EscalaCut 2.1).
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decupador_engine as eng


def _create_test_wav(path: str, duration_sec: float = 1.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n_samples = int(16000 * duration_sec)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * n_samples, *([2000] * n_samples)))


class TestFfmpegSecurityAndHandling(unittest.TestCase):
    def setUp(self):
        # Cria pasta fora do diretório Temp do Windows (dentro do workspace) para testar caminhos fixos
        self.base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_test_ffmpeg_sandbox")
        if os.path.exists(self.base_dir):
            shutil.rmtree(self.base_dir, ignore_errors=True)
        os.makedirs(self.base_dir, exist_ok=True)
        self.log_file = os.path.join(self.base_dir, "test_escalacut.log")

    def tearDown(self):
        shutil.rmtree(self.base_dir, ignore_errors=True)

    def _make_fake_ffmpeg(self, rel_dir: str = "fixed_bin", name: str = "ffmpeg.exe") -> str:
        d = os.path.join(self.base_dir, rel_dir)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, name)
        with open(p, "wb") as f:
            f.write(b"MZ_FAKE_FFMPEG_BINARY_FOR_UNIT_TEST")
        return p

    def test_1_ffmpeg_found_and_sha256_verified(self):
        ff = self._make_fake_ffmpeg("custom_ffmpeg", "ffmpeg.exe")
        expected_hash = eng.compute_file_sha256(ff)

        resolved = eng.find_ffmpeg(configured_path=ff, expected_sha256=expected_hash)
        self.assertEqual(os.path.normcase(resolved), os.path.normcase(ff))

        with self.assertRaises(eng.FFmpegError) as ctx:
            eng.find_ffmpeg(configured_path=ff, expected_sha256="0" * 64)
        self.assertEqual(ctx.exception.code, "ffmpeg_hash_mismatch")

    def test_2_ffmpeg_missing(self):
        missing = os.path.join(self.base_dir, "nao_existe", "ffmpeg.exe")
        with self.assertRaises(eng.FFmpegError) as ctx:
            eng.find_ffmpeg(configured_path=missing)
        self.assertEqual(ctx.exception.code, "ffmpeg_missing")

        wav_in = os.path.join(self.base_dir, "in.wav")
        wav_out = os.path.join(self.base_dir, "out.wav")
        _create_test_wav(wav_in)
        with mock.patch.object(eng, "find_ffmpeg", return_value=None):
            with self.assertRaises(eng.FFmpegError) as ctx2:
                eng.extract_wav_16k(wav_in, wav_out, start_sec=0.1, allow_pyav_fallback=False)
        self.assertEqual(ctx2.exception.code, "ffmpeg_missing")

    def test_3_invalid_paths_rejected_unexpected_binary_temp_and_winget_shared(self):
        # Binário inesperado (não é ffmpeg.exe)
        bad_exe = self._make_fake_ffmpeg("bad_bin", "cmd.exe")
        with self.assertRaises(eng.FFmpegError) as ctx1:
            eng.validate_ffmpeg_executable(bad_exe)
        self.assertEqual(ctx1.exception.code, "ffmpeg_invalid_path")

        # Executável em pasta Temp deve ser recusado
        tmp_dir = tempfile.mkdtemp(prefix="escalacut_tmp_test_")
        try:
            tmp_ff = os.path.join(tmp_dir, "ffmpeg.exe")
            with open(tmp_ff, "wb") as f:
                f.write(b"MZ")
            with self.assertRaises(eng.FFmpegError) as ctx2:
                eng.validate_ffmpeg_executable(tmp_ff)
            self.assertEqual(ctx2.exception.code, "ffmpeg_invalid_path")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # Caminho WinGet Shared deve ser bloqueado/rejeitado
        winget_like = os.path.join(
            self.base_dir, "Microsoft", "WinGet", "Packages",
            "Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe", "bin", "ffmpeg.exe"
        )
        os.makedirs(os.path.dirname(winget_like), exist_ok=True)
        with open(winget_like, "wb") as f:
            f.write(b"MZ")
        with self.assertRaises(eng.FFmpegError) as ctx3:
            eng.validate_ffmpeg_executable(winget_like)
        self.assertEqual(ctx3.exception.code, "ffmpeg_blocked")

    def test_4_paths_with_spaces_escaped_safely_without_shell(self):
        ff_spaces = self._make_fake_ffmpeg("Pasta Com Espacos (FFmpeg)", "ffmpeg.exe")
        media_spaces = os.path.join(self.base_dir, "Meus Videos Final", "entrevista 01 (final).wav")
        out_spaces = os.path.join(self.base_dir, "Saida Temporaria", "audio extraido 16k.wav")
        _create_test_wav(media_spaces)
        os.makedirs(os.path.dirname(out_spaces), exist_ok=True)

        captured_cmd = {}

        def fake_run(cmd, **kwargs):
            captured_cmd["cmd"] = cmd
            captured_cmd["shell"] = kwargs.get("shell")
            _create_test_wav(out_spaces, duration_sec=0.5)
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

        with mock.patch.object(subprocess, "run", side_effect=fake_run):
            res = eng.run_ffmpeg_extract(ff_spaces, media_spaces, out_spaces, start_sec=0.2, duration_sec=0.5)

        self.assertEqual(res, os.path.abspath(out_spaces))
        self.assertIs(captured_cmd["shell"], False)
        self.assertEqual(captured_cmd["cmd"][0], os.path.abspath(ff_spaces))
        self.assertIn(os.path.abspath(media_spaces), captured_cmd["cmd"])
        self.assertIn(os.path.abspath(out_spaces), captured_cmd["cmd"])

    def test_5_blocked_by_smart_app_control_winerror_and_ntstatus(self):
        ff = self._make_fake_ffmpeg("blocked_bin", "ffmpeg.exe")
        media = os.path.join(self.base_dir, "clip.wav")
        out = os.path.join(self.base_dir, "out.wav")
        _create_test_wav(media)

        # Caso A: OSError WinError 4551 (Application Control Policy)
        sac_err = OSError("Uma política de Controle de Aplicativo bloqueou este arquivo.")
        sac_err.winerror = 4551
        with mock.patch.object(eng, "get_escalacut_log_path", return_value=self.log_file), \
             mock.patch.object(subprocess, "run", side_effect=sac_err):
            with self.assertRaises(eng.FFmpegError) as ctx:
                eng.run_ffmpeg_extract(ff, media, out)
        self.assertEqual(ctx.exception.code, "ffmpeg_blocked")
        self.assertIn("Controle", ctx.exception.user_message)
        self.assertTrue(os.path.isfile(self.log_file))

        # Caso B: NTSTATUS 0xC0000135 (3221225781) — DLL bloqueada (ex.: avformat-63.dll)
        with mock.patch.object(eng, "get_escalacut_log_path", return_value=self.log_file), \
             mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([ff], 3221225781, b"", b"")):
            with self.assertRaises(eng.FFmpegError) as ctx2:
                eng.run_ffmpeg_extract(ff, media, out)
        self.assertEqual(ctx2.exception.code, "ffmpeg_blocked")

    def test_6_permission_denied_and_nonzero_exit(self):
        ff = self._make_fake_ffmpeg("perm_bin", "ffmpeg.exe")
        media = os.path.join(self.base_dir, "clip.wav")
        out = os.path.join(self.base_dir, "out.wav")
        _create_test_wav(media)

        perm_err = PermissionError("Access is denied")
        perm_err.winerror = 5
        with mock.patch.object(eng, "get_escalacut_log_path", return_value=self.log_file), \
             mock.patch.object(subprocess, "run", side_effect=perm_err):
            with self.assertRaises(eng.FFmpegError) as ctx:
                eng.run_ffmpeg_extract(ff, media, out)
        self.assertEqual(ctx.exception.code, "ffmpeg_permission_denied")

        # Código de saída diferente de zero
        with mock.patch.object(eng, "get_escalacut_log_path", return_value=self.log_file), \
             mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([ff], 1, b"", b"Invalid data found")):
            with self.assertRaises(eng.FFmpegError) as ctx2:
                eng.run_ffmpeg_extract(ff, media, out)
        self.assertEqual(ctx2.exception.code, "ffmpeg_nonzero_exit")
        self.assertIn("Invalid data found", ctx2.exception.user_message)

    def test_7_unexpected_termination_and_transcription_started_and_cancelled(self):
        ff = self._make_fake_ffmpeg("term_bin", "ffmpeg.exe")
        media = os.path.join(self.base_dir, "clip.wav")
        out = os.path.join(self.base_dir, "out.wav")
        _create_test_wav(media, duration_sec=2.0)

        # Encerramento inesperado (STATUS_CONTROL_C_EXIT / sinal)
        with mock.patch.object(eng, "get_escalacut_log_path", return_value=self.log_file), \
             mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([ff], -15, b"", b"")):
            with self.assertRaises(eng.FFmpegError) as ctx:
                eng.run_ffmpeg_extract(ff, media, out)
        self.assertEqual(ctx.exception.code, "ffmpeg_terminated")

        # Transcrição iniciada com sucesso no modo Automático (sem FFmpeg externo!)
        job_path = os.path.join(self.base_dir, "job.json")
        out_json = os.path.join(self.base_dir, "out.json")
        job_data = {
            "media_path": media,
            "script_text": "Olá mundo teste.",
            "mock_words": [
                {"word": "Olá", "start": 0.1, "end": 0.4},
                {"word": "mundo", "start": 0.45, "end": 0.8},
                {"word": "teste.", "start": 0.85, "end": 1.2},
            ],
            "config": {"use_script": True, "ffmpeg_path": ""}
        }
        with open(job_path, "w", encoding="utf-8") as jf:
            json.dump(job_data, jf)

        eng.process_job(job_path, out_json)
        with open(out_json, "r", encoding="utf-8") as of:
            res = json.load(of)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["engine_version"], "2.1")
        self.assertGreaterEqual(len(res["selected_clips"]), 1)

        # Transcrição cancelada via main() (KeyboardInterrupt -> código 130 + JSON status cancelled)
        cancel_out = os.path.join(self.base_dir, "cancel_out.json")
        with mock.patch.object(eng, "get_escalacut_log_path", return_value=self.log_file), \
             mock.patch.object(eng, "process_job", side_effect=KeyboardInterrupt("Cancelado pelo usuário")), \
             mock.patch.object(sys, "argv", ["decupador_engine.py", "--job", job_path, "--output", cancel_out]):
            with self.assertRaises(SystemExit) as sysex:
                eng.main()
        self.assertEqual(sysex.exception.code, 130)
        with open(cancel_out, "r", encoding="utf-8") as cf:
            cres = json.load(cf)
        self.assertEqual(cres["error_code"], "cancelled")


if __name__ == "__main__":
    unittest.main()
