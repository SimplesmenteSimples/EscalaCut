# -*- coding: utf-8 -*-
"""
Suite completa de testes de regressão do AutoDecupador v4.0:
1. Fluxo clássico: treino em voz baixa + erro incompleto + repetição anterior + divergência real no take final.
2. Caso real da clínica: frases curtas emendadas + treino em voz média-baixa + frase longa com vírgulas.
3. Caso "Agende uma demonstração da Selliq": fusão contextual 1-para-2 ("A gente" == "Agende") + extensão acústica da marca "Selliq".
4. Regressão 15 frases + regravação de pickup da Frase #1 no final do vídeo: ZERO efeito dominó (todas as 15 frases encontradas!).
5. Repetição em bloco (S1+S2 treino/erro -> S1+S2 take final): escolhe o 2º bloco para S1 e S2!
6. Última repetição com 1ª palavra omitida/trocada pelo Whisper enquanto a 1ª repetição tinha a 1ª palavra exata: escolhe a ÚLTIMA!
7. Última repetição 3.8 dB mais natural/suave que a 1ª repetição exagerada: NÃO descarta a última como voz baixa!
8. Timecode embutido de câmera (01:00:00:00 = 3600s) num vídeo de 10s: extrai WAV do início real (0s) e devolve source_in/out corretos em 3600s+!
9. Orçamento de tokens do `build_safe_short_prompt`: nunca estoura 160 caracteres (< 45 tokens dos 448 do Whisper).
"""

import json
import math
import os
import struct
import tempfile
import unittest
import wave

from decupador_engine import process_job, build_safe_short_prompt


def generate_synthetic_test_wav(wav_path: str, duration_sec: float, segments_db: list):
    sample_rate = 16000
    total_samples = int(duration_sec * sample_rate)
    samples = [0] * total_samples

    bg_amp = int(32767 * (10 ** (-65.0 / 20.0)))
    for i in range(total_samples):
        samples[i] = bg_amp if (i % 2 == 0) else -bg_amp

    for (start_s, end_s, target_db) in segments_db:
        rms_linear = 10.0 ** (target_db / 20.0)
        peak_amp = min(32760, int(32767 * rms_linear * math.sqrt(2.0)))
        i0 = max(0, int(start_s * sample_rate))
        i1 = min(total_samples, int(end_s * sample_rate))
        for i in range(i0, i1):
            samples[i] = int(peak_amp * math.sin(2.0 * math.pi * 220.0 * (i / sample_rate)))

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{total_samples}h", *samples))


def make_timed_words(sentence_str, t_start, t_end):
    toks = sentence_str.split()
    dur = (t_end - t_start) / max(1, len(toks))
    out = []
    for idx, tk in enumerate(toks):
        s = round(t_start + idx * dur, 3)
        e = round(s + max(0.04, dur - 0.02), 3)
        out.append({"word": tk, "start": s, "end": e})
    return out


class TestAutoDecupadorEngineV4(unittest.TestCase):
    def _run_mock_job(self, script_text, segments_db, mock_words, total_dur, config_override=None, job_extra=None):
        tmp_dir = tempfile.mkdtemp(prefix="test_decupador_v4_")
        wav_path = os.path.join(tmp_dir, "test.wav")
        job_path = os.path.join(tmp_dir, "job.json")
        out_path = os.path.join(tmp_dir, "out.json")
        generate_synthetic_test_wav(wav_path, total_dur, segments_db)

        cfg = {
            "silence_threshold_db": -38.0,
            "low_voice_drop_db": 6.0,
            "divergence_similarity_threshold": 0.85,
            "cut_internal_silences": True
        }
        if config_override:
            cfg.update(config_override)

        job_data = {
            "media_path": wav_path,
            "script_text": script_text,
            "mock_words": mock_words,
            "config": cfg
        }
        if job_extra:
            job_data.update(job_extra)

        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job_data, f)

        process_job(job_path, out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_1_classic_workflow(self):
        script_text = (
            "Olá pessoal, bem-vindos ao nosso curso de edição.\n"
            "Hoje vamos configurar o corte automático pelo roteiro.\n"
            "Clique no botão abaixo para baixar o material completo."
        )
        segments_db = [
            (1.0, 3.2, -34.0),   # Frase 1: Treino em voz baixa
            (4.5, 6.0, -15.0),   # Frase 1: Tentativa abortada
            (7.2, 10.0, -15.0),  # Frase 1: Take final correto
            (12.0, 15.0, -15.0), # Frase 2: Tentativa 1 descartada
            (16.5, 19.5, -15.0), # Frase 2: Última repetição correta
            (22.0, 25.5, -15.0), # Frase 3: Divergência real no final
        ]
        mock_words = (
            make_timed_words("Olá pessoal, bem-vindos ao nosso curso de edição.", 1.0, 3.2)
            + make_timed_words("Olá pessoal, bem-vindos ao", 4.5, 6.0)
            + make_timed_words("Olá pessoal, bem-vindos ao nosso curso de edição.", 7.2, 10.0)
            + make_timed_words("Hoje vamos configurar o corte automático pelo roteiro.", 12.0, 15.0)
            + make_timed_words("Hoje vamos configurar o corte automático pelo roteiro.", 16.5, 19.5)
            + make_timed_words("Clique no botão abaixo para baixar o arquivo secreto.", 22.0, 25.5)
        )

        res = self._run_mock_job(script_text, segments_db, mock_words, 28.0)
        self.assertEqual(res["status"], "success")
        selected = res["selected_clips"]
        self.assertEqual(len(selected), 3)
        self.assertAlmostEqual(selected[0]["source_in_sec"], 7.2, delta=0.25)
        self.assertAlmostEqual(selected[1]["source_in_sec"], 16.5, delta=0.25)
        self.assertEqual(len(res["warnings"]), 1)
        self.assertIn("material completo", res["warnings"][0]["details"])
        self.assertIn("arquivo secreto", res["warnings"][0]["details"])

    def test_2_clinica_real_case(self):
        script_text = (
            "Sua clínica é referência. Mas será que o seu atendimento também é?\n\n"
            "tem uma coisa que eu acho curiosa.\n\n"
            "O dono da clínica sabe exatamente quais são os melhores procedimentos, os profissionais mais procurados e tudo o que acontece dentro do consultório."
        )
        segments_db = [
            (1.0, 4.5, -15.0),
            (5.5, 7.2, -21.0),  # Treino 6 dB abaixo antes do take bom
            (8.0, 9.8, -15.0),
            (11.0, 20.0, -15.0)
        ]
        mock_words = (
            make_timed_words("Sua clínica é referência. Mas será que o seu atendimento também é?", 1.0, 4.5)
            + make_timed_words("tem uma coisa que eu acho curiosa.", 5.5, 7.2)
            + make_timed_words("tem uma coisa que eu acho curiosa.", 8.0, 9.8)
            + make_timed_words(
                "O dono da clínica sabe exatamente quais são os melhores procedimentos, os profissionais mais procurados e tudo que acontece dentro do consultório.",
                11.0, 20.0
            )
        )
        res = self._run_mock_job(script_text, segments_db, mock_words, 22.0)
        self.assertEqual(len(res["unmatched_script_sentences"]), 0)
        self.assertEqual(len(res["warnings"]), 0)
        self.assertEqual(sorted({c["sentence_index"] for c in res["selected_clips"]}), [1, 2, 3, 4])
        self.assertAlmostEqual(res["selected_clips"][2]["source_in_sec"], 8.0, delta=0.25)

    def test_3_selliq_brand_and_homophones(self):
        script_text = "Agende uma demonstração da Selliq."
        segments_db = [(1.0, 3.2, -15.0)]
        mock_words = [
            {"word": "A", "start": 1.0, "end": 1.15},
            {"word": "gente", "start": 1.18, "end": 1.55},
            {"word": "uma", "start": 1.60, "end": 1.80},
            {"word": "demonstração", "start": 1.85, "end": 2.35},
            {"word": "da", "start": 2.38, "end": 2.55},
        ]
        res = self._run_mock_job(script_text, segments_db, mock_words, 5.0)
        self.assertEqual(len(res["selected_clips"]), 1)
        self.assertGreaterEqual(res["selected_clips"][0]["source_out_sec"], 3.15)
        self.assertEqual(len(res["warnings"]), 0)

    def test_4_fifteen_sentences_with_pickup_of_sentence_1_at_end(self):
        """
        Regressão do bug catastrófico "14 avisos + 1 corte":
        15 frases gravadas em ordem, e no final do vídeo a atriz faz um pickup da Frase #1!
        A DP Global DEVE escolher as 15 frases em ordem (ZERO frases puladas!), não pular para o fim na Frase #1!
        """
        sentences = [
            "Sua clínica é referência no mercado de estética.",
            "Mas será que o seu atendimento acompanha esse nível?",
            "Existe um detalhe muito importante que poucos gestores percebem.",
            "O dono sabe exatamente quais procedimentos dão mais lucro.",
            "Ele conhece cada médico e cada equipamento do consultório.",
            "Porém o primeiro contato acontece no WhatsApp da recepção.",
            "Quando um paciente manda mensagem esperando uma resposta rápida.",
            "Demorar horas para responder faz você perder agendamentos todos os dias.",
            "Muitas clínicas investem pesado em tráfego pago e anúncios.",
            "Mas deixam dezenas de leads esfriando na fila de espera.",
            "Com atendimento inteligente você responde em segundos com empatia.",
            "A agenda fica organizada automaticamente sem sobrecarregar sua equipe.",
            "O paciente sente confiança desde a primeira conversa pelo celular.",
            "Transforme conversas comuns em consultas confirmadas no calendário.",
            "Agende agora uma demonstração gratuita da plataforma Selliq."
        ]
        script_text = "\n".join(sentences)
        segments_db = []
        mock_words = []
        t = 1.0
        for idx, sent in enumerate(sentences):
            # Simula 2 repetições da frase idx (1ª errada/mais cedo, 2ª boa logo depois)
            s1_end = t + 2.5
            segments_db.append((t, s1_end, -16.0))
            mock_words += make_timed_words(sent, t, s1_end)
            t = s1_end + 1.0

            s2_end = t + 2.5
            segments_db.append((t, s2_end, -15.0))
            mock_words += make_timed_words(sent, t, s2_end)
            t = s2_end + 1.2

        # Pickup da Frase #1 no finalzinho do vídeo!
        segments_db.append((t + 1.0, t + 3.5, -15.0))
        mock_words += make_timed_words(sentences[0], t + 1.0, t + 3.5)

        res = self._run_mock_job(script_text, segments_db, mock_words, t + 6.0)
        self.assertEqual(len(res["unmatched_script_sentences"]), 0)
        self.assertEqual(len(res["selected_clips"]), 15)
        self.assertEqual(len(res["warnings"]), 0)
        # Cada frase i deve ter selecionado a 2ª repetição (NÃO a 1ª repetição!)
        # Frase 1: 1ª repetição [1.0, 3.5], 2ª repetição [4.5, 7.0]
        self.assertAlmostEqual(res["selected_clips"][0]["source_in_sec"], 4.5, delta=0.3)

    def test_5_block_repetition_s1_s2_twice(self):
        """
        Atriz grava Frase 1 + Frase 2 (Bloco 1 - treino/errado) e depois regrava Frase 1 + Frase 2 (Bloco 2 - valendo).
        O motor DEVE escolher o Bloco 2 para AMBAS as frases (e NÃO ficar preso no Bloco 1)!
        """
        script_text = (
            "Primeiro vamos falar sobre o atendimento na recepção.\n"
            "Depois vamos mostrar como aumentar suas conversões."
        )
        segments_db = [
            (1.0, 3.5, -22.0),   # Bloco 1 - Frase 1 (treino baixo)
            (4.0, 6.5, -22.0),   # Bloco 1 - Frase 2 (treino baixo)
            (9.0, 11.5, -15.0),  # Bloco 2 - Frase 1 (VALENDO)
            (12.2, 14.7, -15.0), # Bloco 2 - Frase 2 (VALENDO)
        ]
        mock_words = (
            make_timed_words("Primeiro vamos falar sobre o atendimento na recepção.", 1.0, 3.5)
            + make_timed_words("Depois vamos mostrar como aumentar suas conversões.", 4.0, 6.5)
            + make_timed_words("Primeiro vamos falar sobre o atendimento na recepção.", 9.0, 11.5)
            + make_timed_words("Depois vamos mostrar como aumentar suas conversões.", 12.2, 14.7)
        )
        res = self._run_mock_job(script_text, segments_db, mock_words, 17.0)
        self.assertEqual(len(res["selected_clips"]), 2)
        self.assertAlmostEqual(res["selected_clips"][0]["source_in_sec"], 9.0, delta=0.3)
        self.assertAlmostEqual(res["selected_clips"][1]["source_in_sec"], 12.2, delta=0.3)

    def test_6_last_repetition_missing_first_word_still_wins(self):
        """
        Na 1ª repetição (treino), o Whisper transcreveu a 1ª palavra exata.
        Na 2ª repetição (última, valendo), o Whisper comeu a 1ª palavra ("Sua").
        O alinhador Multi-Seed DEVE encontrar e escolher a 2ª (última) repetição!
        """
        script_text = "Sua clínica precisa responder cada paciente rapidamente."
        segments_db = [
            (1.0, 4.0, -15.0),
            (6.0, 9.0, -15.0),
        ]
        mock_words = (
            make_timed_words("Sua clínica precisa responder cada paciente rapidamente.", 1.0, 4.0)
            + make_timed_words("clínica precisa responder cada paciente rapidamente.", 6.0, 9.0)
        )
        res = self._run_mock_job(script_text, segments_db, mock_words, 11.0)
        self.assertEqual(len(res["selected_clips"]), 1)
        self.assertAlmostEqual(res["selected_clips"][0]["source_in_sec"], 6.0, delta=0.3)

    def test_7_last_repetition_slightly_softer_not_falsely_discarded(self):
        """
        Take 1 (tenso/alto: -13.5 dB) vs Take 2 (último, natural: -17.3 dB, diferença de 3.8 dB).
        NÃO deve classificar o Take 2 como voz baixa! Deve manter o Take 2 (última repetição)!
        """
        script_text = "Organize toda a agenda da sua clínica em um só lugar."
        segments_db = [
            (1.0, 4.0, -13.5),
            (6.0, 9.0, -17.3),
        ]
        mock_words = (
            make_timed_words(script_text, 1.0, 4.0)
            + make_timed_words(script_text, 6.0, 9.0)
        )
        res = self._run_mock_job(script_text, segments_db, mock_words, 11.0)
        self.assertEqual(len(res["selected_clips"]), 1)
        self.assertAlmostEqual(res["selected_clips"][0]["source_in_sec"], 6.0, delta=0.3)

    def test_8_camera_embedded_timecode_offset(self):
        """
        Câmera Sony/Canon com Start Timecode embutido de 01:00:00:00 (3600s) num arquivo físico de 8s.
        O FFmpeg DEVE extrair a partir de 0.0s físico (sem falhar!) e os cortes devolvidos ao Premiere
        devem estar no espaço de timecode do Premiere (3601.0s .. 3604.0s).
        """
        script_text = "Teste de timecode embutido de câmera profissional."
        segments_db = [(1.0, 4.0, -15.0)]
        mock_words = make_timed_words(script_text, 1.0, 4.0)
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            8.0,
            job_extra={
                "media_start_sec": 3600.0,
                "clip_in_point_sec": 3600.0,
                "premiere_source_base_sec": 3600.0,
                "clip_duration_sec": 8.0
            }
        )
        self.assertEqual(len(res["selected_clips"]), 1)
        self.assertAlmostEqual(res["selected_clips"][0]["source_in_sec"], 3601.0, delta=0.3)
        self.assertAlmostEqual(res["selected_clips"][0]["source_out_sec"], 3604.0, delta=0.3)

    def test_9_safe_short_prompt_never_overflows(self):
        huge_script = (
            "Sua clínica é referência no Brasil. "
            "Agende uma demonstração da Selliq pelo WhatsApp usando nosso CRM integrado. "
        ) * 30
        prompt = build_safe_short_prompt(huge_script)
        self.assertIsNotNone(prompt)
        self.assertLessEqual(len(prompt), 160)
        self.assertIn("Selliq", prompt)

    def test_10_paused_final_take_beats_continuous_earlier_take(self):
        """
        Caso exato do usuário:
        - Teste contínuo anterior: [1.0s - 4.0s] "Considerando o comportamento real das vendas da sua autopeças."
        - Versão final cortada por silêncio: [7.0s - 9.0s] "Considerando o comportamento real das"
          + [silêncio 1.8s em -55 dB] + [10.8s - 12.6s] "vendas da sua auto peças."
        DEVE escolher a última repetição (7.0s..9.0s e 10.8s..12.6s) e CORTAR o silêncio de 1.8s no meio!
        """
        script_text = "Considerando o comportamento real das vendas da sua autopeças."
        segments_db = [
            (1.0, 4.0, -25.0),
            (7.0, 9.0, -25.0),
            (10.8, 12.6, -26.0),
        ]
        mock_words = (
            make_timed_words("Considerando o comportamento real das vendas da sua autopeças.", 1.0, 4.0)
            + make_timed_words("Considerando o comportamento real das", 7.0, 9.0)
            + make_timed_words("vendas da sua auto peças.", 10.8, 12.6)
        )
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            15.0,
            config_override={"silence_threshold_db": -38.0, "min_internal_silence_sec": 0.30}
        )
        clips = res["selected_clips"]
        self.assertEqual(len(clips), 2)
        self.assertAlmostEqual(clips[0]["source_in_sec"], 7.0, delta=0.15)
        self.assertAlmostEqual(clips[0]["source_out_sec"], 9.0, delta=0.15)
        self.assertAlmostEqual(clips[1]["source_in_sec"], 10.8, delta=0.15)
        self.assertAlmostEqual(clips[1]["source_out_sec"], 12.6, delta=0.15)
        self.assertEqual(len(res["warnings"]), 0)

    def test_11_internal_clause_repetitions_stitched_cleanly(self):
        """
        Caso real da Frase #7 do vídeo CDSFive:
        Repetições internas de cláusulas ("Curva ABC" x2, "Necessidade de compra" x2,
        "organiza ... com muito mais controle" -> "organiza ... com muito mais critério").
        DEVE descartar TODAS as 1as repetições e o erro "controle", costurando apenas os takes finais limpos!
        """
        script_text = (
            "Com o CDSFive, você acompanha o giro dos produtos, curva ABC, necessidade de compra "
            "e organiza cotações e fornecedores com muito mais critério."
        )
        segments_db = [
            (1.0, 4.5, -25.0),   # Com o CDS5 você acompanha o giro dos produtos.
            (6.0, 7.0, -25.0),   # Curva ABC. (1o - descartar)
            (7.5, 8.5, -25.0),   # Curva ABC. (2o - MANTER!)
            (10.0, 11.4, -25.0), # Necessidade de compra. (1o - descartar)
            (12.0, 13.4, -25.0), # Necessidade de compra. (2o - MANTER!)
            (15.0, 19.0, -25.0), # e organiza cotações e fornecedores com muito mais controle (ERRO - descartar)
            (20.5, 24.5, -25.0), # e organiza cotações e fornecedores com muito mais critério. (CORRETO - MANTER!)
        ]
        mock_words = (
            make_timed_words("Com o CDS5 você acompanha o giro dos produtos.", 1.0, 4.5)
            + make_timed_words("Curva ABC.", 6.0, 7.0)
            + make_timed_words("Curva ABC.", 7.5, 8.5)
            + make_timed_words("Necessidade de compra.", 10.0, 11.4)
            + make_timed_words("Necessidade de compra.", 12.0, 13.4)
            + make_timed_words("e organiza cotações e fornecedores com muito mais controle", 15.0, 19.0)
            + make_timed_words("e organiza cotações e fornecedores com muito mais critério.", 20.5, 24.5)
        )
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            26.0,
            config_override={"silence_threshold_db": -38.0, "min_internal_silence_sec": 0.30}
        )
        clips = res["selected_clips"]
        self.assertEqual(len(res["warnings"]), 0)
        # Verifica que o 2o "Curva ABC" (7.5s), o 2o "Necessidade de compra" (12.0s) e o "critério" (20.5s) foram mantidos
        starts = [c["source_in_sec"] for c in clips]
        self.assertTrue(any(abs(s - 7.5) < 0.2 for s in starts), f"Esperado 2o Curva ABC em ~7.5s, obtido {starts}")
        self.assertTrue(any(abs(s - 12.0) < 0.2 for s in starts), f"Esperado 2o Necessidade em ~12.0s, obtido {starts}")
        self.assertTrue(any(abs(s - 20.5) < 0.2 for s in starts), f"Esperado take final criterio em ~20.5s, obtido {starts}")
        # Garante que o erro "controle" (15.0s..19.0s) NÃO está em nenhum clipe selecionado
        self.assertFalse(any(14.5 <= c["source_in_sec"] <= 19.5 for c in clips))

    def test_12_mandatory_silence_gate_strict_minus_38db_030s(self):
        """
        Voz normal a -26 dB, com um silêncio interno de 0.45s a -42 dB (estritamente < -38 dB!).
        Na v4.0 a trava derrubava -38 para -48 dB e NÃO cortava!
        Na v5.0 o Gate Acústico 10ms DEVE obrigatoriamente cortar esse silêncio em 2 clipes!
        """
        script_text = "Teste obrigatório de corte de silêncio abaixo de trinta e oito."
        # 1.0..2.5 (-26 dB), 2.5..3.0 (-42 dB = 0.50s abaixo de -38 dB!), 3.0..4.5 (-26 dB)
        segments_db = [
            (1.0, 2.5, -26.0),
            (2.5, 3.0, -42.0),
            (3.0, 4.5, -26.0),
        ]
        # Mesmo se o Whisper devolver timestamps colados (2.5 -> 2.8), o Gate RMS 10ms deve achar o silêncio real de 0.50s em -42 dB!
        mock_words = (
            make_timed_words("Teste obrigatório de corte de", 1.0, 2.6)
            + make_timed_words("silêncio abaixo de trinta e oito.", 2.85, 4.5)
        )
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            6.0,
            config_override={"silence_threshold_db": -38.0, "min_internal_silence_sec": 0.30}
        )
        clips = res["selected_clips"]
        self.assertEqual(len(clips), 2, f"Esperado 2 cortes separando silêncio -42 dB, obtido {clips}")
        self.assertLess(clips[0]["source_out_sec"], 2.70)
        self.assertGreater(clips[1]["source_in_sec"], 2.85)

    def test_13_stubborn_test_take_with_higher_similarity_still_loses_to_last_take(self):
        """
        Cenário real onde às vezes a fala de teste vencia:
        - Take 1 (teste em 1.0s): 100% exato palavra por palavra.
        - Take 2 (fala final em 12.0s): 1 pequena variação/omissão de stopword pelo Whisper, mas voz normal e completa!
        Tanto em modo Original quanto em modo Roteiro, o Take 2 (12.0s) DEVE vencer o teste (1.0s)!
        """
        script_text = "O dono da clínica sabe exatamente quais são os melhores procedimentos."
        segments_db = [
            (1.0, 5.0, -22.0),   # Teste 100% literal
            (12.0, 16.0, -22.0), # Fala final olhando pra câmera (Whisper omitiu "os")
        ]
        mock_words = (
            make_timed_words("O dono da clínica sabe exatamente quais são os melhores procedimentos.", 1.0, 5.0)
            + make_timed_words("O dono da clínica sabe exatamente quais são melhores procedimentos.", 12.0, 16.0)
        )
        for org_mode in (False, True):
            res = self._run_mock_job(
                script_text,
                segments_db,
                mock_words,
                18.0,
                config_override={"organize_by_script": org_mode}
            )
            clips = res["selected_clips"]
            self.assertGreaterEqual(len(clips), 1)
            self.assertGreater(
                clips[0]["source_in_sec"], 10.5,
                f"[organize={org_mode}] Esperado take final em ~12.0s, mas pegou teste em {clips[0]['source_in_sec']}s"
            )

    def test_14_single_clip_out_of_order_organized_by_script(self):
        """
        Dentro de UM único vídeo, a atriz gravou a Frase 2 primeiro (em 1.0s) e a Frase 1 depois (em 8.0s).
        Com `organize_by_script=True`, a timeline final deve colocar Frase 1 (8.0s) ANTES da Frase 2 (1.0s)!
        """
        script_text = "Primeiro passo importante do processo.\nSegundo passo para fechar a venda."
        segments_db = [
            (1.0, 4.0, -22.0),
            (8.0, 11.0, -22.0),
        ]
        mock_words = (
            make_timed_words("Segundo passo para fechar a venda.", 1.0, 4.0)
            + make_timed_words("Primeiro passo importante do processo.", 8.0, 11.0)
        )
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            13.0,
            config_override={"organize_by_script": True}
        )
        clips = res["selected_clips"]
        self.assertEqual(len(clips), 2)
        self.assertEqual(clips[0]["sentence_index"], 1)
        self.assertEqual(clips[1]["sentence_index"], 2)
        self.assertGreater(clips[0]["source_in_sec"], 7.0)
        self.assertLess(clips[1]["source_in_sec"], 2.0)

    def test_15_multi_clip_organize_takes_by_script_and_pick_last_rerecording(self):
        """
        Múltiplos clipes na timeline gravados fora de ordem + regravação em clipe posterior:
        - Clipe 1 (`TakeA.mp4`): Frase 3 (antiga) + Frase 4.
        - Clipe 2 (`TakeB.mp4`): Frase 1 (teste) + Frase 1 (final) + Frase 2.
        - Clipe 3 (`TakeC.mp4`): Frase 3 (regravação final!).
        Resultado esperado na timeline:
          1) Frase 1 -> TakeB.mp4 (versão final, ~6.0s, NÃO o teste em 1.0s!)
          2) Frase 2 -> TakeB.mp4 (~11.0s)
          3) Frase 3 -> TakeC.mp4 (regravação final, NÃO TakeA.mp4!)
          4) Frase 4 -> TakeA.mp4 (~6.0s)
        """
        script_text = (
            "Bem vindo ao nosso sistema inteligente.\n"
            "Ele automatiza todo o atendimento da clínica.\n"
            "Você economiza horas da sua equipe comercial.\n"
            "Clique no botão abaixo e comece agora."
        )
        tmp_dir = tempfile.mkdtemp(prefix="test_decupador_multi_")
        try:
            wav_a = os.path.join(tmp_dir, "TakeA.wav")
            wav_b = os.path.join(tmp_dir, "TakeB.wav")
            wav_c = os.path.join(tmp_dir, "TakeC.wav")

            generate_synthetic_test_wav(wav_a, 12.0, [(1.0, 4.0, -22.0), (6.0, 9.5, -22.0)])
            generate_synthetic_test_wav(wav_b, 16.0, [(1.0, 4.0, -22.0), (6.0, 9.0, -22.0), (11.0, 14.5, -22.0)])
            generate_synthetic_test_wav(wav_c, 6.0, [(1.0, 4.5, -22.0)])

            job_path = os.path.join(tmp_dir, "job_multi.json")
            out_path = os.path.join(tmp_dir, "out_multi.json")
            job_data = {
                "script_text": script_text,
                "clips": [
                    {
                        "clip_name": "TakeA.mp4",
                        "media_path": wav_a,
                        "project_item_node_id": "node_A",
                        "timeline_start_sec": 0.0,
                        "timeline_end_sec": 12.0,
                        "mock_words": (
                            make_timed_words("Você economiza horas da sua equipe comercial.", 1.0, 4.0)
                            + make_timed_words("Clique no botão abaixo e comece agora.", 6.0, 9.5)
                        )
                    },
                    {
                        "clip_name": "TakeB.mp4",
                        "media_path": wav_b,
                        "project_item_node_id": "node_B",
                        "timeline_start_sec": 12.0,
                        "timeline_end_sec": 28.0,
                        "mock_words": (
                            make_timed_words("Bem vindo ao nosso sistema inteligente.", 1.0, 4.0)
                            + make_timed_words("Bem vindo ao nosso sistema inteligente.", 6.0, 9.0)
                            + make_timed_words("Ele automatiza todo o atendimento da clínica.", 11.0, 14.5)
                        )
                    },
                    {
                        "clip_name": "TakeC.mp4",
                        "media_path": wav_c,
                        "project_item_node_id": "node_C",
                        "timeline_start_sec": 28.0,
                        "timeline_end_sec": 34.0,
                        "mock_words": make_timed_words("Você economiza horas da sua equipe comercial.", 1.0, 4.5)
                    }
                ],
                "config": {
                    "organize_by_script": True,
                    "silence_threshold_db": -38.0,
                    "min_internal_silence_sec": 0.30
                }
            }
            with open(job_path, "w", encoding="utf-8") as f:
                json.dump(job_data, f, ensure_ascii=False)

            process_job(job_path, out_path)
            with open(out_path, "r", encoding="utf-8") as f:
                res = json.load(f)
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

        clips = res["selected_clips"]
        self.assertEqual([c["sentence_index"] for c in clips], [1, 2, 3, 4])
        # Frase 1 veio do TakeB, take final (~6.0s), não do teste (1.0s)
        self.assertEqual(clips[0]["project_item_node_id"], "node_B")
        self.assertGreater(clips[0]["source_in_sec"], 5.0)
        # Frase 2 veio do TakeB (~11.0s)
        self.assertEqual(clips[1]["project_item_node_id"], "node_B")
        self.assertGreater(clips[1]["source_in_sec"], 10.0)
        # Frase 3 veio da regravação final no TakeC (não do TakeA antigo!)
        self.assertEqual(clips[2]["project_item_node_id"], "node_C")
        # Frase 4 veio do TakeA (~6.0s)
        self.assertEqual(clips[3]["project_item_node_id"], "node_A")
        self.assertGreater(clips[3]["source_in_sec"], 5.0)

    def test_16_distant_rehearsal_over_70_seconds_earlier_is_discarded(self):
        """
        Ensaio gravado > 70 segundos antes (fora da antiga janela de 60s/32 palavras) seguido de fala final.
        A fala final DEVE vencer em ambos os modos!
        """
        script_text = "Organize toda a agenda médica com inteligência artificial."
        segments_db = [
            (1.0, 4.5, -22.0),   # Ensaio muito antes
            (80.0, 83.5, -22.0), # Fala final 75 segundos depois
        ]
        mock_words = (
            make_timed_words("Organize toda a agenda médica com inteligência artificial.", 1.0, 4.5)
            + make_timed_words("Organize toda a agenda médica com inteligência artificial.", 80.0, 83.5)
        )
        for org_mode in (False, True):
            res = self._run_mock_job(
                script_text,
                segments_db,
                mock_words,
                86.0,
                config_override={"organize_by_script": org_mode}
            )
            clips = res["selected_clips"]
            self.assertEqual(len(clips), 1)
            self.assertGreater(
                clips[0]["source_in_sec"], 78.0,
                f"[organize={org_mode}] Esperado fala final em ~80.0s, obtido {clips[0]['source_in_sec']}s"
            )

    def test_17_long_sentence_split_across_two_clips_stitched_completely(self):
        """
        Caso real do usuário (10 clipes ISA Pro — Frase #3):
        Uma frase longa no roteiro foi gravada dividida em 2 clipes separados:
          - Clipe 1: 3 takes de "Agenda desorganizada, prontuário em um lugar, prescrições em outro."
          - Clipe 2: 2 takes de "E tarefas que consomem tempo que você deveria dedicar aos seus pacientes."
        Com `organize_by_script=True`, o motor DEVE costurar o último take do Clipe 1 + o último take do Clipe 2
        na ordem exata da frase, SEM cortar a primeira metade!
        """
        script_text = (
            "Agenda desorganizada, prontuário em um lugar, prescrições em outro "
            "e tarefas que consomem o tempo que você deveria dedicar aos seus pacientes."
        )
        tmp_dir = tempfile.mkdtemp(prefix="test_decupador_split_")
        try:
            wav_1 = os.path.join(tmp_dir, "Clip1.wav")
            wav_2 = os.path.join(tmp_dir, "Clip2.wav")

            generate_synthetic_test_wav(wav_1, 18.0, [
                (1.0, 5.5, -27.0),   # Take 1 (superado)
                (7.0, 11.5, -33.0),  # Take 2 (voz baixa)
                (13.0, 17.5, -26.5), # Take 3 (FINAL!)
            ])
            generate_synthetic_test_wav(wav_2, 14.0, [
                (1.0, 5.5, -29.0),   # Take 1 (superado)
                (8.0, 12.8, -27.0),  # Take 2 (FINAL!)
            ])

            job_path = os.path.join(tmp_dir, "job_split.json")
            out_path = os.path.join(tmp_dir, "out_split.json")
            job_data = {
                "script_text": script_text,
                "clips": [
                    {
                        "clip_name": "Clip1.mp4",
                        "media_path": wav_1,
                        "project_item_node_id": "node_C1",
                        "timeline_start_sec": 0.0,
                        "timeline_end_sec": 18.0,
                        "mock_words": (
                            make_timed_words("Agenda desorganizada, prontuário em um lugar, prescrições em outro.", 1.0, 5.5)
                            + make_timed_words("Agenda desorganizada é prontuar em um lugar e prescrições em outro.", 7.0, 11.5)
                            + make_timed_words("Agenda desorganizada, prontuar em um lugar, prescrições em outro.", 13.0, 17.5)
                        )
                    },
                    {
                        "clip_name": "Clip2.mp4",
                        "media_path": wav_2,
                        "project_item_node_id": "node_C2",
                        "timeline_start_sec": 18.0,
                        "timeline_end_sec": 32.0,
                        "mock_words": (
                            make_timed_words("E tarefas que consomem tempo que você deveria dedicar aos seus pacientes.", 1.0, 5.5)
                            + make_timed_words("E tarefas que consomem tempo que você deveria dedicar aos seus pacientes.", 8.0, 12.8)
                        )
                    }
                ],
                "config": {
                    "organize_by_script": True,
                    "silence_threshold_db": -38.0,
                    "min_internal_silence_sec": 0.30
                }
            }
            with open(job_path, "w", encoding="utf-8") as f:
                json.dump(job_data, f, ensure_ascii=False)

            process_job(job_path, out_path)
            with open(out_path, "r", encoding="utf-8") as f:
                res = json.load(f)
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

        clips = res["selected_clips"]
        self.assertEqual(len(clips), 2, f"Esperado 2 cortes (Clipe 1 + Clipe 2), obtido {clips}")
        self.assertEqual(clips[0]["project_item_node_id"], "node_C1")
        self.assertGreater(clips[0]["source_in_sec"], 12.0)  # Último take do Clipe 1 (~13.0s)
        self.assertEqual(clips[1]["project_item_node_id"], "node_C2")
        self.assertGreater(clips[1]["source_in_sec"], 7.0)   # Último take do Clipe 2 (~8.0s)

    def test_18_silence_only_mode_cuts_silences_without_script(self):
        """
        Modo Sem Roteiro (`use_script=False`, `script_text=""`):
        Deve funcionar com roteiro vazio, sem chamar Whisper, cortando silêncio inicial,
        silêncio interno (>= 0.30s) e silêncio final (`cut_trailing_silence=True`).
        """
        # 0..1.2 silêncio, 1.2..3.0 fala, 3.0..4.2 silêncio (1.2s), 4.2..6.0 fala, 6.0..8.0 silêncio final (2.0s)
        segments_db = [
            (1.2, 3.0, -22.0),
            (4.2, 6.0, -22.0),
        ]
        res = self._run_mock_job(
            "",
            segments_db,
            [],
            8.0,
            config_override={
                "use_script": False,
                "cut_internal_silences": True,
                "silence_threshold_db": -38.0,
                "min_internal_silence_sec": 0.30
            }
        )
        self.assertFalse(res["use_script"])
        self.assertEqual(len(res["warnings"]), 0)
        clips = res["selected_clips"]
        self.assertEqual(len(clips), 2, f"Esperado 2 trechos de fala, obtido {clips}")
        self.assertGreater(clips[0]["source_in_sec"], 1.0)
        self.assertLess(clips[0]["source_out_sec"], 3.2)
        self.assertGreater(clips[1]["source_in_sec"], 4.0)
        self.assertLess(clips[1]["source_out_sec"], 6.3)

    def test_19_whispered_no_never_steals_words_from_loud_do_final_take(self):
        """
        Caso real do vídeo Confec Azoup (segundo 30 da timeline):
        - Teste sussurrado em 1.0s (-37.4 dB): "A perda no corte não entrou não."
        - Fala final real em 6.0s (-22.9 dB):  "A perda do corte não entrou na conta."
        Mesmo com "no" vs "do", o teste sussurrado JAMAIS pode roubar "A perda" da fala final!
        """
        script_text = "A perda no corte não entrou na conta."
        segments_db = [
            (1.0, 3.0, -37.4), # Sussurro / teste
            (6.0, 8.2, -22.9), # Fala final real
        ]
        mock_words = (
            make_timed_words("A perda no corte não entrou não.", 1.0, 3.0)
            + make_timed_words("A perda do corte não entrou na conta.", 6.0, 8.2)
        )
        for org_mode in (False, True):
            res = self._run_mock_job(
                script_text,
                segments_db,
                mock_words,
                10.0,
                config_override={"organize_by_script": org_mode}
            )
            clips = res["selected_clips"]
            self.assertEqual(len(clips), 1, f"[org={org_mode}] Não deve fatiar/puxar do sussurro: {clips}")
            self.assertGreater(clips[0]["source_in_sec"], 5.5, f"[org={org_mode}] Pegou teste sussurrado em {clips[0]['source_in_sec']}s")

    def test_20_whispered_hallucination_never_steals_prefix_word_in_split_sentence(self):
        """
        Caso real da Frase #7 do vídeo Confec Azoup:
        - 2.0s (-24.2 dB): "E em janeiro começa tudo de novo."
        - 10.0s (-38.6 dB): "Nomes e marcas. Cozumou. Sendo feito com o livro." (sussurro)
        - 14.0s (-21.1 dB): "Com o orçamento da coleção nova sendo feita do mesmo jeito."
        Deve manter SOMENTE [2.0..5.0] e [14.0..17.5], ZERO micro-cortes do sussurro em 10..13s!
        """
        script_text = "E em janeiro já começa tudo de novo, com orçamento da coleção nova sendo feito do mesmo jeito."
        segments_db = [
            (2.0, 5.0, -24.2),
            (10.0, 12.6, -38.6),
            (14.0, 17.5, -21.1),
        ]
        mock_words = (
            make_timed_words("E em janeiro começa tudo de novo.", 2.0, 5.0)
            + make_timed_words("Nomes e marcas. Cozumou. Sendo feito com o livro.", 10.0, 12.6)
            + make_timed_words("Com o orçamento da coleção nova sendo feita do mesmo jeito.", 14.0, 17.5)
        )
        for org_mode in (False, True):
            res = self._run_mock_job(
                script_text,
                segments_db,
                mock_words,
                19.0,
                config_override={"organize_by_script": org_mode}
            )
            clips = res["selected_clips"]
            self.assertEqual(len(clips), 2, f"[org={org_mode}] Esperado exatamente 2 cortes limpos, obtido {clips}")
            self.assertLess(clips[0]["source_in_sec"], 2.5)
            self.assertGreater(clips[1]["source_in_sec"], 13.5)
            self.assertFalse(any(9.0 <= c["source_in_sec"] <= 13.2 for c in clips))

    def test_21_tight_030s_gap_splits_whisper_test_from_loud_take_island(self):
        """
        Caso real dos segundos 14-20 do vídeo Confec Azoup:
        Um teste sussurrado (-37 dB) separado por apenas 0.32s de silêncio (-50 dB) da fala real (-22 dB)
        DEVE ser dividido em 2 ilhas distintas de transcrição para que o Whisper nunca suprima a fala real!
        """
        tmp_dir = tempfile.mkdtemp(prefix="test_islands_")
        try:
            wav_p = os.path.join(tmp_dir, "islands.wav")
            generate_synthetic_test_wav(wav_p, 8.0, [
                (1.0, 2.4, -36.5),  # Teste sussurrado
                (2.72, 4.8, -22.0), # Fala final real (gap = 0.32s!)
            ])
            import decupador_engine
            an = decupador_engine.AudioEnergyAnalyzer(wav_p, window_ms=10)
            islands = decupador_engine.extract_transcription_islands(an, silence_threshold_db=-38.0)
            self.assertEqual(len(islands), 2, f"Esperado 2 ilhas separadas (gap 0.32s), obtido {islands}")
            self.assertLess(islands[0][1], 2.65)
            self.assertGreater(islands[1][0], 2.55)
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_22_restart_with_word_gap_1_keeps_first_word_and_upgrades_subclause(self):
        """
        Caso real da Frase #1 do vídeo CondoNow:
        - "Administradora de Condomínio" (1.0s) + "Janeiro chega." (4.0s)
        - Reinício imediato (word_gap == 1!): "Administradora de Condomínio. Janeiro chega." (6.0s)
        - Cláusula 2 original: "E com ele, a temporada de AGO." (10.0s)
        - Cláusula 2 regravada depois: "E com ele, a temporada de Iago." (20.0s)
        Deve manter "Administradora" (~6.0s, sem cortar a 1a palavra!) e pegar a regravação final da cláusula 2 (~20.0s)!
        """
        script_text = "Administradora de condomínio: janeiro chega, e com ele a temporada de AGO."
        segments_db = [
            (1.0, 3.0, -24.6),
            (4.0, 4.9, -29.5),
            (6.0, 8.7, -23.7),
            (10.0, 11.9, -23.6),
            (20.0, 21.9, -21.4),
        ]
        mock_words = (
            make_timed_words("Administradora de Condomínio.", 1.0, 3.0)
            + make_timed_words("Janeiro chega.", 4.0, 4.9)
            + make_timed_words("Administradora de Condomínio. Janeiro chega.", 6.0, 8.7)
            + make_timed_words("E com ele, a temporada de AGO.", 10.0, 11.9)
            + make_timed_words("E com ele, a temporada de Iago.", 20.0, 21.9)
        )
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            24.0,
            config_override={"organize_by_script": True, "min_internal_silence_sec": 0.45}
        )
        clips = res["selected_clips"]
        self.assertEqual(len(clips), 2, f"Esperado 2 cortes (cláusula 1 em 6s + cláusula 2 em 20s), obtido {clips}")
        self.assertLess(clips[0]["source_in_sec"], 6.2, f"Cortou a 1a palavra 'Administradora'! in={clips[0]['source_in_sec']}")
        self.assertGreater(clips[0]["source_in_sec"], 5.5)
        self.assertGreater(clips[1]["source_in_sec"], 19.5, f"Não pegou última fala da cláusula 2 em 20s! in={clips[1]['source_in_sec']}")

    def test_23_numbers_in_words_cinquenta_sem_match_50_100_final_take(self):
        """
        Caso real da Frase #6 do vídeo CondoNow:
        - Teste em 1.0s: "Multiplica isso por 30, 50, 100 condomínios."
        - Final em 6.0s: "Multiplica isso por 30." + "Cinquenta." + "Sem condomínios."
        Deve reconhecer "Cinquenta" == "50" e "Sem" == "100" e manter 100% da fala final (>= 5.8s),
        JAMAIS voltando para o teste em 1.0s..4.0s!
        """
        script_text = "Multiplica isso por 30, 50, 100 condomínios."
        segments_db = [
            (1.0, 4.0, -28.5),
            (6.0, 7.3, -28.4),
            (7.9, 8.4, -30.5),
            (9.0, 9.9, -28.5),
        ]
        mock_words = (
            make_timed_words("Multiplica isso por 30, 50, 100 condomínios.", 1.0, 4.0)
            + make_timed_words("Multiplica isso por 30.", 6.0, 7.3)
            + make_timed_words("Cinquenta.", 7.9, 8.4)
            + make_timed_words("Sem condomínios.", 9.0, 9.9)
        )
        for org_mode in (False, True):
            res = self._run_mock_job(
                script_text,
                segments_db,
                mock_words,
                12.0,
                config_override={"organize_by_script": org_mode, "min_internal_silence_sec": 0.45}
            )
            clips = res["selected_clips"]
            self.assertGreaterEqual(len(clips), 1)
            for c in clips:
                self.assertGreater(
                    c["source_in_sec"], 5.5,
                    f"[org={org_mode}] Voltou para o teste antigo em {c['source_in_sec']}s! clips={clips}"
                )

    def test_24_soft_consonant_edges_not_clipped_below_minus_38db(self):
        """
        Consoantes suaves (-42 dB) no início (1.00..1.10s) e no final (3.00..3.12s) de uma fala (-25 dB)
        NÃO devem ser mordidas pelo gate de -38 dB!
        """
        script_text = "Fala suave preservada."
        segments_db = [
            (1.00, 1.10, -42.0),  # Consoante inicial suave
            (1.10, 3.00, -25.0),  # Núcleo da fala
            (3.00, 3.12, -42.0),  # Consoante final suave
        ]
        mock_words = make_timed_words(script_text, 1.00, 3.12)
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            5.0,
            config_override={"silence_threshold_db": -38.0, "min_internal_silence_sec": 0.30}
        )
        clips = res["selected_clips"]
        self.assertEqual(len(clips), 1)
        self.assertLessEqual(clips[0]["source_in_sec"], 1.01, f"Mordeu início da fala: {clips[0]}")
        self.assertGreaterEqual(clips[0]["source_out_sec"], 3.11, f"Mordeu final da fala: {clips[0]}")

    def test_25_num_lead_nao_lide_never_splices_mid_speech(self):
        """
        Caso real do segundo 40 (vídeo SetaBot — Frase #13):
        - Take 1 (1.0..3.2s): "Um lead que ficou dois dias sem resposta."
        - Take 2 (5.0..7.4s): "Não lide que ficou dois dias sem resposta." (Whisper ouviu 'Num lead' como 'Não lide')
        JAMAIS pode cortar 'Num lea-' (1.0..1.4s) e colar no meio do Take 2 (5.6..7.4s)!
        Deve manter 1 único corte inteiro do Take 2 começando ANTES de 'Não lide' (~5.0s) até o fim (~7.4s)!
        """
        script_text = "Num lead que ficou dois dias sem resposta."
        segments_db = [
            (1.0, 3.2, -28.8),
            (5.0, 7.4, -30.4),
        ]
        mock_words = (
            make_timed_words("Um lead que ficou dois dias sem resposta.", 1.0, 3.2)
            + make_timed_words("Não lide que ficou dois dias sem resposta.", 5.0, 7.4)
        )
        for org_mode in (False, True):
            res = self._run_mock_job(
                script_text,
                segments_db,
                mock_words,
                9.0,
                config_override={"organize_by_script": org_mode, "min_internal_silence_sec": 0.45}
            )
            clips = res["selected_clips"]
            self.assertEqual(len(clips), 1, f"[org={org_mode}] Não pode fatiar no meio de 'Num lea-': {clips}")
            self.assertLessEqual(clips[0]["source_in_sec"], 5.05, f"[org={org_mode}] Cortou início do Take 2! {clips[0]}")
            self.assertGreater(clips[0]["source_in_sec"], 4.5)
            self.assertGreaterEqual(clips[0]["source_out_sec"], 7.35)

    def test_26_stopword_o_inside_sentence_does_not_chop_leading_words(self):
        """
        Caso real da Frase #18 (vídeo SetaBot):
        - "O vendedor move o card no funil" (repetido 2x)
        - "E a automação manda mensagem e agenda o próximo contato" (repetido 2x)
        O 'o' interno ('move O card', 'agenda O próximo') JAMAIS pode disparar reinício falso nem
        cortar 'O' ou 'E a automação' do início das falas finais!
        """
        script_text = "O vendedor move o card no funil, e a automação manda a mensagem e agenda o próximo contato."
        segments_db = [
            (1.0, 2.7, -28.1),   # Take 1 cláusula 1
            (3.5, 5.4, -25.3),   # Take 2 cláusula 1 (FINAL!)
            (7.0, 10.2, -25.8),  # Take 1 cláusula 2
            (10.8, 14.0, -25.8), # Take 2 cláusula 2 (FINAL!)
        ]
        mock_words = (
            make_timed_words("O vendedor move o card no funil.", 1.0, 2.7)
            + make_timed_words("O vendedor move o card no Funil.", 3.5, 5.4)
            + make_timed_words("E a automação manda mensagem e agenda o próximo contato.", 7.0, 10.2)
            + make_timed_words("E a automação manda mensagem e agenda o próximo contato.", 10.8, 14.0)
        )
        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            16.0,
            config_override={"organize_by_script": True, "min_internal_silence_sec": 0.45}
        )
        clips = res["selected_clips"]
        self.assertEqual(len(clips), 2, f"Esperado 2 cortes limpos, obtido {clips}")
        self.assertLessEqual(clips[0]["source_in_sec"], 3.55, f"Cortou 'O' de 'O vendedor': {clips[0]}")
        self.assertGreater(clips[0]["source_in_sec"], 3.0)
        self.assertLessEqual(clips[1]["source_in_sec"], 10.85, f"Cortou 'E a automação': {clips[1]}")
        self.assertGreater(clips[1]["source_in_sec"], 10.3)

    def test_27_no_cross_sentence_mid_speech_splice_clinica_agil(self):
        """
        Caso real do vídeo Clínica Ágil (organize_by_script=True):
        - Frase 1 termina com 'os repasses dos profissionais?' (22-26s e correção em 30.7-34.6s).
        - Frase 5 contém exatamente 'os repasses dos profissionais' no meio da fala contínua (192-198.6s).
        - Frase 5 começa com 'Com o Clínica Ágil,' e Frase 8 contém 'o Clínica Ágil' no meio (236.9-239.4s).
        - Frase 2 omite 'muitas vezes' no take final (117.6-119.5s), após um take anterior que dizia 'muitas vezes' (107.2-110.9s).
        Garante que:
        1) Frase 1 JAMAIS roube 'repasses dos profissionais' (195-197s) da Frase 5;
        2) Frase 5 JAMAIS roube 'o Clínica Ágil' (237-238s) da Frase 8;
        3) Frase 2 JAMAIS rasgue 'E com regras diferentes de pagamento' voltando para 'muitas vezes' em 109s;
        4) Nenhuma frase reutilize o mesmo intervalo de áudio de outra frase!
        """
        script_text = (
            "Se você administra uma clínica multidisciplinar, me responde: quanto tempo sua equipe perde calculando os repasses dos profissionais?\n"
            "São psicólogos, fisioterapeutas, fonoaudiólogos e outros especialistas, cada um com seus atendimentos e, muitas vezes, regras diferentes de pagamento.\n"
            "No fim do mês, alguém precisa conferir as sessões realizadas, calcular os valores e cruzar tudo com o financeiro.\n"
            "E quando esse controle depende de planilhas, qualquer informação errada pode virar retrabalho.\n"
            "Com o Clínica Ágil, você acompanha os atendimentos e organiza os repasses dos profissionais dentro do próprio sistema.\n"
            "Além disso, consegue acompanhar contas a pagar, recebimentos, fluxo de caixa e indicadores financeiros da clínica.\n"
            "Sua clínica multidisciplinar não precisa continuar fechando o financeiro na mão.\n"
            "Conheça o Clínica Ágil e veja como funciona."
        )
        utterances = [
            (2.57, 6.02, -23.2, "Se você administra uma clínica multidisciplinar, me responde."),
            (7.53, 10.66, -23.2, "Se você administra uma clínica multidisciplinar, me responde."),
            (22.14, 26.21, -23.7, "Quanto tempo a sua equipe perde calculando os repasses dos seus profissionais?"),
            (29.31, 30.65, -23.8, "Não, é dos profissionais."),
            (30.71, 34.58, -23.8, "Quanto tempo a sua equipe passa calculando o repasse dos profissionais?"),
            (39.67, 42.18, -24.5, "São psicólogos, fisioterapeutas, fonoaudiólogos."),
            (59.10, 61.35, -18.0, "Oi, tudo bom? Quanto tempo!"),
            (70.89, 73.80, -20.2, "E outros especialistas, cada um com seus atendimentos."),
            (107.23, 110.94, -21.8, "Cada um com seus atendimentos e, muitas vezes, regras diferentes de pagamento."),
            (114.13, 115.60, -21.6, "Cada um com seus atendimentos."),
            (117.58, 119.47, -22.0, "E com regras diferentes de pagamento."),
            (159.42, 162.29, -22.7, "No fim do mês, alguém precisa conferir as sessões realizadas."),
            (168.16, 170.64, -23.5, "Calcular os valores e cruzar tudo com o financeiro."),
            (176.04, 178.15, -25.8, "E quando esse controle depende de planilhas,"),
            (183.69, 186.11, -23.2, "Qualquer informação errada pode virar retrabalho."),
            (192.19, 198.58, -21.3, "Com Clínica, Ágil você acompanha os atendimentos e organiza os repasses dos profissionais dentro do próprio sistema."),
            (198.58, 204.60, -21.3, "Além disso, consegue acompanhar contas a pagar. Recebimentos, fluxo de caixa e indicadores financeiros da clínica."),
            (205.14, 208.77, -22.4, "Sua clínica multidisciplinar não precisa continuar fechando o financeiro na mão."),
            (236.94, 239.41, -19.7, "Conheça o Clínica Ágil e veja como funciona."),
        ]
        segments_db = [(s, e, db) for (s, e, db, _) in utterances]
        mock_words = []
        for (s, e, _, txt) in utterances:
            mock_words.extend(make_timed_words(txt, s, e))

        res = self._run_mock_job(
            script_text,
            segments_db,
            mock_words,
            244.0,
            config_override={"organize_by_script": True, "min_internal_silence_sec": 0.45}
        )
        self.assertEqual(res["unmatched_script_sentences"], [])
        clips = res["selected_clips"]

        s1_clips = [c for c in clips if c["sentence_index"] == 1]
        s2_clips = [c for c in clips if c["sentence_index"] == 2]
        s5_clips = [c for c in clips if c["sentence_index"] == 5]
        s8_clips = [c for c in clips if c["sentence_index"] == 8]

        self.assertGreaterEqual(len(s1_clips), 2)
        # Frase 1 NUNCA pode puxar trecho lá dos 195s (Frase 5)!
        for c in s1_clips:
            self.assertLess(c["source_out_sec"], 36.0, f"Frase 1 enxertou trecho fora de contexto: {s1_clips}")
        # 2ª parte da Frase 1 deve ficar em um único take contínuo (sem picotar 22s + 33s)
        self.assertEqual(len(s1_clips), 2, f"Frase 1 deveria ter exatamente 2 cortes limpos, obtido: {s1_clips}")

        # Frase 2 não pode voltar no tempo para 109s no meio de 117..119s
        s2_starts = [c["source_in_sec"] for c in s2_clips]
        self.assertEqual(s2_starts, sorted(s2_starts), f"Frase 2 saltou para trás no tempo: {s2_clips}")
        for c in s2_clips:
            self.assertLess(c["source_out_sec"], 122.0)

        # Frase 5 NUNCA pode roubar 'o Clínica Ágil' dos 237s (Frase 8)!
        self.assertEqual(len(s5_clips), 1, f"Frase 5 deveria ser 1 único corte limpo, obtido: {s5_clips}")
        self.assertGreater(s5_clips[0]["source_in_sec"], 191.5)
        self.assertLess(s5_clips[0]["source_out_sec"], 199.5)

        # Frase 8 intacta no final
        self.assertEqual(len(s8_clips), 1)
        self.assertGreater(s8_clips[0]["source_in_sec"], 236.5)

        # Nenhum trecho de áudio reutilizado entre duas frases diferentes
        for i in range(len(clips)):
            for j in range(i + 1, len(clips)):
                if clips[i]["sentence_index"] == clips[j]["sentence_index"]:
                    continue
                ov = min(clips[i]["source_out_sec"], clips[j]["source_out_sec"]) - max(clips[i]["source_in_sec"], clips[j]["source_in_sec"])
                self.assertLess(ov, 0.15, f"Sobreposição indevida entre frases: {clips[i]} vs {clips[j]}")


if __name__ == "__main__":
    unittest.main()
