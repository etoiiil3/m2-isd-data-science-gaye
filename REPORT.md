# Project S: real-time speech recognition for a push-to-talk assistant on a laptop

Group: Grace Silva, Anastassia Fugier, Eliote Verchère, Yoan. M2 ISD 26-27, Data science, Université Paris-Saclay.
Decision log: `DECISIONS.md` (D1-D5). Detailed limits: `LIMITS.md`. Day reports: `DAY1_EVALUATION.md`,
`DAY2_EVALUATION.md`.

## Task and constraints

**Question of the project.** How much does language knowledge add to acoustic evidence, what does it cost, and
what would we deploy on a laptop for a push-to-talk assistant?

**Use case.** The user presses a key, says a short English command ("set a timer for ten minutes", "call my
mother"), releases the key, and the assistant executes the final text. Requests last 2-3 s.

**What the user feels.** Four numbers describe one request (lecture L5): the *first partial* (press to first text),
the *wait after release* (release to final text), the *RTF* (compute / audio duration) and the *WER*. Partials are
a comfort; the wait after release and the final text are what count.

**Budget** (`results/pareto.yaml`, decision D5):
- wait after release (`finish_p50`) ≤ **0.2 s**, because the user is waiting with nothing to do;
- WER (`wer_stream`) ≤ **5%**, because a wrong word (a digit, a name) makes the command fail.

**Constraints.** A laptop CPU with no GPU, which is also the demo machine; pretrained models only (no training of
neural models); English.

## Method

We followed the history of the field over three days and kept one decision per question (`DECISIONS.md`).

**Day 1: classical recogniser (FSDD spoken digits, 8 kHz).** MFCC features, one GMM-HMM per digit trained with EM,
and isolated-digit recognition by maximum likelihood (forward algorithm). We then built a word-loop decoder for
connected digits (Viterbi in the log domain) with an n-gram LM (add-k and interpolated smoothing, perplexity) and the
decision rule Ŵ = argmax log p(X|W) + λ log P(W) + β|W|. Finally we added beam pruning (score beam, top-N).
- D1: LM weight λ ≈ 16, which helps with both a matched and a mismatched LM.
- D2: score beam 400, which keeps the exact-search result.

**Day 2: neural recognisers and external LMs (LibriSpeech test-clean).** We benchmarked a model zoo on the laptop
CPU: an encoder-decoder (Whisper tiny/base), CTC (wav2vec2-base-960h) and Moonshine tiny, at batch 1 (latency) and
batch 16 (throughput). We then compared CTC decodings: greedy (argmax, collapse repeats, drop blanks), prefix beam
search without LM, and beam search with shallow fusion of a pruned LibriSpeech 3-gram (KenLM, pyctcdecode). The LM
weight α (= λ), word bonus β and N_beam were tuned on a dev half and tested once on the other half.
- D3: wav2vec2-base-960h at batch 1.
- D4: explicit LM, CTC + 3-gram with α 0.5, β 1, N_beam 10.

**Day 3: deployment and streaming.** We turned offline models into streaming ones with LocalAgreement-2: the growing
buffer is re-decoded every `step` seconds, and a word is committed (shown, never retracted) once two consecutive
hypotheses agree on it. We compared this with the provided native streaming transducer (FastConformer, 114M, int8).
We set the budget from the use case, predicted the wait and the WER before the demo, then checked the prediction live
in the browser demo with our own voices.
- D5: wav2vec2-base-960h + LocalAgreement-2, step 0.5 s.

**Final: limits.** A controlled study with white noise at fixed SNRs on our system and on the reference; a second one
with base-100h with and without the 3-gram in noise; and the 3-gram re-measured on base-960h (an update of D4).

## Benchmark protocol

| | Data | Hardware | Metrics | Evidence |
|---|---|---|---|---|
| Day 1, isolated | FSDD, 300 test recordings (standard split) + 500 of an unseen speaker (Theo); clean, white noise 10 dB, babble 5 dB, reverb RT60 0.6 s, telephone | laptop CPU | accuracy, latency (ms/recording), parameters | `results/speech_classical/isolated_digits.csv` |
| Day 1, connected | 3-7 digit strings built from FSDD; clean, 20, 15, 10 dB; β tuned on 30 dev utterances | laptop CPU | WER, Viterbi ms/utterance, active states, search errors | `connected_digits_lm.csv`, `beam_search.csv` |
| Day 2, model zoo | 200 LibriSpeech test-clean utterances (22.5 min); 50 for whisper-base (slow on CPU) | laptop CPU (x86_64, 16 cores), fp32 | WER (provided normaliser), RTF, p50/p90/p99 latency, memory | rows `task=asr, cfg_milestone=d2` |
| Day 2, CTC + LM | wav2vec2 logits on 200 utterances, computed once; dev = first 100, test = last 100 | same | WER, decoding ms/utterance (acoustic model excluded) | rows `task=ctc_decoding` |
| Day 3, streaming | the same 20 test-clean utterances (137 s) for every system; word end times from a CTC forced alignment | the demo laptop (10 cores) | `wer_stream`, `lag_p50/p90`, `finish_p50`, RTF, `behind_frac` | rows `task=asr_streaming, cfg_milestone=d3` |
| Day 3, demo | replay of 8 utterances; 6 live recordings of 5 commands (29 words); uploaded WAV files | the demo laptop | first partial, wait after release, RTF, WER | rows `task=demo`, `demo_replay`, `demo_from_file` |
| Limits | the same 20 utterances + white noise (clean, 20, 10, 5, 0 dB), fixed seed per utterance | laptop CPU | `wer_stream`, `finish_p50` | `results/limits_noise*.csv` |

Each configuration was run once. Every comparison uses the same utterances for every system (paired), but we report
no confidence intervals (see Limits).

## Pareto analysis

**Day 1** (`results/speech_classical/isolated_digits.png`). On clean isolated digits the front of accuracy against
latency is S2M1, S2M2, S2M4 and S5M4 (95.7-99.7%, 1.5-3.4 ms). Larger models are dominated. With connected digits
the LM is worth almost nothing on clean audio (1.6% to 1.0%) but halves the WER at 15 dB with a matched LM (37.7%
to 18.9%). A mismatched LM at weight 64 is worse than no LM (61.4% against 54.7% at 10 dB): this is the reason for
D1 (λ ≈ 16).

**Day 2, model zoo** (`results/figures/asr_pareto.png`). At batch 1, wav2vec2-base-960h dominates the shared 200
utterances: 3.3% WER, RTF 0.043, p90 553 ms. Moonshine has 3.6% and 1050 ms, Whisper tiny 5.0% and 1514 ms.
Whisper base (3.1%, RTF 0.224) was measured on 50 utterances only. On CPU, batch 16 is slower than batch 1 for every
model (padding), and wav2vec2 degrades to 24.5% when batched.

**Day 2, CTC + LM** (`results/figures/ctc_decoding_pareto.png`). The front is greedy (fastest) and beam + 3-gram
(most accurate). A beam without LM is dominated: CTC posteriors are spiky. On test with base-100h, the 3-gram goes
from 5.92% to 3.93%, removing a third of the errors for about 6 ms. With α = 2 it is worse than no LM.
**Update:** on base-960h it goes from 3.39% to 2.85%, so the gain is halved because the acoustic model makes fewer
errors.

**Day 3, streaming** (`results/figures/streaming_pareto.png`, axes of `results/pareto.yaml`).

| System | WER | wait after release | commit lag p50 | in budget? |
|---|---:|---:|---:|---|
| reference transducer (native) | 2.1% | 37 ms | 0.63 s | yes |
| **wav2vec2-960h + LocalAgreement, step 0.5 s (ours)** | 3.4% | 97 ms | 0.82 s | yes |
| wav2vec2-960h + LocalAgreement, step 1 / 2 s | 3.4% | 85 / 103 ms | 1.51 / 2.71 s | yes |
| whisper-tiny + LocalAgreement, step 0.5 / 1 / 2 s | 5.5 / 5.2 / 4.7% | 442 / 290 / 287 ms | 1.09-2.95 s | no (wait) |

The reference transducer is the only point on the front: it dominates every re-decoded system. Among our systems,
wav2vec2 dominates Whisper, which is outside the budget. The step does not change wav2vec2's WER but trades lag for
compute. Step 0.5 s shows words about 2 s earlier than step 2 s and never falls behind (RTF 0.16).

## Pipeline

**Deployed system (D5):** browser microphone, 16 kHz, 100 ms chunks, sent over WebSocket to
`LocalAgreementSession` around wav2vec2-base-960h with greedy CTC (`speech/streaming_live.py`). The whole buffer is
re-decoded every 0.5 s of new audio, and the words two consecutive hypotheses agree on are committed. At release,
one last full decoding gives the final text.

**Why this system.** It meets the budget, it is our own pipeline (the D3 model, our streaming policy), and an explicit
LM can be added to it and retrained on the assistant's commands, which the implicit LM of Whisper does not allow.
The provided transducer is better on every axis. It is the bar to beat, and the system we would switch to in a noisy
room (see Limits).

**Prediction against measurement** (D5). For a 3 s command we predicted a first text after about 1 s, a wait of
about 0.1 s and a WER of about 3.4%. Live, with our voices:
- **Wait: held.** 99-199 ms, median 107 ms.
- **First text: not held.** 1.3-1.8 s, because of the silence before speaking and because LocalAgreement needs two
  agreeing hypotheses.
- **WER: not held.** About 10% (3 errors in 29 words: "weazor", "join" for "Yoan", "cor"), because of non-native
  accents, a name absent from LibriSpeech and a laptop microphone. The reference also rose, to about 17%. On 29 words
  the two are not significantly different.

**Next step.** Add the 3-gram to base-960h: offline it removes a sixth of the errors (3.39% to 2.85%). Retrained on
the commands, it would fix names such as "Yoan".

## Limits

Full details and evidence in `LIMITS.md`.
- **Noise (controlled study).** Our system meets the 5% budget only on clean audio: 3.4% clean, 5.5% at 20 dB,
  17.8% at 10 dB, 51% at 5 dB and 85% at 0 dB. The reference degrades much more slowly (3.4%, 5.5%, 8.6% and 28.5%).
  Our choice is valid in a quiet room only (`results/figures/limits_noise.png`).
- **The LM in noise.** With base-100h, the 3-gram helps at every SNR, but the share of errors it corrects falls from
  about a quarter (clean, 20 dB) to 6% at 0 dB. It cannot rebuild an utterance the acoustic model has lost. Unlike
  day 1, where the LM matched the test digits, a book-text LM with α tuned on clean speech helps little in noise
  (`results/figures/limits_noise_3gram.png`).
- **Our voices, names and language.** About 10% WER live, against 3.4% on LibriSpeech. Names and domain words are
  fragile without an LM, and a French command fails on every system (English-only models).
- **Machine and length.** The wait was 97 ms on the demo laptop but about 300 ms on a slower laptop, which is over
  budget. It grows with the length of the request (199 ms at 6.6 s), so long dictation would exceed the budget.
- **Implicit-LM hallucinations.** On noisy uploads, Whisper looped on a phrase ("come on, …", or "i'll see you in a
  minute" more than 50 times) with waits of 8-16 s. CTC made phonetic errors but invented nothing. This supports an
  explicit, controllable LM (D4).
- **Statistics.** The sets are small (20 utterances for streaming, 29 live words), each configuration was run once,
  only white noise was tested on the neural systems, and we report no confidence intervals. A paired bootstrap (L5)
  is the next check.

## Reproducibility

**Environment.** Python 3.12, `pip install -r requirements.txt`, then `pip install --no-deps pyctcdecode==0.5.0` and
`pip install kenlm` (see README). Data and models: `python scripts/fetch_data.py`. Set the milestone before each run
(`export DSP_MILESTONE=d1|d2|d3|final`); every run appends one row per configuration to `results/results.jsonl`.

| Result | Command |
|---|---|
| Day 1, isolated digits | `python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part isolated` (add `--split unseen_speaker` for Theo) |
| Day 1, n-gram LMs, connected digits, beam | the same command with `--part lm`, then `--part connected`, then `--part beam` (`--part plot` for the figures) |
| Day 2, model zoo | `python -m speech.asr_benchmark`, then `--models openai/whisper-base.en --n 50`, then `--plot` |
| Day 2, CTC + LM | `python -m speech.ctc_lm --selftest`, then `python -m speech.ctc_lm --arpa data/lm/3-gram.pruned.1e-7.arpa` |
| D4 update (base-960h) | `python -m speech.ctc_lm --arpa data/lm/3-gram.pruned.1e-7.arpa --model facebook/wav2vec2-base-960h` |
| Day 3, streaming | `python -m speech.streaming_sim`, then `python plot_streaming_pareto.py` |
| Day 3, replay and demo | `python -m asr_demo.replay --librispeech data/LibriSpeech --n 8 --backends ...`; `python -m asr_demo.server` |
| Limits | `python -m speech.limits_noise`; with `--models facebook/wav2vec2-base-100h hf/wav2vec2-base-100h+3gram` and separate `--jsonl/--out/--fig` for the LM study |
| Smoke test (< 10 min) | `bash run_smoke.sh` |

Tests: `pytest -m "d1 or d2 or d3"` and `pytest -m stretch`. Tags: `d1`, `d2`, `d3` and `final`. Latencies depend on
the machine (see Limits): day 3 numbers come from the demo laptop.

## Contributions

*(First version, built from the commit history: to be checked by each member.)*

| Member | Day 1 | Day 2 | Day 3 and final |
|---|---|---|---|
| **Grace Silva** | `recognise_isolated` (isolated-digit recognition) | `bench_model` and the model-zoo benchmark; CTC + LM runs, figures and write-up; decisions D3 and D4; `DAY2_EVALUATION.md` | budget and `pareto.yaml`; decision D5 (prediction, demo analysis); WAV upload in the demo (`demo_from_file`); both limits studies (`speech/limits_noise.py`), the 3-gram on base-960h (D4 update), `LIMITS.md`; streaming Pareto figure; voice in the demo recordings |
| **Anastassia Fugier** | acoustic-model sweep (isolated digits, Pareto filter), n-gram LMs and perplexity, beam pruning and silence handling, decision D2, `DAY1_EVALUATION.md` | repository and course updates (merges) | `local_agreement`, `simulate_streaming`, `stream_native`; streaming measurements on the demo laptop; `LocalAgreementSession` (live); live demo, recordings, replays and the Whisper hallucination captures |
| **Eliote Verchère** | word-loop decoder for connected digits (`_build`, `decode_emissions`) | `greedy_ctc` | analysis and discussion of the decisions and of the results *(to complete)* |
| **Yoan** | bigram LM in the decoder, connected-digit benchmark, plots and decision D1 | `sweep` (greedy, beam without LM, beam + 3-gram rows) | analysis and discussion of the decisions and of the results *(to complete)* |

All four members took part in the decisions and will defend all of them at the oral.