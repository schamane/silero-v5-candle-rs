#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "numpy", "scipy", "safetensors", "soundfile"]
# ///
"""Export Silero v5_6_ru weights, dictionaries and golden tensors.

Reads the packaged TorchScript model once, unpacks the quantized BERT embeddings
exactly once (via one warm apply_tts), writes f32 safetensors plus the text
frontend dictionaries, and records golden tensors for every stage of the
pipeline. Run with `uv run scripts/export_silero_v5_6.py /path/to/v5_6_ru.pt`;
the output directory is gitignored (CC BY-NC-SA 4.0, derived weights).

The v5_6 package differs from v5_ru: the vocoder (with its ISTFT window) lives
inside the acoustic model, the duration and pitch predictors carry type, focus
and emphasis embeddings, and the forward pass is conditioned on per-sentence
utterance types. `golden/*.safetensors` therefore also store `type_ids`; the
separate `golden/focus.jsonl` and `golden/focus-*.safetensors` cover
`*word*` focus, `**word**` emphasis and the multi-sentence focus windows.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.package import PackageImporter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models/silero-v5_6-ru"
CORPUS = ROOT / "tests/corpus.txt"
VOICES = ["baya", "kseniya", "xenia", "aidar", "eugene"]
EXPECTED_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
# Sentences with full intermediate tensors (only baya); the rest get mel/audio.
FULL_GOLDEN = 6
# Voices beyond baya are exported for the first N sentences (mel/audio only).
MULTI_VOICE_GOLDEN = 5
FOCUS_CASES = [
    "*привет* мир",
    "**привет** мир",
    "Привет, *как* дела?",
    "*привет* мир. Как *дела*?",
    "**привет** мир. Как дела?",
    "**как** дела?",
    "*привет,* мир",
    "*как-то* дела?",
    "Привет. **как** дела?",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().clone()


def state_dict(module) -> dict[str, torch.Tensor]:
    return {name: contiguous(value) for name, value in module.state_dict().items()}


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: contiguous(value) for name, value in tensors.items()}, str(path))


def homosolver_phrase_table(compiled_phrases: dict) -> dict:
    """Decode the compiled phrase regexes into a JSON-friendly rule table.

    `HomoSolver._load_phrases_dict` builds one regex per word with one named
    group per stressed variant. The AST contains only literals, alternations and
    the boundary assertions; expand it back into ordered phrase lists.
    """
    from re import _constants, _parser

    def decapitalize_stress(word: str) -> str:
        for index, char in enumerate(word):
            if char.isupper():
                return word[:index] + "+" + word[index:].lower()
        raise ValueError(f"no stress marker in {word!r}")

    def expand(nodes) -> list[str]:
        results = [""]
        for op, argument in nodes:
            if op is _constants.LITERAL:
                char = chr(argument)
                results = [prefix + char for prefix in results]
            elif op is _constants.BRANCH:
                choices: list[str] = []
                for branch in argument[1]:
                    choices.extend(expand(branch))
                results = [prefix + choice for prefix in results for choice in choices]
            elif op is _constants.IN:
                choices = []
                for inner_op, inner in argument:
                    if inner_op is _constants.LITERAL:
                        choices.append(chr(inner))
                    elif inner_op is _constants.RANGE:
                        choices.extend(chr(code) for code in range(inner[0], inner[1] + 1))
                    else:
                        raise ValueError(f"unsupported phrase class node {inner_op}")
                results = [prefix + choice for prefix in results for choice in choices]
            else:
                raise ValueError(f"unsupported phrase regex node {op}")
        return results

    def parse(pattern) -> list[dict]:
        parsed = _parser.parse(pattern.pattern, pattern.flags)
        if (
            len(parsed) == 1
            and parsed[0][0] is _constants.BRANCH
            and parsed[0][1][0] is None
        ):
            branches = parsed[0][1][1]
        else:
            branches = [list(parsed)]
        names = {index: name for name, index in pattern.groupindex.items()}
        variants = []
        for branch in branches:
            nodes = list(branch)
            if len(nodes) != 1 or nodes[0][0] is not _constants.SUBPATTERN:
                raise ValueError(f"unexpected phrase branch in {pattern.pattern[:120]}")
            group_id, _, _, body = nodes[0][1]
            body = list(body)
            if (
                len(body) < 3
                or body[0][0] is not _constants.ASSERT_NOT
                or body[-1][0] is not _constants.ASSERT_NOT
            ):
                raise ValueError(f"unexpected phrase body in {pattern.pattern[:120]}")
            variants.append(
                {
                    "variant": decapitalize_stress(names[group_id]),
                    "phrases": expand(body[1:-1]),
                }
            )
        return variants

    return {
        str(word): parse(pattern)
        for word, pattern in sorted(compiled_phrases.items())
    }


def postprocess_durations(raw: torch.Tensor) -> torch.Tensor:
    """`exp(pred) - 1`, clamp, round, `cap_sos(5)` and `fx_durs` without emphasis."""
    dur = torch.exp(raw) - 1
    dur = torch.where(dur < 0, torch.zeros_like(dur), dur)
    dur = torch.round(dur)
    dur = torch.round(dur / 1.0)
    if bool(dur[0, 0] > 5):
        dur[0, 0] = 5
    if bool(dur[0, -1] > 7):
        dur[0, -1] = 7
    dur[0, -2] = 13
    if bool(dur[0, -3] > 13):
        dur[0, -3] = 13
    return dur


def type_ids_for(part, sequence: torch.Tensor, text: str, classify_text, classify_sentence) -> torch.Tensor:
    """`apply_tts` for plain text: sentence types over the token sequence, no emphasis."""
    spans, sent_texts = part.token_sent_spans(sequence[0])
    types_list = classify_text(text).split("|")
    if len(types_list) != len(spans):
        types_list = [classify_sentence(t.replace("+", "")) for t in sent_texts]
    return part.build_type_ids_tokens(sequence[0], types_list, set())


def run_pipeline(part, tsm, sentence: str, voice: str, classify_text, classify_sentence):
    """Computes every intermediate exactly as the TorchScript forward does."""
    speaker_id = part.speaker_to_ids[0][voice]
    speaker_ids = torch.tensor([speaker_id])
    sequence, _, _, pitch_coefs = part.merge_batch_model([sentence], [None], [1.0], [1.0])
    seq_len = sequence.shape[1]
    mask = torch.zeros(1, seq_len, dtype=torch.bool)
    type_ids = type_ids_for(part, sequence, sentence, classify_text, classify_sentence)
    focus = torch.zeros(1, seq_len, dtype=torch.long)

    raw_dur = tsm.dur_predictor(
        sequence, speaker_ids, mask, 1.0, None, type_ids=type_ids, focus_mask=focus
    )
    dur = postprocess_durations(raw_dur)
    raw_pitch = tsm.pitch_predictor(
        sequence, speaker_ids, mask, type_ids=type_ids, focus_mask=focus
    )
    coef = torch.unsqueeze(pitch_coefs[0], 0)
    # `update_pitch_coef` mutiert sein Argument; der Golden braucht den Rohwert.
    pitch = tsm.update_pitch_coef(raw_pitch.clone(), coef, speaker_ids)

    tacotron = tsm.tacotron
    embedded = tacotron.embedding(sequence)
    speaker = tacotron.speaker_embedding(speaker_ids).unsqueeze(1).expand(-1, seq_len, -1)
    encoder = tacotron.encoder(embedded, mask, None)
    cond = encoder + speaker
    cond = cond + tacotron.pitch_proj(pitch).transpose(1, 2)
    expanded = tacotron.len_reg(cond, dur)
    decoder = tacotron.decoder(expanded, None, None)
    mel = tacotron.lin(decoder).transpose(1, 2)

    backbone = tsm.vocoder.backbone(mel)
    packed = tsm.vocoder.head.out(backbone).transpose(1, 2)
    mag_raw, phase = torch.chunk(packed, 2, 1)
    mag = torch.clamp(torch.exp(mag_raw), None, 100.0)
    cos = torch.cos(phase)
    sin = torch.sin(phase)
    audio = tsm.vocoder(mel, 48000).reshape(-1)

    reference = part.apply_tts(text=sentence, speaker=voice, sample_rate=48000)
    if audio.shape != reference.shape or not torch.equal(audio, reference):
        diff = (audio - reference).abs().max().item() if audio.shape == reference.shape else float("nan")
        raise SystemExit(
            f"manual pipeline differs from apply_tts for '{sentence}' ({voice}): "
            f"diff={diff} manual={tuple(audio.shape)} reference={tuple(reference.shape)}"
        )

    return {
        "sequence": sequence,
        "mask": mask,
        "type_ids": type_ids,
        "dur": dur,
        "dur_raw": raw_dur,
        "pitch": pitch,
        "pitch_raw": raw_pitch,
        "encoder": encoder,
        "cond": cond,
        "expanded": expanded,
        "decoder": decoder,
        "mel": mel,
        "backbone": backbone,
        "mag": mag,
        "cos": cos,
        "sin": sin,
        "audio": audio,
    }


def parse_markup(text: str):
    """Split v5_6 focus (`*word*`) and emphasis (`**word**`) markup."""
    emph_idx = set()
    if "**" in text:
        matches = re.findall(r"\*\*([^*\s]+)\*\*", text)
        if text.count("**") != 2 * len(matches):
            raise ValueError("invalid emphasis markup")
        if matches:
            star_re = re.compile(r"(\*{1,2})([^*\s]+)\1")
            emph_idx = {
                i
                for i, match in enumerate(star_re.finditer(text))
                if len(match.group(1)) == 2
            }
            text = re.sub(r"\*\*([^*\s]+)\*\*", r"*\1*", text)
    has_focus = "*" in text
    original = text if has_focus else None
    clear = text.replace("*", "") if has_focus else text
    return clear, original, has_focus, emph_idx


def run_markup_pipeline(part, tsm, raw: str, voice: str, classify_text, classify_sentence):
    """Manual forward for plain text with focus/emphasis markup."""
    clear_text, original, has_focus, emph_idx = parse_markup(raw)
    prepared, _, has_text = part.prepare_text_input(clear_text, None)
    if not has_text:
        raise SystemExit(f"markup golden has no text: {raw!r}")
    speaker_id = part.speaker_to_ids[0][voice]
    speaker_ids = torch.tensor([speaker_id])
    sequence, symb_durs, durs_rate, pitch_coefs = part.merge_batch_model([prepared], [None], [1.0], [1.0])
    seq_len = sequence.shape[1]
    mask = torch.zeros(1, seq_len, dtype=torch.bool)
    focus_mask = torch.zeros(1, seq_len, dtype=torch.long)
    if has_focus:
        accented_text = part.accentor(
            original.replace("*", ""),
            put_stress=True,
            put_stress_homo=True,
            put_yo=True,
            put_yo_homo=True,
            stress_single_vowel=True,
        )
        focus_words = [
            word.replace("*", "").replace("+", "").lower()
            for word in original.split()
            if "*" in word
        ]
        accented_with_focus = []
        for word in accented_text.split():
            clean_word = word.replace("+", "").lower()
            if clean_word in focus_words:
                accented_with_focus.append("*" + word + "*")
                focus_words.remove(clean_word)
            else:
                accented_with_focus.append(word)
        accented_focus_text = " ".join(accented_with_focus)
        _, focus_mask = part.parse_focus_from_text(accented_focus_text, seq_len, intensity=3)
    fm = focus_mask[0]
    fm_list = fm.tolist()
    spans, sent_texts = part.token_sent_spans(sequence[0])
    types_list = classify_text(clear_text).split("|")
    if len(types_list) != len(spans):
        types_list = [classify_sentence(t.replace("+", "")) for t in sent_texts]
    emph_spans = part.emph_spans_from_focus(spans, fm_list, emph_idx)
    type_ids = part.build_type_ids_tokens(sequence[0], types_list, emph_spans)
    base_type_ids = part.build_type_ids_tokens(sequence[0], types_list, set())
    pitch_type_num = tsm.pitch_predictor.pitch_pred.type_embedding.weight.shape[0]
    emph_pitch = part.emph_pitch and pitch_type_num >= 12
    emph = bool(type_ids[0][0] >= 6)
    sos_cap = 20 if emph else 5
    gt_pitch = None
    gt_durs = None
    dur_raw_tensor = None
    if has_focus and len(spans) > 1:
        full_pitch = tsm.pitch_predictor(
            sequence, speaker_ids, mask, type_ids=base_type_ids, focus_mask=torch.zeros_like(focus_mask)
        )
        full_durs = tsm.dur_predictor(
            sequence, speaker_ids, mask, type_ids=base_type_ids, focus_mask=torch.zeros_like(focus_mask)
        )
        full_durs = torch.exp(full_durs) - 1
        zero1 = torch.zeros_like(fm[:1])
        for k, (a, b) in enumerate(spans):
            if not any(fm_list[a:b]):
                continue
            tid = types_list[k] if types_list[k] in ("st", "wh_q", "general_q", "alternative_q", "tag_q", "exclam") else "st"
            tid = {"st": 0, "wh_q": 1, "general_q": 2, "alternative_q": 3, "tag_q": 4, "exclam": 5}[tid]
            tid_pitch = tid
            if k in emph_spans:
                tid += 6
                if emph_pitch:
                    tid_pitch = tid
            short_seq = torch.cat([sequence[0, :1], sequence[0, a:b], sequence[0, -1:]]).unsqueeze(0)
            short_focus = torch.cat([fm[a : a + 1], fm[a:b], zero1]).unsqueeze(0)
            short_type = torch.full_like(short_seq, tid_pitch)
            short_mask = torch.zeros_like(short_seq, dtype=torch.bool)
            short_pitch = tsm.pitch_predictor(
                short_seq, speaker_ids, short_mask, type_ids=short_type, focus_mask=short_focus
            )
            full_pitch[0, :, a:b] = short_pitch[0, :, 1:-1]
            lo = spans[k - 1][0] if k > 0 else a
            hi = spans[k + 1][1] if k + 1 < len(spans) else b
            end_k = spans[k + 1][0] if k + 1 < len(spans) else b
            focus_k = torch.zeros_like(fm)
            focus_k[a:b] = fm[a:b]
            type_k = base_type_ids[0].clone()
            type_k[a:end_k] = tid
            win_seq = torch.cat([sequence[0, :1], sequence[0, lo:hi], sequence[0, -1:]]).unsqueeze(0)
            win_focus = torch.cat([focus_k[lo : lo + 1], focus_k[lo:hi], zero1]).unsqueeze(0)
            win_type = torch.cat(
                [type_k[lo : lo + 1], type_k[lo:hi], type_k[hi - 1 : hi]]
            ).unsqueeze(0)
            win_mask = torch.zeros_like(win_seq, dtype=torch.bool)
            win_durs = tsm.dur_predictor(
                win_seq, speaker_ids, win_mask, type_ids=win_type, focus_mask=win_focus
            )
            win_durs = torch.exp(win_durs) - 1
            a0 = a + 1 if k in emph_spans else a
            s = a0 - lo + 1
            full_durs[0, a0:b] = win_durs[0, s : s + b - a0]
        gt_pitch = full_pitch
        gt_durs = full_durs
    elif emph_idx and not emph_pitch:
        gt_pitch = tsm.pitch_predictor(
            sequence, speaker_ids, mask, type_ids=base_type_ids, focus_mask=focus_mask
        )
    if gt_durs is not None:
        dur_raw_tensor = torch.clamp(gt_durs.clone(), min=0.0)
    else:
        dur_raw_tensor = tsm.dur_predictor(
            sequence, speaker_ids, mask, 1.0, None, type_ids=type_ids, focus_mask=focus_mask
        )
    kwargs = {
        "sequence": sequence,
        "speaker_ids": speaker_ids,
        "sr": 48000,
        "symb_durs": symb_durs,
        "durs_rate": durs_rate,
        "pitch_coefs": pitch_coefs,
        "device": "cpu",
        "type_ids": type_ids,
        "focus_mask": focus_mask,
    }
    if gt_pitch is not None:
        kwargs["gt_pitch"] = gt_pitch
    if gt_durs is not None:
        kwargs["gt_durs"] = gt_durs
    out, out_add = tsm(**kwargs)
    reference = part.apply_tts(text=raw, speaker=voice, sample_rate=48000)
    manual_audio = out.reshape(-1)
    if manual_audio.shape != reference.shape or not torch.equal(manual_audio, reference):
        raise SystemExit(f"markup forward differs from apply_tts for {raw!r} ({voice})")

    if gt_pitch is not None:
        pitch_raw = gt_pitch.clone()
        pitch_eff = gt_pitch.clone()
    else:
        pitch_raw = tsm.pitch_predictor(
            sequence, speaker_ids, mask, type_ids=type_ids, focus_mask=focus_mask
        )
        coef = torch.unsqueeze(pitch_coefs[0], 0)
        pitch_eff = tsm.update_pitch_coef(pitch_raw.clone(), coef, speaker_ids)
    dur_final = out_add
    tacotron = tsm.tacotron
    embedded = tacotron.embedding(sequence)
    speaker = tacotron.speaker_embedding(speaker_ids).unsqueeze(1).expand(-1, seq_len, -1)
    encoder = tacotron.encoder(embedded, mask, None)
    cond = encoder + speaker
    cond = cond + tacotron.pitch_proj(pitch_eff).transpose(1, 2)
    expanded = tacotron.len_reg(cond, dur_final)
    decoder = tacotron.decoder(expanded, None, None)
    mel = tacotron.lin(decoder).transpose(1, 2)
    backbone = tsm.vocoder.backbone(mel)
    packed = tsm.vocoder.head.out(backbone).transpose(1, 2)
    mag_raw, phase = torch.chunk(packed, 2, 1)
    mag = torch.clamp(torch.exp(mag_raw), None, 100.0)
    cos = torch.cos(phase)
    sin = torch.sin(phase)
    audio = tsm.vocoder(mel, 48000).reshape(-1)
    return {
        "state": {
            "dur": dur_final,
            "dur_raw": dur_raw_tensor,
            "pitch": pitch_eff,
            "pitch_raw": pitch_raw,
            "encoder": encoder,
            "cond": cond,
            "expanded": expanded,
            "decoder": decoder,
            "mel": mel,
            "backbone": backbone,
            "mag": mag,
            "cos": cos,
            "sin": sin,
            "audio": audio,
        },
        "entry": {
            "text": raw,
            "prepared": prepared,
            "sequence": sequence[0].tolist(),
            "focus_mask": focus_mask[0].tolist(),
            "type_ids": type_ids[0].tolist(),
            "base_type_ids": base_type_ids[0].tolist(),
            "spans": [list(span) for span in spans],
            "types": types_list,
            "emph_spans": sorted(emph_spans),
            "emph": emph,
            "sos_cap": sos_cap,
        },
    }


def homo_logits(homosolver, sentence: str):
    """Replicates HomoSolver.__call__ up to the model logits."""
    tagged = homosolver._find_and_tag_homos(sentence)
    starts, ends, sents, words = [], [], [], []
    for start, end, word, _, raw_mark, _ in tagged:
        if raw_mark is None:
            continue
        ids = torch.tensor(homosolver.tokenizer(raw_mark))
        homo_start = torch.where(ids == homosolver.tokenizer.homo_start_id)[0][0]
        homo_end = torch.where(ids == homosolver.tokenizer.homo_end_id)[0][0]
        starts.append(homo_start)
        ends.append(homo_end)
        sents.append(ids)
        words.append(word)
    if not sents:
        return None, None, []
    # The TorchScript model has no attention mask; padding rows would attend to
    # pad tokens. Evaluate one row at a time so the golden matches the Rust
    # masked forward (and stays independent of batch composition).
    with torch.no_grad():
        logits = torch.cat(
            [
                homosolver.model(
                    ids.unsqueeze(0),
                    torch.LongTensor([start]),
                    torch.LongTensor([end]),
                )
                for ids, start, end in zip(sents, starts, ends)
            ],
            dim=0,
        )
    return logits, torch.round(torch.sigmoid(logits)), words


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: export_silero_v5_6.py /path/to/v5_6_ru.pt")
    package = Path(sys.argv[1])
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    digest = sha256(package)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"{package}: sha256 {digest} != {EXPECTED_SHA256}")

    print(f"loading {package}", file=sys.stderr)
    importer = PackageImporter(str(package))
    model = importer.load_pickle("tts_models", "model")
    part = model.packages[0]
    tsm = part.models[0]
    accentor_model = part.accentor.accentor.model
    homosolver = part.accentor.homosolver
    globals_ = type(part).apply_tts.__globals__
    classify_text = globals_["classify_text"]
    classify_sentence = globals_["classify_sentence"]

    # Warm run: this is the only place the int8 BERT embeddings are unpacked.
    warm = "привет, как дела?"
    warm_audio = model.apply_tts(text=warm, speaker="baya", sample_rate=48000)
    if not part.q_model_unpacked:
        raise SystemExit("warm apply_tts did not unpack the quantized BERT embeddings")
    again = model.apply_tts(text=warm, speaker="baya", sample_rate=48000)
    if not torch.equal(warm_audio, again):
        raise SystemExit("apply_tts is not deterministic across runs")

    OUT.mkdir(parents=True, exist_ok=True)
    tts_state = state_dict(tsm)
    accentor_state = state_dict(accentor_model)
    homo_state = state_dict(homosolver.model)
    window = contiguous(tsm.vocoder.head.istft.window)
    write_safetensors(OUT / "acoustic.safetensors", tts_state)
    write_safetensors(OUT / "accentor.safetensors", accentor_state)
    write_safetensors(OUT / "homosolver.safetensors", homo_state)
    write_safetensors(OUT / "istft_window.safetensors", {"window": window})

    # Gate: every tensor can be loaded back strictly and audio stays bit-identical.
    tsm.load_state_dict(tts_state, strict=True)
    accentor_model.load_state_dict(accentor_state, strict=True)
    homosolver.model.load_state_dict(homo_state, strict=True)
    reloaded = model.apply_tts(text=warm, speaker="baya", sample_rate=48000)
    if not torch.equal(warm_audio, reloaded):
        raise SystemExit("audio changed after strict state_dict reload")

    symbols = list(part.symbols)
    istft = tsm.vocoder.head.istft
    config = {
        "symbols": "".join(symbols),
        "symbol_to_id": part.symbol_to_id,
        "speakers": part.speaker_to_ids[0],
        "sample_rate": 48000,
        "n_fft": int(istft.n_fft),
        "hop_length": int(istft.hop_length),
        "win_length": int(istft.win_length),
        "max_positions": 5000,
        "sil_value": float(tsm.sil_value),
        "mean_std_coef": [float(x) for x in tsm.mean_std_coef],
        "punkt_symbols": [int(x) for x in tsm.punkt_symbols],
        "point_id": int(tsm.point_id),
        "comma_ids": [int(x) for x in tsm.comma_ids],
        "bert": {
            "vocab_size": 83830,
            "hidden_size": 312,
            "num_hidden_layers": 3,
            "num_attention_heads": 12,
            "intermediate_size": 600,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1,
            "max_position_embeddings": 2048,
            "type_vocab_size": 2,
            "initializer_range": 0.02,
            "layer_norm_eps": 1e-12,
            "pad_token_id": 0,
            "position_embedding_type": "absolute",
            "use_cache": False,
            "classifier_dropout": None,
            "model_type": None,
        },
        "tokenizer": {
            "never_split": sorted(homosolver.tokenizer.never_split),
            "tokenize_chinese_chars": True,
            "model_max_length": 2048,
            "unk_token_id": homosolver.tokenizer.unk_token_id,
            "sep_token_id": homosolver.tokenizer.sep_token_id,
            "pad_token_id": homosolver.tokenizer.pad_token_id,
            "cls_token_id": homosolver.tokenizer.cls_token_id,
            "mask_token_id": homosolver.tokenizer.mask_token_id,
            "homo_start_id": homosolver.tokenizer.homo_start_id,
            "homo_end_id": homosolver.tokenizer.homo_end_id,
        },
    }
    if config["symbols"] != "_~|!+,-.:;?абвгдежзийклмнопрстуфхцчшщъыьэюяё–… ":
        raise SystemExit(f"unexpected symbols: {config['symbols']!r}")
    if len(config["speakers"]) != 5 or config["speakers"]["baya"] != 1:
        raise SystemExit("unexpected speaker ids")
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")

    ngrams = accentor_model.embedding.ngram_dict
    ordered = sorted(ngrams, key=ngrams.__getitem__)
    if [ngrams[g] for g in ordered] != list(range(len(ordered))):
        raise SystemExit("ngram ids are not contiguous")
    (OUT / "ngrams.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")

    exceptions = part.accentor.accentor.exceptions
    lines = [f"{word}\t{stress}\t{yo}" for word, (stress, yo) in exceptions.items()]
    (OUT / "exceptions.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (OUT / "homodict.json").write_text(
        json.dumps(homosolver.homodict, ensure_ascii=False, indent=0, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (OUT / "phrases.json").write_text(
        json.dumps(
            homosolver_phrase_table(homosolver.compiled_phrases),
            ensure_ascii=False,
            indent=0,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    vocab = sorted(homosolver.tokenizer.vocab, key=homosolver.tokenizer.vocab.__getitem__)
    if [homosolver.tokenizer.vocab[t] for t in vocab] != list(range(len(vocab))):
        raise SystemExit("BERT vocab ids are not contiguous")
    (OUT / "bert_vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")

    corpus = [line.rstrip("\n") for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = []
    for index, line in enumerate(corpus):
        prepared, clean, has_text = part.prepare_text_input(line, None)
        entry = {
            "id": index,
            "text": line,
            "prepared": prepared,
            "clean": clean,
            "has_text": bool(has_text),
        }
        if not has_text:
            texts.append(entry)
            continue
        homo = homosolver(prepared, put_stress=True, put_yo=True, stress_single_vowel=True)
        accented = part.accentor.accentor(homo, put_stress=True, put_yo=True, stress_single_vowel=True)
        no_homo = part.accentor.accentor(
            prepared,
            put_stress=True,
            put_yo=True,
            stress_single_vowel=True,
            skip_stress_words=homosolver.homodict,
            skip_yo_words=homosolver.yohomodict,
        )
        logits, preds, words = homo_logits(homosolver, prepared)
        sequence, _, _, _ = part.merge_batch_model([prepared], [None], [1.0], [1.0])
        expected = [part.symbol_to_id[c] for c in part.sos_token + accented + part.eos_token]
        if sequence[0].tolist() != expected:
            raise SystemExit(f"sentence {index}: merge_batch_model sequence differs from accentor output")
        entry.update(
            {
                "homo": homo,
                "accented": accented,
                "accented_no_homo": no_homo,
                "sequence": sequence[0].tolist(),
                "type_ids": type_ids_for(part, sequence, prepared, classify_text, classify_sentence)[0].tolist(),
                "homo_words": words,
                "homo_preds": preds.flatten().int().tolist() if preds is not None else [],
            }
        )
        texts.append(entry)
        if logits is not None:
            write_safetensors(OUT / f"golden/homo-{index}.safetensors", {"logits": logits})

        voices = VOICES if index < MULTI_VOICE_GOLDEN else ["baya"]
        for voice in voices:
            state = run_pipeline(part, tsm, prepared, voice, classify_text, classify_sentence)
            keys = ["type_ids", "dur", "dur_raw", "pitch", "pitch_raw", "mel", "audio"]
            if voice == "baya":
                keys += ["backbone"]
            tensors = {key: state[key] for key in keys}
            if index < FULL_GOLDEN and voice == "baya":
                tensors.update(
                    {key: state[key] for key in ["encoder", "cond", "expanded", "decoder", "mag", "cos", "sin"]}
                )
            write_safetensors(OUT / f"golden/{index}-{voice}.safetensors", tensors)
        print(f"golden {index}: {' '.join(entry['homo_words']) or '-'}", file=sys.stderr)

    with (OUT / "golden/text.jsonl").open("w", encoding="utf-8") as handle:
        for entry in texts:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    focus_entries = []
    for index, raw in enumerate(FOCUS_CASES):
        result = run_markup_pipeline(part, tsm, raw, "baya", classify_text, classify_sentence)
        entry = {"id": index}
        entry.update(result["entry"])
        focus_entries.append(entry)
        state = result["state"]
        keys = ["dur", "dur_raw", "pitch", "pitch_raw", "mel", "audio"]
        if index == 0:
            keys += ["backbone", "mag", "cos", "sin", "encoder", "cond", "expanded", "decoder"]
        write_safetensors(
            OUT / f"golden/focus-{index}.safetensors",
            {key: state[key] for key in keys},
        )
        print(f"focus golden {index}: {raw}", file=sys.stderr)
    with (OUT / "golden/focus.jsonl").open("w", encoding="utf-8") as handle:
        for entry in focus_entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Chunking and Cyrillic filter come from the v5_ru exporter (same contract as export_silero.py).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import export_silero

    chunks = []
    for index, line in enumerate(corpus):
        split = export_silero.split_chunks(line)
        kept = [chunk for chunk in split if export_silero.CYRILLIC.search(chunk.lower())]
        chunks.append({"id": index, "chunks": split, "kept": kept})
    (OUT / "golden/chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=0) + "\n", encoding="utf-8"
    )

    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {OUT} ({total / 1e6:.1f} MB)", file=sys.stderr)


if __name__ == "__main__":
    main()
