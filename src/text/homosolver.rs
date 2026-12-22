//! Homograph-Löser: BERT (rubert-tiny2-Form) plus `homo_clf` auf
//! `[Marker-Embedding ; Wort-Mittel]`.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::bert::{BertModel, Config as BertCandleConfig, HiddenAct};
use serde::Deserialize;

use crate::config::{BertConfig, TokenizerConfig};
use crate::error::{io_at, stage};
use crate::text::accentor::AccentOptions;
use crate::text::bert_tokenizer::BertTokenizer;
use crate::{Error, Result};

/// Unterstützte Wortzahlen in `homodict.json`: `v5_ru` (1.924) und `v5_6_ru`
/// (2.208). Das Paket legt sie fest, `config.json` enthält sie nicht.
const HOMODICT_WORD_COUNTS: [usize; 2] = [1_924, 2_208];
/// `v5_6_ru` nutzt zusätzlich die Kontextregeln aus `phrases.json`, gereinigte
/// 300-Zeichen-Fenster und eine capitalisierte linke Kontextseite.
const V5_6_HOMODICT_WORD_COUNT: usize = HOMODICT_WORD_COUNTS[1];
/// Halbe Fensterbreite aus `HomoSolver.window_size = 300`.
const CONTEXT_WINDOW_HALF: usize = 150;
/// Breite der verborgenen Schicht `homo_clf.0`. Der Kopf nimmt `2 * hidden_size`
/// Eingaben auf (Marker-Embedding und Wort-Mittel).
const HOMO_HEAD_HIDDEN: usize = 256;

#[derive(Debug, Clone, Deserialize)]
struct PhraseVariant {
    variant: String,
    phrases: Vec<String>,
}

pub(crate) struct HomoSolver {
    bert: BertModel,
    head0: Linear,
    head1: Linear,
    tokenizer: BertTokenizer,
    homodict: HashMap<String, Vec<String>>,
    phrases: Option<HashMap<String, Vec<PhraseVariant>>>,
    device: Device,
    /// `hidden_size` des BERT-Modells; der Kopf nimmt `2 * hidden_size` Merkmale.
    hidden_size: usize,
    /// Maximale BERT-Sequenzlänge (`bert.max_position_embeddings`).
    max_positions: usize,
}

impl HomoSolver {
    /// Lädt BERT, Kopf, Vokabular und Homograph-Wörterbuch aus `dir`.
    ///
    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn eine Datei oder ein Gewicht fehlt, die BERT-
    /// Konfiguration unbekannt ist oder das Wörterbuch nicht eine der unterstützten
    /// Wortzahlen enthält.
    pub(crate) fn load(
        dir: &Path,
        device: &Device,
        bert_config: &BertConfig,
        tokenizer_config: &TokenizerConfig,
    ) -> Result<Self> {
        let config = BertCandleConfig {
            vocab_size: bert_config.vocab_size,
            hidden_size: bert_config.hidden_size,
            num_hidden_layers: bert_config.num_hidden_layers,
            num_attention_heads: bert_config.num_attention_heads,
            intermediate_size: bert_config.intermediate_size,
            hidden_act: match bert_config.hidden_act.as_str() {
                "gelu" => HiddenAct::Gelu,
                "gelu_approximate" => HiddenAct::GeluApproximate,
                "relu" => HiddenAct::Relu,
                other => {
                    return Err(Error::model_msg(format!(
                        "unbekannte BERT-Aktivierung {other}"
                    )));
                }
            },
            hidden_dropout_prob: bert_config.hidden_dropout_prob,
            max_position_embeddings: bert_config.max_position_embeddings,
            type_vocab_size: bert_config.type_vocab_size,
            initializer_range: bert_config.initializer_range,
            layer_norm_eps: bert_config.layer_norm_eps,
            pad_token_id: bert_config.pad_token_id,
            position_embedding_type: Default::default(),
            use_cache: bert_config.use_cache,
            classifier_dropout: bert_config.classifier_dropout,
            model_type: bert_config.model_type.clone(),
        };
        let path = dir.join("homosolver.safetensors");
        let weights = std::fs::read(&path).map_err(io_at(path.clone()))?;
        let vb = VarBuilder::from_buffered_safetensors(weights, DType::F32, device)
            .map_err(|e| Error::model(path.display().to_string(), e))?;
        let bert = BertModel::load(vb.pp("bert"), &config)
            .map_err(|e| Error::model(path.display().to_string(), e))?;
        let head_in = 2 * bert_config.hidden_size;
        let head0 = candle_nn::linear(head_in, HOMO_HEAD_HIDDEN, vb.pp("homo_clf.0"))
            .map_err(|e| Error::model(format!("{}: homo_clf.0", path.display()), e))?;
        let head1 = candle_nn::linear(HOMO_HEAD_HIDDEN, 1, vb.pp("homo_clf.3"))
            .map_err(|e| Error::model(format!("{}: homo_clf.3", path.display()), e))?;
        drop(vb);

        let dict_path = dir.join("homodict.json");
        let dict_text = std::fs::read_to_string(&dict_path).map_err(io_at(dict_path))?;
        let mut homodict: HashMap<String, Vec<String>> =
            serde_json::from_str(&dict_text).map_err(|e| Error::model("homodict.json", e))?;
        if !HOMODICT_WORD_COUNTS.contains(&homodict.len()) {
            return Err(Error::model_msg(format!(
                "homodict.json: {} Wörter, erwartet {} oder {}",
                homodict.len(),
                HOMODICT_WORD_COUNTS[0],
                HOMODICT_WORD_COUNTS[1]
            )));
        }
        // Der Index aus dem Modell zeigt in die sortierte Reihenfolge der Varianten.
        // Sortieren wir einmal hier, nicht bei jedem Treffer.
        for variants in homodict.values_mut() {
            variants.sort();
        }
        let phrases = if homodict.len() == V5_6_HOMODICT_WORD_COUNT {
            let path = dir.join("phrases.json");
            let text = std::fs::read_to_string(&path).map_err(io_at(path))?;
            let mut phrases: HashMap<String, Vec<PhraseVariant>> =
                serde_json::from_str(&text).map_err(|e| Error::model("phrases.json", e))?;
            for variants in phrases.values_mut() {
                for variant in variants.iter_mut() {
                    if !variant.variant.contains('+') {
                        return Err(Error::model_msg(format!(
                            "phrases.json: Variante {:?} ohne '+'",
                            variant.variant
                        )));
                    }
                    for phrase in &mut variant.phrases {
                        *phrase = phrase.to_lowercase();
                    }
                }
            }
            Some(
                phrases
                    .into_iter()
                    .map(|(word, variants)| (word.to_lowercase(), variants))
                    .collect(),
            )
        } else {
            None
        };
        let tokenizer = BertTokenizer::load(dir, tokenizer_config.clone(), bert_config.vocab_size)?;
        Ok(Self {
            bert,
            head0,
            head1,
            tokenizer,
            homodict,
            phrases,
            device: device.clone(),
            hidden_size: bert_config.hidden_size,
            max_positions: bert_config.max_position_embeddings,
        })
    }

    /// Setzt Betonung und `ё` für Homographen im Satz.
    ///
    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn BERT oder der Kopf fehlschlägt ([`Error::Pipeline`])
    /// oder das Vokabular die Homograph-Marker nicht enthält ([`Error::Model`]).
    pub(crate) fn solve(&self, sentence: &[char], options: AccentOptions) -> Result<Vec<char>> {
        if !(options.put_stress || options.put_yo) {
            return Ok(sentence.to_vec());
        }
        let matches = self.find_matches(sentence);
        if matches.is_empty() {
            return Ok(sentence.to_vec());
        }

        enum Outcome {
            Phrase(String),
            Neural(usize),
        }
        let mut outcomes: Vec<(&Found, Outcome)> = Vec::new();
        let mut ids_batch = Vec::new();
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        for found in &matches {
            let key = found.word.iter().collect::<String>().to_lowercase();
            let raw_mark = self
                .phrases
                .as_ref()
                .map(|_| build_marked_v56(sentence, found));
            if let Some(prediction) = raw_mark
                .as_deref()
                .and_then(|mark| self.phrase_prediction(&key, mark))
            {
                outcomes.push((found, Outcome::Phrase(prediction)));
                continue;
            }
            if !self.homodict.contains_key(&key) {
                continue;
            }
            let (ids, start, end) = self.encode_marked(sentence, found)?;
            let index = ids_batch.len();
            ids_batch.push(ids);
            starts.push(start);
            ends.push(end);
            outcomes.push((found, Outcome::Neural(index)));
        }
        let predictions: Vec<u32> = if ids_batch.is_empty() {
            Vec::new()
        } else {
            self.predict(&ids_batch, &starts, &ends, self.max_positions.max(1))?
        };

        let mut result = sentence.to_vec();
        let mut offset: i32 = 0;
        for (found, outcome) in outcomes {
            let replacement = match outcome {
                Outcome::Phrase(variant) => self.variant_replacement(found, &variant, options)?,
                Outcome::Neural(index) => {
                    let Some(&pred) = predictions.get(index) else {
                        continue;
                    };
                    let pred = self.context_override(sentence, found).unwrap_or(pred);
                    let key = found.word.iter().collect::<String>().to_lowercase();
                    let Some(variant) = self
                        .homodict
                        .get(&key)
                        .and_then(|variants| variants.get(pred as usize))
                    else {
                        continue;
                    };
                    self.variant_replacement(found, variant, options)?
                }
            };
            let Some(replacement) = replacement else {
                continue;
            };
            let start = found.start as i32 + offset;
            let end = found.end as i32 + offset;
            offset = splice_replacement(&mut result, start, end, replacement, offset);
        }
        Ok(result)
    }

    /// Kontextregeln für Homographen, deren Klassifikator das entscheidende
    /// Nachbarwort nicht zuverlässig sieht.
    ///
    /// - `двери`: nach `в`/`на`/`о`/`при` ist die Endbetonung `двер+и`
    ///   orthoepisch die Form des Präpositivs; `дв+ери` gilt in Genitiv/Dativ.
    /// - `права`: nach einer Kopula (`был`, `была`, `было`, `были`) ist die
    ///   Kurzform des Adjektivs `прав+а` gemeint, nicht das Nomen `пр+ава`.
    /// - `стены`: vor einer Kopula innerhalb der nächsten drei Wörter ist der
    ///   Nominativ Plural `ст+ены` gemeint, nicht der Genitiv Singular `стен+ы`.
    fn context_override(&self, sentence: &[char], found: &Found) -> Option<u32> {
        let key = found.word.iter().collect::<String>().to_lowercase();
        match key.as_str() {
            "двери" => {
                let previous = previous_word(sentence, found.start)?;
                let previous = lower_word(&previous);
                if matches!(
                    previous.as_str(),
                    "в" | "во" | "на" | "о" | "об" | "обо" | "при"
                ) {
                    self.variant_index("двери", "двер+и")
                } else {
                    None
                }
            }
            "права" => {
                let context = previous_words(sentence, found.start, 2);
                if context.iter().any(|word| is_copula(word)) {
                    self.variant_index("права", "прав+а")
                } else {
                    None
                }
            }
            "стены" => {
                let context = next_words(sentence, found.end, 3);
                if context.iter().any(|word| is_copula(word)) {
                    self.variant_index("стены", "ст+ены")
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Index der Variante `variant` im sortierten Wörterbucheintrag `key`.
    fn variant_index(&self, key: &str, variant: &str) -> Option<u32> {
        self.homodict
            .get(key)?
            .iter()
            .position(|candidate| candidate == variant)
            .and_then(|index| u32::try_from(index).ok())
    }

    /// Ersatz für `found` nach Variante `pred` seines Wörterbucheintrags.
    /// `None`, wenn die Variante oder ihre Betonungsmarke fehlt.
    ///
    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn die Variante ohne `+` nicht genauso viele
    /// Zeichen hat wie das Wort im Satz. Eine stillschweigend gekürzte Ersetzung
    /// würde die Spannen der folgenden Treffer verschieben.
    fn variant_replacement(
        &self,
        found: &Found,
        variant: &str,
        options: AccentOptions,
    ) -> Result<Option<Vec<char>>> {
        let AccentOptions {
            put_stress,
            put_yo,
            stress_single_vowel,
        } = options;
        let mut word_pred: Vec<char> = if put_yo {
            variant.chars().collect()
        } else {
            variant
                .chars()
                .map(|ch| if ch == 'ё' { 'е' } else { ch })
                .collect()
        };
        let n_vowels = word_pred
            .iter()
            .filter(|ch| crate::text::accentor::is_vowel(**ch))
            .count();
        let Some(stress_idx) = word_pred.iter().position(|ch| *ch == '+') else {
            return Ok(None);
        };
        word_pred.retain(|ch| *ch != '+');
        let mut replacement = with_case(&found.word, &word_pred, variant)?;
        let insert_stress =
            (n_vowels > 1 || stress_single_vowel) && put_stress && stress_idx <= replacement.len();
        if insert_stress {
            replacement.insert(stress_idx, '+');
        }
        Ok(Some(replacement))
    }

    /// Logits für alle Homographen eines Satzes, `None` ohne Treffer.
    ///
    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn BERT oder der Kopf fehlschlägt ([`Error::Pipeline`])
    /// oder das Vokabular die Homograph-Marker nicht enthält ([`Error::Model`]).
    #[cfg(feature = "test-util")]
    pub(crate) fn logits(&self, sentence: &[char]) -> Result<Option<Tensor>> {
        let matches = self.find_matches(sentence);
        if matches.is_empty() {
            return Ok(None);
        }
        let (ids_batch, starts, ends) = self.batch(sentence, &matches)?;
        self.forward(&ids_batch, &starts, &ends).map(Some)
    }

    fn marked_text(&self, sentence: &[char], found: &Found) -> String {
        if self.phrases.is_some() {
            build_marked_v56(sentence, found)
        } else {
            build_marked(sentence, found).into_iter().collect()
        }
    }

    fn encode_marked(&self, sentence: &[char], found: &Found) -> Result<(Vec<u32>, usize, usize)> {
        let mark = self.marked_text(sentence, found);
        let ids = self.tokenizer.encode(&mark);
        let ids = if ids.len() <= self.max_positions {
            ids
        } else {
            self.windowed_ids(sentence, found)?
        };
        let start = ids
            .iter()
            .position(|id| *id == self.tokenizer.config().homo_start_id)
            .ok_or_else(|| Error::model_msg("HOMO-Startmarker fehlt"))?;
        let end = ids
            .iter()
            .position(|id| *id == self.tokenizer.config().homo_end_id)
            .ok_or_else(|| Error::model_msg("HOMO-Endmarker fehlt"))?;
        Ok((ids, start, end))
    }

    /// Baut ein Fenster um `found`, dessen BERT-Sequenz in
    /// `max_position_embeddings` passt. Kurze Texte nehmen weiterhin den
    /// unveränderten Pfad in [`Self::encode_marked`].
    fn windowed_ids(&self, sentence: &[char], found: &Found) -> Result<Vec<u32>> {
        let mut radius = self.max_positions.max(1);
        loop {
            let left = found.start.saturating_sub(radius);
            let right = found.end.saturating_add(radius).min(sentence.len());
            let offset = found.start - left;
            let window = Found {
                start: offset,
                end: offset + found.word.len(),
                word: found.word.clone(),
            };
            let mark = self.marked_text(&sentence[left..right], &window);
            let ids = self.tokenizer.encode(&mark);
            if ids.len() <= self.max_positions {
                return Ok(ids);
            }
            if radius == 0 {
                return Err(Error::model_msg(format!(
                    "HOMO-Fenster überschreitet max_position_embeddings {}",
                    self.max_positions
                )));
            }
            radius /= 2;
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    fn batch(&self, sentence: &[char], matches: &[Found]) -> Result<Batch> {
        let mut ids_batch = Vec::with_capacity(matches.len());
        let mut starts = Vec::with_capacity(matches.len());
        let mut ends = Vec::with_capacity(matches.len());
        for found in matches {
            let (ids, start, end) = self.encode_marked(sentence, found)?;
            ids_batch.push(ids);
            starts.push(start);
            ends.push(end);
        }
        Ok((ids_batch, starts, ends))
    }

    /// Wendet die integrierten Phrasenregeln (`phrases.json`) auf `raw_mark` an.
    ///
    /// Reihenfolge und Boundary-Prüfung entsprechen `HomoSolver._predict_with_pattern`:
    /// Varianten und ihre Alternativen werden von links nach rechts versucht; vor und
    /// nach der Phrase darf kein kyrillischer Buchstabe und kein Bindestrich stehen.
    fn phrase_prediction(&self, word_lower: &str, raw_mark: &str) -> Option<String> {
        let variants = self.phrases.as_ref()?.get(word_lower)?;
        let text = raw_mark.to_lowercase();
        for (start, _) in text.char_indices() {
            if let Some(previous) = text[..start].chars().next_back()
                && is_phrase_boundary_char(previous)
            {
                continue;
            }
            for variant in variants {
                for phrase in &variant.phrases {
                    if !text[start..].starts_with(phrase.as_str()) {
                        continue;
                    }
                    let end = start + phrase.len();
                    if text[end..]
                        .chars()
                        .next()
                        .is_some_and(is_phrase_boundary_char)
                    {
                        continue;
                    }
                    return Some(variant.variant.clone());
                }
            }
        }
        None
    }

    /// `(?=.*[а-яё])[а-яё+]+` mit IGNORECASE als Zeichenschleife.
    fn find_matches(&self, sentence: &[char]) -> Vec<Found> {
        // Der Vorausblick `(?=.*[а-яё])` gilt, wenn ein kyrillisches Zeichen ab `start`
        // folgt. Das ist genau dann der Fall, wenn das letzte solche Zeichen ab `start`
        // liegt. Den Index berechnen wir einmal, statt den Rest des Satzes zu scannen.
        let last_cyrillic = sentence.iter().rposition(|ch| is_cyrillic(*ch));
        let mut found = Vec::new();
        let mut i = 0;
        while i < sentence.len() {
            if !is_pattern_char(sentence[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < sentence.len() && is_pattern_char(sentence[i]) {
                i += 1;
            }
            let end = i;
            if !last_cyrillic.is_some_and(|last| last >= start) {
                continue;
            }
            let word = sentence[start..end].to_vec();
            let key = word.iter().collect::<String>().to_lowercase();
            let in_homodict = self.homodict.contains_key(&key);
            let in_phrases = self
                .phrases
                .as_ref()
                .is_some_and(|phrases| phrases.contains_key(&key));
            if in_homodict || in_phrases {
                found.push(Found { start, end, word });
            }
        }
        found
    }

    /// Klassifiziert alle Zeilen in Sub-Batches mit höchstens `budget` Tokens
    /// (`rows * max_len`). Passt der ganze Batch in das Budget, bleibt es bei
    /// einem einzigen `forward`-Aufruf und derselben Rundung wie zuvor.
    fn predict(
        &self,
        ids_batch: &[Vec<u32>],
        starts: &[usize],
        ends: &[usize],
        budget: usize,
    ) -> Result<Vec<u32>> {
        let lengths: Vec<usize> = ids_batch.iter().map(Vec::len).collect();
        let mut predictions = Vec::with_capacity(ids_batch.len());
        for range in batch_ranges(&lengths, budget) {
            let logits = self.forward(
                &ids_batch[range.clone()],
                &starts[range.clone()],
                &ends[range],
            )?;
            let probs = candle_nn::ops::sigmoid(&logits).map_err(stage("homosolver"))?;
            predictions.extend(
                values(&probs)?
                    .into_iter()
                    .map(|value| value.round_ties_even() as u32),
            );
        }
        Ok(predictions)
    }

    /// Führt BERT und den kleinen Kopf für alle Zeilen des Batches in einem Durchlauf aus.
    fn forward(&self, ids_batch: &[Vec<u32>], starts: &[usize], ends: &[usize]) -> Result<Tensor> {
        let batch = ids_batch.len();
        let max_len = ids_batch.iter().map(Vec::len).max().unwrap_or(0);
        let pad_token_id = self.tokenizer.config().pad_token_id;
        let mut flat = vec![pad_token_id; batch * max_len];
        for (row, ids) in ids_batch.iter().enumerate() {
            flat[row * max_len..row * max_len + ids.len()].copy_from_slice(ids);
        }
        let device = &self.device;
        let input_ids =
            Tensor::from_vec(flat, (batch, max_len), device).map_err(stage("homosolver"))?;
        let token_types =
            Tensor::zeros((batch, max_len), DType::U32, device).map_err(stage("homosolver"))?;
        // Maskiert die Pad-Positionen, damit kurze Zeilen nicht auf ihr Padding achten.
        let mut attention = vec![0u32; batch * max_len];
        for (row, ids) in ids_batch.iter().enumerate() {
            attention[row * max_len..row * max_len + ids.len()].fill(1);
        }
        let attention_mask =
            Tensor::from_vec(attention, (batch, max_len), device).map_err(stage("homosolver"))?;
        let hidden = self
            .bert
            .forward(&input_ids, &token_types, Some(&attention_mask))
            .map_err(stage("bert"))?;

        // Je Zeile eine Gewichtsmatrix (2, max_len): Zeile 0 wählt das Marker-Token,
        // Zeile 1 mittelt die Wortspanne. Ein Matmul ergibt `[marker ; wort]` für alle
        // Zeilen zugleich. Ohne Wortspanne bleibt die Mittelzeile null.
        let mut weights = vec![0f32; batch * 2 * max_len];
        for row in 0..batch {
            let base = row * 2 * max_len;
            let marker_slot = base + starts[row];
            *weights
                .get_mut(marker_slot)
                .ok_or_else(|| Error::Pipeline {
                    stage: "homosolver",
                    source: candle_core::Error::Msg(format!(
                        "HOMO-Startmarker {} außerhalb der Sequenz {max_len}",
                        starts[row]
                    )),
                })? = 1.0;
            let count = ends[row].saturating_sub(starts[row] + 1);
            if count > 0 {
                let share = 1.0 / count as f32;
                for position in starts[row] + 1..starts[row] + 1 + count {
                    let slot = base + max_len + position;
                    *weights.get_mut(slot).ok_or_else(|| Error::Pipeline {
                        stage: "homosolver",
                        source: candle_core::Error::Msg(format!(
                            "HOMO-Wortspanne {position} außerhalb der Sequenz {max_len}"
                        )),
                    })? = share;
                }
            }
        }
        let weights =
            Tensor::from_vec(weights, (batch, 2, max_len), device).map_err(stage("homosolver"))?;
        let pooled = weights.matmul(&hidden).map_err(stage("homosolver"))?;
        let features = pooled
            .reshape((batch, 2 * self.hidden_size))
            .map_err(stage("homosolver"))?;
        self.head0
            .forward(&features)
            .and_then(|hidden| hidden.relu())
            .and_then(|hidden| self.head1.forward(&hidden))
            .map_err(stage("homo_clf"))
    }
}

#[cfg(any(test, feature = "test-util"))]
type Batch = (Vec<Vec<u32>>, Vec<usize>, Vec<usize>);

/// Teilt Zeilen in zusammenhängende Sub-Batches, deren `rows * max_len` das
/// Budget nicht überschreitet. Eine einzelne Zeile bleibt immer ein Batch.
fn batch_ranges(lengths: &[usize], budget: usize) -> Vec<std::ops::Range<usize>> {
    if lengths.is_empty() {
        return Vec::new();
    }
    let budget = budget.max(1);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < lengths.len() {
        let mut end = start + 1;
        let mut max_len = lengths[start];
        while end < lengths.len() {
            let candidate_max = max_len.max(lengths[end]);
            let rows = end - start + 1;
            if rows.saturating_mul(candidate_max) > budget {
                break;
            }
            max_len = candidate_max;
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

struct Found {
    start: usize,
    end: usize,
    word: Vec<char>,
}

fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    tensor
        .flatten_all()
        .and_then(|tensor| tensor.to_vec1::<f32>())
        .map_err(stage("homosolver"))
}

/// Überträgt die Groß-/Kleinschreibung von `original` auf die Wörterbuchvariante
/// ohne `+`. Beide müssen gleich lang sein; sonst würde `zip` die Ersetzung
/// stillschweigend kürzen.
fn with_case(original: &[char], predicted: &[char], variant: &str) -> Result<Vec<char>> {
    if original.len() != predicted.len() {
        return Err(Error::model_msg(format!(
            "homodict.json: Variante {variant:?} hat {} Zeichen, das Wort {:?} aber {}",
            predicted.len(),
            original.iter().collect::<String>(),
            original.len()
        )));
    }
    Ok(original
        .iter()
        .zip(predicted)
        .map(|(original, predicted)| {
            if original.is_lowercase() {
                predicted.to_lowercase().next().unwrap_or(*predicted)
            } else {
                predicted.to_uppercase().next().unwrap_or(*predicted)
            }
        })
        .collect())
}

/// Ersetzt `start..end` in `result` und gibt den um die tatsächliche Längendifferenz
/// verschobenen Offset zurück. Liegt die Spanne außerhalb, bleibt alles unverändert.
fn splice_replacement(
    result: &mut Vec<char>,
    start: i32,
    end: i32,
    replacement: Vec<char>,
    offset: i32,
) -> i32 {
    let delta = replacement.len() as i32 - (end - start);
    if start >= 0 && (end as usize) <= result.len() {
        result.splice(start as usize..end as usize, replacement);
        offset + delta
    } else {
        offset
    }
}

/// Das Wort direkt vor `start` mit seinem Startindex; `None`, wenn ein
/// Satzzeichen oder der Satzanfang davor liegt.
fn previous_word_span(sentence: &[char], start: usize) -> Option<(usize, Vec<char>)> {
    let mut end = start;
    while end > 0 && sentence[end - 1].is_whitespace() {
        end -= 1;
    }
    let mut begin = end;
    while begin > 0 && is_pattern_char(sentence[begin - 1]) {
        begin -= 1;
    }
    (begin < end).then(|| (begin, sentence[begin..end].to_vec()))
}

/// Das Wort direkt vor `start`, ohne dazwischenliegende Leerzeichen.
fn previous_word(sentence: &[char], start: usize) -> Option<Vec<char>> {
    previous_word_span(sentence, start).map(|(_, word)| word)
}

/// Bis zu `count` Wörter vor `start`, entfernteste zuletzt.
fn previous_words(sentence: &[char], start: usize, count: usize) -> Vec<String> {
    let mut cursor = start;
    let mut words = Vec::with_capacity(count);
    for _ in 0..count {
        let Some((begin, word)) = previous_word_span(sentence, cursor) else {
            break;
        };
        words.push(lower_word(&word));
        cursor = begin;
    }
    words
}

/// Bis zu `count` Wörter nach `end`, nächstes zuerst.
fn next_words(sentence: &[char], end: usize, count: usize) -> Vec<String> {
    let mut cursor = end;
    let mut words = Vec::with_capacity(count);
    for _ in 0..count {
        let mut begin = cursor;
        while begin < sentence.len() && sentence[begin].is_whitespace() {
            begin += 1;
        }
        let mut word_end = begin;
        while word_end < sentence.len() && is_pattern_char(sentence[word_end]) {
            word_end += 1;
        }
        if begin == word_end {
            break;
        }
        words.push(lower_word(&sentence[begin..word_end]));
        cursor = word_end;
    }
    words
}

fn lower_word(word: &[char]) -> String {
    word.iter()
        .map(|ch| ch.to_lowercase().next().unwrap_or(*ch))
        .collect()
}

fn is_copula(word: &str) -> bool {
    matches!(word, "был" | "была" | "было" | "были")
}

fn build_marked(sentence: &[char], found: &Found) -> Vec<char> {
    let mut mark = Vec::with_capacity(sentence.len() + 20);
    mark.extend_from_slice(&sentence[..found.start]);
    mark.extend(" [HOMO] ".chars());
    mark.extend_from_slice(&found.word);
    mark.extend(" [/HOMO] ".chars());
    mark.extend_from_slice(&sentence[found.end..]);
    mark
}

/// `_find_and_tag_homos` für `v5_6_ru`: gereinigter 300-Zeichen-Kontext um das Wort.
fn build_marked_v56(sentence: &[char], found: &Found) -> String {
    let prefix: String = sentence[..found.start].iter().collect();
    let suffix: String = sentence[found.end..].iter().collect();
    let prefix = clean_context_text(&prefix, true);
    let suffix = clean_context_text(&suffix, false);
    let prefix: String = prefix
        .chars()
        .rev()
        .take(CONTEXT_WINDOW_HALF)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let suffix: String = suffix.chars().take(CONTEXT_WINDOW_HALF).collect();
    let word_lower = found.word.iter().collect::<String>().to_lowercase();
    format!("{prefix} [HOMO] {word_lower} [/HOMO] {suffix}")
        .trim()
        .to_string()
}

fn is_phrase_boundary_char(ch: char) -> bool {
    matches!(ch, 'а'..='я' | 'ё' | '-')
}

/// `HomoSolver._clean_text` für das Homograph-Kontextfenster.
fn clean_context_text(text: &str, is_start: bool) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut filtered = String::with_capacity(text.len());
    for ch in text.chars() {
        let keep = ch.is_ascii_alphanumeric()
            || matches!(ch, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё')
            || ch.is_whitespace()
            || matches!(ch, '.' | '!' | '?' | ',' | '-');
        if keep {
            filtered.push(ch);
        }
    }
    let collapsed = collapse_whitespace(&filtered);
    let dashes = collapse_dashes(&collapsed);
    let punct = collapse_repeated_punctuation(&dashes);
    let commas = collapse_commas(&punct);
    let tightened = remove_space_before_punctuation(&commas);
    let punct = collapse_repeated_punctuation(&tightened);
    let commas = collapse_commas(&punct);
    let spaced = add_space_after_punctuation(&commas);
    let cleaned = collapse_whitespace(&spaced);
    let cleaned = cleaned.trim();
    if is_start {
        let stripped = cleaned.trim_start_matches([' ', '.', ',', '!', '?', '-']);
        let mut chars = stripped.chars();
        let Some(first) = chars.next() else {
            return String::new();
        };
        let mut out = first.to_uppercase().collect::<String>();
        out.push_str(&chars.as_str().to_lowercase());
        out
    } else {
        let mut chars = cleaned.chars();
        let Some(first) = chars.next() else {
            return String::new();
        };
        let mut out = String::with_capacity(cleaned.len() + 1);
        out.push(first);
        out.push_str(&chars.as_str().to_lowercase());
        if !out.ends_with('.') && !out.ends_with('!') && !out.ends_with('?') {
            out.push('.');
        }
        out
    }
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_whitespace = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !in_whitespace {
                out.push(' ');
                in_whitespace = true;
            }
        } else {
            out.push(ch);
            in_whitespace = false;
        }
    }
    out
}

fn collapse_dashes(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == '-' {
            let start = index;
            while index < chars.len() && chars[index] == '-' {
                index += 1;
            }
            if index - start >= 2 {
                out.push_str(" - ");
            } else {
                out.push('-');
            }
        } else {
            out.push(chars[index]);
            index += 1;
        }
    }
    out
}

fn collapse_repeated_punctuation(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        out.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            while index + 1 < chars.len() && chars[index + 1] == ch {
                index += 1;
            }
        }
        index += 1;
    }
    out
}

fn collapse_commas(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut previous_comma = false;
    for ch in text.chars() {
        if ch == ',' {
            if !previous_comma {
                out.push(',');
            }
            previous_comma = true;
        } else {
            out.push(ch);
            previous_comma = false;
        }
    }
    out
}

fn remove_space_before_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, '.' | ',' | '!' | '?') {
            while out.ends_with(' ') {
                out.pop();
            }
        }
        out.push(ch);
    }
    out
}

fn add_space_after_punctuation(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + chars.len() / 8);
    for (index, &ch) in chars.iter().enumerate() {
        out.push(ch);
        if matches!(ch, '.' | ',' | '!' | '?')
            && chars
                .get(index + 1)
                .is_some_and(|next| !next.is_whitespace())
        {
            out.push(' ');
        }
    }
    out
}

fn is_pattern_char(ch: char) -> bool {
    matches!(ch, 'а'..='я' | 'ё' | '+' | 'А'..='Я' | 'Ё')
}

/// Kyrillische Buchstaben in beiden Groß-/Kleinschreibungen.
fn is_cyrillic(ch: char) -> bool {
    matches!(ch, 'а'..='я' | 'ё' | 'А'..='Я' | 'Ё')
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Deserialize)]
    struct ModelConfig {
        bert: BertConfig,
        tokenizer: TokenizerConfig,
    }

    fn load_solver() -> Option<HomoSolver> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v5-ru");
        if !dir.join("homosolver.safetensors").is_file() {
            if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
                panic!(
                    "SILERO_REQUIRE_GOLDEN gesetzt, aber {} fehlt",
                    dir.display()
                );
            }
            eprintln!(
                "SKIP: {} fehlt; Homosolver-Tests übersprungen",
                dir.display()
            );
            return None;
        }
        let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json lesbar");
        let config: ModelConfig = serde_json::from_str(&text).expect("config.json gültig");
        Some(
            HomoSolver::load(&dir, &Device::Cpu, &config.bert, &config.tokenizer)
                .expect("HomoSolver lädt"),
        )
    }

    fn marked_row(solver: &HomoSolver, text: &str) -> (Vec<u32>, usize, usize) {
        let sentence: Vec<char> = text.chars().collect();
        let matches = solver.find_matches(&sentence);
        assert_eq!(
            matches.len(),
            1,
            "{text:?} muss genau einen Homographen haben"
        );
        let (mut ids, starts, ends) = solver.batch(&sentence, &matches).expect("Batch");
        (ids.remove(0), starts[0], ends[0])
    }

    #[test]
    fn batch_ranges_cap_rows_times_max_len() {
        assert_eq!(batch_ranges(&[4, 4, 4, 4], 16), vec![0..4]);
        assert_eq!(batch_ranges(&[4, 4, 4, 4], 8), vec![0..2, 2..4]);
        assert_eq!(batch_ranges(&[4, 4, 4, 4], 4), vec![0..1, 1..2, 2..3, 3..4]);
        assert_eq!(batch_ranges(&[10, 4], 5), vec![0..1, 1..2]);
        assert!(batch_ranges(&[], 8).is_empty());
    }

    #[test]
    fn small_batches_stay_single_and_split_predictions_match() {
        let Some(solver) = load_solver() else {
            return;
        };
        let (short_ids, short_start, short_end) = marked_row(&solver, "Замок лежит рядом.");
        let (long_ids, long_start, long_end) = marked_row(&solver, "Антитела защищают организм.");
        let ids = vec![short_ids, long_ids];
        let starts = vec![short_start, long_start];
        let ends = vec![short_end, long_end];
        let lengths: Vec<usize> = ids.iter().map(Vec::len).collect();
        assert_eq!(
            batch_ranges(&lengths, solver.max_positions),
            vec![0..2],
            "kleiner Batch muss ein einziger forward-Aufruf bleiben"
        );

        let single = solver
            .predict(&ids, &starts, &ends, usize::MAX)
            .expect("Einzelbatch");
        assert_eq!(single.len(), ids.len());
        let split_budget = lengths.iter().copied().max().unwrap_or(1);
        assert_eq!(
            batch_ranges(&lengths, split_budget),
            vec![0..1, 1..2],
            "Test braucht getrennte Sub-Batches"
        );
        let split = solver
            .predict(&ids, &starts, &ends, split_budget)
            .expect("Sub-Batches");
        assert_eq!(
            split, single,
            "Sub-Batches müssen dieselben Varianten wählen"
        );
    }

    /// `forward` akzeptiert beliebige Zeilen. Ohne Maske nimmt eine kurze Zeile ihre
    /// Pad-Tokens an der Attention teil; ihre Logits hängen dann von der längsten
    /// Zeile im Batch ab. Die Maske muss diese Abhängigkeit entfernen.
    #[test]
    fn padded_rows_match_single_rows() {
        let Some(solver) = load_solver() else {
            return;
        };
        let (short_ids, short_start, short_end) = marked_row(&solver, "Замок лежит рядом.");
        let (long_ids, long_start, long_end) = marked_row(&solver, "Антитела защищают организм.");
        assert_ne!(
            short_ids.len(),
            long_ids.len(),
            "der Test braucht Zeilen mit ungleicher Länge"
        );
        let ids = vec![short_ids, long_ids];
        let starts = vec![short_start, long_start];
        let ends = vec![short_end, long_end];
        let batched = values(&solver.forward(&ids, &starts, &ends).expect("Batch-Logits"))
            .expect("Logits lesbar");
        for row in 0..ids.len() {
            let single = values(
                &solver
                    .forward(
                        std::slice::from_ref(&ids[row]),
                        std::slice::from_ref(&starts[row]),
                        std::slice::from_ref(&ends[row]),
                    )
                    .expect("Einzel-Logits"),
            )
            .expect("Logits lesbar");
            let diff = (batched[row] - single[0]).abs();
            assert!(
                diff <= 1e-5,
                "Zeile {row}: Batch {} vs. Einzel {} (Δ {diff})",
                batched[row],
                single[0]
            );
        }
    }

    #[test]
    fn russian_context_homographs_select_copula_reading() {
        let Some(solver) = load_solver() else {
            return;
        };
        for (text, word, expected) in [
            ("Она была совершенно права в этом споре.", "права", "прав+а"),
            ("Стены старого дома были белыми.", "стены", "ст+ены"),
        ] {
            let sentence: Vec<char> = text.chars().collect();
            let found = solver
                .find_matches(&sentence)
                .into_iter()
                .find(|found| lower_word(&found.word) == word)
                .expect("Homograph im Satz");
            let index = solver
                .context_override(&sentence, &found)
                .expect("Kontextregel greift");
            assert_eq!(solver.homodict[word][index as usize], expected, "{text:?}");
        }
    }

    #[test]
    fn russian_context_homographs_keep_the_classifier_without_copula() {
        let Some(solver) = load_solver() else {
            return;
        };
        for (text, word) in [
            ("Она получила права в этом году.", "права"),
            ("Стены старого дома стоят.", "стены"),
        ] {
            let sentence: Vec<char> = text.chars().collect();
            let found = solver
                .find_matches(&sentence)
                .into_iter()
                .find(|found| lower_word(&found.word) == word)
                .expect("Homograph im Satz");
            assert!(
                solver.context_override(&sentence, &found).is_none(),
                "{text:?} darf nicht überschrieben werden"
            );
        }
    }

    #[test]
    fn mismatched_variant_is_an_error() {
        let Some(mut solver) = load_solver() else {
            return;
        };
        // Beide Varianten sind ein Zeichen zu lang; der Klassifikator darf wählen,
        // welche er will.
        solver.homodict.insert(
            "замок".to_string(),
            vec!["зам+окк".to_string(), "з+амокк".to_string()],
        );
        let sentence: Vec<char> = "Замок лежит рядом.".chars().collect();
        let error = solver
            .solve(&sentence, AccentOptions::default())
            .expect_err("eine gekürzte Variante muss ein Fehler sein");
        let message = error.to_string();
        assert!(
            message.contains("Замок"),
            "Meldung nennt das Wort: {message}"
        );
        assert!(
            message.contains("амокк"),
            "Meldung nennt die Variante: {message}"
        );
    }

    #[test]
    fn long_sentence_windows_the_bert_input_within_position_limit() {
        let Some(solver) = load_solver() else {
            return;
        };
        let mut text = "а ".repeat(solver.max_positions + 50);
        text.push_str("Замок лежит рядом.");
        let sentence: Vec<char> = text.chars().collect();
        let matches = solver.find_matches(&sentence);
        assert_eq!(matches.len(), 1, "genau ein Homograph erwartet");
        let (ids, start, end) = solver
            .encode_marked(&sentence, &matches[0])
            .expect("Fensterkodierung");
        assert!(
            ids.len() <= solver.max_positions,
            "BERT-Sequenz {} > {}",
            ids.len(),
            solver.max_positions
        );
        assert!(start < end);
        let solved = solver
            .solve(&sentence, AccentOptions::default())
            .expect("langer Satz wird gelöst")
            .into_iter()
            .collect::<String>()
            .to_lowercase();
        assert!(
            solved.contains("з+амок") || solved.contains("зам+ок"),
            "Homograph nicht betont: {solved:?}"
        );
    }

    #[test]
    fn v5_6_context_cleaning_matches_python() {
        for (text, is_start, expected) in [
            ("привет, как ", true, "Привет, как"),
            (
                " замечательный день, и мы идём!!  в  парк...",
                false,
                "замечательный день, и мы идём! в парк.",
            ),
            ("...!!?? ,, -- привет", true, "Привет"),
            ("конец", false, "конец."),
            ("", true, ""),
        ] {
            assert_eq!(
                clean_context_text(text, is_start),
                expected,
                "{text:?} is_start={is_start}"
            );
        }
    }

    #[test]
    fn splice_advances_by_real_delta() {
        let mut result: Vec<char> = "abcdef".chars().collect();
        let offset = splice_replacement(&mut result, 1, 5, vec!['X'], 0);
        assert_eq!(result.iter().collect::<String>(), "aXf");
        assert_eq!(offset, -3, "der Offset folgt der tatsächlichen Länge");

        let offset = splice_replacement(&mut result, 1, 2, vec!['Y', '+', 'Z'], offset);
        assert_eq!(result.iter().collect::<String>(), "aY+Zf");
        assert_eq!(offset, -1);
    }
}
