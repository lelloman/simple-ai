//! Typed semantic decisions. These are distinct from three-way NLI scores.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

pub const DECISION_MODEL: &str = "autotrust/JEV-9B";
pub const DECISION_REVISION: &str = "4ab5dfb9331c4eb3a212742e1a1aa5446c1fda35";
pub const DECISION_BODY_LIMIT: usize = 2 * 1024 * 1024;
/// Longest prompt (state plus one question) a decision may use.
pub const DECISION_MAX_TOKENS: usize = 18432;
/// Probability key added to answers whose question opted in to abstaining.
pub const NOT_ENOUGH_INFORMATION: &str = "not_enough_information";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionRequest {
    pub model: String,
    pub state: Value,
    pub questions: Vec<DecisionQuestion>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionQuestion {
    Boolean {
        id: String,
        instruction: String,
        /// Let the model answer "not enough information". Off by default, so
        /// callers only see that answer when they ask for it.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_not_enough_information: bool,
    },
    Choice {
        id: String,
        instruction: String,
        options: Vec<DecisionOption>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_not_enough_information: bool,
    },
    Rating {
        id: String,
        instruction: String,
        levels: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_not_enough_information: bool,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionOption {
    pub id: String,
    pub description: String,
}
impl DecisionQuestion {
    pub fn id(&self) -> &str {
        match self {
            Self::Boolean { id, .. } | Self::Choice { id, .. } | Self::Rating { id, .. } => id,
        }
    }
    pub fn instruction(&self) -> &str {
        match self {
            Self::Boolean { instruction, .. }
            | Self::Choice { instruction, .. }
            | Self::Rating { instruction, .. } => instruction,
        }
    }
    pub fn allows_not_enough_information(&self) -> bool {
        match self {
            Self::Boolean {
                allow_not_enough_information,
                ..
            }
            | Self::Choice {
                allow_not_enough_information,
                ..
            }
            | Self::Rating {
                allow_not_enough_information,
                ..
            } => *allow_not_enough_information,
        }
    }
    /// Probability keys of the answer, in option order.
    pub fn answer_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = match self {
            Self::Boolean { .. } => vec!["false".into(), "true".into()],
            Self::Choice { options, .. } => options.iter().map(|o| o.id.clone()).collect(),
            Self::Rating { levels, .. } => (0..levels.len()).map(|i| i.to_string()).collect(),
        };
        if self.allows_not_enough_information() {
            keys.push(NOT_ENOUGH_INFORMATION.into());
        }
        keys
    }
    /// Build the answer from probabilities given in `answer_keys` order.
    pub fn answer(&self, probabilities: &[f64]) -> Result<DecisionAnswer, String> {
        let keys = self.answer_keys();
        if keys.len() != probabilities.len() {
            return Err("one probability per option is required".into());
        }
        let map: BTreeMap<String, f64> = keys
            .iter()
            .cloned()
            .zip(probabilities.iter().copied())
            .collect();
        let best = best_key(&keys, &map);
        let decided = !(self.allows_not_enough_information() && best == NOT_ENOUGH_INFORMATION);
        Ok(match self {
            Self::Boolean { id, .. } => DecisionAnswer::Boolean {
                id: id.clone(),
                value: decided.then_some(best == "true"),
                probabilities: map,
            },
            Self::Choice { id, .. } => DecisionAnswer::Choice {
                id: id.clone(),
                selected: decided.then(|| best.to_string()),
                probabilities: map,
            },
            Self::Rating { id, levels, .. } => DecisionAnswer::Rating {
                id: id.clone(),
                value: decided.then(|| expected_level(levels.len(), &map)),
                probabilities: map,
                levels: levels.clone(),
            },
        })
    }
}
/// Most probable key; the earlier option wins a tie.
fn best_key<'a>(keys: &'a [String], probabilities: &BTreeMap<String, f64>) -> &'a str {
    keys.iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| {
            probabilities[*a]
                .total_cmp(&probabilities[*b])
                .then(ib.cmp(ia))
        })
        .map(|(_, key)| key.as_str())
        .unwrap_or_default()
}
/// Expected level, given that the model did not abstain.
fn expected_level(levels: usize, probabilities: &BTreeMap<String, f64>) -> f64 {
    let (weighted, total) = (0..levels).fold((0.0, 0.0), |(weighted, total), i| {
        let p = probabilities[&i.to_string()];
        (weighted + i as f64 * p, total + p)
    });
    weighted / total
}
fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
fn valid_text(s: &str) -> bool {
    !s.trim().is_empty() && s.chars().count() <= 8192
}
impl DecisionRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("model is required".into());
        }
        let state_ok = match &self.state {
            Value::String(s) => !s.trim().is_empty(),
            Value::Object(v) => !v.is_empty(),
            Value::Array(v) => !v.is_empty(),
            _ => false,
        };
        if !state_ok {
            return Err("state must be nonempty text, object or array".into());
        }
        if serde_json::to_vec(self).map_err(|e| e.to_string())?.len() > DECISION_BODY_LIMIT {
            return Err("request exceeds 2 MiB".into());
        }
        if !(1..=128).contains(&self.questions.len()) {
            return Err("questions requires 1..128 items".into());
        }
        let mut ids = HashSet::new();
        for q in &self.questions {
            if !valid_id(q.id()) || !ids.insert(q.id()) || !valid_text(q.instruction()) {
                return Err("questions require unique ASCII IDs (1..64) and nonempty instructions (at most 8192 characters)".into());
            }
            match q {
                DecisionQuestion::Choice {
                    options,
                    allow_not_enough_information,
                    ..
                } => {
                    if *allow_not_enough_information
                        && options.iter().any(|o| o.id == NOT_ENOUGH_INFORMATION)
                    {
                        return Err(format!(
                            "option ID {NOT_ENOUGH_INFORMATION} is reserved when allow_not_enough_information is set"
                        ));
                    }
                    let mut keys = HashSet::new();
                    if !(2..=16).contains(&options.len())
                        || options.iter().any(|o| {
                            !valid_id(&o.id) || !keys.insert(&o.id) || !valid_text(&o.description)
                        })
                    {
                        return Err(
                            "choice requires 2..16 unique option IDs and nonempty descriptions"
                                .into(),
                        );
                    }
                }
                DecisionQuestion::Rating { levels, .. }
                    if (levels.len() != 6 || levels.iter().any(|s| !valid_text(s))) =>
                {
                    return Err("rating requires exactly six nonempty levels".into());
                }
                _ => {}
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionAnswer {
    Boolean {
        id: String,
        /// `None` means "not enough information"; only when the question allowed it.
        value: Option<bool>,
        probabilities: BTreeMap<String, f64>,
    },
    Choice {
        id: String,
        selected: Option<String>,
        probabilities: BTreeMap<String, f64>,
    },
    Rating {
        id: String,
        value: Option<f64>,
        probabilities: BTreeMap<String, f64>,
        levels: Vec<String>,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionUsage {
    pub question_count: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: Option<u64>,
}
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DecisionTiming {
    pub prepare_ms: f64,
    pub inference_ms: f64,
    #[serde(default)]
    pub queue_ms: f64,
    #[serde(default)]
    pub total_ms: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionResponse {
    pub request_id: String,
    pub model: String,
    pub revision: String,
    pub answers: Vec<DecisionAnswer>,
    pub usage: DecisionUsage,
    pub timing: DecisionTiming,
    pub calibrated: bool,
    pub upstream_temperature_applied: bool,
}
impl DecisionResponse {
    pub fn validate_for(
        &self,
        request: &DecisionRequest,
        revision: &str,
        upstream_temperature_applied: bool,
    ) -> Result<(), String> {
        if self.model != request.model
            || self.request_id.is_empty()
            || [
                self.timing.prepare_ms,
                self.timing.inference_ms,
                self.timing.queue_ms,
                self.timing.total_ms,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || self.revision != revision
            || self.answers.len() != request.questions.len()
            || self.usage.question_count != request.questions.len()
            || self.calibrated
            || self.upstream_temperature_applied != upstream_temperature_applied
        {
            return Err("invalid decision response metadata".into());
        }
        for (q, a) in request.questions.iter().zip(&self.answers) {
            let (id, probabilities) = match (q, a) {
                (
                    DecisionQuestion::Boolean { .. },
                    DecisionAnswer::Boolean {
                        id, probabilities, ..
                    },
                )
                | (
                    DecisionQuestion::Choice { .. },
                    DecisionAnswer::Choice {
                        id, probabilities, ..
                    },
                ) => (id, probabilities),
                (
                    DecisionQuestion::Rating { levels, .. },
                    DecisionAnswer::Rating {
                        id,
                        probabilities,
                        levels: got,
                        ..
                    },
                ) if levels == got => (id, probabilities),
                _ => return Err("decision answer type mismatch".into()),
            };
            let keys = q.answer_keys();
            if id != q.id()
                || probabilities.len() != keys.len()
                || keys.iter().any(|k| !probabilities.contains_key(k))
                || probabilities
                    .values()
                    .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
                || (probabilities.values().sum::<f64>() - 1.0).abs() > 1e-5
            {
                return Err("invalid decision probabilities or IDs".into());
            }
            let ordered: Vec<f64> = keys.iter().map(|k| probabilities[k]).collect();
            match (a, q.answer(&ordered)?) {
                (
                    DecisionAnswer::Boolean { value, .. },
                    DecisionAnswer::Boolean { value: want, .. },
                ) if *value != want => return Err("boolean selection mismatch".into()),
                (
                    DecisionAnswer::Choice { selected, .. },
                    DecisionAnswer::Choice { selected: want, .. },
                ) if *selected != want => return Err("choice selection mismatch".into()),
                (
                    DecisionAnswer::Rating { value, .. },
                    DecisionAnswer::Rating { value: want, .. },
                ) if !match (value, want) {
                    (Some(value), Some(want)) => (value - want).abs() <= 1e-5,
                    (None, None) => true,
                    _ => false,
                } =>
                {
                    return Err("rating expectation mismatch".into())
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Value {
        serde_json::json!({"model":"class:semantic_decisions","state":{"text":"refund"},"questions":[{"id":"refund","type":"boolean","instruction":"Refund requested?"}]})
    }
    #[test]
    fn validation_and_strict_variants() {
        let value = request();
        serde_json::from_value::<DecisionRequest>(value.clone())
            .unwrap()
            .validate()
            .unwrap();
        let mut bad = value.clone();
        bad["questions"][0]["levels"] = serde_json::json!([]);
        assert!(serde_json::from_value::<DecisionRequest>(bad).is_err());
        let mut bad = value.clone();
        bad["questions"]
            .as_array_mut()
            .unwrap()
            .push(value["questions"][0].clone());
        assert!(serde_json::from_value::<DecisionRequest>(bad)
            .unwrap()
            .validate()
            .is_err());
        let mut bad = value;
        bad["state"] = Value::Bool(true);
        assert!(serde_json::from_value::<DecisionRequest>(bad)
            .unwrap()
            .validate()
            .is_err());
    }
    #[test]
    fn responses_reject_wrong_identity_probabilities_and_selection() {
        let mut input = request();
        input["model"] = DECISION_MODEL.into();
        let request: DecisionRequest = serde_json::from_value(input).unwrap();
        let value = serde_json::json!({
            "request_id":"test", "model":DECISION_MODEL, "revision":DECISION_REVISION,
            "answers":[{"id":"refund","type":"boolean","value":true,"probabilities":{"false":0.2,"true":0.8}}],
            "usage":{"question_count":1,"prompt_tokens":20,"completion_tokens":1,"cached_tokens":null},
            "timing":{"prepare_ms":1.0,"inference_ms":2.0},
            "calibrated":false,"upstream_temperature_applied":true
        });
        serde_json::from_value::<DecisionResponse>(value.clone())
            .unwrap()
            .validate_for(&request, DECISION_REVISION, true)
            .unwrap();
        for (pointer, replacement) in [
            ("/model", serde_json::json!("wrong")),
            ("/revision", serde_json::json!("wrong")),
            ("/answers/0/id", serde_json::json!("other")),
            ("/answers/0/value", serde_json::json!(false)),
            ("/answers/0/probabilities/true", serde_json::json!(0.3)),
            ("/calibrated", serde_json::json!(true)),
            ("/timing/inference_ms", serde_json::json!(-1.0)),
        ] {
            let mut bad = value.clone();
            *bad.pointer_mut(pointer).unwrap() = replacement;
            assert!(
                serde_json::from_value::<DecisionResponse>(bad)
                    .unwrap()
                    .validate_for(&request, DECISION_REVISION, true)
                    .is_err(),
                "{pointer}"
            );
        }
    }

    #[test]
    fn rating_has_six_levels() {
        let mut value = request();
        value["questions"] = serde_json::json!([{"id":"rate","type":"rating","instruction":"Urgency","levels":["0","1","2","3","4","5"]}]);
        serde_json::from_value::<DecisionRequest>(value.clone())
            .unwrap()
            .validate()
            .unwrap();
        value["questions"][0]["levels"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(serde_json::from_value::<DecisionRequest>(value)
            .unwrap()
            .validate()
            .is_err());
    }

    #[test]
    fn not_enough_information_is_opt_in() {
        let mut value = request();
        let plain: DecisionRequest = serde_json::from_value(value.clone()).unwrap();
        // Unset, the field stays off the wire: older runners reject unknown fields.
        assert_eq!(serde_json::to_value(&plain).unwrap(), value);
        assert_eq!(plain.questions[0].answer_keys(), ["false", "true"]);

        value["questions"] = serde_json::json!([
            {"id":"b","type":"boolean","instruction":"Safe?","allow_not_enough_information":true},
            {"id":"c","type":"choice","instruction":"Team?","allow_not_enough_information":true,
             "options":[{"id":"x","description":"X"},{"id":"y","description":"Y"}]},
            {"id":"r","type":"rating","instruction":"Rate","allow_not_enough_information":true,
             "levels":["0","1","2","3","4","5"]}
        ]);
        let asked: DecisionRequest = serde_json::from_value(value.clone()).unwrap();
        asked.validate().unwrap();
        let abstain = [
            asked.questions[0].answer(&[0.1, 0.1, 0.8]).unwrap(),
            asked.questions[1].answer(&[0.1, 0.1, 0.8]).unwrap(),
            asked.questions[2]
                .answer(&[0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.8])
                .unwrap(),
        ];
        let json = serde_json::to_value(&abstain).unwrap();
        assert!(json[0]["value"].is_null());
        assert!(json[1]["selected"].is_null());
        assert!(json[2]["value"].is_null());
        assert_eq!(json[0]["probabilities"][NOT_ENOUGH_INFORMATION], 0.8);
        // A rating that is given ignores the probability of abstaining.
        let rated = asked.questions[2]
            .answer(&[0.0, 0.0, 0.4, 0.0, 0.4, 0.0, 0.2])
            .unwrap();
        assert!(
            matches!(rated, DecisionAnswer::Rating { value: Some(v), .. } if (v - 3.0).abs() < 1e-9)
        );

        value["questions"][1]["options"][0]["id"] = NOT_ENOUGH_INFORMATION.into();
        let reserved: DecisionRequest = serde_json::from_value(value).unwrap();
        assert!(reserved.validate().is_err());
    }
}
