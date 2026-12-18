//! The Nano wire protocol operates on control IDs. Only the JSON portions
//! enter llguidance, so literal text like "[ARGS]" has no control semantics.
use crate::{
    chat::{ARGS, Chat, END_THINK, EOS, THINK, TOOL_CALL},
    tokenizer::{SPECIAL, Tekken, VOCAB},
};
use anyhow::{Context, Result, bail, ensure};
use jsonschema::{PatternOptions, Validator};
use llguidance::{Matcher, api::TopLevelGrammar, toktrie::SimpleVob};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use std::sync::Arc;

const MAX_SCHEMA_BYTES: usize = 64 * 1024;
const MAX_TOOLS: usize = 32;

// Check the wire representation before passing schemas through serde_json::Value:
// f64 would silently turn a bound like 1.00000000000000001 into 1.0.
pub fn check_request_numbers(body: &[u8]) -> Result<()> {
    #[derive(Deserialize)]
    struct Fields<'a> {
        #[serde(borrow)]
        response_format: Option<&'a RawValue>,
        #[serde(borrow)]
        tools: Option<&'a RawValue>,
        #[serde(borrow)]
        text: Option<&'a RawValue>,
    }
    let fields: Fields = serde_json::from_slice(body)?;
    for raw in [fields.response_format, fields.tools, fields.text]
        .into_iter()
        .flatten()
    {
        check_numbers(raw.get().as_bytes())?;
    }
    Ok(())
}

fn decimal(value: &str) -> Result<(String, i32)> {
    let (mantissa, exp) = value.split_once(['e', 'E']).unwrap_or((value, "0"));
    let exp = exp
        .parse::<i32>()
        .context("excessive JSON number precision")?;
    ensure!(
        (-1000..=1000).contains(&exp),
        "excessive JSON number precision"
    );
    let (whole, fraction) = mantissa
        .trim_start_matches('-')
        .split_once('.')
        .unwrap_or((mantissa.trim_start_matches('-'), ""));
    let digits = format!("{whole}{fraction}");
    let significant = digits.trim_end_matches('0');
    let shift = digits.len() as i32 - significant.len() as i32 - fraction.len() as i32;
    Ok((
        significant.trim_start_matches('0').to_owned(),
        if significant.is_empty() {
            0
        } else {
            exp + shift
        },
    ))
}

// Called only on parsed JSON. Skip quoted strings including escaped quotes.
fn check_numbers(bytes: &[u8]) -> Result<()> {
    let mut i = 0;
    let mut string = false;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => string = !string,
            b'\\' if string => i += 1,
            b'-' | b'0'..=b'9' if !string => {
                let start = i;
                while i < bytes.len()
                    && matches!(bytes[i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    i += 1;
                }
                ensure!(i - start <= 64, "excessive JSON number precision");
                let number = str::from_utf8(&bytes[start..i])?;
                let parsed = number.parse::<f64>()?;
                ensure!(
                    parsed.is_finite() && decimal(number)? == decimal(&parsed.to_string())?,
                    "JSON number loses precision"
                );
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

// llguidance converts numeric constraints to f64 and expands compound
// constants into nested schemas. Avoid rounding integers or bypassing limits.
fn check_literal(value: &Value, depth: usize) -> Result<()> {
    ensure!(depth <= 16, "JSON schema literal too deep");
    match value {
        Value::Array(values) => {
            ensure!(values.len() <= 256, "JSON schema literal too large");
            for v in values {
                check_literal(v, depth + 1)?;
            }
        }
        Value::Object(map) => {
            ensure!(map.len() <= 128, "JSON schema literal too large");
            for v in map.values() {
                check_literal(v, depth + 1)?;
            }
        }
        Value::Number(n) => ensure!(
            n.as_f64()
                .is_some_and(|x| x.abs() < 9_007_199_254_740_992.0),
            "JSON schema number outside safe range"
        ),
        _ => {}
    }
    Ok(())
}

fn response_schema(format: &Value) -> Result<Option<Value>> {
    let kind = format["type"]
        .as_str()
        .context("missing response_format type")?;
    let fields = format.as_object().context("invalid response_format")?;
    ensure!(
        fields
            .keys()
            .all(|k| k == "type" || (kind == "json_schema" && k == "json_schema")),
        "unsupported response_format field"
    );
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(json!({"type":"object"}))),
        "json_schema" => {
            let spec = format["json_schema"]
                .as_object()
                .context("missing json_schema")?;
            for (key, value) in spec {
                match key.as_str() {
                    "schema" => ensure!(value.is_object(), "expected a JSON Schema object"),
                    "name" | "description" => {
                        ensure!(value.is_string(), "invalid json_schema {key}")
                    }
                    "strict" => ensure!(value.is_boolean(), "expected boolean json_schema strict"),
                    _ => bail!("unsupported json_schema field: {key}"),
                }
            }
            Ok(Some(
                spec.get("schema")
                    .context("missing json_schema.schema")?
                    .clone(),
            ))
        }
        _ => bail!("unsupported response_format type"),
    }
}

// Neither library treats unknown JSON Schema keywords as errors. Check the
// subset explicitly, including otherwise unused definitions. Charge references
// against both the depth and node limits to bound cycles and repeated expansion.
fn check_schema(root: &Value, schema: &Value, depth: usize, fuel: &mut usize) -> Result<()> {
    ensure!(
        depth <= 16 && *fuel > 0,
        "JSON schema too complex or recursive"
    );
    *fuel -= 1;
    if schema.is_boolean() {
        return Ok(());
    }
    for (key, v) in schema.as_object().context("invalid JSON schema")? {
        let mut visit = |v| check_schema(root, v, depth + 1, fuel);
        match key.as_str() {
            "$schema" => ensure!(
                v == "https://json-schema.org/draft/2020-12/schema",
                "unsupported schema draft"
            ),
            "$ref" => {
                let path = v
                    .as_str()
                    .and_then(|s| s.strip_prefix('#'))
                    .context("only local schema references are supported")?;
                let name = path
                    .strip_prefix("/$defs/")
                    .or_else(|| path.strip_prefix("/definitions/"));
                ensure!(
                    name.is_some_and(|s| !s.contains(['/', '%'])),
                    "expected a local definition reference"
                );
                visit(root.pointer(path).context("unknown local definition")?)?;
            }
            "$defs" | "definitions" | "properties" => {
                let map = v.as_object().context("invalid schema properties")?;
                ensure!(map.len() <= 128, "too many schema properties");
                for child in map.values() {
                    visit(child)?;
                }
            }
            "items" | "additionalProperties" => visit(v)?,
            "prefixItems" | "anyOf" | "allOf" => {
                let children = v.as_array().context("expected schema array")?;
                ensure!(children.len() <= 64, "too many subschemas");
                for child in children {
                    visit(child)?;
                }
            }
            "minItems" | "maxItems" | "minProperties" | "maxProperties" | "minLength"
            | "maxLength" => {
                ensure!(
                    v.as_u64().is_some_and(|n| n <= 65536),
                    "invalid or excessive {key}"
                );
            }
            "pattern" => ensure!(
                v.as_str().is_some_and(|s| s.len() <= 512),
                "invalid or excessive pattern"
            ),
            "required" => {
                // allOf can merge many small lists into one large production.
                let count = v.as_array().context("invalid required")?.len();
                ensure!(
                    count <= 128 && count <= *fuel,
                    "too many required properties"
                );
                *fuel -= count;
            }
            "enum" | "const" | "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum"
            | "multipleOf" => check_literal(v, depth)?,
            "type" | "format" | "$comment" | "title" | "description" | "default" | "examples"
            | "readOnly" | "writeOnly" => {}
            _ => bail!("unsupported JSON schema keyword: {key}"),
        }
    }
    Ok(())
}

#[derive(Clone)]
struct Json {
    matcher: Matcher,
    validator: Arc<Validator>,
    bytes: Vec<u8>,
}

impl Json {
    fn compile(tok: &Tekken, schema: Value) -> Result<Self> {
        ensure!(
            schema.to_string().len() <= MAX_SCHEMA_BYTES,
            "JSON schema exceeds 64 KiB"
        );
        check_schema(&schema, &schema, 0, &mut 512)?;
        let validator = jsonschema::draft202012::options()
            .should_validate_formats(true)
            .should_ignore_unknown_formats(false)
            .with_pattern_options(PatternOptions::regex().size_limit(256 * 1024))
            .build(&schema)
            .context("invalid JSON schema")?;
        let mut grammar = TopLevelGrammar::from_json_schema(schema);
        grammar.max_tokens = Some(65_536);
        let mut parser = tok.parsers()?.create_parser(grammar)?;
        ensure!(
            parser.grammar_warnings().is_empty(),
            "unsupported JSON schema constraint"
        );
        Ok(Self {
            matcher: Matcher::new(Ok(parser)),
            validator: Arc::new(validator),
            bytes: Vec::new(),
        })
    }

    fn push(&mut self, id: u32) -> Result<()> {
        let env = self.matcher.tok_env()?;
        self.bytes.extend_from_slice(env.tok_trie().token(id));
        ensure!(
            self.bytes.len() <= 1024 * 1024,
            "generated JSON exceeds 1 MiB"
        );
        self.matcher.consume_token(id)
    }

    fn finish(&mut self) -> Result<()> {
        ensure!(self.matcher.is_accepting()?, "incomplete JSON");
        let value: Value = serde_json::from_slice(&self.bytes).context("invalid generated JSON")?;
        check_numbers(&self.bytes)?;
        ensure!(
            self.validator.is_valid(&value),
            "generated JSON violates schema"
        );
        Ok(())
    }
}

enum Phase {
    Required,
    Text,
    Thinking,
    Name(Vec<u32>),
    Json(Box<Json>),
    Done,
}

pub struct Grammar {
    phase: Phase,
    // Canonical BPE names and pristine argument parsers, shared across calls
    // in this request only. A clone starts each call with an empty parse.
    tools: Vec<(Vec<u32>, Json)>,
    remaining_calls: usize,
    allowed: Option<SimpleVob>,
}

impl Grammar {
    pub fn compile(
        tok: &Tekken,
        format: Option<&Value>,
        chat: Option<&Chat>,
    ) -> Result<Option<Self>> {
        let selection = chat
            .map(Chat::selected_tools)
            .transpose()?
            .unwrap_or_default();
        let mut tools = Vec::new();
        let mut remaining_calls = 0;
        let phase = if let Some(schema) = format.map(response_schema).transpose()?.flatten() {
            ensure!(
                selection.functions.is_empty(),
                "JSON response_format conflicts with tools"
            );
            Phase::Json(Box::new(Json::compile(tok, schema)?))
        } else {
            if !selection.required && !selection.functions.iter().any(|f| f.strict) {
                return Ok(None);
            }
            ensure!(
                selection.functions.len() <= MAX_TOOLS,
                "too many constrained tools"
            );
            remaining_calls = if selection.named || chat.is_some_and(Chat::single_call) {
                1
            } else {
                MAX_TOOLS
            };
            let mut size = 0;
            for f in selection.functions {
                size += f.parameters().len();
                ensure!(
                    size <= MAX_SCHEMA_BYTES && f.name.len() <= 128,
                    "constrained tool definitions too large"
                );
                let mut name = Vec::new();
                tok.encode(&f.name, &mut name)?;
                let mut schema: Value = if selection.required || f.strict {
                    serde_json::from_str(f.parameters())?
                } else {
                    json!({})
                };
                ensure!(
                    schema.get("type").is_none_or(|t| t == "object"),
                    "expected object tool parameters"
                );
                schema["type"] = json!("object");
                tools.push((name, Json::compile(tok, schema)?));
            }
            if selection.required {
                Phase::Required
            } else {
                Phase::Text
            }
        };
        Ok(Some(Self {
            phase,
            tools,
            remaining_calls,
            allowed: None,
        }))
    }

    fn compute_mask(&mut self) -> Result<SimpleVob> {
        let controls = |ids: &[u32]| {
            let mut mask = SimpleVob::alloc(VOCAB as usize);
            for &id in ids {
                mask.allow_token(id);
            }
            mask
        };
        let mut mask = match &mut self.phase {
            Phase::Required => return Ok(controls(&[TOOL_CALL])),
            Phase::Text => controls(&[THINK, TOOL_CALL, EOS]),
            Phase::Thinking => controls(&[END_THINK]),
            Phase::Name(prefix) => {
                let mut mask = controls(&[]);
                for (name, _) in &self.tools {
                    if name.starts_with(prefix) {
                        mask.allow_token(name.get(prefix.len()).copied().unwrap_or(ARGS));
                    }
                }
                return Ok(mask);
            }
            Phase::Json(json) => {
                let mut mask = json.matcher.compute_mask_or_eos()?;
                ensure!(
                    json.matcher.stop_reason().is_ok(),
                    "JSON parser stopped unexpectedly"
                );
                ensure!(
                    (0..SPECIAL).all(|id| id == EOS || !mask.is_allowed(id)),
                    "unexpected JSON control token"
                );
                if self.remaining_calls > 0 && mask.is_allowed(EOS) {
                    mask.allow_token(TOOL_CALL);
                }
                return Ok(mask);
            }
            Phase::Done => bail!("grammar already finished"),
        };
        mask.allow_range(SPECIAL..=VOCAB - 1);
        Ok(mask)
    }

    fn allowed(&mut self) -> Result<&SimpleVob> {
        if self.allowed.is_none() {
            let mask = self.compute_mask()?;
            ensure!(!mask.is_zero(), "no allowed tokens");
            self.allowed = Some(mask);
        }
        self.allowed.as_ref().context("missing grammar mask")
    }

    pub fn mask(&mut self) -> Result<Vec<u32>> {
        // TokTrie may reserve an additional word for an internal sentinel.
        Ok(self.allowed()?.as_slice()[..VOCAB as usize / 32].to_vec())
    }

    pub fn advance(&mut self, id: u32) -> Result<()> {
        ensure!(
            id < VOCAB && self.allowed()?.is_allowed(id),
            "token outside grammar"
        );
        self.allowed = None;
        // A failed consume or validation must leave no usable continuation.
        self.phase = match (id, std::mem::replace(&mut self.phase, Phase::Done)) {
            (EOS | TOOL_CALL, phase) => {
                if let Phase::Json(mut json) = phase {
                    json.finish()?;
                }
                if id == EOS {
                    Phase::Done
                } else {
                    self.remaining_calls -= 1;
                    Phase::Name(Vec::new())
                }
            }
            (THINK, _) => Phase::Thinking,
            (END_THINK, _) => Phase::Text,
            (ARGS, Phase::Name(name)) => {
                let (_, template) = self
                    .tools
                    .iter()
                    .find(|(n, _)| *n == name)
                    .context("unknown tool name")?;
                Phase::Json(Box::new(template.clone()))
            }
            (_, Phase::Json(mut json)) => {
                json.push(id)?;
                Phase::Json(json)
            }
            (_, Phase::Name(mut name)) => {
                name.push(id);
                Phase::Name(name)
            }
            (_, phase @ (Phase::Text | Phase::Thinking)) => phase,
            _ => bail!("unexpected token"),
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Reply;
    use std::{path::Path, sync::LazyLock};

    static TOK: LazyLock<Tekken> = LazyLock::new(|| {
        Tekken::load(Path::new(&std::env::var_os("TEKKEN_JSON").unwrap())).unwrap()
    });

    fn chat(choice: Value, strict: bool) -> Chat {
        serde_json::from_value(json!({
            "messages":[{"role":"user","content":"read a file"}], "tool_choice":choice,
            "tools":[
                {"type":"function","function":{"name":"read","strict":strict,"parameters":{
                    "type":"object","properties":{"path":{"enum":["a","b"]}},
                    "required":["path"], "additionalProperties":false
                }}},
                {"type":"function","function":{"name":"list","parameters":{"type":"object"}}}
            ]
        }))
        .unwrap()
    }

    fn named(name: &str) -> Value {
        json!({"type":"function", "function":{"name":name}})
    }

    fn format(schema: Value) -> Value {
        json!({"type":"json_schema","json_schema":{"name":"test","strict":true,"schema":schema}})
    }

    fn allowed(mask: &[u32], id: u32) -> bool {
        assert_eq!(mask.len(), 8192);
        mask[id as usize / 32] & (1 << (id % 32)) != 0
    }

    fn ids(text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        TOK.encode(text, &mut ids).unwrap();
        ids
    }

    fn feed(g: &mut Grammar, text: &str) -> Result<()> {
        for id in ids(text) {
            ensure!(
                allowed(&g.mask()?, id),
                "unexpectedly blocked token {id} in {text:?}"
            );
            g.advance(id)?;
        }
        Ok(())
    }

    #[test]
    fn auto_checks_every_generated_call() -> Result<()> {
        let chat = chat(json!("auto"), false);
        let reply = Reply::new(true, true, vec![]);
        chat.validate_reply(&reply)?;
        for (name, args, ok) in [
            ("read", "{}", true),
            ("write", "{}", false),
            ("list", "[]", false),
            ("list", "{", false),
            ("list", "{}{}", false),
        ] {
            let mut r = Reply::new(true, true, vec![]);
            for (name, args) in [("list", "{}"), (name, args)] {
                r.push(9, b"", true);
                r.push(1000, name.as_bytes(), true);
                r.push(32, b"", true);
                r.push(1000, args.as_bytes(), true);
            }
            assert_eq!(chat.validate_reply(&r).is_ok(), ok, "{name} {args}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn object_masks_specials_and_invalid_tokens() -> Result<()> {
        fn send<T: Send>() {}
        send::<Grammar>();
        let mut g = Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
        let first = g.mask()?;
        assert!(!allowed(&first, ids("[")[0]));
        assert!(!allowed(&first, EOS));
        feed(&mut g, r#"{"k":""#)?;
        let string = g.mask()?;
        assert!((0..1000).all(|id| !allowed(&string, id)));
        feed(&mut g, r#"[THINK]🦀</s>","b":[true,1]}"#)?;
        assert!(allowed(&g.mask()?, EOS));
        g.advance(EOS)?;
        assert!(g.mask().is_err());
        for bad in [2, 9, 34, 262144, ids("[")[0]] {
            let mut g =
                Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
            assert!(g.advance(bad).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn schema_constrains_at_sampling_time() -> Result<()> {
        let schema = format(
            json!({"type":"object","required":["n"], "additionalProperties":false,
            "properties":{"n":{"$ref":"#/$defs/small"}}, "$defs":{"small":{"type":"integer","minimum":2,"maximum":4}}}),
        );
        let mut g = Grammar::compile(&TOK, Some(&schema), None)?.unwrap();
        feed(&mut g, "{")?;
        assert!(!allowed(&g.mask()?, ids("}")[0]));
        feed(&mut g, r#""n":"#)?;
        let mask = g.mask()?;
        for bad in ["\"", "1", "5", "}"] {
            assert!(!allowed(&mask, ids(bad)[0]));
        }
        feed(&mut g, "3}")?;
        g.advance(EOS)
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn rejects_invalid_and_unsupported_constraints() {
        let many_keys: Vec<_> = (0..5)
            .map(|i| {
                let names: Vec<_> = (0..110).map(|n| format!("k{i}_{n}")).collect();
                json!({"required":names})
            })
            .collect();
        let wide = json!({"type":"object", "allOf":many_keys});
        assert!(check_schema(&wide, &wide, 0, &mut 512).is_err());
        for schema in [
            json!({"type":"array","uniqueItems":true}),
            json!({"type":"object","properties":{"n":{"$ref":"file:///x"}}}),
            json!({"$defs":{"x":{"$ref":"https://example.org"}}}),
            json!({"$ref":"#/$defs/missing"}),
            json!({"$defs":{"x":{"$ref":"#/$defs/x"}}}),
            json!({"type":"integer","minimum":9007199254740993u64}),
            json!({"enum":[1,9007199254740993u64]}),
            json!({"const":vec![true; 1024]}),
            json!({"type":"integer","minimumm":12}),
            json!({"x-guidance":{"lenient":true}}),
            json!({"type":"object","required":true}),
            json!({"type":"array","minItems":1_000_000_000}),
            json!({"type":"string","description":"a".repeat(65537)}),
        ] {
            let f = format(schema);
            assert!(
                Grammar::compile(&TOK, Some(&f), None).is_err(),
                "unexpectedly accepted {f}"
            );
        }
        for f in [
            json!({"type":"json_schema"}),
            json!({"type":"unknown"}),
            json!({}),
        ] {
            assert!(Grammar::compile(&TOK, Some(&f), None).is_err());
        }
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn validates_actual_bytes_before_finishing() -> Result<()> {
        let mut g = Grammar::compile(&TOK, Some(&json!({"type":"json_object"})), None)?.unwrap();
        feed(&mut g, "{}")?;
        // Simulate disagreement between the recognizer and final validator.
        let Phase::Json(json) = &mut g.phase else {
            unreachable!()
        };
        json.validator = Arc::new(jsonschema::validator_for(&json!({"required":["k"]}))?);
        assert!(g.advance(EOS).is_err());
        assert!(g.mask().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn strict_calls_handle_multi_token_names_and_reject_ambiguous_definitions() -> Result<()> {
        let name = "read_a_file";
        assert!(ids(name).len() > 1);
        let tool = json!({"type":"function","function":{"name":name,"strict":true,"parameters":{
            "properties":{"k":{"const":true}}, "required":["k"], "additionalProperties":false
        }}});
        let request =
            |tools: Value| serde_json::from_value::<Chat>(json!({"tools":tools})).unwrap();
        let c = request(json!([tool]));
        let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
        g.advance(TOOL_CALL)?;
        for id in ids(name) {
            assert!(!allowed(&g.mask()?, ARGS));
            g.advance(id)?;
        }
        g.advance(ARGS)?;
        feed(&mut g, r#"{"k":true}"#)?;
        g.advance(EOS)?;
        assert!(Grammar::compile(&TOK, None, Some(&request(json!([tool, tool])))).is_err());
        let mut invalid = tool;
        invalid["function"]["parameters"] = json!({"$ref":"https://example.org"});
        assert!(Grammar::compile(&TOK, None, Some(&request(json!([invalid])))).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn ordinary_auto_and_none_skip_the_grammar() -> Result<()> {
        let a = chat(json!("auto"), false);
        let none = chat(json!("none"), true);
        assert!(Grammar::compile(&TOK, Some(&json!({"type":"text"})), None)?.is_none());
        assert!(Grammar::compile(&TOK, None, Some(&a))?.is_none());
        assert!(Grammar::compile(&TOK, None, Some(&none))?.is_none());
        assert!(!none.encode(&TOK)?.contains(&5));
        assert_eq!(a.encode(&TOK)?, chat(json!("auto"), true).encode(&TOK)?);
        let f = json!({"type":"json_object"});
        assert!(Grammar::compile(&TOK, Some(&f), Some(&a)).is_err());
        assert!(Grammar::compile(&TOK, Some(&f), Some(&none))?.is_some());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn required_and_forced_names_are_constrained() -> Result<()> {
        for choice in [json!("required"), named("read")] {
            let c = chat(choice.clone(), false);
            c.encode(&TOK)?;
            assert!(c.validate_reply(&Reply::new(true, true, vec![])).is_err());
            let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
            let first = g.mask()?;
            assert!(allowed(&first, 9));
            assert_eq!(first.iter().map(|w| w.count_ones()).sum::<u32>(), 1);
            g.advance(9)?;
            let names = g.mask()?;
            assert_eq!(allowed(&names, ids("list")[0]), choice == "required");
            assert!(!allowed(&names, 32));
            feed(&mut g, "read")?;
            g.advance(32)?;
            feed(&mut g, "{")?;
            assert!(!allowed(&g.mask()?, ids("}")[0]));
            feed(&mut g, r#""path":"a"}"#)?;
            assert_eq!(allowed(&g.mask()?, TOOL_CALL), choice == "required");
            g.advance(EOS)?;
        }
        for c in [
            chat(named("missing"), false),
            chat(json!("bad"), false),
            serde_json::from_value(json!({
                "messages":[{"role":"user","content":"hi"}], "tool_choice":"required"
            }))?,
        ] {
            assert!(c.encode(&TOK).is_err());
            assert!(Grammar::compile(&TOK, None, Some(&c)).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn single_tool_mode_masks_second_call() -> Result<()> {
        let c: Chat = serde_json::from_value(json!({"parallel_tool_calls":false,
            "tool_choice":"required","tools":[{"type":"function",
            "function":{"name":"run","parameters":{"type":"object"}}}]}))?;
        let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
        g.advance(TOOL_CALL)?;
        feed(&mut g, "run")?;
        g.advance(ARGS)?;
        feed(&mut g, "{}")?;
        assert!(!allowed(&g.mask()?, TOOL_CALL));
        g.advance(EOS)
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn strict_auto_allows_reasoning_text_and_parallel_calls() -> Result<()> {
        let c = chat(json!("auto"), true);
        let mut g = Grammar::compile(&TOK, None, Some(&c))?.unwrap();
        assert!(allowed(&g.mask()?, VOCAB - 1));
        g.advance(34)?;
        feed(&mut g, "plan")?;
        assert!(!allowed(&g.mask()?, 9));
        g.advance(35)?;
        feed(&mut g, "OK")?;
        assert!(allowed(&g.mask()?, EOS));
        for path in ["a", "b"] {
            g.advance(9)?;
            feed(&mut g, "read")?;
            g.advance(32)?;
            feed(&mut g, r#"{"path":""#)?;
            let mask = g.mask()?;
            assert!(!allowed(&mask, ids("x")[0]) && !allowed(&mask, 9));
            feed(&mut g, path)?;
            feed(&mut g, "\"}")?;
        }
        g.advance(EOS)
    }
}
