// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Bounded, offline decoding. YAML aliases are charged before cloning.
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use yaml_rust2::{
    parser::{Event, Parser},
    scanner::{Marker, TScalarStyle},
};

pub const MAX_BYTES: usize = 1024 * 1024;
pub const MAX_DEPTH: usize = 32;
pub const MAX_NODES: usize = 16384; // Includes map keys and retained anchors; entries have a separate cap.
pub const MAX_ENTRIES: usize = 4096;
pub const MAX_ALIASES: usize = 128;

#[derive(Clone, Copy)]
pub enum Format {
    Yaml,
    Toml,
}

pub struct Document {
    pub value: Value,
    pub locations: BTreeMap<String, usize>,
}

pub fn decode(text: &str, format: Format) -> Result<Document, String> {
    if text.len() > MAX_BYTES {
        return Err(format!("file exceeds {MAX_BYTES} bytes"));
    }
    match format {
        Format::Toml => {
            let parsed = toml::from_str::<toml::Value>(text).map_err(|e| e.to_string())?;
            let value = toml_value(parsed, "")?;
            let (nodes, entries, bytes, depth) = weight(&value);
            if depth > MAX_DEPTH {
                return Err("depth limit exceeded".into());
            }
            if nodes > MAX_NODES || entries > MAX_ENTRIES || bytes > MAX_BYTES {
                return Err("expanded document limit exceeded".into());
            }
            Ok(Document {
                value,
                locations: BTreeMap::new(),
            })
        }
        Format::Yaml => {
            if text.contains('\t') {
                return Err("YAML tabs are not allowed".into());
            }
            let mut reader = YamlReader {
                parser: Parser::new_from_str(text),
                anchors: BTreeMap::new(),
                nodes: 0,
                entries: 0,
                bytes: 0,
                aliases: 0,
                locations: BTreeMap::new(),
            };
            reader.expect(Event::StreamStart)?;
            reader.expect(Event::DocumentStart)?;
            let event = reader.next()?;
            let value = reader.node(event, 1, "")?;
            reader.expect(Event::DocumentEnd)?;
            reader.expect(Event::StreamEnd)?;
            Ok(Document {
                value,
                locations: reader.locations,
            })
        }
    }
}

fn toml_value(value: toml::Value, path: &str) -> Result<Value, String> {
    Ok(match value {
        toml::Value::String(s) => Value::String(s),
        toml::Value::Integer(n) => n.into(),
        toml::Value::Float(n) => serde_json::Number::from_f64(n)
            .ok_or_else(|| format!("{path}: non-finite number"))?
            .into(),
        toml::Value::Boolean(b) => b.into(),
        toml::Value::Datetime(_) => {
            return Err(format!("{path}: dates are not configuration values"));
        }
        toml::Value::Array(a) => Value::Array(
            a.into_iter()
                .map(|v| toml_value(v, path))
                .collect::<Result<_, _>>()?,
        ),
        toml::Value::Table(t) => Value::Object(
            t.into_iter()
                .map(|(k, v)| {
                    let p = joined(path, &k);
                    Ok((k, toml_value(v, &p)?))
                })
                .collect::<Result<_, String>>()?,
        ),
    })
}

fn joined(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.into()
    } else {
        format!("{path}.{key}")
    }
}

// Count before alias clones. Bound traversals by previously admitted trees.
fn weight(v: &Value) -> (usize, usize, usize, usize) {
    let mut out = (1, 0, 0, 1);
    match v {
        Value::Object(m) => {
            for (k, v) in m {
                let (n, e, b, d) = weight(v);
                out.0 += n + 1;
                out.1 += e + 1;
                out.2 += b + k.len();
                out.3 = out.3.max(d + 1);
            }
        }
        Value::Array(a) => {
            for v in a {
                let (n, e, b, d) = weight(v);
                out.0 += n;
                out.1 += e + 1;
                out.2 += b;
                out.3 = out.3.max(d + 1);
            }
        }
        Value::String(s) => out.2 += s.len(),
        _ => (),
    }
    out
}

struct YamlReader<'a> {
    parser: Parser<std::str::Chars<'a>>,
    anchors: BTreeMap<usize, Value>,
    nodes: usize,
    entries: usize,
    bytes: usize,
    aliases: usize,
    locations: BTreeMap<String, usize>,
}
impl YamlReader<'_> {
    fn next(&mut self) -> Result<(Event, Marker), String> {
        self.parser.next_token().map_err(|e| e.to_string())
    }
    fn expect(&mut self, event: Event) -> Result<(), String> {
        let (actual, mark) = self.next()?;
        if actual != event {
            return Err(format!(
                "line {}: expected {event:?}, found {actual:?}; exactly one document is required",
                mark.line()
            ));
        }
        Ok(())
    }
    fn charge(&mut self, nodes: usize, entries: usize, bytes: usize) -> Result<(), String> {
        if nodes > MAX_NODES - self.nodes
            || entries > MAX_ENTRIES - self.entries
            || bytes > MAX_BYTES - self.bytes
        {
            return Err("expanded YAML document limit exceeded".into());
        }
        self.nodes += nodes;
        self.entries += entries;
        self.bytes += bytes;
        Ok(())
    }
    fn node(
        &mut self,
        (event, mark): (Event, Marker),
        depth: usize,
        path: &str,
    ) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return Err(format!("line {}: depth limit exceeded", mark.line()));
        }
        self.locations.insert(path.into(), mark.line());
        if let Event::Alias(id) = event {
            self.aliases += 1;
            if self.aliases > MAX_ALIASES {
                return Err("YAML alias count limit exceeded".into());
            }
            let v = self
                .anchors
                .get(&id)
                .ok_or("recursive or unknown YAML alias")?;
            let (n, e, b, d) = weight(v);
            if depth + d - 1 > MAX_DEPTH {
                return Err("expanded YAML depth limit exceeded".into());
            }
            self.charge(n, e, b)?;
            return Ok(self.anchors[&id].clone());
        }
        self.charge(1, 0, 0)?;
        let (value, anchor) = match event {
            Event::Scalar(s, style, id, None) => {
                self.charge(0, 0, s.len())?;
                (
                    scalar(s, style).map_err(|e| format!("line {}: {e}", mark.line()))?,
                    id,
                )
            }
            Event::MappingStart(id, None) => {
                let mut map = Map::new();
                loop {
                    let (ev, keymark) = self.next()?;
                    if ev == Event::MappingEnd {
                        break;
                    }
                    let Event::Scalar(key, _, 0, None) = ev else {
                        return Err(format!(
                            "line {}: keys must be untagged strings, without anchors",
                            keymark.line()
                        ));
                    };
                    if key == "<<" {
                        return Err(format!(
                            "line {}: YAML merge keys are not supported; use templates",
                            keymark.line()
                        ));
                    }
                    if map.contains_key(&key) {
                        return Err(format!(
                            "line {}: duplicate key {}",
                            keymark.line(),
                            joined(path, &key)
                        ));
                    }
                    self.charge(1, 1, key.len())?;
                    let value_event = self.next()?;
                    let value = self.node(value_event, depth + 1, &joined(path, &key))?;
                    map.insert(key, value);
                }
                (Value::Object(map), id)
            }
            Event::SequenceStart(id, None) => {
                let mut values = Vec::new();
                loop {
                    let ev = self.next()?;
                    if ev.0 == Event::SequenceEnd {
                        break;
                    }
                    // Every element is an entry, charged before the element is
                    // built or retained. The parser has already produced its
                    // event: the lexer's own token is not bounded here, only
                    // by the document's byte limit.
                    self.charge(0, 1, 0)?;
                    values.push(self.node(ev, depth + 1, path)?);
                }
                (Value::Array(values), id)
            }
            _ => {
                return Err(format!(
                    "line {}: tags or unexpected YAML structure",
                    mark.line()
                ));
            }
        };
        if anchor != 0 {
            // Anchors are retained in addition to the output tree. Bound that copy too.
            let (n, e, b, _) = weight(&value);
            self.charge(n, e, b)?;
            self.anchors.insert(anchor, value.clone());
        }
        Ok(value)
    }
}

fn scalar(s: String, style: TScalarStyle) -> Result<Value, String> {
    if style != TScalarStyle::Plain {
        return Ok(Value::String(s));
    }
    match s.as_str() {
        "true" => return Ok(true.into()),
        "false" => return Ok(false.into()),
        _ => (),
    }
    let lower = s.to_ascii_lowercase();
    if s.is_empty()
        || [
            "null", "~", "yes", "no", "on", "off", "y", "n", "true", "false", ".nan", ".inf",
            "+.inf", "-.inf",
        ]
        .contains(&lower.as_str())
    {
        return Err(format!(
            "ambiguous scalar {s:?}; use true/false or a quoted string"
        ));
    }
    if s.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '+') {
        if let Ok(value) = serde_json::from_str::<Value>(&s)
            && value.is_number()
        {
            return Ok(value);
        }
        // IPs and URLs are strings, but alternate numeric spellings are not.
        if !s.contains('.') && !s.contains('/') && !s.contains(char::is_alphabetic)
            || s.starts_with("0x")
            || s.starts_with("0o")
        {
            return Err(format!(
                "non-canonical number {s:?}; use decimal without leading zeroes"
            ));
        }
    }
    Ok(Value::String(s))
}
