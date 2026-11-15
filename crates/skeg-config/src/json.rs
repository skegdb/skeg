// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! JSON read under the loader's limits, counted while parsing: no node is
//! read past the budget, no container past the depth, no key twice.
//!
//! The convention is the YAML reader's: a node is any value or object key;
//! an entry is an array element or an object member, over the whole
//! document; a node's depth is one more than its parent's, the root's is
//! one, and every node, scalar or container, is at most [`MAX_DEPTH`]. Every node but the root comes with an entry, at most two per
//! entry, so the node limit holds whenever the entry limit does. The reader takes any JSON with this shape: canonical bytes
//! (sorted keys, no insignificant whitespace) are what a writer produces,
//! not what this reader requires.

use serde::de::{DeserializeSeed, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

pub use crate::document::{MAX_BYTES, MAX_DEPTH, MAX_ENTRIES, MAX_NODES};

/// What a document has used of the limits so far.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub nodes: usize,
    pub entries: usize,
}

impl Budget {
    /// One more node, refused at the limit before it is read.
    pub fn node(&mut self) -> Result<(), String> {
        if self.nodes >= MAX_NODES {
            return Err(format!("more than {MAX_NODES} nodes"));
        }
        self.nodes += 1;
        Ok(())
    }

    /// One more entry, refused at the limit before it is read.
    pub fn entry(&mut self) -> Result<(), String> {
        if self.entries >= MAX_ENTRIES {
            return Err(format!("more than {MAX_ENTRIES} entries"));
        }
        self.entries += 1;
        Ok(())
    }
}

/// A node at `depth`, refused past the limit before it is read.
pub fn enter(depth: usize) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err(format!("nested deeper than {MAX_DEPTH}"));
    }
    Ok(())
}

/// `bytes` as JSON within the limits, with no object holding a key twice.
pub fn decode(bytes: &[u8]) -> Result<Value, String> {
    if bytes.len() > MAX_BYTES {
        return Err(format!("more than {MAX_BYTES} bytes"));
    }
    let mut budget = Budget::default();
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let value = Node {
        budget: &mut budget,
        depth: 1,
        entry: false,
    }
    .deserialize(&mut de)
    .map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    Ok(value)
}

/// The next value: charged before it is read.
struct Node<'b> {
    budget: &'b mut Budget,
    depth: usize,
    entry: bool,
}

impl<'de> DeserializeSeed<'de> for Node<'_> {
    type Value = Value;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        if self.entry {
            self.budget.entry().map_err(D::Error::custom)?;
        }
        self.budget.node().map_err(D::Error::custom)?;
        enter(self.depth).map_err(D::Error::custom)?;
        d.deserialize_any(self)
    }
}

/// The next object key: an entry and a node, charged before it is read.
struct Key<'b> {
    budget: &'b mut Budget,
}

impl<'de> DeserializeSeed<'de> for Key<'_> {
    type Value = String;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<String, D::Error> {
        self.budget.entry().map_err(D::Error::custom)?;
        self.budget.node().map_err(D::Error::custom)?;
        <String as serde::Deserialize>::deserialize(d)
    }
}

impl<'de> Visitor<'de> for Node<'_> {
    type Value = Value;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JSON")
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = a.next_element_seed(Node {
            budget: &mut *self.budget,
            depth: self.depth + 1,
            entry: true,
        })? {
            out.push(v);
        }
        Ok(out.into())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(k) = a.next_key_seed(Key {
            budget: &mut *self.budget,
        })? {
            if out.contains_key(&k) {
                return Err(A::Error::custom(format!("{k} given twice")));
            }
            let v = a.next_value_seed(Node {
                budget: &mut *self.budget,
                depth: self.depth + 1,
                entry: false,
            })?;
            out.insert(k, v);
        }
        Ok(out.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` nested arrays around a scalar, or empty at the bottom.
    fn arrays(n: usize, leaf: bool) -> String {
        format!(
            "{}{}{}",
            "[".repeat(n),
            if leaf { "1" } else { "" },
            "]".repeat(n)
        )
    }

    /// `n` nested objects around a scalar, or empty at the bottom.
    fn objects(n: usize, leaf: bool) -> String {
        if leaf {
            format!("{}1{}", "{\"a\":".repeat(n), "}".repeat(n))
        } else {
            format!("{}{{}}{}", "{\"a\":".repeat(n - 1), "}".repeat(n - 1))
        }
    }

    /// Depth counts every node: 32 containers hold an empty one at the
    /// bottom, not a scalar, which would be the 33rd node down.
    #[test]
    fn depth_is_bounded_at_the_limit_for_every_node() {
        for shape in [arrays as fn(usize, bool) -> String, objects] {
            assert!(
                decode(shape(MAX_DEPTH - 1, true).as_bytes()).is_ok(),
                "31 and a scalar"
            );
            assert!(
                decode(shape(MAX_DEPTH, false).as_bytes()).is_ok(),
                "32, empty"
            );
            for refused in [
                shape(MAX_DEPTH, true),
                shape(MAX_DEPTH + 1, false),
                shape(MAX_DEPTH + 1, true),
            ] {
                assert!(
                    decode(refused.as_bytes()).unwrap_err().contains("deeper"),
                    "{refused}"
                );
            }
        }
    }

    /// JSON and YAML read the same document to the same verdict, at the
    /// parser, before any schema: depth and entries share one definition.
    #[test]
    fn json_and_yaml_agree_at_every_limit() {
        use crate::document::{Format, decode as yaml};
        let list = |n: usize| format!("[{}]", vec!["0"; n].join(","));
        let members = |n: usize| {
            format!(
                "{{{}}}",
                (0..n)
                    .map(|i| format!("\"k{i}\": 0"))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let nested_lists =
            |outer: usize, inner: usize| format!("[{}]", vec![list(inner); outer].join(","));
        let mut cases = Vec::new();
        for n in [MAX_DEPTH - 1, MAX_DEPTH, MAX_DEPTH + 1] {
            for leaf in [true, false] {
                cases.push(arrays(n, leaf));
                cases.push(objects(n, leaf));
            }
        }
        for n in [MAX_ENTRIES, MAX_ENTRIES + 1] {
            cases.push(list(n));
            cases.push(members(n));
        }
        // 64 lists of 63 elements: 64 + 64 * 63 = 4096 entries; one more element is past.
        cases.push(nested_lists(64, 63));
        cases.push(nested_lists(64, 63).replacen("[0", "[0,0", 1));
        for doc in cases {
            let j = decode(doc.as_bytes()).is_ok();
            let y = yaml(&doc, Format::Yaml).is_ok();
            assert_eq!(j, y, "json {j}, yaml {y}: {}...", &doc[..doc.len().min(60)]);
        }
        assert!(decode(nested_lists(64, 63).as_bytes()).is_ok());
        assert!(decode(nested_lists(64, 63).replacen("[0", "[0,0", 1).as_bytes()).is_err());
    }

    /// An alias's copy is charged its entries, elements included.
    #[test]
    fn yaml_alias_copies_are_charged_their_elements() {
        use crate::document::{Format, decode as yaml};
        let anchored = |n: usize| format!("a: &x [{}]\nb: *x\n", vec!["0"; n].join(","));
        // 2 members, n elements, n again for the anchor the reader keeps,
        // and n for the alias's copy: 2 + 3n.
        let n = (MAX_ENTRIES - 2) / 3;
        assert!(yaml(&anchored(n), Format::Yaml).is_ok());
        let e = yaml(&anchored(n + 1), Format::Yaml)
            .err()
            .expect("past the entries");
        assert!(e.contains("limit"), "{e}");
    }

    #[test]
    fn entries_are_bounded_at_the_limit() {
        let list = |n: usize| format!("[{}]", vec!["0"; n].join(","));
        assert!(decode(list(MAX_ENTRIES).as_bytes()).is_ok());
        assert!(
            decode(list(MAX_ENTRIES + 1).as_bytes())
                .unwrap_err()
                .contains("entries")
        );
        let members = |n: usize| {
            format!(
                "{{{}}}",
                (0..n)
                    .map(|i| format!("\"k{i}\":0"))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        assert!(decode(members(MAX_ENTRIES).as_bytes()).is_ok());
        assert!(
            decode(members(MAX_ENTRIES + 1).as_bytes())
                .unwrap_err()
                .contains("entries")
        );
    }

    /// The budget refuses at its limits without charging the refused one.
    /// A JSON document cannot reach the node limit first: every node past
    /// the root comes with an entry, two at most per entry (a key and its
    /// value), so nodes stay within 2 * `MAX_ENTRIES` + 1.
    #[test]
    fn nodes_are_bounded_at_the_limit() {
        let mut b = Budget {
            nodes: MAX_NODES - 1,
            entries: 0,
        };
        assert!(b.node().is_ok());
        assert!(b.node().is_err());
        assert_eq!(b.nodes, MAX_NODES, "a refused node was charged");
        let mut e = Budget {
            nodes: 0,
            entries: MAX_ENTRIES,
        };
        assert!(e.entry().is_err());
        assert_eq!(e.entries, MAX_ENTRIES);
        const { assert!(2 * MAX_ENTRIES < MAX_NODES) };
    }

    #[test]
    fn a_key_given_twice_is_refused_at_any_depth() {
        assert!(
            decode(br#"{"a":1,"a":2}"#)
                .unwrap_err()
                .contains("a given twice")
        );
        assert!(
            decode(br#"{"m":{"b":[{"c":1,"c":1}]}}"#)
                .unwrap_err()
                .contains("c given twice")
        );
    }

    /// Equivalent JSON is the same document: whitespace, key order, escapes
    /// and number spellings are the writer's concern.
    #[test]
    fn equivalent_json_reads_the_same() {
        let a = decode(br#"{"a":1,"b":"x"}"#).unwrap();
        for text in [
            &b"{\n  \"b\": \"x\",\n  \"a\": 1\n}"[..],
            br#"{"b":"x","a":1}"#,
            br#"{ "a" : 1 , "b" : "x" }"#,
        ] {
            assert_eq!(
                decode(text).unwrap(),
                a,
                "{}",
                String::from_utf8_lossy(text)
            );
        }
    }

    #[test]
    fn bytes_are_bounded_and_trailing_input_refused() {
        assert!(
            decode(&vec![b' '; MAX_BYTES + 1])
                .unwrap_err()
                .contains("bytes")
        );
        assert!(decode(b"{} {}").is_err());
    }
}
