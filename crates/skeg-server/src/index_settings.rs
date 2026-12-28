// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a `SKEG.VINDEX.CREATE` starts from before its keywords: the built-in
//! defaults, the configuration file's `index_defaults` over them, and a named
//! template over those.
//!
//! The file is checked by `skeg-config`, which resolves every template over
//! `index_defaults` and those over the built-in defaults; this module reads
//! the resolved tables into the values a contract is made of. A setting this
//! build does not apply is refused here, at the start, never ignored.

use std::collections::BTreeMap;

use serde_json::Value;
use skeg_vector::contract::{GraphKind, IndexContract, RerankSpec};
use skeg_vector::{QuantKind, Space};

/// One resolved table: everything a disk index's contract needs but its
/// keywords.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexBase {
    pub space: Space,
    pub graph: GraphKind,
    /// The space the graph is built in, where the file names one for this
    /// `space`; without it the graph follows the index's.
    pub graph_space: Option<Space>,
    pub code: QuantKind,
    pub degree: u32,
    pub l_build: u32,
    pub l: u32,
    pub rerank: RerankSpec,
    /// The size of the index's own row cache, in MiB.
    pub cache_mib: Option<u32>,
}

impl IndexBase {
    /// The contract a disk index gets from this table alone.
    #[must_use]
    pub fn contract(&self) -> IndexContract {
        let graph_space = self.graph_space.unwrap_or(self.space);
        let mut c =
            IndexContract::with_defaults(self.space, self.graph, graph_space, self.code, self.l);
        c.graph.degree = self.degree;
        c.graph.l_build = self.l_build;
        c.rerank = self.rerank;
        c.cache_mib = self.cache_mib;
        c
    }
}

/// The `index_defaults` and the templates a server creates indexes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSettings {
    defaults: IndexBase,
    templates: BTreeMap<String, IndexBase>,
}

impl IndexSettings {
    /// The built-in defaults and no template: a server started without a
    /// configuration file.
    #[must_use]
    pub fn builtin() -> Self {
        let defaults = skeg_config::schema::index_settings(None, None, "index_defaults")
            .expect("the built-in index settings are valid");
        Self::from_checked(&defaults, &Value::Object(serde_json::Map::new()))
            .expect("this build applies its own defaults")
    }

    /// Read the `index_defaults` and `templates` tables the configuration
    /// checker resolved.
    ///
    /// # Errors
    ///
    /// A table this build cannot read or a setting it does not apply, named
    /// by its path.
    pub fn from_checked(defaults: &Value, templates: &Value) -> Result<Self, String> {
        let defaults = base("index_defaults", defaults)?;
        let templates = templates
            .as_object()
            .ok_or("templates: expected table")?
            .iter()
            .map(|(name, t)| Ok((name.clone(), base(&format!("templates.{name}"), t)?)))
            .collect::<Result<_, String>>()?;
        Ok(Self {
            defaults,
            templates,
        })
    }

    /// The table a create starts from: the template it names, else the
    /// defaults.
    ///
    /// # Errors
    ///
    /// An unknown template, with the names that exist.
    pub fn base(&self, template: Option<&str>) -> Result<IndexBase, String> {
        match template {
            None => Ok(self.defaults),
            Some(name) => self.templates.get(name).copied().ok_or_else(|| {
                let known: Vec<&str> = self.templates.keys().map(String::as_str).collect();
                format!(
                    "unknown TEMPLATE '{name}'; this server knows: {}",
                    if known.is_empty() {
                        "none".to_owned()
                    } else {
                        known.join(", ")
                    }
                )
            }),
        }
    }
}

/// The name of a component's `type`, its version dropped: the checker
/// accepts version 1 only.
fn type_name<'a>(path: &str, table: &'a Value) -> Result<&'a str, String> {
    let ty = table["type"]
        .as_str()
        .ok_or_else(|| format!("{path}.type: expected string"))?;
    Ok(ty.split_once('@').map_or(ty, |(name, _)| name))
}

fn uint(path: &str, value: &Value) -> Result<u32, String> {
    value
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| format!("{path}: expected an integer that fits 32 bits"))
}

fn base(path: &str, t: &Value) -> Result<IndexBase, String> {
    let space = Space::from_name(type_name(&format!("{path}.space"), &t["space"])?)
        .ok_or_else(|| format!("{path}.space: not served by this build"))?;
    let graph = GraphKind::from_name(type_name(&format!("{path}.graph"), &t["graph"])?)
        .ok_or_else(|| format!("{path}.graph: not served by this build"))?;
    let code_name = type_name(&format!("{path}.code"), &t["code"])?;
    let code = QuantKind::wire_kinds()
        .iter()
        .map(|(_, k)| *k)
        .find(|k| k.wire_name() == Some(code_name))
        .ok_or_else(|| format!("{path}.code: not served by this build"))?;
    let graph_space = match t["graph"]["space"].as_str() {
        None => None,
        Some(name) => Some(
            Space::from_name(name)
                .ok_or_else(|| format!("{path}.graph.space: not served by this build"))?,
        ),
    };
    Ok(IndexBase {
        space,
        graph,
        graph_space,
        code,
        degree: uint(&format!("{path}.graph.degree"), &t["graph"]["degree"])?,
        l_build: uint(&format!("{path}.graph.l_build"), &t["graph"]["l_build"])?,
        l: uint(&format!("{path}.search.l"), &t["search"]["l"])?,
        rerank: RerankSpec {
            mult: uint(&format!("{path}.rerank.mult"), &t["rerank"]["mult"])?,
            floor: uint(&format!("{path}.rerank.floor"), &t["rerank"]["floor"])?,
            stop: t["rerank"]["stop"]
                .as_bool()
                .ok_or_else(|| format!("{path}.rerank.stop: expected true or false"))?,
        },
        cache_mib: match &t["cache"]["size"] {
            Value::Null => None,
            size => Some(uint(&format!("{path}.cache.size"), size)?),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checked(defaults: &str, templates: &str) -> Result<IndexSettings, String> {
        let defaults: Value = serde_json::from_str(defaults).unwrap();
        let templates: Value = serde_json::from_str(templates).unwrap();
        let d = skeg_config::schema::index_settings(Some(&defaults), None, "index_defaults")?;
        let t = skeg_config::schema::templates(Some(&templates), &d)?;
        IndexSettings::from_checked(&d, &t)
    }

    /// The built-in table is the contract an index created before contracts
    /// existed carries: changing one default changes both or neither.
    #[test]
    fn the_builtin_base_is_the_legacy_contract() {
        let b = IndexSettings::builtin().base(None).unwrap();
        let legacy = IndexContract::legacy_cosine(b.code, b.l);
        assert_eq!(
            (b.space, b.graph, b.degree, b.l_build, b.rerank),
            (
                legacy.space,
                legacy.graph.kind,
                legacy.graph.degree,
                legacy.graph.l_build,
                legacy.rerank
            )
        );
        assert_eq!(b.code, QuantKind::TurboQuant { bits: 2 });
    }

    #[test]
    fn a_template_starts_from_the_defaults_and_overrides_them() {
        let s = checked(
            r#"{"code":{"type":"tq4"},"rerank":{"mult":3,"stop":true}}"#,
            r#"{"small":{"code":{"type":"int8"},"search":{"l":33}},"whole":{"rerank":{"stop":false}}}"#,
        )
        .unwrap();
        let d = s.base(None).unwrap();
        assert_eq!(
            (d.code, d.rerank.mult, d.rerank.stop),
            (QuantKind::TurboQuant { bits: 4 }, 3, true)
        );
        let t = s.base(Some("small")).unwrap();
        assert_eq!((t.code, t.l, t.rerank.mult), (QuantKind::Int8, 33, 3));
        assert!(t.rerank.stop);
        assert!(!s.base(Some("whole")).unwrap().rerank.stop);
        let err = s.base(Some("large")).unwrap_err();
        assert!(err.contains("large") && err.contains("small"), "{err}");
    }

    /// A graph space is chosen for a metric: it holds for the table that sets
    /// both and for those over it, until one sets the metric again.
    #[test]
    fn a_graph_space_holds_until_the_metric_is_set_again() {
        let s = checked(
            r#"{"space":{"type":"dot"},"graph":{"space":"cosine"}}"#,
            r#"{"same":{"search":{"l":33}},
                "again":{"space":{"type":"dot"}},
                "both":{"space":{"type":"dot"},"graph":{"space":"dot"}},
                "graph":{"graph":{"space":"dot"}}}"#,
        )
        .unwrap();
        let of = |t: Option<&str>| {
            let b = s.base(t).unwrap();
            (b.space, b.graph_space)
        };
        assert_eq!(of(None), (Space::Dot, Some(Space::Cosine)));
        assert_eq!(of(Some("same")), (Space::Dot, Some(Space::Cosine)));
        assert_eq!(of(Some("again")), (Space::Dot, None));
        assert_eq!(of(Some("both")), (Space::Dot, Some(Space::Dot)));
        assert_eq!(of(Some("graph")), (Space::Dot, Some(Space::Dot)));
        let l2 = checked(
            r#"{"space":{"type":"l2"},"graph":{"space":"cosine"}}"#,
            "{}",
        )
        .unwrap();
        let b = l2.base(None).unwrap();
        assert_eq!((b.space, b.graph_space), (Space::L2, Some(Space::Cosine)));
        let err = checked(r#"{"graph":{"space":"l3"}}"#, "{}").unwrap_err();
        assert!(err.contains("index_defaults.graph.space"), "{err}");
    }

    #[test]
    fn an_index_has_a_cache_of_its_own_only_where_a_size_is_given() {
        let size = |defaults, template| {
            let s = checked(defaults, &format!(r#"{{"t":{template}}}"#)).unwrap();
            let of = |name| s.base(name).unwrap().contract().cache_mib;
            (of(None), of(Some("t")))
        };
        assert_eq!(size("{}", "{}"), (None, None));
        assert_eq!(size("{}", r#"{"cache":{"size":0}}"#), (None, Some(0)));
        let defaults = r#"{"cache":{"size":64}}"#;
        assert_eq!(size(defaults, "{}"), (Some(64), Some(64)));
        assert_eq!(
            size(defaults, r#"{"cache":{"size":8}}"#),
            (Some(64), Some(8))
        );
    }
}
