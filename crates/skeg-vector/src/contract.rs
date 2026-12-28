// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What an index is: its metric, its graph, its code and its search and
//! rerank parameters, fixed when the index is created.
//!
//! Candidates are selected in the graph's space: the graph and the codes are
//! built there, and the walk over them runs there. Results are scored in the
//! index's space: the exact rerank on the stored f32, the score returned and
//! the merge across shards. The search budget `L` belongs to neither.
//! Changing the graph or the codes rebuilds the files; anything else rewrites
//! the contract ([`plan_alter`]).
//!
//! The persisted form is
//!
//! ```text
//! [u16 len][entry]*[u32 crc32c]
//! entry = [u8 role][u8 type][u8 version][u8 space][u16 plen][params]
//! params = ([u8 id][u64 value])*
//! ```
//!
//! where `len` counts the entry bytes, `plen` the parameter bytes, and the
//! CRC covers `len` and the entries. Every code is fixed once and never
//! reused, and every parameter is stored resolved, so a default that changes
//! in a later build cannot change an index that already exists. A value this
//! build does not know refuses the contract: nothing is guessed.

use crate::{QuantKind, Space};

/// The largest encoded contract, CRC included.
pub const MAX_CONTRACT_BYTES: usize = 512;

const L_BUILD_MAX: u32 = to_u32(crate::vamana::MAX_L_BUILD);
const L_SEARCH_MAX: u32 = to_u32(crate::vamana::MAX_L_SEARCH);

const fn to_u32(n: usize) -> u32 {
    assert!(n <= u32::MAX as usize);
    #[allow(clippy::cast_possible_truncation)]
    {
        n as u32
    }
}

/// The kind of graph an index walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphKind {
    Vamana,
}

impl GraphKind {
    pub const ALL: &'static [GraphKind] = &[GraphKind::Vamana];

    /// The name a request and a reply use for this kind of graph.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            GraphKind::Vamana => "vamana",
        }
    }

    /// The kind named `name`, case ignored.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|k| k.name().eq_ignore_ascii_case(name))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphSpec {
    pub kind: GraphKind,
    /// The space the graph and the codes are built and walked in.
    pub space: Space,
    pub degree: u32,
    pub l_build: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchSpec {
    pub l: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RerankSpec {
    pub mult: u32,
    pub floor: u32,
    /// End the exact reads of a query once the rows it has read say that no
    /// later one can enter its result. Acts on a cosine index with tq2 or tq4
    /// codes; any other reads its whole budget.
    pub stop: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexContract {
    /// The space results are reranked, scored and merged in.
    pub space: Space,
    pub graph: GraphSpec,
    pub code: QuantKind,
    pub search: SearchSpec,
    pub rerank: RerankSpec,
    /// The most the row cache of this index takes over all its shards, in
    /// MiB, within the server's; without it, whatever the server's has left.
    pub cache_mib: Option<u32>,
}

/// What an ALTER from one contract to another has to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlterPlan {
    NoOp,
    /// Only query-time settings change: rewrite the contract.
    ContractOnly,
    /// The graph or the codes change: rebuild the files.
    Rebuild,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractError {
    Truncated,
    TooLong(usize),
    Crc {
        stored: u32,
        computed: u32,
    },
    UnknownRole(u8),
    DuplicateRole(u8),
    MissingRole(u8),
    UnknownType {
        role: u8,
        ty: u8,
    },
    UnknownVersion {
        role: u8,
        version: u8,
    },
    UnknownSpace {
        role: u8,
        space: u8,
    },
    BadParamLen {
        role: u8,
        plen: u16,
    },
    UnknownParam {
        role: u8,
        id: u8,
    },
    DuplicateParam {
        role: u8,
        id: u8,
    },
    MissingParam {
        role: u8,
        id: u8,
    },
    ParamOutOfRange {
        role: u8,
        id: u8,
        value: u64,
    },
    /// A code with no persisted form (PQ, or `TurboQuant` with other bits).
    NoCode(QuantKind),
    /// A well-formed contract this build does not serve.
    Unsupported(String),
}

const ROLE_SPACE: u8 = 1;
const ROLE_GRAPH: u8 = 2;
const ROLE_CODE: u8 = 3;
const ROLE_SEARCH: u8 = 4;
const ROLE_RERANK: u8 = 5;
const ROLES: [u8; 5] = [ROLE_SPACE, ROLE_GRAPH, ROLE_CODE, ROLE_SEARCH, ROLE_RERANK];

const VERSION: u8 = 1;
const VAMANA: u8 = 1;
const FIXED_L: u8 = 1;
const EXACT: u8 = 1;

const GRAPH_DEGREE: u8 = 1;
const GRAPH_L_BUILD: u8 = 2;
const SEARCH_L: u8 = 1;
const RERANK_MULT: u8 = 1;
const RERANK_FLOOR: u8 = 2;
/// Written, as 1, only by an index that has it on.
const RERANK_STOP: u8 = 3;
/// Written only by an index that has a size of its own.
const RERANK_CACHE_MIB: u8 = 4;

/// The parameter ids a role accepts. Ids are small, so a decoded set is an
/// array indexed by id.
const fn param_ids(role: u8) -> &'static [u8] {
    match role {
        ROLE_GRAPH => &[GRAPH_DEGREE, GRAPH_L_BUILD],
        ROLE_SEARCH => &[SEARCH_L],
        ROLE_RERANK => &[RERANK_MULT, RERANK_FLOOR, RERANK_STOP, RERANK_CACHE_MIB],
        _ => &[],
    }
}

const fn space_code(space: Space) -> u8 {
    match space {
        Space::Cosine => 1,
        Space::Dot => 2,
        Space::L2 => 3,
    }
}

const fn space_from_code(code: u8) -> Option<Space> {
    match code {
        1 => Some(Space::Cosine),
        2 => Some(Space::Dot),
        3 => Some(Space::L2),
        _ => None,
    }
}

/// Whether a code's estimate keeps a row's length, as ranking by inner
/// product or distance needs.
const fn keeps_length(code: QuantKind) -> bool {
    matches!(code, QuantKind::TurboQuant { bits: 2 | 4 })
}

/// Whether a flat index serves `code` in `space`. It walks no graph: in dot
/// and L2 it takes exact f32 or a code that keeps a row's length.
///
/// # Errors
/// [`ContractError::Unsupported`] naming the code and what is allowed.
pub fn flat_supported(space: Space, code: QuantKind) -> Result<(), ContractError> {
    if space == Space::Cosine || code == QuantKind::F32 || keeps_length(code) {
        return Ok(());
    }
    Err(ContractError::Unsupported(format!(
        "code {} on a flat {} index; served: f32, tq2, tq4",
        code.wire_name().unwrap_or("?"),
        space.name()
    )))
}

/// The graphs this build serves: index space, graph kind, graph space.
const SERVED_GRAPHS: &[(Space, GraphKind, Space)] = &[
    (Space::Cosine, GraphKind::Vamana, Space::Cosine),
    (Space::Dot, GraphKind::Vamana, Space::Dot),
    (Space::Dot, GraphKind::Vamana, Space::Cosine),
    (Space::L2, GraphKind::Vamana, Space::L2),
    (Space::L2, GraphKind::Vamana, Space::Cosine),
];
const SERVED_DEGREE: u32 = 64;

impl IndexContract {
    /// The contract of an index written before contracts were persisted:
    /// cosine, the code its record names and the `l` its graph header
    /// carries, every other parameter at the default those builds used.
    #[must_use]
    pub fn legacy_cosine(code: QuantKind, l: u32) -> Self {
        Self::with_defaults(Space::Cosine, GraphKind::Vamana, Space::Cosine, code, l)
    }

    /// A contract with the given spaces, graph, code and `l`, every other
    /// parameter at this build's default. Not checked: see [`Self::supported`].
    #[must_use]
    pub fn with_defaults(
        space: Space,
        graph: GraphKind,
        graph_space: Space,
        code: QuantKind,
        l: u32,
    ) -> Self {
        Self {
            space,
            graph: GraphSpec {
                kind: graph,
                space: graph_space,
                degree: SERVED_DEGREE,
                l_build: to_u32(crate::vamana::DEFAULT_L_BUILD),
            },
            code,
            search: SearchSpec { l },
            rerank: crate::vamana::DEFAULT_RERANK,
            cache_mib: None,
        }
    }

    /// # Errors
    /// [`ContractError::NoCode`] for a code with no persisted form.
    pub fn encode(&self) -> Result<Vec<u8>, ContractError> {
        let code = self
            .code
            .to_wire()
            .ok_or(ContractError::NoCode(self.code))?;
        let mut rerank = vec![
            (RERANK_MULT, self.rerank.mult),
            (RERANK_FLOOR, self.rerank.floor),
        ];
        if self.rerank.stop {
            rerank.push((RERANK_STOP, 1));
        }
        rerank.extend(self.cache_mib.map(|mib| (RERANK_CACHE_MIB, mib)));
        let entries: [(u8, u8, u8, &[(u8, u32)]); 5] = [
            (ROLE_SPACE, space_code(self.space), 0, &[]),
            (
                ROLE_GRAPH,
                match self.graph.kind {
                    GraphKind::Vamana => VAMANA,
                },
                space_code(self.graph.space),
                &[
                    (GRAPH_DEGREE, self.graph.degree),
                    (GRAPH_L_BUILD, self.graph.l_build),
                ],
            ),
            (ROLE_CODE, code, 0, &[]),
            (ROLE_SEARCH, FIXED_L, 0, &[(SEARCH_L, self.search.l)]),
            (ROLE_RERANK, EXACT, 0, &rerank),
        ];
        let mut out = vec![0, 0];
        for (role, ty, space, params) in entries {
            out.extend_from_slice(&[role, ty, VERSION, space]);
            let plen = u16::try_from(params.len() * 9).expect("a handful of parameters");
            out.extend_from_slice(&plen.to_le_bytes());
            for &(id, value) in params {
                out.push(id);
                out.extend_from_slice(&u64::from(value).to_le_bytes());
            }
        }
        let len = u16::try_from(out.len() - 2).expect("a fixed set of entries");
        out[..2].copy_from_slice(&len.to_le_bytes());
        let crc = crc32c::crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert!(out.len() <= MAX_CONTRACT_BYTES);
        Ok(out)
    }

    /// Decode one contract from the front of `bytes`, returning it and the
    /// bytes it took. Bytes after it are left to the caller.
    ///
    /// # Errors
    /// Any value this build does not know, a wrong CRC, a truncated or
    /// oversized contract.
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), ContractError> {
        let len_bytes = bytes.get(..2).ok_or(ContractError::Truncated)?;
        let len = usize::from(u16::from_le_bytes([len_bytes[0], len_bytes[1]]));
        let total = 2 + len + 4;
        if total > MAX_CONTRACT_BYTES {
            return Err(ContractError::TooLong(total));
        }
        let whole = bytes.get(..total).ok_or(ContractError::Truncated)?;
        let (covered, crc) = whole.split_at(2 + len);
        let stored = u32::from_le_bytes(crc.try_into().expect("four bytes"));
        let computed = crc32c::crc32c(covered);
        if stored != computed {
            return Err(ContractError::Crc { stored, computed });
        }

        let mut space = None;
        let mut graph = None;
        let mut code = None;
        let mut search = None;
        let mut rerank = None;
        let mut cache_mib = None;
        let mut seen = [false; 256];
        let mut body = &covered[2..];
        while !body.is_empty() {
            let head = body.get(..6).ok_or(ContractError::Truncated)?;
            let (role, ty, version, space_byte) = (head[0], head[1], head[2], head[3]);
            let plen = u16::from_le_bytes([head[4], head[5]]);
            if !ROLES.contains(&role) {
                return Err(ContractError::UnknownRole(role));
            }
            if std::mem::replace(&mut seen[usize::from(role)], true) {
                return Err(ContractError::DuplicateRole(role));
            }
            if version != VERSION {
                return Err(ContractError::UnknownVersion { role, version });
            }
            if plen % 9 != 0 {
                return Err(ContractError::BadParamLen { role, plen });
            }
            let raw = body
                .get(6..6 + usize::from(plen))
                .ok_or(ContractError::Truncated)?;
            body = &body[6 + usize::from(plen)..];
            let params = Params::read(role, raw)?;
            let no_space = || {
                if space_byte == 0 {
                    Ok(())
                } else {
                    Err(ContractError::UnknownSpace {
                        role,
                        space: space_byte,
                    })
                }
            };
            let unknown_type = ContractError::UnknownType { role, ty };
            match role {
                ROLE_SPACE => {
                    no_space()?;
                    space = Some(space_from_code(ty).ok_or(unknown_type)?);
                }
                ROLE_GRAPH => {
                    let kind = match ty {
                        VAMANA => GraphKind::Vamana,
                        _ => return Err(unknown_type),
                    };
                    let graph_space =
                        space_from_code(space_byte).ok_or(ContractError::UnknownSpace {
                            role,
                            space: space_byte,
                        })?;
                    graph = Some(GraphSpec {
                        kind,
                        space: graph_space,
                        degree: params.get(GRAPH_DEGREE)?,
                        l_build: params.get(GRAPH_L_BUILD)?,
                    });
                }
                ROLE_CODE => {
                    no_space()?;
                    code = Some(QuantKind::from_wire(ty).ok_or(unknown_type)?);
                }
                ROLE_SEARCH => {
                    no_space()?;
                    if ty != FIXED_L {
                        return Err(unknown_type);
                    }
                    search = Some(SearchSpec {
                        l: params.get(SEARCH_L)?,
                    });
                }
                ROLE_RERANK => {
                    no_space()?;
                    if ty != EXACT {
                        return Err(unknown_type);
                    }
                    rerank = Some(RerankSpec {
                        mult: params.get(RERANK_MULT)?,
                        floor: params.get(RERANK_FLOOR)?,
                        stop: params.get_flag(RERANK_STOP)?,
                    });
                    if params.values[usize::from(RERANK_CACHE_MIB)].is_some() {
                        cache_mib = Some(params.get(RERANK_CACHE_MIB)?);
                    }
                }
                _ => unreachable!("roles checked above"),
            }
        }
        let contract = Self {
            space: space.ok_or(ContractError::MissingRole(ROLE_SPACE))?,
            graph: graph.ok_or(ContractError::MissingRole(ROLE_GRAPH))?,
            code: code.ok_or(ContractError::MissingRole(ROLE_CODE))?,
            search: search.ok_or(ContractError::MissingRole(ROLE_SEARCH))?,
            rerank: rerank.ok_or(ContractError::MissingRole(ROLE_RERANK))?,
            cache_mib,
        };
        Ok((contract, total))
    }

    /// Whether this build serves the contract.
    ///
    /// # Errors
    /// [`ContractError::Unsupported`] naming the value and what is allowed.
    pub fn supported(&self) -> Result<(), ContractError> {
        let refuse = |what: String| Err(ContractError::Unsupported(what));
        let graph = (self.space, self.graph.kind, self.graph.space);
        if !SERVED_GRAPHS.contains(&graph) {
            return refuse(format!(
                "index space {:?} with a {:?} graph in {:?}; served: {SERVED_GRAPHS:?}; \
                 use GRAPHSPACE cosine",
                graph.0, graph.1, graph.2
            ));
        }
        match self.code {
            QuantKind::Int8 | QuantKind::TurboQuant { bits: 1 | 2 | 4 } => {}
            other => return refuse(format!("code {other:?}; served: int8, tq1, tq2, tq4")),
        }
        // A dot or L2 graph walks codes that estimate the inner product: tq2
        // and tq4 keep the norm in their per-row scale; int8 and tq1 are not
        // measured there. A cosine graph walks its cosine codes whatever
        // space the index scores in.
        let under = match self.graph.space {
            Space::Cosine => None,
            Space::Dot => Some("a dot"),
            Space::L2 => Some("an l2"),
        };
        if let Some(under) = under
            && !keeps_length(self.code)
        {
            return refuse(format!(
                "code {:?} under {under} graph; served: tq2, tq4",
                self.code
            ));
        }
        if self.graph.degree != SERVED_DEGREE {
            return refuse(format!(
                "graph degree {}; served: {SERVED_DEGREE}",
                self.graph.degree
            ));
        }
        if !(1..=L_BUILD_MAX).contains(&self.graph.l_build) {
            return refuse(format!(
                "graph l_build {}; served: 1..={L_BUILD_MAX}",
                self.graph.l_build
            ));
        }
        if !(1..=L_SEARCH_MAX).contains(&self.search.l) {
            return refuse(format!(
                "search l {}; served: 1..={L_SEARCH_MAX}",
                self.search.l
            ));
        }
        if self.rerank.mult == 0 || self.rerank.floor == 0 {
            return refuse(format!(
                "rerank mult {} floor {}; both must be at least 1",
                self.rerank.mult, self.rerank.floor
            ));
        }
        Ok(())
    }
}

/// One role's decoded parameters.
struct Params {
    role: u8,
    values: [Option<u64>; 256],
}

impl Params {
    fn read(role: u8, raw: &[u8]) -> Result<Self, ContractError> {
        let mut values = [None; 256];
        for p in raw.chunks_exact(9) {
            let id = p[0];
            if !param_ids(role).contains(&id) {
                return Err(ContractError::UnknownParam { role, id });
            }
            let value = u64::from_le_bytes(p[1..].try_into().expect("eight bytes"));
            if values[usize::from(id)].replace(value).is_some() {
                return Err(ContractError::DuplicateParam { role, id });
            }
        }
        Ok(Self { role, values })
    }

    fn get(&self, id: u8) -> Result<u32, ContractError> {
        let role = self.role;
        let value = self.values[usize::from(id)].ok_or(ContractError::MissingParam { role, id })?;
        u32::try_from(value).map_err(|_| ContractError::ParamOutOfRange { role, id, value })
    }

    /// A parameter that is 1 where it is set and absent otherwise.
    fn get_flag(&self, id: u8) -> Result<bool, ContractError> {
        let role = self.role;
        match self.values[usize::from(id)] {
            None => Ok(false),
            Some(1) => Ok(true),
            Some(value) => Err(ContractError::ParamOutOfRange { role, id, value }),
        }
    }
}

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => write!(f, "index contract truncated"),
            Self::TooLong(n) => {
                write!(f, "index contract of {n} bytes, over {MAX_CONTRACT_BYTES}")
            }
            Self::Crc { stored, computed } => write!(
                f,
                "index contract CRC {stored:#010x} does not match {computed:#010x}"
            ),
            Self::UnknownRole(r) => write!(f, "index contract: unknown role {r}"),
            Self::DuplicateRole(r) => write!(f, "index contract: role {r} given twice"),
            Self::MissingRole(r) => write!(f, "index contract: role {r} missing"),
            Self::UnknownType { role, ty } => {
                write!(f, "index contract: unknown type {ty} for role {role}")
            }
            Self::UnknownVersion { role, version } => {
                write!(
                    f,
                    "index contract: unknown version {version} for role {role}"
                )
            }
            Self::UnknownSpace { role, space } => {
                write!(f, "index contract: unknown space {space} for role {role}")
            }
            Self::BadParamLen { role, plen } => write!(
                f,
                "index contract: parameter length {plen} for role {role} is not a whole number of parameters"
            ),
            Self::UnknownParam { role, id } => {
                write!(f, "index contract: unknown parameter {id} for role {role}")
            }
            Self::DuplicateParam { role, id } => {
                write!(
                    f,
                    "index contract: parameter {id} for role {role} given twice"
                )
            }
            Self::MissingParam { role, id } => {
                write!(f, "index contract: parameter {id} for role {role} missing")
            }
            Self::ParamOutOfRange { role, id, value } => write!(
                f,
                "index contract: parameter {id} for role {role} is {value}, over {}",
                u32::MAX
            ),
            Self::NoCode(code) => write!(f, "code {code:?} has no persisted form"),
            Self::Unsupported(what) => write!(f, "index contract not served: {what}"),
        }
    }
}

impl std::error::Error for ContractError {}

/// What an ALTER asks for: the fields it names. The rest come from the
/// template it names, and without one stay as they are.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContractChange {
    /// What a create from the template alone would give.
    pub template: Option<IndexContract>,
    pub space: Option<Space>,
    pub graph: Option<GraphKind>,
    pub graph_space: Option<Space>,
    pub code: Option<QuantKind>,
    pub l: Option<u32>,
}

impl ContractChange {
    /// `old` with this change made. A new space takes the graph with it
    /// unless the graph's own is named, as at a create.
    #[must_use]
    pub fn apply(&self, old: &IndexContract) -> IndexContract {
        let from = self.template.as_ref().unwrap_or(old);
        let mut new = *from;
        new.space = self.space.unwrap_or(from.space);
        new.graph.kind = self.graph.unwrap_or(from.graph.kind);
        new.graph.space = self.graph_space.or(self.space).unwrap_or(from.graph.space);
        new.code = self.code.unwrap_or(from.code);
        new.search.l = self.l.unwrap_or(from.search.l);
        new
    }
}

/// An ALTER rebuilds when the graph or the codes change, since both are
/// files built in the graph's space; anything else is read at query time.
#[must_use]
pub fn plan_alter(old: &IndexContract, new: &IndexContract) -> AlterPlan {
    if old == new {
        AlterPlan::NoOp
    } else if old.graph != new.graph || old.code != new.code {
        AlterPlan::Rebuild
    } else {
        AlterPlan::ContractOnly
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const DISK_CODES: [QuantKind; 4] = [
        QuantKind::Int8,
        QuantKind::TurboQuant { bits: 1 },
        QuantKind::TurboQuant { bits: 2 },
        QuantKind::TurboQuant { bits: 4 },
    ];

    fn base() -> IndexContract {
        IndexContract::legacy_cosine(QuantKind::TurboQuant { bits: 2 }, 100)
    }

    /// A contract built from raw entries `(role, type, version, space,
    /// params)` with a valid length and CRC, so a test reaches the check it
    /// targets and not the CRC.
    fn raw(entries: &[(u8, u8, u8, u8, &[(u8, u64)])]) -> Vec<u8> {
        let mut body = Vec::new();
        for &(role, ty, version, space, params) in entries {
            body.extend_from_slice(&[role, ty, version, space]);
            let plen = u16::try_from(params.len() * 9).unwrap();
            body.extend_from_slice(&plen.to_le_bytes());
            for &(id, value) in params {
                body.push(id);
                body.extend_from_slice(&value.to_le_bytes());
            }
        }
        seal(&body)
    }

    fn seal(body: &[u8]) -> Vec<u8> {
        let mut out = u16::try_from(body.len()).unwrap().to_le_bytes().to_vec();
        out.extend_from_slice(body);
        let crc = crc32c::crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// The raw entries `base()` encodes to, as a starting point to change
    /// one value at a time.
    fn base_entries() -> Vec<(u8, u8, u8, u8, Vec<(u8, u64)>)> {
        let c = base();
        let bytes = c.encode().unwrap();
        let len = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let mut body = &bytes[2..2 + len];
        let mut out = Vec::new();
        while !body.is_empty() {
            let (role, ty, version, space) = (body[0], body[1], body[2], body[3]);
            let plen = usize::from(u16::from_le_bytes([body[4], body[5]]));
            let params = body[6..6 + plen]
                .chunks(9)
                .map(|p| (p[0], u64::from_le_bytes(p[1..9].try_into().unwrap())))
                .collect();
            out.push((role, ty, version, space, params));
            body = &body[6 + plen..];
        }
        out
    }

    fn reseal(entries: &[(u8, u8, u8, u8, Vec<(u8, u64)>)]) -> Vec<u8> {
        let borrowed: Vec<_> = entries
            .iter()
            .map(|(r, t, v, s, p)| (*r, *t, *v, *s, p.as_slice()))
            .collect();
        raw(&borrowed)
    }

    #[test]
    fn the_legacy_contract_is_what_older_builds_ran() {
        for code in DISK_CODES {
            let c = IndexContract::legacy_cosine(code, 137);
            assert_eq!(c.space, Space::Cosine);
            assert_eq!(c.graph.kind, GraphKind::Vamana);
            assert_eq!(c.graph.space, Space::Cosine);
            assert_eq!(c.graph.degree, 64);
            assert_eq!(c.graph.l_build, 48);
            assert_eq!(c.code, code);
            assert_eq!(c.search.l, 137);
            assert_eq!(
                c.rerank,
                RerankSpec {
                    mult: 8,
                    floor: 64,
                    stop: false
                }
            );
            c.supported().unwrap();
        }
    }

    #[test]
    fn a_contract_round_trips_and_reports_its_length() {
        for code in DISK_CODES {
            let c = IndexContract::legacy_cosine(code, 100);
            let bytes = c.encode().unwrap();
            assert!(bytes.len() <= MAX_CONTRACT_BYTES);
            let mut record = bytes.clone();
            record.extend_from_slice(b"rest of the record");
            assert_eq!(IndexContract::decode(&record).unwrap(), (c, bytes.len()));
        }
    }

    /// An index with no size of its own is written as one from before the
    /// setting existed; zero is a size.
    #[test]
    fn the_cache_size_is_written_only_where_it_is_given() {
        let without = base();
        for mib in [0, 128, u32::MAX] {
            let with = IndexContract {
                cache_mib: Some(mib),
                ..without
            };
            let bytes = with.encode().unwrap();
            assert_eq!(bytes.len(), without.encode().unwrap().len() + 9);
            assert_eq!(IndexContract::decode(&bytes).unwrap(), (with, bytes.len()));
            assert_eq!(plan_alter(&without, &with), AlterPlan::ContractOnly);
        }
    }

    /// An index without the stop is written as one from before the setting
    /// existed; one with it adds a parameter that is 1 and nothing else.
    #[test]
    fn the_rerank_stop_is_written_only_where_it_is_on() {
        let off = base();
        let on = IndexContract {
            rerank: RerankSpec {
                stop: true,
                ..off.rerank
            },
            ..off
        };
        let bytes = on.encode().unwrap();
        assert_eq!(bytes.len(), off.encode().unwrap().len() + 9);
        assert_eq!(IndexContract::decode(&bytes).unwrap(), (on, bytes.len()));
        for value in [0, 2] {
            let mut m = base_entries();
            let rerank = m.iter_mut().find(|e| e.0 == ROLE_RERANK).unwrap();
            rerank.4.push((RERANK_STOP, value));
            assert_eq!(
                IndexContract::decode(&reseal(&m)),
                Err(ContractError::ParamOutOfRange {
                    role: ROLE_RERANK,
                    id: RERANK_STOP,
                    value
                })
            );
        }
    }

    #[test]
    fn an_l2_index_over_a_cosine_graph_is_served_and_persisted_as_three() {
        for code in DISK_CODES {
            let c = IndexContract::with_defaults(
                Space::L2,
                GraphKind::Vamana,
                Space::Cosine,
                code,
                100,
            );
            c.supported().unwrap();
            let bytes = c.encode().unwrap();
            // Length, then the space entry: role, then its persisted code.
            assert_eq!(bytes[2..4], [ROLE_SPACE, 3]);
            assert_eq!(IndexContract::decode(&bytes).unwrap(), (c, bytes.len()));
        }
    }

    #[test]
    fn an_l2_graph_is_served_on_tq2_and_tq4_only() {
        let l2 =
            |code| IndexContract::with_defaults(Space::L2, GraphKind::Vamana, Space::L2, code, 100);
        for code in DISK_CODES {
            let c = l2(code);
            if matches!(code, QuantKind::TurboQuant { bits: 2 | 4 }) {
                c.supported().unwrap();
                let bytes = c.encode().unwrap();
                assert_eq!(IndexContract::decode(&bytes).unwrap(), (c, bytes.len()));
            } else {
                let err = c.supported().unwrap_err().to_string();
                assert!(err.contains("under an l2 graph"), "{err}");
            }
        }
    }

    #[test]
    fn a_graph_of_another_metric_is_refused_naming_what_serves() {
        for (space, graph_space) in [
            (Space::L2, Space::Dot),
            (Space::Cosine, Space::L2),
            (Space::Dot, Space::L2),
        ] {
            let c = IndexContract::with_defaults(
                space,
                GraphKind::Vamana,
                graph_space,
                QuantKind::TurboQuant { bits: 2 },
                100,
            );
            let err = c.supported().unwrap_err().to_string();
            assert!(err.contains("use GRAPHSPACE cosine"), "{err}");
            assert!(err.contains("(L2, Vamana, Cosine)"), "{err}");
        }
    }

    #[test]
    fn a_code_without_a_persisted_form_is_not_encoded() {
        for code in [
            QuantKind::Pq { m: 8, k: 256 },
            QuantKind::TurboQuant { bits: 3 },
        ] {
            let c = IndexContract { code, ..base() };
            assert_eq!(c.encode(), Err(ContractError::NoCode(code)));
        }
    }

    #[test]
    fn every_truncation_is_refused() {
        let bytes = base().encode().unwrap();
        for n in 0..bytes.len() {
            assert_eq!(
                IndexContract::decode(&bytes[..n]),
                Err(ContractError::Truncated),
                "prefix {n}"
            );
        }
    }

    #[test]
    fn a_length_past_the_maximum_is_refused_before_reading() {
        let body = vec![0u8; MAX_CONTRACT_BYTES];
        let bytes = seal(&body);
        assert_eq!(
            IndexContract::decode(&bytes),
            Err(ContractError::TooLong(bytes.len()))
        );
    }

    #[test]
    fn a_wrong_crc_is_refused() {
        let mut bytes = base().encode().unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        assert!(matches!(
            IndexContract::decode(&bytes),
            Err(ContractError::Crc { .. })
        ));
    }

    #[test]
    fn every_value_this_build_does_not_know_is_named() {
        let e = base_entries();
        let at = |role: u8| e.iter().position(|x| x.0 == role).unwrap();
        let (graph, code, search) = (at(2), at(3), at(4));

        let mut m = e.clone();
        m[search].0 = 99;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownRole(99))
        );

        let mut m = e.clone();
        m[graph].1 = 99;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownType { role: 2, ty: 99 })
        );

        let mut m = e.clone();
        m[code].1 = 99;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownType { role: 3, ty: 99 })
        );

        let mut m = e.clone();
        m[graph].2 = 2;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownVersion {
                role: 2,
                version: 2
            })
        );

        let mut m = e.clone();
        m[graph].3 = 99;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownSpace { role: 2, space: 99 })
        );

        let mut m = e.clone();
        m[graph].3 = 0;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownSpace { role: 2, space: 0 })
        );

        let mut m = e.clone();
        m[code].3 = 1;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownSpace { role: 3, space: 1 })
        );

        let mut m = e.clone();
        m[search].4.push((99, 1));
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::UnknownParam { role: 4, id: 99 })
        );
    }

    #[test]
    fn roles_and_parameters_appear_once_each() {
        let e = base_entries();
        let at = |role: u8| e.iter().position(|x| x.0 == role).unwrap();
        let (graph, search) = (at(2), at(4));

        let mut m = e.clone();
        m.push(e[search].clone());
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::DuplicateRole(4))
        );

        let mut m = e.clone();
        m.remove(search);
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::MissingRole(4))
        );

        let mut m = e.clone();
        let first = m[graph].4[0];
        m[graph].4.push(first);
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::DuplicateParam {
                role: 2,
                id: first.0
            })
        );

        let mut m = e.clone();
        let dropped = m[graph].4.remove(0);
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::MissingParam {
                role: 2,
                id: dropped.0
            })
        );

        let mut m = e.clone();
        m[search].4[0].1 = u64::from(u32::MAX) + 1;
        assert_eq!(
            IndexContract::decode(&reseal(&m)),
            Err(ContractError::ParamOutOfRange {
                role: 4,
                id: m[search].4[0].0,
                value: u64::from(u32::MAX) + 1
            })
        );
    }

    #[test]
    fn a_parameter_length_off_the_grid_is_refused() {
        let mut bytes = base().encode().unwrap();
        // The first entry's plen sits after len (2) and its four code bytes.
        let plen = u16::from_le_bytes([bytes[6], bytes[7]]);
        let body_end = bytes.len() - 4;
        bytes.truncate(body_end);
        let mut body = bytes.split_off(2);
        body[4..6].copy_from_slice(&(plen + 1).to_le_bytes());
        let insert_at = 6 + usize::from(plen);
        body.insert(insert_at, 0);
        assert_eq!(
            IndexContract::decode(&seal(&body)),
            Err(ContractError::BadParamLen {
                role: body[0],
                plen: plen + 1
            })
        );
    }

    #[test]
    fn this_build_serves_only_what_its_table_lists() {
        base().supported().unwrap();
        let refused = [
            IndexContract {
                code: QuantKind::F32,
                ..base()
            },
            IndexContract {
                code: QuantKind::Binary,
                ..base()
            },
            IndexContract {
                graph: GraphSpec {
                    degree: 32,
                    ..base().graph
                },
                ..base()
            },
            IndexContract {
                graph: GraphSpec {
                    l_build: 0,
                    ..base().graph
                },
                ..base()
            },
            IndexContract {
                graph: GraphSpec {
                    l_build: L_BUILD_MAX + 1,
                    ..base().graph
                },
                ..base()
            },
            IndexContract {
                search: SearchSpec { l: 0 },
                ..base()
            },
            IndexContract {
                search: SearchSpec {
                    l: L_SEARCH_MAX + 1,
                },
                ..base()
            },
            IndexContract {
                rerank: RerankSpec {
                    mult: 0,
                    floor: 64,
                    stop: false,
                },
                ..base()
            },
            IndexContract {
                rerank: RerankSpec {
                    mult: 8,
                    floor: 0,
                    stop: false,
                },
                ..base()
            },
        ];
        for c in refused {
            assert!(
                matches!(c.supported(), Err(ContractError::Unsupported(_))),
                "{c:?}"
            );
        }
        let edges = [
            IndexContract {
                graph: GraphSpec {
                    l_build: 1,
                    ..base().graph
                },
                ..base()
            },
            IndexContract {
                graph: GraphSpec {
                    l_build: L_BUILD_MAX,
                    ..base().graph
                },
                ..base()
            },
            IndexContract {
                search: SearchSpec { l: 1 },
                ..base()
            },
            IndexContract {
                search: SearchSpec { l: L_SEARCH_MAX },
                ..base()
            },
            IndexContract {
                rerank: RerankSpec {
                    mult: 1,
                    floor: 1,
                    stop: false,
                },
                ..base()
            },
        ];
        for c in edges {
            c.supported().unwrap();
        }
    }

    #[test]
    fn an_alter_rebuilds_only_when_the_files_change() {
        let b = base();
        assert_eq!(plan_alter(&b, &b), AlterPlan::NoOp);
        let contract_only = [
            IndexContract {
                search: SearchSpec { l: 200 },
                ..b
            },
            IndexContract {
                rerank: RerankSpec {
                    mult: 4,
                    floor: 64,
                    stop: false,
                },
                ..b
            },
            IndexContract {
                rerank: RerankSpec {
                    mult: 8,
                    floor: 32,
                    stop: false,
                },
                ..b
            },
            IndexContract {
                rerank: RerankSpec {
                    mult: 8,
                    floor: 64,
                    stop: true,
                },
                ..b
            },
        ];
        for n in contract_only {
            assert_eq!(plan_alter(&b, &n), AlterPlan::ContractOnly, "{n:?}");
        }
        let rebuild = [
            IndexContract {
                code: QuantKind::TurboQuant { bits: 4 },
                ..b
            },
            IndexContract {
                graph: GraphSpec {
                    degree: 32,
                    ..b.graph
                },
                ..b
            },
            IndexContract {
                graph: GraphSpec {
                    l_build: 64,
                    ..b.graph
                },
                ..b
            },
            IndexContract {
                code: QuantKind::Int8,
                search: SearchSpec { l: 200 },
                ..b
            },
        ];
        for n in rebuild {
            assert_eq!(plan_alter(&b, &n), AlterPlan::Rebuild, "{n:?}");
        }
    }

    fn any_contract() -> impl Strategy<Value = IndexContract> {
        (
            0..DISK_CODES.len(),
            1..=L_BUILD_MAX,
            1..=L_SEARCH_MAX,
            1..=u32::MAX,
            1..=u32::MAX,
            any::<bool>(),
            any::<Option<u32>>(),
        )
            .prop_map(
                |(code, l_build, l, mult, floor, stop, cache_mib)| IndexContract {
                    space: Space::Cosine,
                    graph: GraphSpec {
                        kind: GraphKind::Vamana,
                        space: Space::Cosine,
                        degree: 64,
                        l_build,
                    },
                    code: DISK_CODES[code],
                    search: SearchSpec { l },
                    rerank: RerankSpec { mult, floor, stop },
                    cache_mib,
                },
            )
    }

    proptest! {
        #[test]
        fn any_served_contract_round_trips(c in any_contract()) {
            c.supported().unwrap();
            let bytes = c.encode().unwrap();
            prop_assert_eq!(IndexContract::decode(&bytes).unwrap(), (c, bytes.len()));
        }

        #[test]
        fn no_flipped_byte_decodes(c in any_contract(), pos in any::<prop::sample::Index>(), mask in 1u8..) {
            let mut bytes = c.encode().unwrap();
            let i = pos.index(bytes.len());
            bytes[i] ^= mask;
            prop_assert!(IndexContract::decode(&bytes).is_err());
        }
    }
}
