// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Scalar process layers, lowest priority first. Absence has no opinion.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    BuiltIn,
    File,
    Automatic,
    Environment,
    CommandLine,
}

/// A diagnostic location, supplied by the bounded parser/CLI adapter. Never
/// put secrets here; values must be redacted by their setting descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Origin {
    pub layer: Layer,
    pub location: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate<T> {
    pub value: T,
    /// File path:line, environment variable or flag, for diagnostics.
    pub location: Option<String>,
}

/// Aliases and duplicates within one layer must be checked by its adapter
/// before it constructs this type. This resolver does not silently choose an
/// alias or validate an untrusted input string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layers<T> {
    pub file: Option<Candidate<T>>,
    pub automatic: Option<Candidate<T>>,
    pub environment: Option<Candidate<T>>,
    pub command_line: Option<Candidate<T>>,
}

impl<T> Default for Layers<T> {
    fn default() -> Self {
        Self {
            file: None,
            automatic: None,
            environment: None,
            command_line: None,
        }
    }
}

impl<T> Layers<T> {
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Layers<U> {
        let mut map = |c: Candidate<T>| Candidate {
            value: f(c.value),
            location: c.location,
        };
        Layers {
            file: self.file.map(&mut map),
            automatic: self.automatic.map(&mut map),
            environment: self.environment.map(&mut map),
            command_line: self.command_line.map(&mut map),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sourced<T> {
    pub value: T,
    pub origin: Origin,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved<T> {
    pub effective: Sourced<T>,
    /// All shadowed values, from lowest to highest priority. This is bounded
    /// by the number of layers, not by the size of a user configuration.
    pub shadowed: Shadowed<T>,
}

/// Four lower-priority opinions at most, without a resolver heap allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shadowed<T> {
    first: Option<Sourced<T>>,
    second: Option<Sourced<T>>,
    third: Option<Sourced<T>>,
    fourth: Option<Sourced<T>>,
    len: usize,
}
impl<T> Shadowed<T> {
    fn new() -> Self {
        Self {
            first: None,
            second: None,
            third: None,
            fourth: None,
            len: 0,
        }
    }
    fn push(&mut self, value: Sourced<T>) {
        let slot = match self.len {
            0 => &mut self.first,
            1 => &mut self.second,
            2 => &mut self.third,
            3 => &mut self.fourth,
            _ => unreachable!("only four opinion layers"),
        };
        *slot = Some(value);
        self.len += 1;
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn iter(&self) -> impl Iterator<Item = &Sourced<T>> {
        [
            self.first.as_ref(),
            self.second.as_ref(),
            self.third.as_ref(),
            self.fourth.as_ref(),
        ]
        .into_iter()
        .flatten()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveError {
    AutomaticOpinionForbidden,
}

/// Resolve an already typed scalar setting. `false`, zero and a value equal
/// to the default remain explicit opinions with their own origin.
///
/// An automatic opinion on a forbidden key is rejected even when a higher
/// layer would override it. Component objects need their own type-aware merge.
pub fn resolve<T>(
    default: T,
    layers: Layers<T>,
    automatic_allowed: bool,
) -> Result<Resolved<T>, ResolveError> {
    if !automatic_allowed && layers.automatic.is_some() {
        return Err(ResolveError::AutomaticOpinionForbidden);
    }
    let mut current = Sourced {
        value: default,
        origin: Origin {
            layer: Layer::BuiltIn,
            location: None,
        },
    };
    let mut shadowed = Shadowed::new();
    // Keep the finite precedence order explicit. No temporary owning array or
    // dynamic collection is required to carry four candidates through Drop.
    macro_rules! overlay {
        ($layer:expr, $candidate:expr) => {
            if let Some(candidate) = $candidate {
                shadowed.push(current);
                current = Sourced {
                    value: candidate.value,
                    origin: Origin {
                        layer: $layer,
                        location: candidate.location,
                    },
                };
            }
        };
    }
    overlay!(Layer::File, layers.file);
    overlay!(Layer::Automatic, layers.automatic);
    overlay!(Layer::Environment, layers.environment);
    overlay!(Layer::CommandLine, layers.command_line);
    Ok(Resolved {
        effective: current,
        shadowed,
    })
}

/// No opinion resolves to None. An explicit numeric zero becomes Some(0).
pub fn resolve_optional<T>(
    layers: Layers<T>,
    automatic_allowed: bool,
) -> Result<Resolved<Option<T>>, ResolveError> {
    resolve(None, layers.map(Some), automatic_allowed)
}
