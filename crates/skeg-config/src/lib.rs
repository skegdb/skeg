// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Configuration checking and typed process-setting resolution for the
//! `skeg` server. The server decides which settings it applies; see README.
pub mod checker;
mod document;
pub mod files;
pub mod json;
pub mod layers;
pub mod listeners;
pub mod schema;
