// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Offline configuration checking and typed process-setting resolution.
//! Server startup and runtime installation remain separate integration steps.
pub mod checker;
mod document;
pub mod files;
pub mod json;
pub mod layers;
pub mod listeners;
pub mod schema;
