// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Optional OpenTelemetry OTLP tracing bridge.
//!
//! Gated behind the `tracing-otlp` cargo feature so the default build
//! does not link the `opentelemetry*` crates. When the feature is on
//! AND an endpoint is set (`observability.trace_otlp_endpoint`, or
//! `SKEG_TRACE_OTLP_ENDPOINT` for [`install`]), this module returns a
//! `tracing_subscriber::Layer` that ships spans to that OTLP/gRPC
//! collector.
//!
//! Sampling: head-based. `SKEG_TRACE_SAMPLE_RATE=0.05` keeps 5% of
//! traces. Default 1.0 (sample all). The sampler runs once at span
//! creation, so the cost on non-sampled spans is one rng draw.

use std::sync::OnceLock;

use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::{Protocol, SpanExporter, WithExportConfig};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::trace::{Sampler, SdkTracerProvider};
use tracing::Subscriber;
use tracing_opentelemetry::OpenTelemetryLayer;
use tracing_subscriber::registry::LookupSpan;

pub use crate::trace_settings::OtlpSettings;

/// Stash the provider so [`shutdown`] can drain its batch queue on
/// clean exit. `OnceLock` rejects re-installation, which keeps the
/// lifecycle obvious if some test ends up calling `install` twice.
static PROVIDER: OnceLock<SdkTracerProvider> = OnceLock::new();

const SERVICE_NAME: &str = "skeg";
const TRACER_NAME: &str = "skeg-server";

/// If `SKEG_TRACE_OTLP_ENDPOINT` is set, build an OTLP/gRPC exporter,
/// install a batched span processor, and return a `tracing-opentelemetry`
/// layer ready to be `.with()`-chained onto the subscriber registry.
///
/// Returns `None` when the env var is absent so the caller can chain
/// `.with(install(...))` unconditionally.
///
/// # Errors
///
/// Returns `Err` only when the env var IS set but the exporter cannot
/// be built (malformed endpoint, gRPC channel setup failure, etc).
/// The caller propagates this to `main` so the binary refuses to start
/// silently mis-configured.
pub fn install<S>()
-> Result<Option<OpenTelemetryLayer<S, opentelemetry_sdk::trace::Tracer>>, OtlpError>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    install_with(&OtlpSettings::from_env())
}

/// [`install`] with explicit settings, as the server resolves them.
///
/// # Errors
///
/// As [`install`].
pub fn install_with<S>(
    settings: &OtlpSettings,
) -> Result<Option<OpenTelemetryLayer<S, opentelemetry_sdk::trace::Tracer>>, OtlpError>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    let Some(endpoint) = settings.endpoint.as_deref().filter(|e| !e.is_empty()) else {
        return Ok(None);
    };
    let sample_rate = settings.sample_rate;

    let exporter = SpanExporter::builder()
        .with_tonic()
        .with_endpoint(endpoint)
        .with_protocol(Protocol::Grpc)
        .build()
        .map_err(OtlpError::Exporter)?;

    let resource = build_resource(&settings.resource_attrs);

    let provider = SdkTracerProvider::builder()
        .with_batch_exporter(exporter)
        .with_sampler(Sampler::TraceIdRatioBased(sample_rate))
        .with_resource(resource)
        .build();

    let tracer = provider.tracer(TRACER_NAME);

    // Install globally so libraries that bypass the tracing bridge can
    // still observe the same tracer, and stash a clone for shutdown.
    opentelemetry::global::set_tracer_provider(provider.clone());
    let _ = PROVIDER.set(provider);

    Ok(Some(tracing_opentelemetry::layer().with_tracer(tracer)))
}

/// Shut the exporter down on a clean exit so in-flight spans flush to
/// the collector. Safe to call when the exporter was never installed.
pub fn shutdown() {
    if let Some(p) = PROVIDER.get()
        && let Err(e) = p.shutdown()
    {
        // Don't propagate; the binary is on its way out and the
        // collector either gets the batch or doesn't.
        tracing::warn!(target: "skeg::tracing_otlp", error = %e, "OTLP shutdown failed");
    }
}

fn build_resource(attrs: &[(String, String)]) -> Resource {
    let mut builder = Resource::builder()
        .with_service_name(SERVICE_NAME)
        .with_attribute(opentelemetry::KeyValue::new(
            "service.version",
            env!("CARGO_PKG_VERSION"),
        ));
    // Per-deployment labels (host, region, tenant) without recompiling.
    for (k, v) in attrs {
        builder = builder.with_attribute(opentelemetry::KeyValue::new(k.clone(), v.clone()));
    }
    builder.build()
}

/// Failure modes from [`install`].
#[derive(Debug, thiserror::Error)]
pub enum OtlpError {
    #[error("failed to build OTLP exporter: {0}")]
    Exporter(#[from] opentelemetry_otlp::ExporterBuildError),
}
