# Skeg user manual

Use this manual to understand the data Skeg stores, build an application around
it and operate its server. Read the sections in order for a complete tour, or
go directly to the task you need.

New terms are collected in [the glossary](reference/glossary.md).

Start with [installation](guides/install.md) and [your first search](guides/getting-started.md).
Then use the [quickstart](guides/quickstart.md) to write to an authenticated
server and check the data after a restart. The chapters below explain
the choices behind that example and how they apply to your own data.
Continue with [local embeddings](guides/semantic-search.md) for a complete
text-to-vector-to-article example using Ollama.

## 1. Understand the data

Start with [the data model](concepts/data-model.md): tenants, key-value records,
vector indexes, row IDs and payloads. It explains which objects are connected by
Skeg and which relationships your application maintains.

Then read [vector search](concepts/vector-search.md) for embeddings, similarity
scores and approximate results. Use [architecture](concepts/architecture.md)
to understand graph search, quantization, reranking and storage shards.

## 2. Store and maintain records

- [Key-value records](guides/key-value.md): write and retrieve content, work
  with binary values, use counters and understand multi-key operations.
- [Manage indexes](guides/managing-indexes.md): choose settings, create,
  inspect, consolidate and remove an index.
- [Batch ingestion](guides/bulk-ingestion.md): bound requests, inspect every
  item outcome and repair an incomplete import.
- [Update and delete data](guides/updating-data.md): replace vectors and
  metadata, read rows by ID, and remove their application records.
- [Write outcomes](guides/write-outcomes.md): handle explicit refusals,
  partial completion, timeouts and safe retries.

Keep the model and dimension of your embeddings consistent within an index.
An index name does not identify an embedding model; your application must keep
that association.

## 3. Retrieve the right results

- [Search requests and results](guides/searching.md): supply embeddings,
  interpret scores, decode hits and retrieve application records.
- [Payloads and filters](guides/filtered-search.md): describe eligible rows and
  combine predicates.
- [Search quality and response time](guides/search-quality.md): choose search
  effort and evaluate it on representative queries.
- [Query diagnostics](operations/observability.md#understand-a-query): inspect
  a query with `EXPLAIN`.
- [Troubleshoot search](guides/troubleshooting-search.md): work through stored
  rows, embedding spaces, filters and candidate coverage in order.

Search returns IDs and scores, optionally with payloads. Retrieving a document's
text from a KV record is a separate application read.

## 4. Separate tenants and control access

[Authentication and tenants](guides/multi-tenancy.md) covers login identities,
namespaces, vector and logical disk quotas, and connection setup. Use tenant
authentication for access boundaries; payload filters express application
conditions within a search.

## 5. Operate the store

Read [deployment](operations/deployment.md) before exposing a listener or
choosing a filesystem. Follow [operations](operations/operations.md) for memory
planning, maintenance and graceful shutdown, and
[observability](operations/observability.md) for metrics and diagnostics.
The monitoring guide distinguishes listener reachability, maintenance state
and consistency checks, and connects each signal to an investigation step.

Keep recovery procedures alongside your application:

- [Backup and restore](operations/backup-and-restore.md) describes copying a
  stopped store and checking a restored instance.
- [Upgrade from Skeg 0.7 to 0.8](operations/upgrading.md) describes conversion, security
  declarations, validation and rollback considerations.

## 6. Look up an exact contract

| Reference | Use it to find |
|---|---|
| [Vector API](reference/vector-api.md) | Index options, vector operations, result formats and capabilities |
| [Payload fields and filters](reference/filters.md) | Types, grammar, missing-field rules and negation |
| [Protocol compatibility](reference/compatibility.md) | Supported RESP commands, atomicity boundaries and native-wire differences |
| [Server configuration](reference/configuration.md) | YAML and TOML, validation, precedence and defaults |
| [Metric semantics and coverage](reference/telemetry.md) | Metric types, units, observation boundaries and update cadence |
| [Glossary](reference/glossary.md) | The meaning of terms used across the manual |
| [Clients and integrations](concepts/ecosystem.md) | Language clients, embedding adapters and operator tools |

For troubleshooting, keep the command, its response, the server version and the
relevant startup settings. Avoid inferring a command's result from a timeout:
the connection may have been lost after the server applied a write.
