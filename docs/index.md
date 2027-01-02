# Skeg documentation

Skeg stores key-value records and searches vector indexes. Your application
supplies the vectors for the items it wants to find.

Read the [user manual](manual.md) for a structured path through the data model,
record management, search, tenancy and server administration.

[Install Skeg](guides/install.md) and check that the server starts locally.

## Run your first search

[Your first search](guides/getting-started.md) starts a local server, stores
three help-centre articles and retrieves their titles through vector search.
It uses fixed vectors and a Python client.

Then follow the [quickstart](guides/quickstart.md) with the Skeg CLI, Python
or Rust to require a login and check that a durable index survives a restart.

Use [search text with local embeddings](guides/semantic-search.md) to
generate vectors from article text and a question, and retrieve the matching
articles using a local model.

If vectors are new to you, read
[from a question to search results](concepts/vector-search.md). It explains what
the numbers represent, how a similarity score is calculated and why a search
can miss a good result.

## What do you want to do next?

| Your task | Where to go |
|---|---|
| Understand tenants, records, indexes and row IDs | [The data model](concepts/data-model.md) |
| Store document text, binary values or counters | [Key-value records](guides/key-value.md) |
| Generate embeddings and search actual text | [Search text with local embeddings](guides/semantic-search.md) |
| Create, inspect or remove an index | [Manage vector indexes](guides/managing-indexes.md) |
| Load a dataset and repair failed rows | [Batch ingestion](guides/bulk-ingestion.md) |
| Decide what to do after an error or timeout | [Write outcomes and retries](guides/write-outcomes.md) |
| Interpret scores and decode a search response | [Search requests and results](guides/searching.md) |
| Investigate a missing or unexpected hit | [Troubleshoot search](guides/troubleshooting-search.md) |
| Restrict results to a language, date or category | [Payloads and filters](guides/filtered-search.md) |
| Look up filter types, grammar and missing-field behavior | [Payload and filter reference](reference/filters.md) |
| Find a useful balance between search quality and response time | [Search effort](guides/search-quality.md) |
| Update or remove an article | [Update and delete data](guides/updating-data.md) |
| Keep different users' data in separate namespaces | [Authentication and tenants](guides/multi-tenancy.md) |
| Look up a vector command or response format | [Vector API](reference/vector-api.md) |
| Check which Redis commands Skeg supports | [Protocol compatibility](reference/compatibility.md) |
| Put a server into service | [Deployment](operations/deployment.md) |
| Plan memory use and shut down safely | [Operations](operations/operations.md) |
| Save and check a copy of the store | [Backup and restore](operations/backup-and-restore.md) |
| Move a 0.7 store to Skeg 0.8 | [Upgrade from Skeg 0.7 to 0.8](operations/upgrading.md) |
| Configure a server and check which settings will apply | [Server configuration](reference/configuration.md) |
| Investigate a slow query or monitor a running server | [Observability](operations/observability.md) |
| Understand what happens inside the process | [How Skeg stores and searches data](concepts/architecture.md) |
| Connect a client or ingestion tool | [Clients and integrations](concepts/ecosystem.md) |
