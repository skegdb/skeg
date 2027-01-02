# Glossary

Use these terms when reading the manual or interpreting a server response.

**Acknowledgement.** A complete success reply for an operation. Its meaning
depends on that command's contract and durability path. See
[write outcomes](../guides/write-outcomes.md).

**Admission.** A check deciding whether a request or item can begin its work,
for example based on memory, queue space or a tenant quota. An explicit
admission refusal differs from a connection lost after work was accepted.

**ANN.** Approximate nearest-neighbour search. It finds candidates without
guaranteeing the exact highest-scoring rows across the full eligible dataset.

**Backend.** The search/storage structure selected for an index. Skeg offers
`disk` with durable persistence and `flat` with ephemeral persistence.

**Candidate.** A row selected for further scoring during search. A row missing
from the candidate set cannot be recovered by reranking that set.

**Consolidation.** Disk-index maintenance that folds data into a rebuilt graph.
It is separate from the outcome of the writes that supplied those rows.

**Cosine similarity.** A comparison of nonzero vector directions, using their
dot product divided by their lengths. Higher scores indicate closer directions;
a score is not a probability of relevance.

**Delta.** Mutable recent vector-index changes that have not yet been folded
into immutable search segments or the base graph. A stored row does not need
to be in the base graph to be readable.

**Dimension.** The number of coordinates in each vector of an index. Stored
vectors and queries must match it.

**Embedding.** A vector produced by a model to represent text, an image or
another item. The application supplies embeddings to Skeg.

**Embedding space.** The meaning and coordinate system shared by compatible
embeddings. The model, its revision and preprocessing determine it; dimension
alone does not identify it.

**Ephemeral index.** A temporary flat index that is not restored as a durable
index after a writable restart. Temporary files can still be used while it runs.

**Incarnation.** The identity of one creation of a named vector index. It
survives maintenance and restart; dropping and recreating the name gives a new
identity. Older stores can report no recorded incarnation.

**Index kind.** The vector representation selected by `KIND` at creation,
such as `tq2` or `int8`. It is distinct from the backend and persistence.

**Key-value record.** A byte-string value addressed by a key inside a tenant
namespace. Independent KV records are not automatically linked to vector rows.

**Payload.** Bytes associated with a vector row. Compatible `key=value` tokens
provide searchable fields; the original blob can be returned with a hit.
See [payload and filter rules](filters.md).

**Persistence.** Whether an index survives a writable restart. A persistent
index's lifetime is separate from the durability guarantees of an individual
acknowledged write under a particular failure.

**Quantization.** Representing vectors more compactly for candidate selection.
Skeg uses stored full-precision vectors for candidate scoring and reranking.

**Recall.** The fraction of reference IDs recovered by a query. ANN recall
compares against exact vector neighbours; relevance evaluation checks whether
the returned material is useful to people.

**Reranking.** Scoring candidates more precisely and ordering them before
returning the highest-scoring hits. It does not search rows outside that set.

**Row ID.** An unsigned 64-bit identifier for a vector row within an index.
The same numeric ID in another index is a different row.

**Shard.** A division of storage and work within one Skeg server. A shard is
not an additional tenant or a replica on another server.

**Tenant.** The owner of a key and index namespace, selected through
authentication. Several users can belong to the same tenant.

**Tombstone.** A record of deletion used so an older stored version does not
reappear as live data. Physical reclamation is a separate maintenance step.

**User.** A login identity mapped to a tenant. A username and an admin-tenant
name are different kinds of identifier.

**WAL.** Write-ahead log used to recover changes. Vector and KV storage have
their own paths; the existence of a WAL alone does not establish a uniform
power-loss guarantee for every operation.

Continue with [the data model](../concepts/data-model.md) or return to the
[manual](../manual.md).
