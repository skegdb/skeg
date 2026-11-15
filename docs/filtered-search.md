# Filtered search

A vector in skeg can carry a small payload of typed fields, and a `SKEG.VSEARCH`
can restrict its results to vectors whose payload matches a filter, for example
"the nearest documents in this collection", "this user's vectors", or "anything
tagged `pdf` after 2024". This is the surface most RAG workloads need.

Filtered search is on the RESP3 protocol. The native binary protocol stays
payload and filter free.

## Attaching a payload

`SKEG.VSET <name> <id> <vector> [PAYLOAD <blob>]`. The blob is an opaque byte
buffer stored beside the vector and returned verbatim by a `WITHPAYLOAD` search.
Its `key=value` tokens (whitespace separated) are also parsed into a searchable
index:

```text
> SKEG.VSET docs 1 <vector> PAYLOAD "user=alice type=doc ts=20240115"
OK
```

- A value that parses as an integer is indexed as `i64` (so ranges work);
  anything else is a `keyword`. Datetimes fit as an integer such as `20240115`.
- A field repeated in one payload is multi-valued: `tag=a tag=b` makes the
  vector match both `tag = a` and `tag = b`.
- A payload is a flat list of fields. Each predicate of a filter is matched
  against all the values of its field, independently of the others: flattening
  a list of objects loses which values belonged together. With
  `color=red size=1 color=blue size=2`, the filter `color = red AND size = 2`
  matches, although no single object was red and of size 2. To filter on such
  a pair, store it as one field, for example `variant=red-2`.
- A `VSET` without `PAYLOAD` on a new id stores no blob and does no extra work.
  On an id that already has a payload it replaces the vector and keeps that
  payload and its indexed fields. A `VSET` with `PAYLOAD` replaces both; `VDEL`
  drops the vector, its payload and its fields.

The blob lives in the KV vLog under a reserved, tenant-scoped key, not in the
vector index, so the quantized graph stays dense and the payload inherits the
vLog's crash-safety. After a restart the payload index is rebuilt from the blobs
on the first filtered search.

## Searching

`SKEG.VSEARCH <name> <k> <l_search> <query> [WITHPAYLOAD] [FILTER <expr>]`. The two
trailing modifiers are optional and may appear in either order.

- `WITHPAYLOAD` returns each hit's stored blob alongside its id and score.
- `FILTER <expr>` restricts the result to vectors whose payload matches `<expr>`.

```text
> SKEG.VSEARCH docs 10 100 <query> FILTER "user = alice AND type = doc"
> SKEG.VSEARCH docs 10 100 <query> WITHPAYLOAD FILTER "ts >= 20240101"
```

Without `FILTER` (and `WITHPAYLOAD`) the search is the ordinary nearest-neighbour
path, unchanged.

## Search breadth, latency and upgrades

For graph search, `l_search` controls search breadth; `k` controls the number of
results requested. A broader search can improve recall at the cost of additional
work. The same requested `l_search` is not a guarantee of identical work across
versions: visits, distance calculations and reranking can differ. Filtered search
can also select a different execution strategy, so tune filtered and unfiltered
queries separately.

When upgrading from 0.7 to 0.8, compare explicit search settings as well as the
default path. A more efficient engine can still answer more slowly if the
effective search breadth is larger. Do not assume that an existing index, a newly
created index and a rebuilt index have the same defaults. In the Rust graph API,
`search(q, k)` selects the index default; `search_with_l(q, k, l_search)` accepts
an explicit override when `l_search` is nonzero.

To choose a setting for your workload:

1. Keep the dataset, query set, `k`, tier, filters and payload-return settings
   fixed. Record the index's creation settings and distinguish warm and cold runs.
2. Compare several explicit `l_search` values supported by the API, for example
   64, 128 and 256 for an initial `k=10` graph-search experiment. These are sweep
   points, not recommended defaults for every workload.
3. Measure recall against exact results and latency on representative queries.
   Choose the lowest measured cost that meets your required recall, then validate
   it at the expected concurrency and request rate.
4. Keep that setting explicit in the application if predictable search breadth
   matters across upgrades. Recheck after rebuilding the index or changing filters.

Do not lower `l_search` merely to reproduce an older latency number: that can
discard the recall improvement you wanted from the upgrade. Conversely, a
higher-recall default is not necessarily the right operating point for every
application. Single-client sequential QPS is not server capacity under load.

## Filter grammar

```text
expr    := or
or      := and ( OR and )*
and     := not ( AND not )*
not     := [ NOT ] atom
atom    := '(' or ')' | predicate
predicate :=
      field = value
    | field IN ( value , value , ... )
    | field >= value | field > value | field <= value | field < value
    | field BETWEEN value AND value
    | field EXISTS
```

- `=` and `IN` match keyword or integer values. `IN` is a shorthand for an `OR`
  of equalities.
- The range operators (`>=`, `>`, `<=`, `<`, `BETWEEN`) compare integer fields
  (including datetimes stored as integers).
- `EXISTS` matches any vector that has the field at all; `NOT field EXISTS`
  matches those that lack it.
- `AND`, `OR`, `NOT`, and parentheses combine predicates. Precedence is `NOT`
  then `AND` then `OR`; parentheses override it.

Examples:

```text
user = alice
type IN (doc, pdf, md)
ts BETWEEN 20240101 AND 20241231
user = alice AND (type = doc OR type = pdf) AND NOT archived = 1
source EXISTS
```

## How a filter is served

The planner picks the cheapest correct strategy from the size of the matching
set:

- **Selective filter** (few matches, up to a few thousand): the matching ids are
  scored with the in-RAM quantized proxy and the top handful are re-ranked from
  disk at full precision. The disk reads are bounded, so this is fast and exact
  on the result, and it beats any graph walk when the match set is small.
- **Broad filter** (many matches): the matching set is routed by a coarse
  k-means index (an IVF partition of the corpus) to the query-nearest cells that
  actually contain matches, then the routed shortlist is proxy-scored and
  f32 re-ranked. The routing is *predicate-aware*: it ranks only the cells that
  hold matches, so a filter whose matches sit far from the query is still found.
  The work is proportional to the shortlist, not to the size of the match set, so
  it stays sub-linear as the corpus grows.

The routing index is built off the request path during the background idle
consolidate and persisted in a sidecar next to the graph, so it survives a
restart and adds nothing to query latency. Until it exists (a freshly ingested
index), a broad filter falls back to the exact quantized scan of the match set:
correct, just linear in the number of matches.

On mxbai 500k a 10% filter drops from ~15 ms (score every match) to ~2.6 ms on
the routed path at the same recall, and the routed cost stays flat as the corpus
grows where the plain scan grows with it. Recall stays high (0.95 to 1.00) across
selectivities and metadata shapes; the final result is always f32-exact.

## Scope

- The RESP wire only (RESP2 or RESP3); the native binary protocol is payload
  and filter free.
- Field types are `keyword` and `i64` (datetimes as integers). Floating-point
  fields, geo, and full-text are not indexed.
- Fields are flat. Nested objects are not indexed as objects, and a filter
  cannot require that several values come from the same element of a list.
- Per-tenant indices keep filters scoped per tenant; see
  [`multi-tenancy.md`](multi-tenancy.md).
