import struct

import redis

client = redis.Redis(host="127.0.0.1", port=6379, decode_responses=False)
index = "quickstart_articles"


def vector(values):
    return struct.pack("<4f", *values)


client.execute_command(
    "SKEG.VINDEX.CREATE", index, 4,
    "KIND", "tq2", "BACKEND", "disk", "IFNOTEXISTS",
)

articles = [
    (1, [1.0, 0.0, 0.0, 0.0], b"topic=account title=password-reset"),
    (2, [0.0, 1.0, 0.0, 0.0], b"topic=billing title=download-invoice"),
    (3, [0.8, 0.6, 0.0, 0.0], b"topic=account title=recover-access"),
]
for row_id, coordinates, payload in articles:
    client.execute_command(
        "SKEG.VSET", index, row_id, vector(coordinates), "PAYLOAD", payload,
    )

query = vector([1.0, 0.0, 0.0, 0.0])
hits = client.execute_command(
    "SKEG.VSEARCH", index, 2, 100, query, "WITHPAYLOAD",
)
for offset in range(0, len(hits), 3):
    row_id, score, payload = hits[offset:offset + 3]
    print(int(row_id), f"{float(score):.3f}", payload.decode("utf-8"))
