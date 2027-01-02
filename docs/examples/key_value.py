import redis


key = b"kv_demo:binary"
value = b"\x00\xff\x01"

with redis.Redis(
    host="127.0.0.1", port=6386, protocol=3, decode_responses=False,
) as client:
    client.set(key, value)
    if client.get(key) != value:
        raise RuntimeError("The stored bytes differ from the value written")
    print("Binary value verified")

    client.delete(key)
    if client.get(key) is not None:
        raise RuntimeError("The key is still present after deletion")
    print("Deletion verified")
