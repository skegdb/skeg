from pathlib import Path

from skeg import RespClient


def login(client, user):
    password = Path(f"{user}.pw").read_text(encoding="utf-8").strip()
    client.hello(3, auth=(user, password))
    return client.skeg_whoami()


key = b"tenant_demo:title"
title = b"Reset your password"

with RespClient.connect("127.0.0.1", 6387) as ana:
    acme = login(ana, "ana")
    ana.set(key, title)
    if ana.get(key) != title:
        raise RuntimeError("The record was not read back in tenant acme")

    with RespClient.connect("127.0.0.1", 6387) as ben:
        beta = login(ben, "ben")
        if acme == beta or ben.get(key) is not None:
            raise RuntimeError("Expected a separate namespace for tenant beta")

    ana.delete(key)

print("Tenant acme read its record. The same key was absent in tenant beta.")
