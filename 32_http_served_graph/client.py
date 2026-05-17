"""32 — Client: call the FastAPI-served graph from another machine.

Run server.py in one terminal, then run this in another (or on a
different box). Override SERVER_URL to talk to a remote instance:
  SERVER_URL=http://192.168.1.150:8000 python client.py
"""
import os
import httpx


SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:8000")


def invoke(text: str) -> str:
    r = httpx.post(f"{SERVER_URL}/invoke", json={"input": text}, timeout=120.0)
    r.raise_for_status()
    return r.json()["output"]


if __name__ == "__main__":
    print(f"[server: {SERVER_URL}]")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        try:
            print(f"\nBot: {invoke(user_input)}")
        except httpx.HTTPError as e:
            print(f"error: {e}")
