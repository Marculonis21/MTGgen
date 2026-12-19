"""Open the proof-of-concept generation page (docs/service-poc.md) from the PC.

    mtggen-connect-poc <node> [--frontend tarkil.metacentrum.cz] [--user becvarma] [--port 8003]

Tunnels http://127.0.0.1:<port> to `mtggen-serve-poc` on the GPU node, through the frontend,
and opens the browser once the server answers. <node> is the full name of the job's node.
Ctrl+C closes the tunnel.
"""

import argparse
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Sequence

FRONTEND, USER = "tarkil.metacentrum.cz", "becvarma"
REMOTE_PORT = 8003  # mtggen.server_poc.PORT; not imported, that module needs the GPU packages


def log(message: str) -> None:
    print(f"connect-poc: {message}", flush=True)


def answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return bool(response.status == 200)
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Tunnel to mtggen-serve-poc and open its page.")
    p.add_argument("node", help="Full name of the node the job runs on.")
    p.add_argument("--frontend", default=FRONTEND, help=f"Frontend to jump through ({FRONTEND}).")
    p.add_argument("--user", default=USER, help=f"Login on the cluster ({USER}).")
    p.add_argument("--port", type=int, default=REMOTE_PORT,
                   help=f"Local port (default: {REMOTE_PORT}).")
    args = p.parse_args(argv)

    command = ["ssh", "-N", "-o", "ExitOnForwardFailure=yes",
               "-L", f"{args.port}:127.0.0.1:{REMOTE_PORT}",
               "-J", f"{args.user}@{args.frontend}", f"{args.user}@{args.node}"]
    log(" ".join(command))
    tunnel = subprocess.Popen(command)
    url = f"http://127.0.0.1:{args.port}/"
    try:
        hinted, started = False, time.monotonic()
        while not answers(url + "api/config"):
            if tunnel.poll() is not None:
                raise SystemExit(f"connect-poc: ssh exited with code {tunnel.returncode}")
            if not hinted and time.monotonic() - started > 20:
                log("no answer yet. Is mtggen-serve-poc running and done loading on the node?")
                hinted = True
            time.sleep(1)
        log(f"open at {url} (Ctrl+C to close the tunnel)")
        webbrowser.open(url)
        tunnel.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait()


if __name__ == "__main__":
    main()
