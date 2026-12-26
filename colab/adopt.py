"""Lets the Colab CLI use a runtime opened in the browser: adopt.py NAME GPU, run with the CLI's own Python."""
import sys

from colab_cli.common import state
from colab_cli.state import SessionState

name, gpu = sys.argv[1:]
for a in state.client.list_assignments():
    if gpu in str(a.accelerator):
        p = a.runtime_proxy_info
        state.store.add(SessionState(name=name, token=p.token, url=p.url, endpoint=a.endpoint, accelerator=gpu,
                                     variant="GPU", token_expires_at=p.expires_at()))
        sys.exit(print("adopted", a.endpoint))
sys.exit("no such runtime")
