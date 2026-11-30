"""Give the KV260's fan back to fancontrol when a board run ends (22 Nov 2026).

The fan's PWM wire goes through the FPGA: AMD's k26-starter-kits design connects the PS timer (TTC0) to the fan pin,
our bitstreams (ternary-*) do not. While one of ours stays loaded the fan gets no signal and runs at full speed, even
with the board idle and fancontrol asking for the slowest setting. Every PC-side script that loads one of our designs
calls restore_at_exit() just before loading it; when the script ends (normally, on failure or Ctrl+C) the board gets
k26-starter-kits back. Each run script loads its own design again before it starts, so nothing else changes.

    python3 board/board_fan.py          do it now (e.g. after a run that was killed)
    KV260_KEEP_APP=1 python3 ...        keep our design loaded after the run (for debugging on the board)
"""
import atexit, os, subprocess, sys

HOST = os.environ.get("KV260_HOST", "kria")
DEFAULT_APP = "k26-starter-kits"
_registered = False


def active_app(listapps):
    """Name of the active app in `xmutil listapps` output (Active_slot column "0,"), or None."""
    for line in listapps.splitlines():
        f = line.split()
        if len(f) >= 2 and f[-1].rstrip(",") == "0":
            return f[0]
    return None


def restore(host=HOST, log=None):
    log = log or (lambda s: print(s, flush=True))
    cmd = (f"sudo xmutil unloadapp >/dev/null 2>&1; sudo xmutil loadapp {DEFAULT_APP} >/dev/null 2>&1; "
           "sudo xmutil listapps")
    try:
        p = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
                           capture_output=True, text=True, timeout=120)
        app = active_app(p.stdout)
    except (OSError, subprocess.SubprocessError) as e:
        app, p = None, None
        log(f"fan: board not reachable ({e})")
    if app == DEFAULT_APP:
        log(f"fan: {DEFAULT_APP} loaded again on the board (fan back under fancontrol)")
        return True
    log(f"fan: could NOT load {DEFAULT_APP} (active: {app}); on the board: "
        f"sudo xmutil unloadapp && sudo xmutil loadapp {DEFAULT_APP}")
    return False


def restore_at_exit(host=HOST):
    """Register restore() once per process, unless KV260_KEEP_APP=1."""
    global _registered
    if _registered or os.environ.get("KV260_KEEP_APP") == "1":
        return
    atexit.register(restore, host)
    _registered = True


if __name__ == "__main__":
    sys.exit(0 if restore() else 1)
