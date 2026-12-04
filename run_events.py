"""Optional dashboard events. Keep filesystem writes outside benchmark loops."""
import atexit
import json
import os
import queue
import threading
import time

_path = os.environ.get("KVQT_EVENT_FILE")
_pending = queue.SimpleQueue()
_writer = None


def _write():
    with open(_path, "a", buffering=1, encoding="utf-8") as output:
        while True:
            event = _pending.get()
            if event is None:
                return
            output.write(json.dumps(event, ensure_ascii=False) + "\n")


def _finish():
    _pending.put(None)
    _writer.join()


def emit(kind, label, **values):
    global _writer
    if not _path:
        return
    if _writer is None:
        _writer = threading.Thread(target=_write, daemon=True)
        _writer.start()
        atexit.register(_finish)
    _pending.put(dict(time=time.time(), kind=kind, label=label, **values))


if __name__ == "__main__":
    import sys
    emit("phase", sys.argv[1])
