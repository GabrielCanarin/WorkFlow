# Process-group helpers shared by the engine session and the installer: spawn options and kill-tree.
import contextlib
import ctypes
import os
import signal
import subprocess
import threading

if os.name == "nt":
    import msvcrt

_GRACE_SECONDS, _TASKKILL_SECONDS = 3.0, 10.0
# Of a Windows job: the kind of limits it is given, how many numbers they are, which one holds the
# flags, and the flag that ends all of its processes with the last hold on it.
_LIMITS, _NUMBERS, _FLAGS, _END_ON_CLOSE = 9, 36, 4, 0x2000
_THIS_PROCESS = -1
# How Windows calls the place a process reads from.
_INPUT = 0xFFFFFFF6

PYTHON_VARIABLES = ("PYTHONHOME", "PYTHONPATH")


def clean_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if key not in PYTHON_VARIABLES}
    return {**environment, **(extra or {})}


def process_options() -> dict:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree(process: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        _taskkill(process.pid)
    else:
        _signal_group(process.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(_GRACE_SECONDS)
        # Grandchildren may outlive the process itself, so the group gets SIGKILL either way.
        _signal_group(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(_GRACE_SECONDS)


def hold_this_tree() -> None:
    # On Windows the programs this process starts from now on end with it, however it ends.
    # Elsewhere those that outlive a killed one end once their work is done.
    if os.name != "nt":
        return
    system = ctypes.WinDLL("kernel32")
    system.CreateJobObjectW.restype = ctypes.c_void_p
    limits = (ctypes.c_uint32 * _NUMBERS)()
    limits[_FLAGS] = _END_ON_CLOSE
    # Nobody closes it: this process has the only hold on it.
    job = ctypes.c_void_p(system.CreateJobObjectW(None, None))
    system.SetInformationJobObject(job, _LIMITS, ctypes.byref(limits), ctypes.sizeof(limits))
    system.AssignProcessToJobObject(job, ctypes.c_void_p(_THIS_PROCESS))


def moved_input() -> int:
    # What this process reads from, in another place. A read that waits there holds up whoever asks
    # Windows about it, as many libraries do of the usual place while they are loaded.
    moved = os.dup(0)
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    if os.name == "nt":
        system = ctypes.WinDLL("kernel32")
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(0))
        system.SetStdHandle(ctypes.c_uint32(_INPUT), handle)
    return moved


def end_this_tree() -> None:
    # This process and the programs it started, from any of its threads.
    if os.name == "nt":
        # A signal would be heard only once the main thread waits for nothing.
        _taskkill(os.getpid())
        os._exit(1)
    signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM)


def _taskkill(process: int) -> None:
    # What this process reads from is not for it: it would wait for a read that goes on there.
    with contextlib.suppress(subprocess.TimeoutExpired):
        subprocess.run(
            ["taskkill", "/PID", str(process), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=_TASKKILL_SECONDS,
            check=False,
        )


def _signal_group(group: int, number: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, number)
