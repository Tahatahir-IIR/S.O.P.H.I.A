"""
Child processes that must not outlive her: the desktop avatar (Electron and its helper processes) and the
voice-conversion server (which holds video memory).

    proc = procs.launch([...], cwd=...)     # start it and tie its whole tree to this Python process
    procs.adopt(proc)                       # ...or tie one that was started elsewhere

How it is tied (Windows): the child goes into a Job Object with "kill on job close". The job handle belongs
to this Python process, so when Python ends in ANY way (normal exit, Ctrl+C, crash, killed from Task Manager)
Windows closes the handle and ends every process in the job, including the ones the child started later.
On a normal exit they are also asked to stop first (atexit).

Only processes handed to launch() / adopt() are tied. Programs she opens for him ("open notepad") are not:
they must stay open when she leaves.
"""
import atexit
import ctypes
import os
import subprocess
import threading
from ctypes import wintypes

_lock = threading.Lock()
_job = None                 # handle of the kill-on-close job (Windows), created on first use
_owned: list = []           # Popen objects to stop on a normal exit

_KILL_ON_JOB_CLOSE = 0x00002000
_EXTENDED_LIMIT_INFORMATION = 9


class _BASIC_LIMITS(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [("counts", ctypes.c_uint64 * 6)]


class _EXTENDED_LIMITS(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BASIC_LIMITS), ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.SetInformationJobObject.restype = wintypes.BOOL
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.AssignProcessToJobObject.restype = wintypes.BOOL
    return k


def _job_handle():
    """The job every tied child is put in (made once). None when it cannot be made (not Windows, no rights)."""
    global _job
    if os.name != "nt":
        return None
    with _lock:
        if _job is None:
            k = _kernel32()
            handle = k.CreateJobObjectW(None, None)
            if not handle:
                _job = False
            else:
                info = _EXTENDED_LIMITS()
                info.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
                ok = k.SetInformationJobObject(handle, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info))
                _job = handle if ok else False
        return _job or None


def adopt(proc) -> bool:
    """Tie a running child (and everything it starts from now on) to this Python process.
    True = Windows will end it when Python ends, whatever the way. It is stopped on a normal exit either way."""
    if proc is None:
        return False
    with _lock:
        if proc not in _owned:
            _owned.append(proc)
    job = _job_handle()
    if not job:
        return False
    try:
        return bool(_kernel32().AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))))
    except Exception:
        return False


def launch(args, **kw):
    """subprocess.Popen + adopt. Started directly (no shell), so the child itself is the root of its tree."""
    proc = subprocess.Popen(args, **kw)
    adopt(proc)
    return proc


def stop(proc, wait: float = 2.0):
    """End one child and its tree now (used at exit; safe to call twice or on a process that already ended)."""
    if proc is None:
        return
    with _lock:
        if proc in _owned:
            _owned.remove(proc)
    try:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            # /T = the whole tree: the avatar is one main process plus GPU / renderer helpers
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            proc.terminate()
        proc.wait(timeout=wait)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def stop_all():
    for proc in list(_owned):
        stop(proc)


atexit.register(stop_all)
