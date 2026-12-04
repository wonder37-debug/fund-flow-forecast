"""Process peak resident memory, in bytes, for experiment summaries."""
import os
import subprocess
import sys


def peak_rss_bytes():
    if sys.platform == 'win32':
        output = subprocess.check_output(
            ['powershell.exe', '-NoProfile', '-Command', f'(Get-Process -Id {os.getpid()}).PeakWorkingSet64'],
            text=True,
        )
        return int(output.strip())
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == 'darwin' else value * 1024
