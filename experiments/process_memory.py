"""Process peak resident memory, in bytes, for experiment summaries."""
import logging
import os
import subprocess
import sys


def peak_rss_bytes():
    if sys.platform == 'win32':
        try:
            output = subprocess.check_output(
                ['powershell.exe', '-NoProfile', '-Command', f'(Get-Process -Id {os.getpid()}).PeakWorkingSet64'],
                text=True,
                timeout=10,
            )
            return int(output.strip())
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            logging.getLogger(__name__).warning("Peak RSS unavailable: %s", exc)
            return None
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == 'darwin' else value * 1024


def peak_rss_mb():
    value = peak_rss_bytes()
    return round(value / 1e6, 2) if value is not None else None
