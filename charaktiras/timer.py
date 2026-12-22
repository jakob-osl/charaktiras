# Track named operations and print their elapsed time.

import time

# Dictionary to store our timestamps
_timers = {}


def start(label):
    """Starts a timer for the given label."""
    _timers[label] = time.perf_counter()


def end(label):
    """Ends the timer and prints the elapsed time."""
    if label not in _timers:
        print(f"Error: No timer started for '{label}'")
        return
    
    elapsed = time.perf_counter() - _timers[label]
    print(f"[{label}] took {elapsed:.4f} seconds")
    
    # cleanooo
    del _timers[label]