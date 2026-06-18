## Lightweight, dependency-free live progress reporting for the bispectrum scans.
## Because the estimation runs inside jit-compiled jax.lax.scan calls that are dispatched
## asynchronously to the device, progress is driven from *inside* the scan via a throttled
## jax.debug.callback (the standard JAX idiom, cf. jax_tqdm), which works under jax.jit.
import sys
import time

import jax
import jax.numpy as jnp


def _fmt_time(seconds):
    if seconds != seconds or seconds == float('inf'):  # NaN or inf
        return '--:--'
    seconds = int(max(0., seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class _ProgressBar:
    '''
    Host-side progress bar updated by jax.debug.callback from within a scan.
    It is robust to out-of-order or duplicated callbacks: the displayed count is the running
    maximum, and the remaining-time estimate is derived from the wall-clock time elapsed since
    the first callback (so it reflects real time-to-finish, not per-iteration model assumptions).
    '''
    def __init__(self, total, label, width=30):
        self.total = int(total)
        self.label = label
        self.width = width
        self.start = None
        self.count = 0

    def update(self, count):
        count = int(count)
        now = time.time()
        if count <= 1 or self.start is None:
            # First callback of a (re-)run: reset state. The same _ProgressBar object is captured
            # in the compiled callback and reused across calls (progress is a static jit argument),
            # so it must reset itself when a fresh scan begins.
            self.start = now
            self.count = 0
        self.count = max(self.count, count)
        elapsed = now - self.start
        frac = min(max(self.count / self.total, 0.), 1.) if self.total > 0 else 1.
        remaining = elapsed * (self.total - self.count) / self.count if (self.count > 0 and elapsed > 0) else float('inf')
        filled = int(self.width * frac)
        bar = '#' * filled + '.' * (self.width - filled)
        print(f"\r{self.label} |{bar}| {self.count}/{self.total} [{_fmt_time(elapsed)}<{_fmt_time(remaining)}]",
              end='', file=sys.stderr, flush=True)
        if self.count >= self.total:
            print(file=sys.stderr, flush=True)


def pscan(step, init, xs, length, label, progress=False, checkpoint=True, stride=None):
    '''
    Drop-in wrapper around jax.lax.scan that optionally reports live progress with a
    time-remaining estimate. `step(carry, x) -> (carry, y)` and `length` is the number of
    scan steps (the leading axis of `xs`). When `progress` is False this is exactly
    `jax.lax.scan((jax.checkpoint(step) if checkpoint else step), init, xs)`.

    When `progress` is True, a host-side progress bar is updated as the scan executes via a
    throttled jax.debug.callback (at most ~200 updates), which works under jax.jit. The
    callback only carries the iteration index, so it adds negligible overhead and the bar
    renders in real time while the device runs the scan.
    '''
    if checkpoint:
        step = jax.checkpoint(step)

    if not progress:
        return jax.lax.scan(step, init, xs)

    length = int(length)
    stride = stride or max(1, length // 200)
    bar = _ProgressBar(length, label)

    def _step(carry, x_i):
        x, i = x_i
        jax.lax.cond((i % stride == 0) | (i == length - 1),
                     lambda: jax.debug.callback(bar.update, i + 1),
                     lambda: None)
        return step(carry, x)

    return jax.lax.scan(_step, init, (xs, jnp.arange(length)))
