"""A pre-bound Triton launcher: resolve grid, stream, packed metadata and the
launch-metadata tuple once, then per call do only the driver launch.

Why this matters here: on this machine a Triton JIT launch costs ~30 us of CPU
time while the gating kernel itself is 4-18 us of device time. Any measurement
that puts one event pair around one call therefore reports the CPU path, not the
kernel. Reducing the CPU path is the single biggest lever on the reported number.
"""
import torch
import triton


class PreboundLaunch:
    """Call `kernel` with a frozen signature; only the driver launch runs per call."""

    def __init__(self, kernel, grid, args, *const_args, **options):
        """kernel: @triton.jit fn. grid: tuple. args: positional runtime args.
        const_args: constexpr values in declaration order after `args`.
        options: num_warps / num_stages / etc."""
        compiled = kernel.warmup(*args, *const_args, grid=grid, **options)
        if hasattr(compiled, "result"):
            compiled = compiled.result()
        compiled._init_handles()
        self._k = compiled
        self._grid = tuple(grid) + (1,) * (3 - len(grid))
        self._dev = torch.cuda.current_device()
        self._stream = torch._C._cuda_getCurrentRawStream(self._dev)
        self._fn = compiled.function
        self._meta = compiled.packed_metadata
        self._lm = compiled.launch_metadata(grid, self._stream, *args, *const_args)
        self._args = tuple(args) + tuple(const_args)

    def _refresh_stream(self):
        # cheap (~0.4 us) raw-stream lookup; keeps graph capture / stream
        # switches correct without paying the 7 us of torch.cuda.current_stream()
        s = torch._C._cuda_getCurrentRawStream(self._dev)
        if s != self._stream:
            self._stream = s

    def __call__(self):
        """Launch on whatever stream is current right now.

        Re-reading the stream costs ~0.25 us via the raw-stream accessor, against
        ~7 us for torch.cuda.current_stream(), and it is what keeps CUDA-graph
        capture and user stream switches correct -- a launcher that froze the
        stream at build time captured an *empty* graph.
        """
        st = torch._C._cuda_getCurrentRawStream(self._dev)
        self._stream = st
        self._k.run(self._grid[0], self._grid[1], self._grid[2], st,
                    self._fn, self._meta, self._lm, None, None, *self._args)

    def __call_streamsafe__(self):
        return self.__call__()

    def retarget(self, args, *const_args, grid=None):
        if grid is not None:
            self._grid = tuple(grid) + (1,) * (3 - len(grid))
        self._args = tuple(args) + tuple(const_args)
        self._lm = self._k.launch_metadata(self._grid, self._stream, *self._args)
        return self
