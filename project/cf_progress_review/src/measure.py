# measure.py
import os
import platform
import sys
import threading
import time

import psutil


def measure(fn):
    proc = psutil.Process(os.getpid())
    interval = 0.05
    original_affinity = proc.cpu_affinity()
    if len(original_affinity) < 4:
        raise RuntimeError("Four CPU slots are not available.")
    slots = sorted(original_affinity)[:4]
    stop = threading.Event()
    peak_rss = 0
    samples = 0
    sampling_errors = []

    def tree_rss():
        total = 0
        for p in [proc, *proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
        return total

    def sample():
        nonlocal peak_rss, samples
        rss = tree_rss()
        peak_rss = max(peak_rss, rss)
        samples += 1

    def monitor():
        try:
            while not stop.wait(interval):
                sample()
        except Exception as exc:
            sampling_errors.append(exc)
            stop.set()

    env = {
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1"
    }
    original_env = {k: os.environ.get(k) for k in env}
    worker = None
    original_threads = None
    torch = None
    torch_preimported = "torch" in sys.modules

    try:
        start = time.perf_counter()
        baseline_rss = tree_rss()
        sample()
        worker = threading.Thread(target=monitor, daemon=True)
        worker.start()
        proc.cpu_affinity(slots)
        if set(proc.cpu_affinity()) != set(slots):
            raise RuntimeError("CPU affinity verification failed.")
        os.environ.update(env)

        import torch
        from threadpoolctl import threadpool_limits, threadpool_info

        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA was initialized before replay.")
        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        with threadpool_limits(limits=1):
            result = fn()
            elapsed = time.perf_counter() - start
            stop.set()
            worker.join()
            sample()
            if sampling_errors:
                raise RuntimeError("RSS sampling failed.") from sampling_errors[0]
            if torch.cuda.is_initialized():
                raise RuntimeError("CUDA initialized during replay.")
            if set(proc.cpu_affinity()) != set(slots):
                raise RuntimeError("CPU affinity changed during replay.")
            if torch.get_num_threads() != 1:
                raise RuntimeError("Torch thread count changed during replay.")
            pools = threadpool_info()
            if any(p.get("num_threads") != 1 for p in pools):
                raise RuntimeError("Numerical thread limit verification failed.")
            metadata = {
                "elapsed_seconds": elapsed,
                "peak_rss_bytes": peak_rss,
                "peak_rss_mb": peak_rss / 1e6,
                "peak_rss_mib": peak_rss / (1024 ** 2),
                "baseline_rss_bytes": baseline_rss,
                "peak_rss_increase_bytes": max(0, peak_rss - baseline_rss),
                "device": "cpu", "cpu_only": True,
                "cpu_slots": len(slots), "cpu_affinity": slots,
                "torch_num_threads": torch.get_num_threads(),
                "torch_num_interop_threads": torch.get_num_interop_threads(),
                "blas_num_threads": 1, "threadpools": pools,
                "cuda_initialized": False,
                "torch_preimported": torch_preimported,
                "timing_includes_setup": True,
                "timing_includes_torch_import": not torch_preimported,
                "rss_scope": "process_tree", "sampling_interval_ms": 50,
                "n_memory_samples": samples,
                "logical_cpus": psutil.cpu_count(logical=True),
                "physical_cpus": psutil.cpu_count(logical=False),
                "platform": platform.platform(), "processor": platform.processor()
            }
        return result, metadata
    finally:
        stop.set()
        if worker is not None and worker.is_alive():
            worker.join()
        try:
            if torch is not None and original_threads is not None:
                torch.set_num_threads(original_threads)
        finally:
            try:
                proc.cpu_affinity(original_affinity)
            finally:
                for key, value in original_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
