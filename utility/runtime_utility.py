import os

import torch


def get_allowed_cpus() -> list[int] | None:
    """Return the CPU IDs available to the current process."""

    if not hasattr(os, "sched_getaffinity"):
        return None

    try:
        return sorted(os.sched_getaffinity(0))
    except OSError:
        return None


def configure_runtime(
    default_cpu_threads: int = 2,
    verbose: bool = True,
) -> torch.device:
    """
    Configure the CPU thread limits and select the PyTorch device.

    The number of CPU threads is read from CPU_THREADS_PER_PROCESS.
    If the variable is unavailable, default_cpu_threads is used.
    """

    cpu_threads = int(
        os.environ.get(
            "CPU_THREADS_PER_PROCESS",
            str(default_cpu_threads),
        )
    )

    if cpu_threads < 1:
        raise ValueError(
            "CPU_THREADS_PER_PROCESS must be at least 1, "
            f"but received {cpu_threads}."
        )

    # CPU parallelism within individual PyTorch operations.
    torch.set_num_threads(cpu_threads)

    # Parallelism between independent PyTorch operations.
    torch.set_num_interop_threads(1)

    allowed_cpus = get_allowed_cpus()

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if verbose:
        print("", flush=True)
        print("=" * 68, flush=True)
        print("Process resource configuration", flush=True)
        print("=" * 68, flush=True)

        print(f"PID:                         {os.getpid()}", flush=True)
        print(f"Hostname:                    {os.uname().nodename}", flush=True)

        print(
            "SLURM_JOB_ID:                "
            f"{os.environ.get('SLURM_JOB_ID', 'not set')}",
            flush=True,
        )
        print(
            "SLURM_STEP_ID:               "
            f"{os.environ.get('SLURM_STEP_ID', 'not set')}",
            flush=True,
        )
        print(
            "SLURM_CPUS_PER_TASK:         "
            f"{os.environ.get('SLURM_CPUS_PER_TASK', 'not set')}",
            flush=True,
        )

        print(
            f"Configured CPU thread limit: {cpu_threads}",
            flush=True,
        )
        print(
            "PyTorch intra-op threads:    "
            f"{torch.get_num_threads()}",
            flush=True,
        )
        print(
            "PyTorch inter-op threads:    "
            f"{torch.get_num_interop_threads()}",
            flush=True,
        )
        print(
            f"CPU count reported by OS:    {os.cpu_count()}",
            flush=True,
        )

        if allowed_cpus is None:
            print(
                "CPUs allowed by affinity:   unavailable",
                flush=True,
            )
        else:
            print(
                "CPUs allowed by affinity:   "
                f"{len(allowed_cpus)}",
                flush=True,
            )
            print(
                f"Allowed CPU IDs:            {allowed_cpus}",
                flush=True,
            )

        print(
            "OMP_NUM_THREADS:             "
            f"{os.environ.get('OMP_NUM_THREADS', 'not set')}",
            flush=True,
        )
        print(
            "MKL_NUM_THREADS:             "
            f"{os.environ.get('MKL_NUM_THREADS', 'not set')}",
            flush=True,
        )
        print(
            "OPENBLAS_NUM_THREADS:        "
            f"{os.environ.get('OPENBLAS_NUM_THREADS', 'not set')}",
            flush=True,
        )
        print(
            "CUDA_VISIBLE_DEVICES:        "
            f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}",
            flush=True,
        )
        print(
            f"CUDA available:              {torch.cuda.is_available()}",
            flush=True,
        )
        print(
            f"Visible CUDA devices:        {torch.cuda.device_count()}",
            flush=True,
        )
        print(
            f"Selected device:             {device}",
            flush=True,
        )

        if device.type == "cuda":
            device_index = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device_index)

            print(
                f"CUDA device index:           {device_index}",
                flush=True,
            )
            print(
                "CUDA device name:            "
                f"{torch.cuda.get_device_name(device_index)}",
                flush=True,
            )
            print(
                "CUDA total memory:           "
                f"{properties.total_memory / 1024**3:.2f} GiB",
                flush=True,
            )

        print("=" * 68, flush=True)
        print("", flush=True)

    return device