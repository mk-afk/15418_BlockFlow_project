try:  # the model needs torch. Without it, only the dataset tools (blockflow.data) are available.
    from .model import DiT, DiTConfig, param_specs, num_params, patchify, unpatchify
    from .partition import TimePartition
    from .flow import flow_targets, euler_sample, euler_times
    from .ckpt import save_checkpoint, load_checkpoint, load_specialists
except ModuleNotFoundError as e:
    if e.name != "torch":
        raise
