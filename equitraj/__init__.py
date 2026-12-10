import torch as _torch

# e3nn constants.pt pickles Python slices; allow them under torch>=2.6 weights-only load.
if hasattr(_torch.serialization, "add_safe_globals"):
    _torch.serialization.add_safe_globals([slice])


def __getattr__(name):
    if name in ("EquiTraj", "angular_momentum", "make_model", "remove_angular_momentum", "remove_com"):
        from equitraj import model as _model
        return getattr(_model, name)
    if name in ("PlainTraj", "TrajCastBaseline"):
        from equitraj import baselines as _baselines
        return getattr(_baselines, name)
    if name in ("evaluate_electrolyte_transport", "import_wmi_replica", "load_wmi_build_dir", "reduce_wmi_frames", "transport_calibration_loss"):
        from equitraj import electrolyte as _electrolyte
        return getattr(_electrolyte, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


