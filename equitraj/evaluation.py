"""Shared checkpoint loading and evaluation helpers."""
import hashlib
import os
import numpy as np
import torch
import yaml
from equitraj.dataset import TrajWindows
from equitraj.forcefield import EquiFF
from equitraj.layers import resolve_attention_version
from equitraj.model import make_model
from equitraj.pair_masks import exclusions_from_bonds


def file_sha256(path):
    """Stream SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_file_sha256(data_dir, split=None, data_cfg=None):
    """SHA-256 hashes of config.yaml and trajectory files for a data directory (issue #139).

    When `split` and `data_cfg["split"]` are provided, hashes only the trajectory indices in that
    split; otherwise hashes all `traj_*.h5` files in `data_dir`. Keys are relative basenames.
    """
    if not data_dir or not os.path.isdir(data_dir):
        return {}
    out = {}
    cfg_path = os.path.join(data_dir, "config.yaml")
    if os.path.isfile(cfg_path):
        out["config.yaml"] = file_sha256(cfg_path)
        if data_cfg is None:
            with open(cfg_path, encoding="utf-8") as fh:
                data_cfg = yaml.safe_load(fh) or {}
    indices = None
    if split is not None and isinstance(data_cfg, dict):
        split_map = data_cfg.get("split")
        if isinstance(split_map, dict) and split in split_map:
            indices = list(split_map[split])
    if indices is not None:
        names = [f"traj_{int(i):03d}.h5" for i in sorted(indices)]
    else:
        names = sorted(f for f in os.listdir(data_dir) if f.startswith("traj_") and f.endswith(".h5"))
    for name in names:
        p = os.path.join(data_dir, name)
        if os.path.isfile(p):
            out[name] = file_sha256(p)
    return out


def first_zero(t, c):
    """First time where c crosses zero from above, linearly interpolated (None if it never does)."""
    if len(c) == 0 or c[0] < 0:
        return None
    if c[0] == 0:
        return float(t[0])
    i = int(np.argmax(c < 0))
    if c[i] >= 0:
        return None
    return float(t[i - 1] + (t[i] - t[i - 1]) * c[i - 1] / (c[i - 1] - c[i]))


def load_model(run_dir, ckpt, device, split="test", data_dir=None, attention_version=None):
    if run_dir is None or (os.path.isabs(ckpt) or os.path.isfile(ckpt)):
        ckpt_path = ckpt if (run_dir is None or os.path.isfile(ckpt)) else os.path.join(run_dir, ckpt)
    else:
        ckpt_path = os.path.join(run_dir, ckpt)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "cfg" in ck:
        cfg = dict(ck["cfg"])
        step = ck["step"]
    else:
        if data_dir is None:
            raise ValueError("Released checkpoints require --data_dir for ground-truth evaluation")
        cfg = {"model": ck["model_cfg"], "k": ck["k"], "stride_steps": ck["stride_steps"]}
        step = ck["train_step"]
    if data_dir is not None:
        cfg["data_dir"] = data_dir
    ds = TrajWindows(cfg["data_dir"], split, cfg["stride_steps"], cfg["k"], m=1)
    if "stride_fs" in ck and not np.isclose(ds.stride_fs, ck["stride_fs"]):
        raise ValueError("Dataset stride does not match released checkpoint")
    model_cfg = dict(cfg["model"])
    if model_cfg.get("arch", "equi") not in ("plain", "trajcast"):
        if attention_version is not None:
            model_cfg["attention_version"] = resolve_attention_version(ck, source=ckpt_path, override=attention_version)
        elif "attention_version" not in model_cfg:
            model_cfg["attention_version"] = resolve_attention_version(ck, source=ckpt_path)
    if model_cfg.get("n_ff_types") == "auto":
        model_cfg["n_ff_types"] = 0 if ds.ff_type_names is None else len(ds.ff_type_names)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        if cfg.get("kind") == "ff":
            model = EquiFF(n_types=len(ck["elements"]), **model_cfg)
        else:
            model = make_model(n_types=len(ck["elements"]), k=cfg["k"], stride_fs=ds.stride_fs, **model_cfg)
        model.load_state_dict(ck["model"])
    finally:
        torch.set_default_dtype(prev_dtype)
    model = model.to(device).eval()
    if not ds.periodic and ds.bonds is None and int(model_cfg.get("max_bond_hops", 0)) > 0:
        from equitraj.train import infer_vacuum_bonds_and_r0

        inf_bonds, _ = infer_vacuum_bonds_and_r0(ds)
        if inf_bonds is not None and len(inf_bonds) > 0:
            ds.bonds = inf_bonds
    if (
        (getattr(ds, "particle_metadata", None) is not None or ds.bonds is not None)
        and hasattr(model, "set_chemistry")
    ):
        model.set_chemistry(
            charges=ds.charges,
            ff_types=ds.ff_types,
            bonds=ds.bonds,
            n_atoms=len(ds.types),
        )
    if getattr(model, "prior", None) is not None and ds.bonds is not None and len(ds.bonds) > 0:
        model.prior.excluded_pairs = exclusions_from_bonds(ds.bonds, len(ds.types), max_hops=2, device=device)
    return model, cfg, ds, step
