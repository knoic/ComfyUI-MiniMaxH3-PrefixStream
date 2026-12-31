"""Small continuation state carried with sampler latents and persisted AV assets."""

import json
import torch

STATE_KEYS = ("minimax_video_start_step", "minimax_audio_start_tick", "minimax_global_origin_frame")
OPTIONAL_INT_STATE_KEYS = ("minimax_global_audio_start_tick", "minimax_prefix_audio_ticks")
ANCHOR_KEY = "minimax_identity_anchor"
REFERENCES_KEY = "minimax_identity_refs"
MANIFEST_KEY = "minimax_identity_refs_json"
SINK_ANCHORS_KEY = "minimax_sink_anchors"
SINK_MANIFEST_KEY = "minimax_sink_anchors_json"
ROOT_SPECTRAL_BASELINE_KEY = "minimax_root_spectral_baseline"
PASS1_VIDEO_KEY = "minimax_pass1_video"
TAIL_OVERSHOOT_KEY = "minimax_tail_overshoot"
TAIL_OVERSHOOT_META_KEY = "minimax_tail_overshoot_json"
TAIL_OVERSHOOT_PREV_TENSOR = "minimax_tail_x0_prev"
TAIL_OVERSHOOT_LAST_TENSOR = "minimax_tail_x0_last"
ROOT_SPECTRAL_KEYS = ("hf_rms_p0", "hf_rms_p14", "ch_std_p0", "ch_std_p14")
ROOT_SPECTRAL_OPTIONAL_KEYS = (
    "hf5_rms_p0",
    "hf5_rms_p14",
    "flat_hf_rms_p0",
    "flat_hf_rms_p14",
    "flat_hf5_rms_p0",
    "flat_hf5_rms_p14",
    "rgb_p90_p0",
    "rgb_p90_p14",
    "rgb_p95_p0",
    "rgb_p95_p14",
    "y_p15_p0",
    "y_p15_p14",
)


def encode_state(latent):
    tensors = {}
    anchor = latent.get(ANCHOR_KEY)
    refs = latent.get(REFERENCES_KEY) or []
    if anchor is not None and (not refs or anchor is not refs[0]["latent"]):
        tensors[ANCHOR_KEY] = anchor.detach().cpu().contiguous().clone()
    metadata = {key: str(int(latent.get(key, 0))) for key in STATE_KEYS}
    for key in OPTIONAL_INT_STATE_KEYS:
        val = latent.get(key)
        if val is not None:
            metadata[key] = str(int(val))
    manifest = []
    for index, ref in enumerate(refs):
        key = f"minimax_image_ref_{index}"
        z = ref["latent"]
        tensors[key] = z.detach().cpu().contiguous().clone()
        manifest.append({"tensor": key, "latent_h": ref.get("latent_h", z.shape[-2]),
                         "latent_w": ref.get("latent_w", z.shape[-1])})
    metadata[MANIFEST_KEY] = json.dumps(manifest)

    sink_manifest = []
    for index, item in enumerate(latent.get(SINK_ANCHORS_KEY) or []):
        if not isinstance(item, dict) or item.get("latent") is None:
            continue
        key = f"minimax_sink_anchor_{index}"
        z = item["latent"]
        tensors[key] = z.detach().cpu().contiguous().clone()
        sink_manifest.append({
            "tensor": key,
            "frame_index": int(item.get("frame_index", 0)),
            "step_index": int(item.get("step_index", 0)),
        })
    metadata[SINK_MANIFEST_KEY] = json.dumps(sink_manifest)

    spectral = latent.get(ROOT_SPECTRAL_BASELINE_KEY)
    if isinstance(spectral, dict):
        for sk in ROOT_SPECTRAL_KEYS + ROOT_SPECTRAL_OPTIONAL_KEYS:
            val = spectral.get(sk)
            if torch.is_tensor(val):
                tensors[f"{ROOT_SPECTRAL_BASELINE_KEY}_{sk}"] = val.detach().cpu().float().contiguous().clone()

    tail_ov = latent.get(TAIL_OVERSHOOT_KEY)
    if (
        isinstance(tail_ov, dict)
        and torch.is_tensor(tail_ov.get("x0_prev"))
        and torch.is_tensor(tail_ov.get("x0_last"))
        and tail_ov["x0_prev"].ndim == 5
        and tail_ov["x0_prev"].shape == tail_ov["x0_last"].shape
    ):
        tensors[TAIL_OVERSHOOT_PREV_TENSOR] = tail_ov["x0_prev"].detach().cpu().float().contiguous().clone()
        tensors[TAIL_OVERSHOOT_LAST_TENSOR] = tail_ov["x0_last"].detach().cpu().float().contiguous().clone()
        ov_meta_out = {
            "parent_clip_id": tail_ov.get("parent_clip_id"),
            "tail_steps": int(tail_ov.get("tail_steps", tail_ov["x0_prev"].shape[2])),
            "sigma0": float(tail_ov.get("sigma0", 0.0)),
            "sigma1": float(tail_ov.get("sigma1", 0.0)),
        }
        if tail_ov.get("source_total_steps") is not None:
            ov_meta_out["source_total_steps"] = int(tail_ov["source_total_steps"])
        metadata[TAIL_OVERSHOOT_META_KEY] = json.dumps(ov_meta_out)

    return tensors, metadata


def decode_state(tensors, metadata):
    state = {key: int(metadata.get(key, 0)) for key in STATE_KEYS}
    for key in OPTIONAL_INT_STATE_KEYS:
        raw_val = metadata.get(key)
        if raw_val is not None and str(raw_val).strip() != "":
            state[key] = int(raw_val)
    if ANCHOR_KEY in tensors:
        state[ANCHOR_KEY] = tensors[ANCHOR_KEY]
    refs = tensors.get(REFERENCES_KEY)
    if refs is None:
        refs = [{"kind": "image", "latent": tensors[item["tensor"]],
                 "latent_h": item["latent_h"], "latent_w": item["latent_w"]}
                for item in json.loads(metadata.get(MANIFEST_KEY, "[]"))
                if item.get("tensor") in tensors]
    if refs:
        state[REFERENCES_KEY] = refs
        state.setdefault(ANCHOR_KEY, refs[0]["latent"])

    sinks = tensors.get(SINK_ANCHORS_KEY)
    if sinks is None:
        sinks = [
            {
                "frame_index": int(item.get("frame_index", 0)),
                "step_index": int(item.get("step_index", 0)),
                "latent": tensors[item["tensor"]],
            }
            for item in json.loads(metadata.get(SINK_MANIFEST_KEY, "[]"))
            if item.get("tensor") in tensors
        ]
    if sinks:
        state[SINK_ANCHORS_KEY] = sinks

    spectral = tensors.get(ROOT_SPECTRAL_BASELINE_KEY)
    if isinstance(spectral, dict) and all(torch.is_tensor(spectral.get(sk)) for sk in ROOT_SPECTRAL_KEYS):
        state[ROOT_SPECTRAL_BASELINE_KEY] = spectral
    else:
        restored_spectral = {
            sk: tensors[f"{ROOT_SPECTRAL_BASELINE_KEY}_{sk}"]
            for sk in ROOT_SPECTRAL_KEYS
            if f"{ROOT_SPECTRAL_BASELINE_KEY}_{sk}" in tensors
        }
        if len(restored_spectral) == len(ROOT_SPECTRAL_KEYS):
            for sk in ROOT_SPECTRAL_OPTIONAL_KEYS:
                opt_k = f"{ROOT_SPECTRAL_BASELINE_KEY}_{sk}"
                if opt_k in tensors:
                    restored_spectral[sk] = tensors[opt_k]
            state[ROOT_SPECTRAL_BASELINE_KEY] = restored_spectral

    if PASS1_VIDEO_KEY in tensors and torch.is_tensor(tensors[PASS1_VIDEO_KEY]) and tensors[PASS1_VIDEO_KEY].ndim == 5:
        state[PASS1_VIDEO_KEY] = tensors[PASS1_VIDEO_KEY]

    tail_ov = tensors.get(TAIL_OVERSHOOT_KEY)
    if (
        isinstance(tail_ov, dict)
        and torch.is_tensor(tail_ov.get("x0_prev"))
        and torch.is_tensor(tail_ov.get("x0_last"))
        and tail_ov["x0_prev"].ndim == 5
        and tail_ov["x0_prev"].shape == tail_ov["x0_last"].shape
    ):
        state[TAIL_OVERSHOOT_KEY] = dict(tail_ov)
    elif (
        TAIL_OVERSHOOT_PREV_TENSOR in tensors
        and TAIL_OVERSHOOT_LAST_TENSOR in tensors
        and torch.is_tensor(tensors[TAIL_OVERSHOOT_PREV_TENSOR])
        and torch.is_tensor(tensors[TAIL_OVERSHOOT_LAST_TENSOR])
        and tensors[TAIL_OVERSHOOT_PREV_TENSOR].ndim == 5
        and tensors[TAIL_OVERSHOOT_PREV_TENSOR].shape == tensors[TAIL_OVERSHOOT_LAST_TENSOR].shape
    ):
        try:
            ov_meta = json.loads(metadata.get(TAIL_OVERSHOOT_META_KEY, "{}"))
        except Exception:
            ov_meta = {}
        state[TAIL_OVERSHOOT_KEY] = {
            "parent_clip_id": ov_meta.get("parent_clip_id"),
            "tail_steps": int(ov_meta.get("tail_steps", tensors[TAIL_OVERSHOOT_PREV_TENSOR].shape[2])),
            "source_total_steps": (
                int(ov_meta["source_total_steps"])
                if ov_meta.get("source_total_steps") is not None
                else None
            ),
            "sigma0": float(ov_meta.get("sigma0", 0.0)),
            "sigma1": float(ov_meta.get("sigma1", 0.0)),
            "x0_prev": tensors[TAIL_OVERSHOOT_PREV_TENSOR],
            "x0_last": tensors[TAIL_OVERSHOOT_LAST_TENSOR],
        }
    return state


def prepare_identity_references(conditioning, previous=None, explicit_anchor=None):
    """Retain native image references without inventing references from generated frames.

    Current native images replace saved images. Saved images fill an omitted
    image reference bank; an explicit identity input may add a new image.
    """
    previous = previous or {}
    current = []
    for _, extra in conditioning or []:
        for ref in extra.get("minimax_refs") or []:
            if ref.get("kind") == "image" and not any(_same_image(ref, old) for old in current):
                current.append(dict(ref))
    refs = current or list(previous.get(REFERENCES_KEY) or [])
    if explicit_anchor is not None:
        ref = {"kind": "image", "latent": explicit_anchor,
               "latent_h": explicit_anchor.shape[-2], "latent_w": explicit_anchor.shape[-1]}
        if not any(_same_image(ref, old) for old in refs):
            refs = refs + [ref]
    state = {REFERENCES_KEY: refs}
    if refs:
        state[ANCHOR_KEY] = refs[0]["latent"]
    if not refs or (current and explicit_anchor is None):
        return conditioning, state
    out = []
    for embedding, extra in conditioning:
        updated = dict(extra)
        existing = list(updated.get("minimax_refs") or [])
        additions = [ref for ref in refs if not any(_same_image(ref, old) for old in existing)]
        if additions:
            updated["minimax_refs"] = ([ref for ref in existing if ref.get("kind") == "image"]
                                        + additions + [ref for ref in existing if ref.get("kind") != "image"])
        out.append([embedding, updated])
    return out, state


def _same_image(left, right):
    if left.get("kind") != "image" or right.get("kind") != "image":
        return False
    a, b = left["latent"], right["latent"]
    return a is b or (a.shape == b.shape and torch.equal(a.to(device=b.device), b))
