"""Build a two-stage H3 experiment graph from an API prompt (offline only).

The supplied high-stage picker must be a copy of the same parent with only
the historical audio changed. The final picker, saver and decoder stay on
the original lineage. No registration, model patches or queue submission.
"""
from copy import deepcopy


def early_ambience_copy(audio, inherited_ticks, handover_ticks):
    """Prepare a *temporary* guide from the last ticks of the prior overlap.

    Only for a verified speech-free, same-environment overlap. The caller
    supplies the actual tick counts from the H3 grid, not rounded seconds.
    """
    if audio.ndim != 4 or audio.shape[:3] != (1, 32, 2):
        raise ValueError("Expected one H3 audio stream [1,32,2,T]")
    if not (0 < handover_ticks <= inherited_ticks <= audio.shape[-1] - handover_ticks):
        raise ValueError("Expected two disjoint complete audio windows")
    start = inherited_ticks - handover_ticks
    guide = audio.copy()
    guide[..., -handover_ticks:] = audio[..., start:inherited_ticks]
    return guide


def split_history_graph(prompt, early_picker, *, sampler="79", split=5):
    """Split one Euler run. Resume the noisy output, never the x0 preview."""
    graph = deepcopy(prompt)

    def inputs(key, kind):
        if graph[key]["class_type"] != kind:
            raise ValueError(f"Expected {kind} at {key}")
        return graph[key]["inputs"]

    def add(kind, values):
        key = str(1 + max((int(k) for k in graph if k.isdigit()), default=0))
        graph[key] = {"class_type": kind, "inputs": deepcopy(values)}
        return key

    low = inputs(sampler, "SamplerCustomAdvanced")
    if inputs(low["sampler"][0], "KSamplerSelect")["sampler_name"] != "euler":
        raise ValueError("The split experiment requires Euler")
    if not isinstance(split, int) or split < 1:
        raise ValueError("Expected a positive split index")
    late_id, slot = low["latent_image"]
    late = inputs(late_id, "MiniMaxPrefixCacheApplier")
    guider = inputs(low["guider"][0], "BasicGuider")
    if slot != 3 or guider["model"] != [late_id, 0] or guider["conditioning"] != [late_id, 1]:
        raise ValueError("Sampler and guider must use the same continuation applier")
    if late["context_latent"][1] != 0:
        raise ValueError("Expected the unmodified picker context output")
    picker_id = late["context_latent"][0]
    picker = inputs(picker_id, "MiniMaxClipBinTreePicker")
    if picker.get("custom_clip_path") or not picker.get("clip_selection"):
        raise ValueError("Use a named Clip Bin parent in each project")
    if early_picker["class_type"] != graph[picker_id]["class_type"]:
        raise ValueError("Expected an early Clip Bin picker")
    early_inputs = early_picker["inputs"]
    if any(early_inputs.get(k) != picker.get(k) for k in set(picker) | set(early_inputs)
           if k != "project_name"):
        raise ValueError("Both projects must use the same parent ID and picker settings")
    early_id = add("MiniMaxClipBinTreePicker", early_inputs)
    first = add("MiniMaxPrefixCacheApplier", {**late, "context_latent": [early_id, 0]})
    first_guider = add("BasicGuider", {"model": [first, 0], "conditioning": [first, 1]})
    # Schedulers are often connected to the original applier. Redirect their
    # model to the first one before connecting the late applier to stage one.
    source = low["sigmas"][0]
    if graph[source]["class_type"] == "ExtendIntermediateSigmas":
        source = graph[source]["inputs"]["sigmas"][0]
    schedule = inputs(source, "BasicScheduler")
    if schedule["model"] == [late_id, 0]:
        schedule["model"] = [first, 0]
    grid = add("SplitSigmas", {"sigmas": low["sigmas"], "step": split})
    high = add("SamplerCustomAdvanced", {
        **low, "guider": [first_guider, 0], "latent_image": [first, 3], "sigmas": [grid, 0],
    })
    late["target_latent"] = [high, 0]
    low.update(noise=[add("DisableNoise", {}), 0], sigmas=[grid, 1])
    return graph


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path, help="JSON API prompt with the real parent")
    parser.add_argument("guide_project", help="Independent Clip Bin project holding the guide copy")
    parser.add_argument("--sampler", default="79", help="SamplerCustomAdvanced node ID")
    parser.add_argument("--split", type=int, default=5)
    args = parser.parse_args()
    prompt = json.loads(args.prompt.read_text(encoding="utf-8-sig"))
    try:
        applier_id = prompt[args.sampler]["inputs"]["latent_image"][0]
        picker_id = prompt[applier_id]["inputs"]["context_latent"][0]
        picker = deepcopy(prompt[picker_id])
        picker["inputs"]["project_name"] = args.guide_project
        graph = split_history_graph(prompt, picker, sampler=args.sampler, split=args.split)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(graph, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
