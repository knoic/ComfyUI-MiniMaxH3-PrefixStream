import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import nodes


def _bump_file(path: Path, data: bytes, ns: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, ns=(ns, ns))


class HeadlessCacheInvalidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin_dir = self.root / "clip_bin"
        self.bin_dir.mkdir()
        self.out_dir = self.root / "output"
        self.out_dir.mkdir()
        self.in_dir = self.root / "input"
        self.in_dir.mkdir()
        self.enterContext(patch.dict(os.environ, MINIMAX_CLIP_BIN_DIR=str(self.bin_dir)))
        fake_fp = types.SimpleNamespace(
            get_output_directory=lambda: str(self.out_dir),
            get_input_directory=lambda: str(self.in_dir),
        )
        self.enterContext(patch.dict(sys.modules, {"folder_paths": fake_fp}))

    def _write_index(self, project: str, clips, ns: int = 1_700_000_000_000_000_000) -> Path:
        proj_dir = self.bin_dir / project
        proj_dir.mkdir(parents=True, exist_ok=True)
        idx_path = proj_dir / ".bin_index.json"
        _bump_file(idx_path, json.dumps({"clips": clips}).encode("utf-8"), ns)
        return idx_path

    def _write_clip(
        self,
        project: str,
        clip_id: str,
        latent_bytes: bytes = b"lat1",
        meta: dict = None,
        ns: int = 1_700_000_000_000_000_000,
    ) -> Path:
        clip_dir = self.bin_dir / project / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        _bump_file(clip_dir / "latent.safetensors", latent_bytes, ns)
        _bump_file(
            clip_dir / "meta.json",
            json.dumps(meta or {"clip_id": clip_id}).encode("utf-8"),
            ns,
        )
        return clip_dir

    def test_saver_nodes_always_return_nan(self):
        self.assertTrue(math.isnan(nodes.MiniMaxSaveLatentNode.IS_CHANGED(filename_prefix="x", clip_index=1)))
        self.assertTrue(math.isnan(nodes.MiniMaxClipBinSaverNode.IS_CHANGED(project_name="Proj")))

    def test_load_latent_tracks_latest_and_inplace_overwrite(self):
        clip_dir = self.out_dir / "minimax_h3"
        clip1 = clip_dir / "clip_00001.safetensors"
        _bump_file(clip1, b"v1", 1_700_000_001_000_000_000)

        sig_fixed = nodes.MiniMaxLoadLatentNode.IS_CHANGED(latent_path="minimax_h3/clip", clip_index=1)
        self.assertEqual(
            sig_fixed,
            nodes.MiniMaxLoadLatentNode.IS_CHANGED(latent_path="minimax_h3/clip", clip_index=1),
        )
        _bump_file(clip1, b"v2_overwrite", 1_700_000_002_000_000_000)
        self.assertNotEqual(
            sig_fixed,
            nodes.MiniMaxLoadLatentNode.IS_CHANGED(latent_path="minimax_h3/clip", clip_index=1),
        )

        sig_latest = nodes.MiniMaxLoadLatentNode.IS_CHANGED(latent_path="minimax_h3/clip", clip_index=0)
        self.assertEqual(
            sig_latest,
            nodes.MiniMaxLoadLatentNode.IS_CHANGED(latent_path="minimax_h3/clip", clip_index=0),
        )
        clip2 = clip_dir / "clip_00002.safetensors"
        _bump_file(clip2, b"newer", 1_700_000_003_000_000_000)
        self.assertNotEqual(
            sig_latest,
            nodes.MiniMaxLoadLatentNode.IS_CHANGED(latent_path="minimax_h3/clip", clip_index=0),
        )

    def test_picker_and_tree_picker_track_custom_inplace_noindex_and_bridge(self):
        for cls in (nodes.MiniMaxClipBinPickerNode, nodes.MiniMaxClipBinTreePickerNode):
            proj = f"Proj_{cls.__name__}"
            c1 = self._write_clip(proj, "clip_001", b"c1_v1", ns=1_700_000_010_000_000_000)
            c2 = self._write_clip(proj, "clip_002", b"c2_v1", ns=1_700_000_010_000_000_000)
            idx_path = self._write_index(
                proj,
                [
                    {"clip_id": "clip_002", "parent_clip_id": "clip_001", "rating": 4},
                    {"clip_id": "clip_001", "parent_clip_id": "", "rating": 4},
                ],
                ns=1_700_000_010_000_000_000,
            )
            idx_stat_before = os.stat(idx_path)

            # Selected / latest latent overwritten in place without touching .bin_index.json
            sig_latest = cls.IS_CHANGED(project_name=proj, clip_selection="latest")
            self.assertEqual(sig_latest, cls.IS_CHANGED(project_name=proj, clip_selection="latest"))
            _bump_file(c2 / "latent.safetensors", b"c2_v2_bigger", 1_700_000_011_000_000_000)
            self.assertEqual(os.stat(idx_path).st_mtime_ns, idx_stat_before.st_mtime_ns)
            self.assertNotEqual(sig_latest, cls.IS_CHANGED(project_name=proj, clip_selection="latest"))

            # custom_clip_path directory tracks latent.safetensors even when meta.json is untouched
            meta_before = os.stat(c1 / "meta.json").st_mtime_ns
            sig_custom = cls.IS_CHANGED(project_name=proj, custom_clip_path=str(c1))
            self.assertEqual(sig_custom, cls.IS_CHANGED(project_name=proj, custom_clip_path=str(c1)))
            _bump_file(c1 / "latent.safetensors", b"c1_v2_custom", 1_700_000_012_000_000_000)
            self.assertEqual(os.stat(c1 / "meta.json").st_mtime_ns, meta_before)
            self.assertNotEqual(sig_custom, cls.IS_CHANGED(project_name=proj, custom_clip_path=str(c1)))

            # custom_clip_path pointing directly to a file tracks that file
            direct_file = self.root / f"{proj}_direct.safetensors"
            _bump_file(direct_file, b"d1", 1_700_000_013_000_000_000)
            sig_file = cls.IS_CHANGED(project_name=proj, custom_clip_path=str(direct_file))
            _bump_file(direct_file, b"d2_new", 1_700_000_014_000_000_000)
            self.assertNotEqual(sig_file, cls.IS_CHANGED(project_name=proj, custom_clip_path=str(direct_file)))

            # bridge_selection target latent change invalidates without touching .bin_index.json
            bridge_json = json.dumps({"project": proj, "left_clip_id": "clip_001", "rejoin_clip_id": "clip_002"})
            sig_bridge = cls.IS_CHANGED(project_name=proj, clip_selection="clip_001", bridge_selection=bridge_json)
            _bump_file(c2 / "latent.safetensors", b"c2_v3_bridge", 1_700_000_015_000_000_000)
            self.assertEqual(os.stat(idx_path).st_mtime_ns, idx_stat_before.st_mtime_ns)
            self.assertNotEqual(
                sig_bridge,
                cls.IS_CHANGED(project_name=proj, clip_selection="clip_001", bridge_selection=bridge_json),
            )

            # No .bin_index.json yet: new clip folder busts cache without creating index
            noindex_proj = f"NoIndex_{cls.__name__}"
            (self.bin_dir / noindex_proj).mkdir(parents=True, exist_ok=True)
            sig_no_idx = cls.IS_CHANGED(project_name=noindex_proj, clip_selection="latest")
            self.assertEqual(sig_no_idx, cls.IS_CHANGED(project_name=noindex_proj, clip_selection="latest"))
            self._write_clip(noindex_proj, "clip_001", b"drop", ns=1_700_000_016_000_000_000)
            self.assertFalse((self.bin_dir / noindex_proj / ".bin_index.json").exists())
            self.assertNotEqual(sig_no_idx, cls.IS_CHANGED(project_name=noindex_proj, clip_selection="latest"))

    def test_lineage_decode_tracks_index_inplace_latent_and_halo_neighbor(self):
        proj = "LineageProj"
        c1 = self._write_clip(proj, "clip_001", b"a1", ns=1_700_000_020_000_000_000)
        c2 = self._write_clip(proj, "clip_002", b"a2", ns=1_700_000_020_000_000_000)
        self._write_index(
            proj,
            [
                {"clip_id": "clip_002", "parent_clip_id": "clip_001"},
                {"clip_id": "clip_001", "parent_clip_id": ""},
            ],
            ns=1_700_000_020_000_000_000,
        )
        lineage = json.dumps({"project": proj, "start_clip_id": "clip_001", "end_clip_id": "clip_002"})
        sig0 = nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=True)
        self.assertEqual(
            sig0,
            nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=True),
        )

        # In-place overwrite of ancestor clip latent invalidates cache
        _bump_file(c1 / "latent.safetensors", b"a1_replaced", 1_700_000_021_000_000_000)
        sig1 = nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=True)
        self.assertNotEqual(sig0, sig1)

        # Index update invalidates cache
        self._write_index(
            proj,
            [
                {"clip_id": "clip_002", "parent_clip_id": "clip_001", "note": "updated"},
                {"clip_id": "clip_001", "parent_clip_id": ""},
            ],
            ns=1_700_000_022_000_000_000,
        )
        sig2 = nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=True)
        self.assertNotEqual(sig1, sig2)

        # Adding trailing Halo neighbor child invalidates cache when use_context_halo=True
        c3 = self._write_clip(proj, "clip_003", b"a3", ns=1_700_000_023_000_000_000)
        self._write_index(
            proj,
            [
                {"clip_id": "clip_003", "parent_clip_id": "clip_002"},
                {"clip_id": "clip_002", "parent_clip_id": "clip_001"},
                {"clip_id": "clip_001", "parent_clip_id": ""},
            ],
            ns=1_700_000_023_000_000_000,
        )
        sig3 = nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=True)
        self.assertNotEqual(sig2, sig3)

        # In-place overwrite of trailing Halo neighbor invalidates only when use_context_halo=True
        sig_no_halo = nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=False)
        _bump_file(c3 / "latent.safetensors", b"a3_halo_updated", 1_700_000_024_000_000_000)
        self.assertNotEqual(
            sig3,
            nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=True),
        )
        self.assertEqual(
            sig_no_halo,
            nodes.MiniMaxClipBinLineageDecodeNode.IS_CHANGED(lineage=lineage, use_context_halo=False),
        )
        # Keep c2 referenced cleanly
        self.assertTrue((c2 / "latent.safetensors").is_file())

    def test_video_chunk_slicer_and_reassembler_cache_invalidation(self):
        proj = "TimelineProj"
        video_path = self.in_dir / "source.mp4"
        _bump_file(video_path, b"mp4_v1", 1_700_000_030_000_000_000)
        tl_dir = self.bin_dir / proj / ".timeline"
        meta_path = tl_dir / "session_meta.json"
        _bump_file(
            meta_path,
            json.dumps({"project_name": proj, "chunks": [{"chunk_index": 0, "is_edited": False}]}).encode("utf-8"),
            1_700_000_030_000_000_000,
        )

        slicer_kwargs = dict(
            video_file="source.mp4",
            project_name=proj,
            slice_mode="Next Unedited (自动下一未编辑段)",
        )
        sig0 = nodes.MiniMaxVideoChunkSlicerNode.IS_CHANGED(**slicer_kwargs)
        self.assertEqual(sig0, nodes.MiniMaxVideoChunkSlicerNode.IS_CHANGED(**slicer_kwargs))

        # Source video overwritten on disk
        _bump_file(video_path, b"mp4_v2_reencoded", 1_700_000_031_000_000_000)
        sig1 = nodes.MiniMaxVideoChunkSlicerNode.IS_CHANGED(**slicer_kwargs)
        self.assertNotEqual(sig0, sig1)

        # Timeline session_meta.json updated (e.g. chunk 0 marked edited)
        _bump_file(
            meta_path,
            json.dumps({"project_name": proj, "chunks": [{"chunk_index": 0, "is_edited": True}]}).encode("utf-8"),
            1_700_000_032_000_000_000,
        )
        sig2 = nodes.MiniMaxVideoChunkSlicerNode.IS_CHANGED(**slicer_kwargs)
        self.assertNotEqual(sig1, sig2)

        # New patch file written
        _bump_file(tl_dir / "patches" / "chunk_0_patch.safetensors", b"patch0", 1_700_000_033_000_000_000)
        sig3 = nodes.MiniMaxVideoChunkSlicerNode.IS_CHANGED(**slicer_kwargs)
        self.assertNotEqual(sig2, sig3)

        # Reassembler: NaN when saving, deterministic timeline signature when read-only
        self.assertTrue(
            math.isnan(
                nodes.MiniMaxVideoPatchReassemblerNode.IS_CHANGED(
                    slice_context={"project_name": proj}, save_to_session=True
                )
            )
        )
        r0 = nodes.MiniMaxVideoPatchReassemblerNode.IS_CHANGED(
            slice_context={"project_name": proj}, save_to_session=False
        )
        self.assertEqual(
            r0,
            nodes.MiniMaxVideoPatchReassemblerNode.IS_CHANGED(
                slice_context={"project_name": proj}, save_to_session=False
            ),
        )
        _bump_file(tl_dir / "patches" / "chunk_0_patch.safetensors", b"patch0_updated", 1_700_000_034_000_000_000)
        r1 = nodes.MiniMaxVideoPatchReassemblerNode.IS_CHANGED(
            slice_context={"project_name": proj}, save_to_session=False
        )
        self.assertNotEqual(r0, r1)


if __name__ == "__main__":
    unittest.main()
