# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""End-to-end stdio tests. Run with Python after cargo build, with Blender on PATH."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "target" / "debug" / "arp-clone"


def call(tool, **arguments):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": tool, "arguments": arguments}}
    result = subprocess.run([CLI, "mcp"], input=json.dumps(request) + "\n",
                            text=True, capture_output=True, check=True, timeout=180)
    return json.loads(result.stdout)["result"]


class BlenderBridge(unittest.TestCase):
    def test_pipeline_and_one_click(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Rig's 🌎.glb"
            response = call("blender_run_pipeline", spine_count=7, out_path=str(path))
            self.assertFalse(response["isError"], response)
            result = json.loads(response["content"][0]["text"])
            self.assertEqual(result["spine_count"], 6)
            self.assertEqual(result["out_path"], str(path))
            check = subprocess.run([CLI, "check-delivery", path], capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)

            output = Path(tmp) / "animated.glb"
            response = call("blender_auto_rig_one_click", input_mesh=str(path), out_path=str(output),
                            animations=["idle"], target_height=1.7)
            self.assertFalse(response["isError"], response)
            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix(".animation-contract.json").is_file())
            report = json.loads(output.with_suffix(".manifest.json").read_text())
            self.assertAlmostEqual(report["height"], 1.7, places=3)
            self.assertEqual(len(report["actions"]), 1)

    def test_one_click_split_clips_and_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            body = Path(tmp) / "body.glb"
            response = call("blender_run_pipeline", out_path=str(body))
            self.assertFalse(response["isError"], response)
            output = Path(tmp) / "clips.glb"
            response = call("blender_auto_rig_one_click", input_mesh=str(body), out_path=str(output),
                            animations=["idle", "wave", "jump"], split_clips=True, prepare_face=True)
            self.assertFalse(response["isError"], response)
            result = json.loads(response["content"][0]["text"])
            self.assertEqual([c["name"] for c in result["clips"]], ["idle", "wave", "jump"])
            self.assertIn("report", result["face"])
            data = output.read_bytes()
            gltf = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
            self.assertEqual([a["name"] for a in gltf["animations"]], ["idle", "wave", "jump"])
            for clip in ("idle", "wave", "jump"):
                check = subprocess.run([CLI, "validate-glb", output, "--clips", clip, "--min-rot-bones", "1"],
                                       capture_output=True, text=True)
                self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
            manifest = json.loads(output.with_suffix(".manifest.json").read_text())
            self.assertEqual([a["name"] for a in manifest["actions"]], ["idle", "wave", "jump"])
            check = subprocess.run([CLI, "check-delivery", output], capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)

    def test_failed_import_does_not_export_a_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "unexpected.glb"
            response = call("blender_run_pipeline", input_mesh="unsupported.xyz", out_path=str(output))
            self.assertTrue(response["isError"])
            self.assertIn("unsupported mesh extension", response["content"][0]["text"])
            self.assertFalse(output.exists())

    def test_one_click_keeps_all_mesh_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "parts.obj"
            output = source.with_suffix(".glb")
            # Two closed parts, each with four vertices and its own object name.
            source.write_text(
                "o Body\nv -0.3 0 0\nv 0.3 0 0\nv 0 0 0.2\nv 0 1.5 0\n"
                "f 1 2 3\nf 1 4 2\nf 2 4 3\nf 3 4 1\n"
                "o Hat\nv -0.2 1.5 0\nv 0.2 1.5 0\nv 0 1.5 0.2\nv 0 1.8 0\n"
                "f 5 6 7\nf 5 8 6\nf 6 8 7\nf 7 8 5\n"
            )
            response = call("blender_auto_rig_one_click", input_mesh=str(source), out_path=str(output))
            self.assertFalse(response["isError"], response)
            result = json.loads(response["content"][0]["text"])
            self.assertEqual(result["raw_verts"], 8)
            self.assertEqual(result["final_verts"], 8)
            data = output.read_bytes()
            gltf = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
            self.assertEqual(sum(gltf["accessors"][p["indices"]]["count"]
                                 for m in gltf["meshes"] for p in m["primitives"]), 24)


if __name__ == "__main__":
    unittest.main()
