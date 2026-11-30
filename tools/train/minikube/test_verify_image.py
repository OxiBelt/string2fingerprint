"""Prevent a mutable image tag from satisfying minikube qualification."""

from __future__ import annotations

import unittest

import verify_image


class ImageIdentityTests(unittest.TestCase):
    def test_rootfs_config_and_pod_image_id_are_bound_to_local_build(self):
        local_id = "sha256:" + "a" * 64
        node_id = "sha256:" + "b" * 64
        config = {"User": "65532:65532", "Entrypoint": ["python3"],
                  "WorkingDir": "/opt/repo", "Env": ["X=1"]}
        local = {"Id": local_id, "RootFS": {"Layers": ["sha256:layer"]}, "Config": config}
        node = {"status": {"id": node_id}, "info": {"imageSpec": {
            "rootfs": {"diff_ids": ["sha256:layer"]}, "config": dict(config)}}}
        self.assertEqual(verify_image.verify(local, node, local_id), node_id)
        node["info"]["imageSpec"]["rootfs"]["diff_ids"] = ["sha256:other"]
        with self.assertRaisesRegex(ValueError, "root filesystem differs"):
            verify_image.verify(local, node, local_id)
        node["info"]["imageSpec"]["rootfs"]["diff_ids"] = ["sha256:layer"]
        node["info"]["imageSpec"]["config"]["User"] = "0:0"
        with self.assertRaisesRegex(ValueError, "User differs"):
            verify_image.verify(local, node, local_id)


if __name__ == "__main__":
    unittest.main()
