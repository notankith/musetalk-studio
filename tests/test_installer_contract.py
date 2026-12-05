from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class InstallerContractTests(unittest.TestCase):
    def read(self, path):
        return (ROOT / path).read_text(encoding="utf-8")

    def test_both_downloaders_use_the_pinned_huggingface_cli(self):
        windows = self.read("MuseTalk/download_weights.bat")
        ubuntu = self.read("MuseTalk/download_weights.sh")
        for script in (windows, ubuntu):
            self.assertIn("huggingface-cli download", script)
            self.assertIn("0.30.2", script)
            self.assertNotIn("hf download", script)
            self.assertIn("face-parse-bisent", script)
            self.assertIn("79999_iter.pth", script)
            self.assertIn("resnet18-5c106cde.pth", script)

    def test_setup_and_launchers_run_shared_validator(self):
        for path in ("setup_windows.bat", "setup_gridshare.sh",
                     "start_windows.bat", "start_gridshare.sh"):
            self.assertIn("validate_install.py", self.read(path), path)

    def test_windows_installer_activates_venv_for_weight_downloader(self):
        setup = self.read("setup_windows.bat")
        self.assertIn('call ".venv\\Scripts\\activate.bat"', setup)
        self.assertIn("mim.exe", setup)

    def test_all_checkpoint_paths_are_rooted_under_musetalk(self):
        validator = self.read("scripts/validate_install.py")
        self.assertIn('MUSE = ROOT / "MuseTalk"', validator)
        for relative in (
            "models/musetalkV15/unet.pth",
            "models/sd-vae/diffusion_pytorch_model.bin",
            "models/whisper/pytorch_model.bin",
            "models/dwpose/dw-ll_ucoco_384.pth",
            "models/face-parse-bisent/79999_iter.pth",
            "models/face-parse-bisent/resnet18-5c106cde.pth",
        ):
            self.assertIn(relative, validator)

    def test_html_is_read_as_utf8(self):
        self.assertIn('read_text(encoding="utf-8")', self.read("app/main.py"))

    def test_inference_subprocess_uses_utf8_and_safe_argument_list(self):
        app = self.read("app/main.py")
        self.assertIn('"PYTHONUTF8": "1"', app)
        self.assertIn('"PYTHONIOENCODING": "utf-8"', app)
        self.assertIn('encoding="utf-8", errors="replace", bufsize=1', app)
        self.assertIn('cwd=str(MUSE_ROOT), env=env', app)
        self.assertIn('command = [', app)
        self.assertIn('if not original_video.is_file():', app)
        self.assertIn('if not audio_path.is_file():', app)

    def test_both_launchers_force_utf8_for_python_workers(self):
        self.assertIn('set "PYTHONUTF8=1"', self.read("start_windows.bat"))
        self.assertIn('set "PYTHONIOENCODING=utf-8"', self.read("start_windows.bat"))
        self.assertIn('export PYTHONUTF8=1', self.read("start_gridshare.sh"))
        self.assertIn('export PYTHONIOENCODING=utf-8', self.read("start_gridshare.sh"))


if __name__ == "__main__":
    unittest.main()
