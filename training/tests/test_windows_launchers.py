"""Byte-level Windows batch regression: avoid code-page sensitive CMD parsing."""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest

from redalpha.gui_common import PROJECT, read_json
from tools.build_windows_launchers import scripts, encode


class WindowsLauncherTests(unittest.TestCase):
    def test_every_batch_is_ascii_crlf_and_generated_exactly(self):
        expected=scripts()
        self.assertEqual({p.name for p in PROJECT.glob("*.cmd")},set(expected))
        for name,lines in expected.items():
            with self.subTest(script=name):
                data=(PROJECT/name).read_bytes()
                data.decode("ascii")
                self.assertFalse(data.startswith(b"\xef\xbb\xbf"))
                self.assertTrue(data.endswith(b"\r\n"))
                self.assertEqual(data.count(b"\r\n"),data.count(b"\n"))
                self.assertEqual(data.count(b"\r\n"),data.count(b"\r"))
                self.assertEqual(data,encode(lines))

    def test_batch_control_flow_has_no_codepage_or_block_parser_dependency(self):
        for name,lines in scripts().items():
            with self.subTest(script=name):
                labels=[line[1:].lower() for line in lines if re.fullmatch(r":[A-Za-z_][A-Za-z_0-9]*",line)]
                self.assertEqual(len(labels),len(set(labels)))
                for line in lines:
                    # Strip quoted Python expressions and paths. The CMD control flow
                    # itself never enters a parenthesized block or changes code pages.
                    outer=re.sub(r'"[^"]*"','""',line).lower()
                    self.assertFalse(outer.startswith("chcp"))
                    self.assertNotIn("(",outer);self.assertNotIn(")",outer)
                    if outer.startswith("if ") or outer.startswith("goto "):
                        match=re.search(r"\bgoto ([a-z_][a-z_0-9]*)$",outer)
                        if match:self.assertIn(match[1],labels)

    def test_gui_replacement_is_self_contained_and_does_not_install_or_train(self):
        data=(PROJECT/"START_RA2_GUI.cmd").read_bytes()
        self.assertEqual(data,(PROJECT/"start_windows.cmd").read_bytes())
        self.assertEqual(data,(PROJECT/"start_gui_windows.cmd").read_bytes())
        self.assertIn(b"-m redalpha.gui_server",data)
        self.assertNotIn(b"call start_windows.cmd",data.lower())
        self.assertNotIn(b"pip install",data.lower())
        self.assertNotIn(b"redalpha.evolution",data.lower())
        verify=(PROJECT/"verify_gui_windows.cmd").read_bytes()
        self.assertIn(b"--diagnose --no-browser",verify)

    @unittest.skipUnless(os.name=="nt","actual cmd.exe check requires Windows")
    def test_real_cmd_executable_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            p=subprocess.run(["cmd.exe","/d","/c","START_RA2_GUI.cmd","--diagnose","--no-browser","--data",d],
                             cwd=PROJECT,input="\n",capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=45)
            self.assertEqual(p.returncode,0,p.stdout+"\n"+p.stderr)
            self.assertNotIn("not recognized as an internal",(p.stdout+p.stderr).lower())
            self.assertTrue(read_json(Path(d)/"startup_check.json",{}).get("ready"))


if __name__=="__main__":unittest.main()
