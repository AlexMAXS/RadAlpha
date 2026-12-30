"""Optional native file/folder picker, called only following a GUI button press."""
import argparse
import sys


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("kind",choices=("directory","model")); args=parser.parse_args()
    try:
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk();root.withdraw();root.attributes("-topmost",True)
        try:
            path=(filedialog.askdirectory(title="选择合法红警2资源目录",mustexist=True) if args.kind=="directory"
                  else filedialog.askopenfilename(title="选择可信 SB3 模型 ZIP",filetypes=[("SB3 模型 ZIP","*.zip")]))
        finally: root.destroy()
        print(path,flush=True);return 0
    except Exception as exc:
        print("本机文件对话框不可用，请手工输入路径："+str(exc),file=sys.stderr);return 1


if __name__=="__main__": raise SystemExit(main())
