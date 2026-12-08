import platform
import sys
import matplotlib
matplotlib.use("Agg")  # GUI penceresi açmadan doğrudan dosyaya kaydetmek için
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn


def log_environment(save_path=None):
    info = (
        f"OS: {platform.system()} {platform.release()}\n"
        f"CPU: {platform.processor() or platform.machine()}\n"
        f"Python: {sys.version.split()[0]}\n"
        f"NumPy: {np.__version__} | Pandas: {pd.__version__} | Scikit-Learn: {sklearn.__version__}\n"
    )
    print(info)
    if save_path:
        save_path.write_text(info, encoding="utf-8")


def save_figure(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_table(df, csv_path, tex_path=None, float_fmt="%.4f"):
    df.to_csv(csv_path, index=True)
    if tex_path:
        df.to_latex(tex_path, float_format=float_fmt)
