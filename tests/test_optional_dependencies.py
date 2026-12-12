import subprocess
import sys


def test_import_without_pandas():
    # pandas is not a declared dependency, so importing pysaliency must not need it.
    code = "import sys; sys.modules['pandas'] = None; import pysaliency"
    subprocess.run([sys.executable, "-c", code], check=True)
