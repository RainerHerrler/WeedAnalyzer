"""Run checks using isolated --target dependencies without modifying base Python."""
import runpy
import sys
from pathlib import Path
def main():
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root/'.test-deps'), str(root/'src'), str(root/'scripts')]
    if sys.argv[1:] == ['tests']:
        import pytest
        raise SystemExit(pytest.main(['-q', str(root/'tests')]))
    script = sys.argv.pop(1)
    sys.argv[0] = str(root/'scripts'/script)
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
