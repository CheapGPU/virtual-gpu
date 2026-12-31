"""Use CCCL's native process timer for each precompiled libcu++ test."""

from libcudacxx.test.executor import LocalExecutor
from libcudacxx.util import ExecuteCommandTimeoutException


class ReplayExecutor(LocalExecutor):
    def __init__(self, timeout):
        super().__init__()
        self.timeout = timeout

    def run(self, exe_path, cmd=None, work_dir=".", file_deps=None, env=None):
        executor = LocalExecutor()
        # #798: this SM120 test passed in ~135 s on both GB202 drivers.
        # Keep CCCL's 200 s allowance for it alone, without changing shared worker state.
        if exe_path.endswith("/cuda/iterators/shuffle_iterator/Output/uniformity.pass.cpp.exe"):
            executor.timeout = 200
        else:
            executor.timeout = self.timeout
        try:
            return executor.run(exe_path, cmd, work_dir, file_deps, env)
        except ExecuteCommandTimeoutException as error:
            # CCCL stores the diagnostic in .msg but leaves the exception text empty.
            raise RuntimeError(f"{exe_path}: {error.msg}") from error
