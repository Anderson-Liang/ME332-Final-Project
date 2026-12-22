"""Compare the stateless ONNX adapter with the pinned, stateful TorchScript module."""
import time
from pathlib import Path
import numpy as np
import torch
from me332_go2.rl_policy import Policy, checked

root = Path('.local/rl')
policy = Policy(root)
checked(root/'policy.pt', 'bde5210a8114aa08bb0c611e49def1482faa1b2441673e5681374c30b935e32e')
torch.set_num_threads(1)
ts = torch.jit.load(str(root/'policy.pt'), map_location='cpu').eval()
rng = np.random.default_rng(42)
errors, times = [], []
with torch.inference_mode():
    for frame in rng.standard_normal((512, 45), dtype=np.float32):
        ref = ts(torch.from_numpy(frame)).numpy()[0]
        start = time.perf_counter()
        actual = policy.infer(frame)
        times.append((time.perf_counter()-start)*1000)
        np.testing.assert_array_equal(ts.obs_history.numpy(), policy.history)
        errors.append(float(abs(actual-ref).max()))
print('512 frames. max_abs_error', max(errors), 'CPU ms p50/p99', np.percentile(times, [50, 99]))
# Compare in motor radians, including extreme out-of-distribution inputs.
assert max(errors)*policy.cfg["action_scale"] < 5e-5
