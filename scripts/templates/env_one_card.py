
import ctypes, os, torch
dev = "cuda:0"
# ① 纯 torch 路径
a = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
c = a @ a
torch.cuda.synchronize()
assert torch.isfinite(c).all(), "纯 torch 结果非有限"
# ② **自定义 kernel** —— 这一步才是 2026-11-25 真正崩的东西
lib = ctypes.CDLL(os.environ["PROBE_SO"])
fn = lib.probe_launch
fn.argtypes = [ctypes.c_void_p]
fn.restype = None
t = torch.zeros(4, device=dev, dtype=torch.float32)
fn(t.data_ptr())
torch.cuda.synchronize()
assert float(t[0].item()) == 1.0, "自定义 kernel 没执行"
print("OK")
