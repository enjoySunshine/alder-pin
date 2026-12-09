import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

log_rate = Tensor([[0.0, 0.5], [-0.3, 0.2]])
counts = Tensor([[1.0, 0.0], [2.0, 1.0]])
rate = Tensor([1.0, 0.5, 2.0])
pieces = Tensor([1.0, 0.0, 2.0])
empty_rate = Tensor([1.5, 0.5])
empty_count = Tensor([0.0, 0.0])
short_log = Tensor([0.2, -0.5])
short_count = Tensor([0.0, 1.0])

show("原指", log_rate.exp().sum())
attempt("对数", lambda: log_rate.poisson_nll(counts))
attempt("速率", lambda: nn.CountStirling()(rate, pieces))
attempt("空件", lambda: nn.CountStirling()(empty_rate, empty_count))
attempt("短对", lambda: short_log.poisson_nll(short_count))

def graded(rate_side):
    if rate_side:
        x = Tensor([1.0, 0.5, 2.0])
        y = Tensor([1.0, 0.0, 2.0])
        nn.CountStirling()(x, y).backward()
    else:
        x = Tensor([[0.0, 0.5], [-0.3, 0.2]])
        y = Tensor([[1.0, 0.0], [2.0, 1.0]])
        x.poisson_nll(y).backward()
    return x.grad

try:
    show("对记", graded(False))
except Exception as exc:
    traceback.print_exc()
    print("对记", type(exc).__name__, exc)
try:
    show("速记", graded(True))
except Exception as exc:
    traceback.print_exc()
    print("速记", type(exc).__name__, exc)
