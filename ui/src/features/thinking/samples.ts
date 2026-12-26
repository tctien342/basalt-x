/** Questions to try a template with: one of each kind of work, and one that is not in English. */
export const SAMPLES: { id: string; name: string; text: string }[] = [
  { id: "bug", name: "A bug", text: `This Python function should give the last n lines of a file, but for a large file it sometimes gives one line too few. Find the bug and give the smallest fix.

def tail(path, n):
    with open(path, "rb") as f:
        f.seek(0, 2)
        end, data = f.tell(), b""
        while end > 0 and data.count(b"\\n") < n:
            step = min(4096, end)
            end -= step
            f.seek(end)
            data = f.read(step) + data
        return [l.decode() for l in data.splitlines()[-n:]]` },
  { id: "agent", name: "An agent's step", text: `You are working in a repository. So far you ran the tests: 41 passed, 1 failed.

FAILED tests/test_cart.py::test_discount - assert 90.0 == 89.99
cart.py, line 27: total = round(sum(i.price for i in items) * (1 - rate), 1)

Say what you do next, and why. One step only.` },
  { id: "chat", name: "A chat", text: "I have two hours in a city I do not know, it is raining, and I do not want to spend money. What should I do?" },
  { id: "vi", name: "Tiếng Việt", text: "Nhà mình có 4 người, định đi Đà Lạt 3 ngày 2 đêm bằng xe khách, ngân sách 8 triệu. Lên giúp mình một kế hoạch chi tiêu hợp lý, và chỉ ra khoản nào dễ vượt nhất." },
]
