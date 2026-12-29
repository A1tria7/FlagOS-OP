import os
import sys
import datetime

def env_report():
    import torch
    lines = [f"--- 环境自报 @ {datetime.datetime.now().isoformat(timespec='seconds')}"]
    lines.append(f"torch={torch.__version__}")
    try:
        with open("/sys/module/kunlun/version") as f:
            lines.append(f"kunlun_driver={f.read().strip()}")
    except OSError:
        lines.append("kunlun_driver=<不可读(非本机或无该模块)>")
    try:
        import torch_xmlir
        lines.append(f"torch_xmlir={getattr(torch_xmlir, '__version__', 'installed')}")
    except Exception as e:
        lines.append(f"torch_xmlir: {type(e).__name__}")
    try:
        import flag_gems
        lines.append(f"flag_gems={flag_gems.__version__}")
    except Exception as e:
        lines.append(f"flag_gems: {type(e).__name__}")
    lines.append(f"cuda_available={torch.cuda.is_available()} "
                 f"device_count={torch.cuda.device_count()}")
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
    lines.append(f"target_device={dev}")
    print("\n".join(lines), flush=True)
    return dev

def main():
    dev = env_report()
    import torch
    print("STEP1 OK: torch 导入 + 环境自报完成", flush=True)

    # 内存操作（不经 kernel launch——本故障下应正常）
    a = torch.ones(4, device=dev)
    print("STEP2 OK: 张量内存分配正常", flush=True)

    # 最小 kernel 启动 + 同步（本故障下在此挂起 → 驱动层 kl3/status=299）
    b = a * 2
    torch.cuda.synchronize(dev)
    print("STEP3 DONE: kernel 启动 + stream sync 返回", flush=True)

    # 数值校验
    assert torch.equal(b, torch.full_like(a, 2.0)), f"数值错误: {b.tolist()}"
    print("STEP4 PASS: kernel launch + sync + 数值正确 —— 驱动功能正常", flush=True)

if __name__ == "__main__":
    main()
