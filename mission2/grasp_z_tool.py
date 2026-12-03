#!/usr/bin/env python3
"""在视觉工程的虚拟环境里调用现有的 set_component_grasp_z.set_z（网页任务后端用）。

不重新实现任何模板逻辑：读、写、工作空间边界检查、索引校验值同步都还是那个工具的。
单独做一个包装是因为「读全部元件」要循环十来次，放在一个进程里才不会每次都重新导入视觉库。

    <vision>/.venv-yolo/bin/python grasp_z_tool.py read-all
    <vision>/.venv-yolo/bin/python grasp_z_tool.py set --component tam_inductor --state side --z 17.6

成功时向 stdout 打印一个 JSON 文档；失败时把原因写到 stderr 并以 1 退出（和原命令行一致）。
"""

from __future__ import annotations

import argparse
import json
import sys


def enumerate_items(registry: dict, tam_cfg: dict) -> list[dict]:
    """从元件注册表和 TAM 配置列出全部「元件 × 模板状态」。不导入视觉库。"""
    items = []
    for row in registry.get("components", []):
        display = row.get("display") or row.get("name")
        if row.get("id") == 0 or row.get("name") == "tam_inductor":
            states = (tam_cfg.get("grasp_position_model") or {}).get("fixed_grasp_z_base_mm_by_state") or {}
        else:
            states = row.get("templates") or {}
        for state in states:
            items.append({"component": row["name"], "state": state, "display": display})
    return items


def read_all() -> dict:
    from inspect_sam3_instances import ROOT, read_json
    from set_component_grasp_z import set_z

    items = enumerate_items(read_json(ROOT / "configs/components_grasp_registry.json"),
                            read_json(ROOT / "configs/tam_yolo_two_state_cycle.json"))
    rows, errors = [], []
    for item in items:
        try:
            # set_z 的返回只有 template_state；把 state 和中文名并进去，页面和后端按 component+state 定位一行
            rows.append({**item, **set_z(item["component"], item["state"])})
        except Exception as exc:  # noqa: BLE001 - 单个元件读不到不影响其余行
            errors.append({**item, "error": f"{type(exc).__name__}: {exc}"})
    return {"items": rows, "errors": errors}


def display_name(component: str) -> str:
    from inspect_sam3_instances import ROOT, read_json
    registry = read_json(ROOT / "configs/components_grasp_registry.json")
    for row in registry.get("components", []):
        if row.get("name") == component:
            return row.get("display") or row.get("name")
    return component


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("read-all")
    set_parser = sub.add_parser("set")
    set_parser.add_argument("--component", required=True)
    set_parser.add_argument("--state", required=True, choices=["upright", "side"])
    set_parser.add_argument("--z", type=float, required=True, help="绝对基坐标法兰 Z，毫米")
    args = parser.parse_args()
    try:
        if args.action == "read-all":
            print(json.dumps(read_all(), ensure_ascii=False))
        else:
            from set_component_grasp_z import set_z
            result = {"display": display_name(args.component), "state": args.state,
                      **set_z(args.component, args.state, args.z)}
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:  # noqa: BLE001 - 与原命令行一致：原因进 stderr、退出码 1
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
