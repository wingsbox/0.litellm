"""
从 config.yaml 导入上游模型、fallback 到 gateway DB
（内置简易 YAML 解析，不依赖 PyYAML）
"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(__file__))
from db import (
    init_db, create_provider, list_providers, delete_provider,
    set_fallback, delete_fallback, list_fallbacks,
)

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def _parse_simple_yaml(text: str) -> dict:
    """简易 YAML 解析，覆盖本项目的 config.yaml 结构"""
    lines = text.splitlines()
    root = {}
    current_key = None
    current_dict = None

    for raw in lines:
        stripped = raw.rstrip()
        if not stripped or stripped.lstrip().startswith("#"):
            continue

        # 缩进检测
        indent = len(raw) - len(raw.lstrip(" "))
        line = stripped.strip()

        # 顶层 key: value (无缩进)
        if indent == 0:
            m = re.match(r"^([\w_]+):\s*(.*)", line)
            if m:
                current_key = m.group(1)
                val = m.group(2).strip()
                if val == "":
                    root[current_key] = {}
                    current_dict = root[current_key]
                elif val.startswith("{"):
                    root[current_key] = json.loads(val)
                    current_dict = None
                elif val.startswith("["):
                    root[current_key] = json.loads(val)
                    current_dict = None
                else:
                    try:
                        root[current_key] = int(val)
                    except:
                        try:
                            root[current_key] = float(val)
                        except:
                            root[current_key] = val
                    current_dict = None
            continue

        # 模型列表区域（缩进 2）
        if indent == 2:
            if line.startswith("- "):
                m = re.match(r"^-\s+([\w_]+):\s*(.*)", line)
                if m:
                    key = m.group(1)
                    val = m.group(2).strip()
                    if not current_dict:
                        current_dict = {}
                    if val:
                        current_dict[key] = val
                    else:
                        current_dict[key] = {}
                    if key == "model_name":
                        # 添加空 model_list 条目
                        root.setdefault("model_list", [])
                        entry = {"model_name": val}
                        root["model_list"].append(entry)
                    elif key == "model":
                        root["model_list"][-1]["litellm_params"] = {"model": val}
                elif line.startswith("model:"):
                    m2 = re.match(r"^model:\s*(.*)", line)
                    if m2:
                        root.setdefault("model_list", [])
                        root["model_list"].append({"litellm_params": {"model": m2.group(1).strip()}})
            continue

        # 缩进 4: litellm_params 子键
        if indent == 4:
            m = re.match(r"^([\w_]+):\s*(.*)", line)
            if m:
                key = m.group(1)
                val = m.group(2).strip()
                if root.get("model_list"):
                    params = root["model_list"][-1].setdefault("litellm_params", {})
                    if val:
                        if val.startswith("http"):
                            params[key] = val
                        elif key in ("tool_choice",):
                            params[key] = val
                        elif key == "stream":
                            params[key] = val.lower() == "true"
                        else:
                            try:
                                params[key] = int(val)
                            except:
                                params[key] = val
                    else:
                        pass
                # fallbacks 区域
                if "model_list" not in root or key in ("model_name",):
                    pass
            continue

        # 缩进 4: router_settings
        if indent == 4 and current_key == "router_settings":
            m = re.match(r"^([\w_]+):\s*(.*)", line)
            if m:
                root["router_settings"][m.group(1)] = m.group(2).strip()
                if m.group(1) == "fallbacks":
                    root["router_settings"]["fallbacks"] = []
            continue

        # 缩进 6: fallbacks 子键
        if indent == 6:
            if line.startswith("- "):
                m = re.match(r"^-\s+([\w_\-]+):\s*(.*)", line)
                if m:
                    primary = m.group(1)
                    root["router_settings"]["fallbacks"].append({primary: []})
            else:
                m = re.match(r"^-\s*(\S.*)", line)
                if m:
                    fb = m.group(1).strip().strip(",")
                    root["router_settings"]["fallbacks"][-1][
                        list(root["router_settings"]["fallbacks"][-1].keys())[0]
                    ].append(fb)
            continue

    return root


def import_config():
    init_db()

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        raw = f.read()

    try:
        import yaml
        cfg = yaml.safe_load(raw)
        print("[info] 使用 PyYAML 解析")
    except ImportError:
        cfg = _parse_simple_yaml(raw)
        print("[info] 使用内置 YAML 解析")

    # 清空旧数据
    for p in list_providers():
        delete_provider(p["id"])
    for fb in list_fallbacks():
        delete_fallback(fb["primary_model"])

    # 导入模型
    model_list = cfg.get("model_list", [])
    count = 0
    for m in model_list:
        mn = m["model_name"]
        lp = m["litellm_params"]
        extra_params = {}
        for k in ("tool_choice", "max_tokens", "temperature", "top_p", "stop"):
            if k in lp:
                extra_params[k] = lp[k]

        create_provider({
            "model_name": mn,
            "litellm_model": lp["model"],
            "api_base": lp.get("api_base", ""),
            "api_key": lp.get("api_key", ""),
            "rpm": lp.get("rpm", 0),
            "tpm": lp.get("tpm", 0),
            "stream": 0 if lp.get("stream") is False else 1,
            "extra_params": extra_params,
            "sort_order": count,
            "enabled": True,
        })
        count += 1
        print(f"  [{count}] {mn} → {lp['model']} @ {lp.get('api_base','')[:50]}")

    # 导入 fallback
    router_settings = cfg.get("router_settings", {})
    fb_list = router_settings.get("fallbacks", [])
    for fb_entry in fb_list:
        for primary, fallbacks in fb_entry.items():
            set_fallback(primary, fallbacks)
            print(f"  Fallback: {primary} → {', '.join(fallbacks)}")

    print(f"\n[OK] 导入完成: {count} 个模型, {len(fb_list)} 个 Fallback 配置")


if __name__ == "__main__":
    import_config()