from datetime import datetime


def chat_to_markdown(messages, title: str = "DocuMind conversation") -> str:
    lines = [f"# {title}", f"_Exported {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        if m["role"] == "user":
            lines += [f"## Question", m["content"], ""]
        else:
            lines += ["### Answer", m["content"], ""]
            srcs = m.get("sources") or []
            if srcs:
                refs = ", ".join(f"{s['source']} p.{s['page']}" for s in srcs)
                lines += [f"**Sources:** {refs}", ""]
    return "\n".join(lines)
