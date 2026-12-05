"""Remove the duplicate `sparse` key from the nvme1tb section of storage.cfg.

Proxmox aborts parsing that section with
  "unable to parse value of 'sparse': duplicate attribute"
on every pvesm/qm call. We keep the first `sparse` line and drop later duplicates
inside the same section.
"""
import shutil
import time

SRC = "/etc/pve/storage.cfg"
BAK = f"/root/storage.cfg.bak.{int(time.time())}"

shutil.copy2(SRC, BAK)
print("backup:", BAK)

lines = open(SRC).read().splitlines()
out, section, seen = [], None, False
dropped = []

for ln in lines:
    stripped = ln.strip()
    if stripped and not ln.startswith((" ", "\t")) and ":" in ln:
        section, seen = stripped.split(":", 1)[0].strip(), False
    if section == "nvme1tb" and stripped.startswith("sparse"):
        if seen:
            dropped.append(ln)
            continue
        seen = True
    out.append(ln)

if not dropped:
    print("nothing to do")
else:
    open(SRC, "w").write("\n".join(out) + "\n")
    print(f"dropped {len(dropped)} duplicate line(s):", dropped)
