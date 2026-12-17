"""Read macOS diagnostics without running an extra monitor during RF sampling."""

import ctypes as ct
from datetime import datetime, timezone
import json
import math
import re
import subprocess
import sys


def cpu_ticks():
    """Return aggregate Mach user, system, idle, and nice counters."""
    if sys.platform != "darwin":
        return None
    lib = ct.CDLL("/usr/lib/libSystem.B.dylib")
    ticks = (ct.c_uint32 * 4)()
    count = ct.c_uint32(4)
    host = lib.mach_host_self()
    try:
        # HOST_CPU_LOAD_INFO = 3
        if lib.host_statistics(host, 3, ticks, ct.byref(count)) == 0 and count.value == 4:
            return tuple(ticks)
    finally:
        task = ct.c_uint32.in_dll(lib, "mach_task_self_")
        lib.mach_port_deallocate(task, host)
    return None


def cpu_busy_pct(before, after):
    if before is None or after is None:
        return None
    delta = [(end - start) % (2**32) for start, end in zip(before, after)]
    total = sum(delta)
    return 100 * (total - delta[2]) / total if total else None


def displays():
    cg = ct.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    ids = (ct.c_uint32 * 32)()
    count = ct.c_uint32()
    if cg.CGGetOnlineDisplayList(len(ids), ids, ct.byref(count)) or not count.value:
        return {}
    online = ids[:count.value]
    internal = [display for display in online if cg.CGDisplayIsBuiltin(display)]
    result = {"external_display_count": len(online) - len(internal)}
    if internal:
        try:
            service = ct.CDLL("/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices")
            level = ct.c_float()
            if service.DisplayServicesGetBrightness(internal[0], ct.byref(level)) == 0:
                if 0 <= level.value <= 1:
                    result["screen_brightness_pct"] = round(100 * level.value, 2)
        except (OSError, AttributeError):
            pass
    return result


def read_command(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=8).stdout


def basic_power():
    text = read_command("/usr/bin/pmset", "-g", "batt")
    match = re.search(r"(\d+)%", text)
    result = {}
    if match:
        result["battery_pct"] = int(match[1])
    if "AC Power" in text or "Battery Power" in text:
        result["on_ac_power"] = int("AC Power" in text)
    if "charging" in text or "charged" in text:
        result["charging"] = int(bool(re.search(r";\s*charging\b", text)))
    return result


def hardware_sample():
    # Keep only the relevant readings. mactop also emits process and network details.
    payload = json.loads(read_command("mactop", "--headless", "--count", "1",
                                      "--unit-temp", "celsius", "-i", "500"))
    sample = payload[0] if isinstance(payload, list) else payload
    soc = sample.get("soc_metrics") or {}
    battery = sample.get("battery") or {}
    memory = sample.get("memory") or {}
    values = {
        "cpu_temp_c": soc.get("cpu_temp"),
        "efficiency_mhz": soc.get("e_cluster_freq_mhz"),
        "performance_mhz": soc.get("p_cluster_freq_mhz"),
        "dram_read_gbps": soc.get("dram_read_bw_gbs"),
        "dram_write_gbps": soc.get("dram_write_bw_gbs"),
        "memory_pressure_level": memory.get("pressure_level"),
    }
    if battery.get("present"):
        values.update(battery_pct=battery.get("percent"), on_ac_power=battery.get("on_ac_power"),
                      charging=battery.get("charging"))
    result = {key: value for key, value in values.items()
              if isinstance(value, (float, int)) and math.isfinite(value)}
    result["thermal_state"] = sample.get("thermal_state")
    return result


def snapshot(system_cpu_pct):
    """Capture optional post-tuning diagnostics while workload workers are still active."""
    result = {"system_cpu_pct": system_cpu_pct}
    if sys.platform != "darwin":
        return result
    try:
        result.update(hardware_sample())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, AttributeError, TypeError):
        result["telemetry_source"] = "macOS"
    else:
        result["telemetry_source"] = "macOS+mactop"
    result["telemetry_at"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    if "battery_pct" not in result:
        try:
            result.update(basic_power())
        except (OSError, subprocess.SubprocessError):
            pass
    if "memory_pressure_level" not in result:
        try:
            level = read_command("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
            result["memory_pressure_level"] = int(level)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    try:
        result.update(displays())
    except (OSError, AttributeError):
        pass
    return result
