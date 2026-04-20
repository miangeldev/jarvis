from __future__ import annotations

import json
import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

from jarvis.core.models import RiskLevel
from jarvis.tools.base import (
    BaseTool,
    ToolResult,
    ToolRuntime,
    ToolSpec,
    format_command,
    require_bool,
    require_int,
    require_str,
    resolve_path,
    run_command,
)


class ExplainOnlyTool(BaseTool):
    spec = ToolSpec(
        name="tool_explain_only",
        description="No ejecuta nada. Utilizalo para responder en modo sugerencia o explicacion.",
        risk_level=RiskLevel.LOW,
        arg_help={"message": "Texto a devolver como resumen"},
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str | None:
        return None

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        return ToolResult(success=True, summary=str(args.get("message", "Sin ejecucion.")))


class SystemInfoTool(BaseTool):
    spec = ToolSpec(
        name="tool_system_info",
        description="Muestra informacion general del sistema: hostname, kernel, arquitectura, version de Python y distro.",
        risk_level=RiskLevel.LOW,
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        return "collect system information"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        os_release = {}
        release_path = Path("/etc/os-release")
        if release_path.exists():
            for line in release_path.read_text(encoding="utf-8").splitlines():
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os_release[key] = value.strip().strip('"')

        details = {
            "hostname": platform.node(),
            "kernel": platform.release(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "distribution": os_release.get("PRETTY_NAME", "Unknown"),
        }
        summary = (
            f"{details['distribution']} | kernel {details['kernel']} | "
            f"Python {details['python_version']} | {details['machine']}"
        )
        return ToolResult(
            success=True,
            summary=summary,
            stdout=json.dumps(details, indent=2),
            data=details,
        )


class GraphicalSessionTool(BaseTool):
    spec = ToolSpec(
        name="tool_graphical_session_info",
        description="Detecta entorno de escritorio, tipo de sesion grafica y gestor de ventanas sin usar shells inseguros.",
        risk_level=RiskLevel.LOW,
        arg_help={"focus": "desktop, wm, session o full"},
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        return "inspect graphical session"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        env = os.environ
        focus = require_str(args, "focus", "full")
        desktop = _normalize_desktop_name(
            env.get("XDG_CURRENT_DESKTOP")
            or env.get("XDG_SESSION_DESKTOP")
            or env.get("DESKTOP_SESSION")
        )
        session_type = (
            env.get("XDG_SESSION_TYPE")
            or ("wayland" if env.get("WAYLAND_DISPLAY") else "")
            or ("x11" if env.get("DISPLAY") else "")
            or None
        )
        display_server = "wayland" if env.get("WAYLAND_DISPLAY") else "x11" if env.get("DISPLAY") else None
        session_id = env.get("XDG_SESSION_ID")
        loginctl = _read_loginctl_session(session_id, runtime)
        if not desktop:
            desktop = _normalize_desktop_name(loginctl.get("Desktop"))
        if not session_type:
            session_type = loginctl.get("Type") or display_server

        processes = _read_process_names(runtime)
        window_manager = _detect_window_manager(processes)
        if not window_manager and desktop:
            window_manager = _infer_window_manager_from_desktop(desktop)

        details = {
            "focus": focus,
            "desktop_environment": desktop,
            "window_manager": window_manager,
            "session_type": session_type,
            "display_server": display_server,
            "desktop_session": env.get("DESKTOP_SESSION"),
            "xdg_current_desktop": env.get("XDG_CURRENT_DESKTOP"),
            "xdg_session_desktop": env.get("XDG_SESSION_DESKTOP"),
            "session_id": session_id,
            "detected_processes": sorted(processes.intersection(_KNOWN_SESSION_PROCESSES)),
            "loginctl": loginctl,
        }
        summary = _summarize_graphical_session(details, focus)
        return ToolResult(
            success=True,
            summary=summary,
            stdout=json.dumps(details, indent=2, ensure_ascii=False),
            data=details,
        )


class TimeInfoTool(BaseTool):
    spec = ToolSpec(
        name="tool_time_info",
        description="Devuelve la fecha y hora local actuales sin usar comandos externos.",
        risk_level=RiskLevel.LOW,
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        return "read local date and time"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        now = datetime.now().astimezone()
        details = {
            "iso": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "timezone": str(now.tzinfo),
            "weekday": now.strftime("%A"),
        }
        return ToolResult(
            success=True,
            summary=f"Local time is {details['time']} on {details['date']}",
            stdout=json.dumps(details, indent=2, ensure_ascii=False),
            data=details,
        )


class DiskUsageTool(BaseTool):
    spec = ToolSpec(
        name="tool_disk_usage",
        description="Analiza consumo de disco en una ruta y devuelve los elementos mas pesados.",
        risk_level=RiskLevel.LOW,
        arg_help={
            "path": "Ruta a inspeccionar",
            "top_n": "Cuantos resultados devolver",
            "max_depth": "Profundidad de du",
        },
        path_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        top_n = require_int(args, "top_n", 10)
        max_depth = require_int(args, "max_depth", 1)
        return format_command(
            [
                "du",
                "-x",
                "--max-depth",
                str(max_depth),
                "--block-size=1",
                str(path),
            ]
        ) + f" | top {top_n}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        top_n = require_int(args, "top_n", 10)
        max_depth = require_int(args, "max_depth", 1)
        command = [
            "du",
            "-x",
            "--max-depth",
            str(max_depth),
            "--block-size=1",
            str(path),
        ]
        completed = run_command(
            command,
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        if completed.returncode != 0:
            return ToolResult(
                success=False,
                summary=f"Disk usage query failed for {path}",
                stdout=completed.stdout,
                stderr=completed.stderr,
                returncode=completed.returncode,
            )

        entries: list[tuple[int, str]] = []
        for line in completed.stdout.splitlines():
            size_text, _, entry_path = line.partition("\t")
            try:
                entries.append((int(size_text), entry_path))
            except ValueError:
                continue
        entries.sort(reverse=True)
        top_entries = entries[:top_n]
        stdout = "\n".join(f"{size}\t{entry}" for size, entry in top_entries)
        summary = f"Top {len(top_entries)} disk entries under {path}"
        return ToolResult(success=True, summary=summary, stdout=stdout)


class ProcessListTool(BaseTool):
    spec = ToolSpec(
        name="tool_process_list",
        description="Lista procesos con mayor consumo de RAM o CPU.",
        risk_level=RiskLevel.LOW,
        arg_help={"sort_by": "mem o cpu", "limit": "Numero de procesos"},
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        sort_by = require_str(args, "sort_by", "mem")
        limit = require_int(args, "limit", 10)
        sort_key = "%mem" if sort_by == "mem" else "%cpu"
        return format_command(
            ["ps", "-eo", "pid,user,comm,%cpu,%mem", f"--sort=-{sort_key}"]
        ) + f" | head -n {limit + 1}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        sort_by = require_str(args, "sort_by", "mem")
        limit = require_int(args, "limit", 10)
        sort_key = "%mem" if sort_by == "mem" else "%cpu"
        completed = run_command(
            ["ps", "-eo", "pid,user,comm,%cpu,%mem", f"--sort=-{sort_key}"],
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        if completed.returncode != 0:
            return ToolResult(False, "Process list failed", completed.stdout, completed.stderr, completed.returncode)
        lines = completed.stdout.splitlines()
        stdout = "\n".join(lines[: limit + 1])
        summary = f"Top {min(limit, max(0, len(lines) - 1))} processes by {sort_by}"
        return ToolResult(success=True, summary=summary, stdout=stdout)


class PortListTool(BaseTool):
    spec = ToolSpec(
        name="tool_port_list",
        description="Muestra puertos en escucha y procesos asociados.",
        risk_level=RiskLevel.LOW,
        arg_help={"listening_only": "Si es true usa ss -tulpn"},
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        listening_only = require_bool(args, "listening_only", True)
        argv = ["ss", "-tulpn"] if listening_only else ["ss", "-tunap"]
        return format_command(argv)

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        listening_only = require_bool(args, "listening_only", True)
        argv = ["ss", "-tulpn"] if listening_only else ["ss", "-tunap"]
        completed = run_command(
            argv,
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        success = completed.returncode == 0
        summary = "Listening ports listed" if success else "Port query failed"
        return ToolResult(success, summary, completed.stdout, completed.stderr, completed.returncode)


class ServiceStatusTool(BaseTool):
    spec = ToolSpec(
        name="tool_service_status",
        description="Consulta si un servicio systemd esta activo y muestra su estado reciente.",
        risk_level=RiskLevel.LOW,
        arg_help={"service": "Nombre del servicio, por ejemplo nginx"},
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        service = require_str(args, "service")
        return format_command(["systemctl", "status", service, "--no-pager", "--lines=20"])

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        service = require_str(args, "service")
        completed = run_command(
            ["systemctl", "status", service, "--no-pager", "--lines=20"],
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        success = completed.returncode == 0
        summary = f"Service status collected for {service}" if success else f"Service status failed for {service}"
        return ToolResult(success, summary, completed.stdout, completed.stderr, completed.returncode)


def system_tools() -> list[BaseTool]:
    return [
        ExplainOnlyTool(),
        SystemInfoTool(),
        GraphicalSessionTool(),
        TimeInfoTool(),
        DiskUsageTool(),
        ProcessListTool(),
        PortListTool(),
        ServiceStatusTool(),
    ]


_KNOWN_SESSION_PROCESSES = {
    "gnome-shell",
    "kwin_wayland",
    "kwin_x11",
    "plasmashell",
    "sway",
    "hyprland",
    "xfwm4",
    "openbox",
    "i3",
    "bspwm",
    "awesome",
    "xmonad",
    "river",
    "labwc",
    "mutter",
    "marco",
    "cinnamon",
}

_WINDOW_MANAGER_NAMES = {
    "hyprland": "Hyprland",
    "sway": "Sway",
    "kwin_wayland": "KWin",
    "kwin_x11": "KWin",
    "gnome-shell": "Mutter / GNOME Shell",
    "mutter": "Mutter",
    "i3": "i3",
    "bspwm": "bspwm",
    "openbox": "Openbox",
    "xfwm4": "Xfwm4",
    "awesome": "AwesomeWM",
    "xmonad": "XMonad",
    "river": "River",
    "labwc": "Labwc",
    "marco": "Marco",
}


def _normalize_desktop_name(value: str | None) -> str | None:
    if not value:
        return None
    chunks = [chunk.strip() for chunk in value.replace(":", ";").split(";") if chunk.strip()]
    if not chunks:
        return None
    names = []
    for chunk in chunks:
        lowered = chunk.lower()
        names.append(
            {
                "kde": "KDE Plasma",
                "plasma": "KDE Plasma",
                "gnome": "GNOME",
                "xfce": "XFCE",
                "lxqt": "LXQt",
                "mate": "MATE",
                "cinnamon": "Cinnamon",
                "hyprland": "Hyprland",
                "sway": "Sway",
            }.get(lowered, chunk)
        )
    return " / ".join(dict.fromkeys(names))


def _read_process_names(runtime: ToolRuntime) -> set[str]:
    completed = run_command(
        ["ps", "-e", "-o", "comm="],
        cwd=runtime.cwd,
        timeout=runtime.config.timeout,
        sudo_password=runtime.sudo_password,
    )
    if completed.returncode != 0:
        return set()
    return {line.strip() for line in completed.stdout.splitlines() if line.strip()}


def _read_loginctl_session(session_id: str | None, runtime: ToolRuntime) -> dict[str, str]:
    if not session_id:
        return {}
    completed = run_command(
        ["loginctl", "show-session", session_id, "-p", "Type", "-p", "Desktop", "-p", "Name"],
        cwd=runtime.cwd,
        timeout=runtime.config.timeout,
        sudo_password=runtime.sudo_password,
    )
    if completed.returncode != 0:
        return {}
    data: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value:
            data[key] = value
    return data


def _detect_window_manager(processes: set[str]) -> str | None:
    for process, label in _WINDOW_MANAGER_NAMES.items():
        if process in processes:
            return label
    return None


def _infer_window_manager_from_desktop(desktop: str) -> str | None:
    if "KDE Plasma" in desktop:
        return "KWin"
    if "GNOME" in desktop:
        return "Mutter / GNOME Shell"
    if "XFCE" in desktop:
        return "Xfwm4"
    if "Cinnamon" in desktop:
        return "Muffin"
    if "Hyprland" in desktop:
        return "Hyprland"
    if "Sway" in desktop:
        return "Sway"
    return None


def _summarize_graphical_session(details: dict[str, Any], focus: str) -> str:
    desktop = details.get("desktop_environment")
    window_manager = details.get("window_manager")
    session_type = details.get("session_type")

    if focus == "wm":
        if window_manager:
            return f"Window manager detected: {window_manager}"
        return "No clear window manager detected from this session."

    if focus == "desktop":
        if desktop and session_type:
            return f"Desktop detected: {desktop} over {session_type}"
        if desktop:
            return f"Desktop detected: {desktop}"
        return "No clear desktop environment detected from this session."

    if desktop and window_manager and session_type:
        return f"{desktop} with {window_manager} over {session_type}"
    if desktop and session_type:
        return f"{desktop} over {session_type}"
    if window_manager and session_type:
        return f"{window_manager} over {session_type}"
    if desktop or window_manager:
        return str(desktop or window_manager)
    return "No graphical session details detected."
