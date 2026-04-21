from __future__ import annotations

import json
import re
import shutil
import tomllib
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
    require_list_of_str,
    require_str,
    resolve_path,
    run_command,
)


class GitStatusTool(BaseTool):
    spec = ToolSpec(
        name="tool_git_status",
        description="Muestra el estado Git del repositorio en una ruta.",
        risk_level=RiskLevel.LOW,
        arg_help={"path": "Ruta del repositorio"},
        path_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        return format_command(["git", "-C", str(path), "status", "--short", "--branch"])

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        completed = run_command(
            ["git", "-C", str(path), "status", "--short", "--branch"],
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        success = completed.returncode == 0
        summary = f"Git status collected for {path}" if success else f"Git status failed for {path}"
        return ToolResult(success, summary, completed.stdout, completed.stderr, completed.returncode)


class SetWorkingDirectoryTool(BaseTool):
    spec = ToolSpec(
        name="tool_set_working_directory",
        description="Fija el directorio de trabajo interno del asistente a una carpeta concreta para las siguientes tareas.",
        risk_level=RiskLevel.LOW,
        arg_help={"path": "Ruta del proyecto o carpeta de trabajo"},
        path_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(require_str(args, "path"), runtime.cwd)
        return f"use {path} as the current working directory"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(require_str(args, "path"), runtime.cwd)
        if not path.exists():
            return ToolResult(False, f"Path does not exist: {path}", returncode=1)
        if not path.is_dir():
            return ToolResult(False, f"Path is not a directory: {path}", returncode=1)
        return ToolResult(
            True,
            f"Working directory set to {path}",
            stdout=str(path),
            data={"working_directory": str(path)},
        )


class ProjectInspectTool(BaseTool):
    spec = ToolSpec(
        name="tool_project_inspect",
        description="Inspecciona un proyecto local y devuelve un resumen estructurado de stack, archivos clave, entrypoints y pistas útiles para documentación.",
        risk_level=RiskLevel.LOW,
        arg_help={
            "path": "Ruta del proyecto",
            "max_depth": "Profundidad máxima del árbol resumido",
            "max_files": "Número máximo de archivos a muestrear",
        },
        path_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        return f"inspect project structure under {path}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        max_depth = require_int(args, "max_depth", 2)
        max_files = require_int(args, "max_files", 120)
        if not path.exists():
            return ToolResult(False, f"Path does not exist: {path}", returncode=1)
        if not path.is_dir():
            return ToolResult(False, f"Path is not a directory: {path}", returncode=1)

        files = _scan_project_files(path, max_depth=max_depth, max_files=max_files)
        summary_data = _summarize_project(path, files)
        return ToolResult(
            True,
            summary_data["analysis_summary"],
            stdout=json.dumps(summary_data, ensure_ascii=False, indent=2),
            data=summary_data,
        )


class RunShellCommandTool(BaseTool):
    spec = ToolSpec(
        name="tool_run_shell_command",
        description="Ejecuta un comando arbitrario como argv, sin shell=True y sin pipes. Usalo solo si no existe herramienta dedicada.",
        risk_level=RiskLevel.MEDIUM,
        arg_help={
            "argv": "Lista de argumentos. Ejemplo: ['pytest', '-q']",
            "cwd": "Directorio opcional para ejecutar",
        },
        path_fields=("cwd",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        argv = require_list_of_str(args, "argv")
        return format_command(argv)

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        argv = require_list_of_str(args, "argv")
        cwd = resolve_path(args.get("cwd", runtime.cwd), runtime.cwd)
        completed = run_command(argv, cwd=cwd, timeout=runtime.config.timeout, sudo_password=runtime.sudo_password)
        success = completed.returncode == 0
        summary = f"Command finished with exit code {completed.returncode}"
        return ToolResult(success, summary, completed.stdout, completed.stderr, completed.returncode)


class JournalctlQueryTool(BaseTool):
    spec = ToolSpec(
        name="tool_journalctl_query",
        description="Consulta logs recientes con journalctl para una unidad concreta.",
        risk_level=RiskLevel.LOW,
        arg_help={
            "unit": "Unidad systemd, por ejemplo nginx.service",
            "lines": "Numero de lineas",
            "priority": "Prioridad opcional, por ejemplo err",
            "since": "Ventana opcional, por ejemplo '1 hour ago'",
        },
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        argv = self._build_argv(args)
        return format_command(argv)

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        argv = self._build_argv(args)
        completed = run_command(
            argv,
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        success = completed.returncode == 0
        summary = "Journalctl query completed" if success else "Journalctl query failed"
        return ToolResult(success, summary, completed.stdout, completed.stderr, completed.returncode)

    def _build_argv(self, args: dict[str, Any]) -> list[str]:
        unit = require_str(args, "unit")
        lines = require_int(args, "lines", 50)
        argv = ["journalctl", "-u", unit, "-n", str(lines), "--no-pager"]
        if priority := args.get("priority"):
            argv.extend(["-p", str(priority)])
        if since := args.get("since"):
            argv.extend(["--since", str(since)])
        return argv


class PackageInstallTool(BaseTool):
    spec = ToolSpec(
        name="tool_package_install",
        description="Instala paquetes con el gestor disponible (apt-get o pacman). Siempre requiere confirmacion.",
        risk_level=RiskLevel.CRITICAL,
        arg_help={"packages": "Lista de paquetes a instalar"},
        always_confirm=True,
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        packages = require_list_of_str(args, "packages")
        return format_command(self._build_argv(packages))

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        packages = require_list_of_str(args, "packages")
        argv = self._build_argv(packages)
        completed = run_command(
            argv,
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        success = completed.returncode == 0
        summary = "Package installation completed" if success else "Package installation failed"
        return ToolResult(success, summary, completed.stdout, completed.stderr, completed.returncode)

    def _build_argv(self, packages: list[str]) -> list[str]:
        if shutil.which("apt-get"):
            return ["sudo", "apt-get", "install", "-y", "--no-install-recommends", *packages]
        if shutil.which("pacman"):
            return ["sudo", "pacman", "-S", "--needed", *packages]
        raise ValueError("No supported package manager found. Expected apt-get or pacman.")


class PythonProjectInitTool(BaseTool):
    spec = ToolSpec(
        name="tool_python_project_init",
        description="Inicializa un proyecto Python minimo con pyproject, paquete src y tests.",
        risk_level=RiskLevel.HIGH,
        arg_help={
            "path": "Ruta del proyecto",
            "project_name": "Nombre del proyecto",
            "package_name": "Nombre del paquete",
            "force": "Sobrescribir si ya existe contenido basico",
        },
        path_fields=("path",),
        write_fields=("path",),
        always_confirm=True,
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        return f"initialize Python project at {path}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        project_name = require_str(args, "project_name", path.name or "my-project")
        package_name = require_str(args, "package_name", _slug_to_package(project_name))
        force = require_bool(args, "force", False)

        path.mkdir(parents=True, exist_ok=True)
        package_dir = path / "src" / package_name
        tests_dir = path / "tests"

        files = {
            path / "pyproject.toml": _python_project_pyproject(project_name, package_name),
            package_dir / "__init__.py": '__all__ = ["__version__"]\n__version__ = "0.1.0"\n',
            path / "README.md": f"# {project_name}\n\nProyecto Python inicializado por Jarvis.\n",
            tests_dir / "test_smoke.py": f"from {package_name} import __version__\n\n\ndef test_version() -> None:\n    assert __version__\n",
        }

        for file_path, content in files.items():
            if file_path.exists() and not force:
                raise ValueError(f"Refusing to overwrite existing file: {file_path}")
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")

        created = "\n".join(str(file_path.relative_to(path)) for file_path in files)
        summary = f"Python project initialized at {path}"
        return ToolResult(True, summary, stdout=created)


class ReadmeCreateTool(BaseTool):
    spec = ToolSpec(
        name="tool_readme_create",
        description="Crea un README.md basico en una ruta dada.",
        risk_level=RiskLevel.MEDIUM,
        arg_help={
            "path": "Ruta del proyecto",
            "project_name": "Nombre del proyecto",
            "description": "Descripcion breve",
            "overwrite": "Sobrescribir si ya existe",
        },
        path_fields=("path",),
        write_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        return f"write README.md under {path}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        project_name = require_str(args, "project_name", path.name or "project")
        description = str(args.get("description", "Proyecto generado desde Jarvis.")).strip()
        overwrite = require_bool(args, "overwrite", False)
        target = path / "README.md"
        if target.exists() and not overwrite:
            raise ValueError(f"README already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        content = f"# {project_name}\n\n{description}\n"
        target.write_text(content, encoding="utf-8")
        return ToolResult(True, f"README created at {target}")


class MarkdownWriteTool(BaseTool):
    spec = ToolSpec(
        name="tool_markdown_write",
        description="Escribe un archivo Markdown completo, útil para README ricos y documentación real. Usa content con el markdown final.",
        risk_level=RiskLevel.MEDIUM,
        arg_help={
            "path": "Ruta base del proyecto o carpeta destino",
            "filename": "Nombre del archivo markdown, por ejemplo README.md",
            "content": "Contenido markdown completo",
            "overwrite": "Sobrescribir si ya existe",
        },
        path_fields=("path",),
        write_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        filename = require_str(args, "filename", "README.md")
        return f"write {filename} under {path}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        filename = require_str(args, "filename", "README.md")
        if Path(filename).name != filename or Path(filename).is_absolute() or ".." in Path(filename).parts:
            raise ValueError("filename must be a plain filename inside the target path")
        content = require_str(args, "content")
        overwrite = require_bool(args, "overwrite", False)
        target = path / filename
        if target.exists() and not overwrite:
            raise ValueError(f"Target already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content.rstrip() + "\n", encoding="utf-8")
        return ToolResult(
            True,
            f"Markdown written to {target}",
            stdout=str(target),
            data={"written_file": str(target), "content_preview": content[:1200]},
        )


def _slug_to_package(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "app"


def _python_project_pyproject(project_name: str, package_name: str) -> str:
    payload = {
        "project_name": project_name,
        "package_name": package_name,
    }
    return f"""[build-system]
requires = ["setuptools>=75", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "{payload['project_name']}"
version = "0.1.0"
description = "Proyecto Python inicializado por Jarvis"
readme = "README.md"
requires-python = ">=3.12"

[tool.setuptools]
package-dir = {{ "" = "src" }}

[tool.setuptools.packages.find]
where = ["src"]
include = ["{payload['package_name']}*"]
"""


def _scan_project_files(path: Path, *, max_depth: int, max_files: int) -> list[Path]:
    ignored_dirs = {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        ".mypy_cache",
        ".pytest_cache",
    }
    collected: list[Path] = []
    for file_path in sorted(path.rglob("*")):
        relative = file_path.relative_to(path)
        if any(part in ignored_dirs for part in relative.parts):
            continue
        if file_path.is_dir():
            continue
        if len(relative.parts) > max_depth + 1:
            continue
        collected.append(file_path)
        if len(collected) >= max_files:
            break
    return collected


def _summarize_project(path: Path, files: list[Path]) -> dict[str, Any]:
    top_level_entries = sorted(item.name for item in path.iterdir()) if path.exists() else []
    ext_counts: dict[str, int] = {}
    key_files: list[str] = []
    docs_files: list[str] = []
    asset_dirs: set[str] = set()
    source_dirs: set[str] = set()
    entrypoints: list[str] = []
    level_files: list[str] = []
    imports: set[str] = set()
    pyproject_data: dict[str, Any] = {}
    package_json_data: dict[str, Any] = {}
    requirements: list[str] = []
    for item in path.iterdir():
        if item.is_dir() and item.name.lower() in {"assets", "sounds", "sprites", "images", "levels", "maps"}:
            asset_dirs.add(item.name)

    for file_path in files:
        relative = file_path.relative_to(path)
        suffix = file_path.suffix.lower()
        ext_counts[suffix] = ext_counts.get(suffix, 0) + 1

        if relative.parts:
            source_dirs.add(relative.parts[0])
        if relative.name.lower().startswith("readme") or relative.name.lower() in {"license", "copying"}:
            docs_files.append(str(relative))
        if relative.parts and relative.parts[0].lower() in {"assets", "sounds", "sprites", "images", "levels", "maps"}:
            asset_dirs.add(relative.parts[0])
        if relative.name.lower() in {"main.py", "app.py", "run.py", "manage.py", "level_editor.py"}:
            entrypoints.append(str(relative))
        if relative.suffix.lower() == ".json" and any(part.lower() == "levels" for part in relative.parts):
            level_files.append(str(relative))
        if len(relative.parts) <= 2 and relative.suffix.lower() in {".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go"}:
            key_files.append(str(relative))

        if relative.name == "pyproject.toml":
            try:
                pyproject_data = tomllib.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                pyproject_data = {}
        elif relative.name == "package.json":
            try:
                package_json_data = json.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                package_json_data = {}
        elif relative.name.startswith("requirements") and relative.suffix == ".txt":
            try:
                requirements.extend(
                    line.strip()
                    for line in file_path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")
                )
            except OSError:
                pass
        elif relative.suffix.lower() in {".py", ".js", ".ts"} and file_path.stat().st_size <= 24_000:
            try:
                imports.update(_extract_imports(file_path.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                pass

    languages = _detect_languages(ext_counts)
    frameworks = _detect_frameworks(imports, requirements, pyproject_data, package_json_data)
    project_name = (
        pyproject_data.get("project", {}).get("name")
        or package_json_data.get("name")
        or path.name
    )
    build_tools = _detect_build_tools(path, pyproject_data, package_json_data, files)
    run_hints = _detect_run_hints(entrypoints, pyproject_data, package_json_data, imports)

    snapshot = {
        "path": str(path),
        "project_name": project_name,
        "languages": languages,
        "frameworks": frameworks,
        "top_level_entries": top_level_entries[:30],
        "key_files": key_files[:20],
        "docs_files": docs_files[:10],
        "asset_directories": sorted(asset_dirs),
        "source_directories": sorted(source_dirs)[:20],
        "entrypoints": entrypoints[:10],
        "level_files": level_files[:20],
        "build_tools": build_tools,
        "requirements": requirements[:30],
        "run_hints": run_hints,
    }
    snapshot["project_brief"] = _build_project_brief(snapshot)
    snapshot["analysis_summary"] = _build_analysis_summary(snapshot)
    return snapshot


def _extract_imports(content: str) -> set[str]:
    results: set[str] = set()
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("import "):
            chunk = stripped.removeprefix("import ").split("#", 1)[0]
            for item in chunk.split(","):
                module = item.strip().split(" as ", 1)[0].split(".", 1)[0]
                if module:
                    results.add(module)
        elif stripped.startswith("from "):
            module = stripped.removeprefix("from ").split(" import ", 1)[0].split(".", 1)[0].strip()
            if module:
                results.add(module)
    return results


def _detect_languages(ext_counts: dict[str, int]) -> list[str]:
    mapping = {
        ".py": "Python",
        ".js": "JavaScript",
        ".jsx": "JavaScript",
        ".ts": "TypeScript",
        ".tsx": "TypeScript",
        ".rs": "Rust",
        ".go": "Go",
        ".java": "Java",
        ".c": "C",
        ".cpp": "C++",
        ".cs": "C#",
    }
    ranked = sorted(
        ((count, mapping[suffix]) for suffix, count in ext_counts.items() if suffix in mapping),
        reverse=True,
    )
    seen: set[str] = set()
    languages: list[str] = []
    for _, language in ranked:
        if language in seen:
            continue
        seen.add(language)
        languages.append(language)
    return languages or ["Unknown"]


def _detect_frameworks(
    imports: set[str],
    requirements: list[str],
    pyproject_data: dict[str, Any],
    package_json_data: dict[str, Any],
) -> list[str]:
    tokens = {item.casefold() for item in imports}
    tokens.update(req.split("==", 1)[0].split(">=", 1)[0].split("[", 1)[0].casefold() for req in requirements)
    project_deps = pyproject_data.get("project", {}).get("dependencies", [])
    if isinstance(project_deps, list):
        tokens.update(str(dep).split("==", 1)[0].split(">=", 1)[0].split("[", 1)[0].casefold() for dep in project_deps)
    for section in ("dependencies", "devDependencies"):
        deps = package_json_data.get(section, {})
        if isinstance(deps, dict):
            tokens.update(str(name).casefold() for name in deps)

    framework_map = {
        "pygame": "pygame",
        "textual": "Textual",
        "flask": "Flask",
        "fastapi": "FastAPI",
        "django": "Django",
        "react": "React",
        "vue": "Vue",
        "svelte": "Svelte",
        "pyinstaller": "PyInstaller",
        "pytest": "pytest",
    }
    return [label for token, label in framework_map.items() if token in tokens]


def _detect_build_tools(
    path: Path,
    pyproject_data: dict[str, Any],
    package_json_data: dict[str, Any],
    files: list[Path],
) -> list[str]:
    tools: list[str] = []
    if pyproject_data:
        tools.append("pyproject.toml")
    if package_json_data:
        tools.append("package.json")
    if any(file_path.name == "Makefile" for file_path in files):
        tools.append("Makefile")
    if any(file_path.name.lower().startswith("requirements") for file_path in files):
        tools.append("requirements.txt")
    if any(file_path.name.casefold().startswith("build") and file_path.suffix in {".py", ".sh"} for file_path in files):
        tools.append("build script")
    if (path / ".git").exists():
        tools.append("Git")
    unique: list[str] = []
    for tool in tools:
        if tool not in unique:
            unique.append(tool)
    return unique


def _detect_run_hints(
    entrypoints: list[str],
    pyproject_data: dict[str, Any],
    package_json_data: dict[str, Any],
    imports: set[str],
) -> list[str]:
    hints: list[str] = []
    scripts = pyproject_data.get("project", {}).get("scripts", {})
    if isinstance(scripts, dict):
        hints.extend(f"python -m {target.split(':', 1)[0]}" for target in scripts.values() if isinstance(target, str))
    package_scripts = package_json_data.get("scripts", {})
    if isinstance(package_scripts, dict):
        for name, command in package_scripts.items():
            if isinstance(command, str):
                hints.append(f"npm run {name}  # {command}")
    for entrypoint in entrypoints[:3]:
        if entrypoint.endswith(".py"):
            hints.append(f"python {entrypoint}")
    if "pygame" in imports and "python main.py" not in hints and any(item.endswith("main.py") for item in entrypoints):
        hints.insert(0, "python main.py")
    unique: list[str] = []
    for hint in hints:
        if hint not in unique:
            unique.append(hint)
    return unique[:8]


def _build_project_brief(snapshot: dict[str, Any]) -> str:
    parts = [
        f"Proyecto {snapshot['project_name']} en {', '.join(snapshot['languages'])}",
    ]
    if snapshot["frameworks"]:
        parts.append(f"usa {', '.join(snapshot['frameworks'])}")
    if snapshot["entrypoints"]:
        parts.append(f"entrypoints como {', '.join(snapshot['entrypoints'][:3])}")
    if snapshot["level_files"]:
        parts.append(f"incluye {len(snapshot['level_files'])} archivos de nivel")
    if snapshot["asset_directories"]:
        parts.append(f"y recursos en {', '.join(snapshot['asset_directories'])}")
    return ", ".join(parts) + "."


def _build_analysis_summary(snapshot: dict[str, Any]) -> str:
    summary = snapshot["project_brief"]
    if snapshot["build_tools"]:
        summary += f" Build/config detectados: {', '.join(snapshot['build_tools'])}."
    return summary


def development_tools() -> list[BaseTool]:
    return [
        GitStatusTool(),
        SetWorkingDirectoryTool(),
        ProjectInspectTool(),
        RunShellCommandTool(),
        JournalctlQueryTool(),
        PackageInstallTool(),
        PythonProjectInitTool(),
        ReadmeCreateTool(),
        MarkdownWriteTool(),
    ]
