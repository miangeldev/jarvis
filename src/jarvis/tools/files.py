from __future__ import annotations

import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from jarvis.core.models import RiskLevel
from jarvis.tools.base import (
    BaseTool,
    ToolResult,
    ToolRuntime,
    ToolSpec,
    require_bool,
    require_str,
    resolve_path,
    require_int,
    run_command,
)


def _collect_matches(base_path: Path, pattern: str, recursive: bool) -> list[Path]:
    iterator = base_path.rglob(pattern) if recursive else base_path.glob(pattern)
    return sorted(item for item in iterator if item.exists())


class FileSearchTool(BaseTool):
    spec = ToolSpec(
        name="tool_file_search",
        description="Busca archivos o carpetas por patron, extension o texto en el nombre.",
        risk_level=RiskLevel.LOW,
        arg_help={
            "path": "Ruta base",
            "pattern": "Glob a buscar, por ejemplo *.mp3",
            "recursive": "Buscar recursivamente",
            "limit": "Maximo de resultados",
        },
        path_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        recursive = require_bool(args, "recursive", True)
        mode = "recursive" if recursive else "non-recursive"
        return f"search {mode} for {pattern} under {path}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        recursive = require_bool(args, "recursive", True)
        limit = require_int(args, "limit", 50)
        if not path.exists():
            return ToolResult(False, f"Path does not exist: {path}")
        matches = _collect_matches(path, pattern, recursive)[:limit]
        stdout = "\n".join(str(item) for item in matches)
        summary = f"Found {len(matches)} matching paths under {path}"
        return ToolResult(True, summary, stdout=stdout)


class FileMoveTool(BaseTool):
    spec = ToolSpec(
        name="tool_file_move",
        description="Mueve archivos que coinciden con un patron desde una ruta origen a una ruta destino.",
        risk_level=RiskLevel.HIGH,
        arg_help={
            "source_path": "Ruta origen",
            "destination_path": "Ruta destino",
            "pattern": "Glob de archivos",
            "recursive": "Buscar recursivamente",
            "overwrite": "Sobrescribir destinos existentes",
        },
        path_fields=("source_path", "destination_path"),
        write_fields=("source_path", "destination_path"),
        always_confirm=True,
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        source = resolve_path(require_str(args, "source_path"), runtime.cwd)
        destination = resolve_path(require_str(args, "destination_path"), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        return f"move files matching {pattern} from {source} to {destination}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        source = resolve_path(require_str(args, "source_path"), runtime.cwd)
        destination = resolve_path(require_str(args, "destination_path"), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        recursive = require_bool(args, "recursive", False)
        overwrite = require_bool(args, "overwrite", False)
        matches = [item for item in _collect_matches(source, pattern, recursive) if item.is_file()]
        destination.mkdir(parents=True, exist_ok=True)
        moved: list[str] = []
        for item in matches:
            target = destination / item.name
            if target.exists() and not overwrite:
                raise ValueError(f"Target already exists: {target}")
            shutil.move(str(item), str(target))
            moved.append(f"{item} -> {target}")
        summary = f"Moved {len(moved)} files to {destination}"
        return ToolResult(True, summary, stdout="\n".join(moved))


class FileRenameTool(BaseTool):
    spec = ToolSpec(
        name="tool_file_rename",
        description="Renombra archivos aplicando reemplazos, prefijos o sufijos.",
        risk_level=RiskLevel.HIGH,
        arg_help={
            "path": "Ruta base",
            "pattern": "Glob a renombrar",
            "find_text": "Texto a reemplazar",
            "replace_text": "Reemplazo",
            "prefix": "Prefijo opcional",
            "suffix": "Sufijo opcional",
            "recursive": "Buscar recursivamente",
        },
        path_fields=("path",),
        write_fields=("path",),
        always_confirm=True,
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        return f"rename files matching {pattern} under {path}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        recursive = require_bool(args, "recursive", False)
        find_text = str(args.get("find_text", ""))
        replace_text = str(args.get("replace_text", ""))
        prefix = str(args.get("prefix", ""))
        suffix = str(args.get("suffix", ""))
        renames: list[str] = []
        for item in _collect_matches(path, pattern, recursive):
            if not item.is_file():
                continue
            new_name = item.name
            if find_text:
                new_name = new_name.replace(find_text, replace_text)
            if prefix:
                new_name = prefix + new_name
            if suffix:
                stem = Path(new_name).stem
                ext = Path(new_name).suffix
                new_name = f"{stem}{suffix}{ext}"
            if new_name == item.name:
                continue
            target = item.with_name(new_name)
            if target.exists():
                raise ValueError(f"Target already exists: {target}")
            item.rename(target)
            renames.append(f"{item.name} -> {target.name}")
        summary = f"Renamed {len(renames)} files under {path}"
        return ToolResult(True, summary, stdout="\n".join(renames))


class FileDeleteTool(BaseTool):
    spec = ToolSpec(
        name="tool_file_delete",
        description="Borra archivos o carpetas segun un patron. Accion destructiva.",
        risk_level=RiskLevel.CRITICAL,
        arg_help={
            "path": "Ruta base",
            "pattern": "Glob a borrar",
            "recursive": "Buscar recursivamente",
            "dry_run": "Si es true solo muestra que borraria",
        },
        path_fields=("path",),
        write_fields=("path",),
        always_confirm=True,
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        dry_run = require_bool(args, "dry_run", False)
        mode = "preview delete" if dry_run else "delete"
        return f"{mode} for files matching {pattern} under {path}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(args.get("path", "."), runtime.cwd)
        pattern = require_str(args, "pattern", "*")
        recursive = require_bool(args, "recursive", False)
        dry_run = require_bool(args, "dry_run", False)
        if path == Path("/"):
            raise ValueError("Refusing to delete from filesystem root.")
        matches = [item for item in _collect_matches(path, pattern, recursive) if item != path]
        if dry_run:
            summary = f"Dry run: {len(matches)} paths would be deleted under {path}"
            return ToolResult(True, summary, stdout="\n".join(str(item) for item in matches))
        deleted: list[str] = []
        for item in matches:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
            deleted.append(str(item))
        summary = f"Deleted {len(deleted)} paths under {path}"
        return ToolResult(True, summary, stdout="\n".join(deleted))


class ArchiveCreateTool(BaseTool):
    spec = ToolSpec(
        name="tool_archive_create",
        description="Crea archivos zip o tar.gz a partir de una carpeta o archivo.",
        risk_level=RiskLevel.MEDIUM,
        arg_help={
            "source_path": "Ruta a comprimir",
            "output_path": "Ruta del archivo final",
            "format": "zip o tar.gz",
        },
        path_fields=("source_path", "output_path"),
        write_fields=("output_path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        source = resolve_path(require_str(args, "source_path"), runtime.cwd)
        output = resolve_path(require_str(args, "output_path"), runtime.cwd)
        archive_format = require_str(args, "format", "tar.gz")
        return f"create {archive_format} archive from {source} to {output}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        source = resolve_path(require_str(args, "source_path"), runtime.cwd)
        output = resolve_path(require_str(args, "output_path"), runtime.cwd)
        archive_format = require_str(args, "format", "tar.gz")
        output.parent.mkdir(parents=True, exist_ok=True)
        if archive_format == "zip":
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                if source.is_dir():
                    for item in source.rglob("*"):
                        archive.write(item, item.relative_to(source))
                else:
                    archive.write(source, source.name)
        elif archive_format == "tar.gz":
            with tarfile.open(output, "w:gz") as archive:
                archive.add(source, arcname=source.name)
        else:
            raise ValueError("Unsupported archive format. Use zip or tar.gz.")
        return ToolResult(True, f"Archive created at {output}")


class OpenPathTool(BaseTool):
    spec = ToolSpec(
        name="tool_open_path",
        description="Abre un archivo o carpeta local con xdg-open.",
        risk_level=RiskLevel.MEDIUM,
        arg_help={"path": "Ruta a abrir"},
        path_fields=("path",),
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        path = resolve_path(require_str(args, "path"), runtime.cwd)
        return "xdg-open " + str(path)

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        path = resolve_path(require_str(args, "path"), runtime.cwd)
        completed = run_command(
            ["xdg-open", str(path)],
            cwd=runtime.cwd,
            timeout=runtime.config.timeout,
            sudo_password=runtime.sudo_password,
        )
        success = completed.returncode == 0
        summary = f"Opened {path}" if success else f"Failed to open {path}"
        return ToolResult(success, summary, completed.stdout, completed.stderr, completed.returncode)


def file_tools() -> list[BaseTool]:
    return [
        FileSearchTool(),
        FileMoveTool(),
        FileRenameTool(),
        FileDeleteTool(),
        ArchiveCreateTool(),
        OpenPathTool(),
    ]
