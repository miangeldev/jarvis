# Jarvis CLI

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![UI: Textual](https://img.shields.io/badge/UI-Textual-5A2D82)](https://textual.textualize.io/)

Jarvis es un asistente local para Linux orientado a terminal. Recibe instrucciones en lenguaje natural, planifica acciones con un LLM OpenAI-compatible y ejecuta herramientas locales con controles de riesgo, confirmaciones y trazabilidad.

La interfaz principal está hecha con Textual: chat, feedback de ejecución en tiempo real y panel técnico minimizable para ver plan, contexto, trazas, STDOUT y STDERR cuando lo necesites.

## Características

- Planificación estructurada por pasos (`intent`, `risk_level`, `mode`, `selected_tool`, `tool_args`).
- Marco de tarea con estado: clasificación de entrada, objetivo operativo, criterios de éxito/fallo y siguiente paso mínimo útil.
- Encadenado de pasos seguros para tareas que requieren más de una acción.
- Memoria de sesión para conservar contexto entre mensajes y proyectos activos.
- Memoria episódica compacta para reutilizar estrategias útiles sin contaminar el contexto activo.
- Confirmación explícita para acciones sensibles y opción de override cuando aplica.
- Evaluación dual por riesgo e incertidumbre para decidir cuándo ejecutar, inspeccionar o pedir decisión.
- Recuperación disciplinada con presupuesto (retries, replans, estrategias alternativas, tiempo de fase).
- Panel técnico oculto por defecto para no saturar el chat.
- Soporte para investigación web con búsqueda, apertura de páginas y seguimiento de enlaces.
- Modo TUI y modo plano (`--plain`).
- Historial local por sesión.

## Requisitos

- Linux (probado en Arch y Debian).
- Python 3.12 o superior.
- API key de proveedor OpenAI-compatible.

## Instalación

### Arch Linux

Instalación rápida:

```bash
./scripts/install-arch.sh
```

Instalación manual:

```bash
sudo pacman -Sy --needed python python-pip
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[dev]'
mkdir -p ~/.config/jarvis
cp config.example.toml ~/.config/jarvis/config.toml
```

### Debian

Instalación rápida:

```bash
./scripts/install-debian.sh
```

Instalación manual:

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[dev]'
mkdir -p ~/.config/jarvis
cp config.example.toml ~/.config/jarvis/config.toml
```

Ambos instaladores crean lanzador de escritorio en `~/.local/share/applications/jarvis.desktop`.

## Configuración

Copia y edita:

```bash
cp config.example.toml ~/.config/jarvis/config.toml
```

Ejemplo mínimo:

```toml
provider = "openai-compatible"
api_key = "sk-xxxx"
base_url = "https://api.openai.com/v1"
model = "gpt-4.1-mini"
timeout = 30.0
```

Variables de entorno soportadas:

- `JARVIS_CONFIG`
- `JARVIS_API_KEY`
- `JARVIS_BASE_URL`
- `JARVIS_MODEL`
- `JARVIS_TIMEOUT`

## Uso

Modo interactivo (TUI):

```bash
jarvis
```

Modo una instrucción:

```bash
jarvis "qué desktop y qué window manager tengo"
jarvis "revisa el estado git de este proyecto"
jarvis "busca en internet noticias de tecnología de hoy"
jarvis --suggest-only "proponme comandos para limpiar logs viejos"
jarvis --plain "muestra puertos en escucha"
```

## Herramientas incluidas

Sistema y sesión:

- `tool_system_info`
- `tool_graphical_session_info`
- `tool_time_info`
- `tool_disk_usage`
- `tool_process_list`
- `tool_port_list`
- `tool_service_status`

Archivos:

- `tool_file_search`
- `tool_file_move`
- `tool_file_rename`
- `tool_file_delete`
- `tool_archive_create`
- `tool_open_path`

Desarrollo:

- `tool_git_status`
- `tool_run_shell_command`
- `tool_journalctl_query`
- `tool_package_install`
- `tool_python_project_init`
- `tool_set_working_directory`
- `tool_project_inspect`
- `tool_readme_create`
- `tool_markdown_write`
- `tool_explain_only`

Web:

- `tool_web_search`
- `tool_web_open`
- `tool_web_follow_links`

## Arquitectura

```text
src/jarvis/
├── cli/       # Entry point CLI y modo plano
├── config/    # Carga y guardado de configuración
├── core/      # Modelos, memoria de sesión, historial y orquestador
├── llm/       # Planner y responder con proveedor OpenAI-compatible
├── security/  # Política de riesgo, bloqueos y confirmaciones
├── tools/     # Implementación de herramientas locales y web
└── tui/       # Interfaz Textual
```

Flujo resumido:

1. Jarvis interpreta la petición y genera plan estructurado.
2. Clasifica si es nueva tarea, continuación, corrección, confirmación o interrupción.
3. Actualiza el marco de tarea (meta, hechos, supuestos, bloqueos, estado).
4. Evalúa riesgo + incertidumbre y decide el siguiente paso mínimo útil.
5. Verifica precondiciones antes de ejecutar.
6. Ejecuta con trazabilidad, valida resultado y clasifica tipo de fallo si aplica.
7. Replanifica con presupuesto finito o cierra con estado explícito (`resolved`, `partially_resolved`, `blocked`, `failed`, `canceled`, `pending_decision`).

Documento de cumplimiento operativo:

- [`docs/meta_compliance.md`](docs/meta_compliance.md)

## Seguridad

- Sin `shell=True`.
- `tool_run_shell_command` solo acepta `argv`.
- Bloqueos por denylist y evaluación de riesgo por tipo de acción.
- Confirmaciones obligatorias en acciones de riesgo alto/crítico.
- Protección de rutas sensibles y límites de escritura.
- Herramientas web con validación de URL pública y bloqueo de hosts/IP privadas.

## Desarrollo

Ejecutar tests:

```bash
source .venv/bin/activate
pytest
```

## Licencia

Este proyecto está bajo la licencia [MIT](LICENSE).
