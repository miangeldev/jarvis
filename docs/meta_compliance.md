# Cumplimiento de `Meta.txt`

Este documento mapea cada bloque de `Meta.txt` a componentes reales del proyecto.

## Estado general

- **Implementado** en motor: estado de tarea, memoria de trabajo/episódica, riesgo + incertidumbre, ejecución con pre/post-validación, recuperación con presupuesto, cierre explícito de estado.
- **Implementado** en interfaz: separación chat/técnico, progreso por pasos, continuación con contexto, confirmaciones según política.
- **Enforcement** adicional: guard de objetivo global para evitar cierres prematuros en tareas multiacción (p. ej. “buscar + instalar + ejecutar”).

## Mapa por secciones

1. **Agente orientado a objetivos**
- `src/jarvis/core/memory.py`: `active_task_frame` con `objective`, `required_actions`, `completed_actions`, `remaining_actions`.
- `src/jarvis/core/orchestrator.py`: guard de cierre (`_apply_objective_completion_guard`).

2. **Intención -> cambio verificable**
- `src/jarvis/core/models.py`: `operational_goal`, `success_criteria`, `failure_criteria`, `next_step`, `uncertainty_level`.
- `src/jarvis/llm/planner.py`: prompt estructurado que exige esos campos.

3. **Ciclo por estados**
- Normalización de entrada: `InputClassification` + `_classify_input`.
- Marco de tarea: `active_task_frame` actualizado por turno.
- Delimitación de éxito/fallo: `task_status`, `completion_reason`.

4. **Planificación proporcional**
- Planner guiado a “next step mínimo útil” y continuidad por `task_complete=false` hasta evidencia de cierre.

5. **Ejecución disciplinada**
- Precondiciones: `_verify_preconditions`.
- Preflight de entorno obligatorio en tareas sensibles (instalación/ejecución/orquestación sin contexto): `Orchestrator._requires_system_preflight` + `tool_system_info` antes del paso riesgoso.
- Observabilidad: `trace`, `stdout`, `stderr`, `returncode`, `history`.
- Post-validación: `_validate_step` + clasificación de fallo.

6. **Recuperación ante fallos**
- Presupuestos configurables: `max_failure_recovery_steps`, `max_replans_per_task`, `max_alternative_strategies`, `max_phase_seconds`.
- Replanificación con evidencia en `follow_up_context`.
- Detección de estancamiento con hint explícito (`stagnation_detected`) para cambiar estrategia.
- Escalado automático a investigación web cuando hay bucles locales repetidos (vía prompt del planner).

7. **Confirmaciones y autonomía**
- Política por riesgo + bloqueos.
- `lab_mode` con barreras duras opcionales (`require_confirmation_for_hard_barriers_in_lab_mode`).

8. **Privilegios y credenciales**
- `sudo` efímero por ejecución (`sudo_password` no persistente en memoria histórica).

9. **Memoria y contexto**
- Memoria de trabajo: `active_task_frame`.
- Memoria episódica: `episodic_memory`.
- Memoria de sesión transversal: `session_facts`.
- Invalidez contextual por cambio de ruta/proyecto.

10. **Tareas de código**
- Orquestación + validación proporcional integrada (tests/lint/build según herramientas disponibles por plan).

11. **Criterios de terminación**
- `TaskResolutionStatus`: `resolved`, `partially_resolved`, `blocked`, `failed`, `canceled`, `pending_decision`, `in_progress`.

12. **Transparencia**
- Chat resumido + panel técnico con plan/contexto/trazas/stdout/stderr.
- Estado de objetivo global (`required_actions/completed_actions/remaining_actions`) para evitar cierres falsos.

13-14. **Filosofía / antiobjetivos**
- Reglas de prompt + guardas del motor para evitar falsa finalización y bucles ciegos.

15-16. **Modelo operativo resumido**
- Implementado end-to-end en `orchestrator + memory + planner + responder`.

## Validación automática

- Suite actual: `65 passed` con foco en memoria, orquestación, TUI, planner y límites de recuperación.
