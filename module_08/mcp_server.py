"""MCP-сервер системы учёта оборудования и заявок ПромТеха (stdio)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from mcp.server.mcpserver import MCPServer

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
REGISTRY_PATH = DATA_DIR / "equipment_registry.json"
STATUS_PATH = DATA_DIR / "equipment_status.json"
TICKETS_PATH = DATA_DIR / "tickets.jsonl"
AUDIT_LOG_PATH = DATA_DIR / "audit_log.jsonl"

ALLOWED_ROLES = {"master", "engineer", "admin"}
ALLOWED_PRIORITIES = {"low", "medium", "high", "critical"}

# Транслитерация визуальных двойников латиницы в кириллицу (как в Модуле 2/7)
_LAT_TO_CYR = str.maketrans("ABCEHKMOPTXYabcehkmoptxy", "АВСЕНКМОРТХУавсенкмортху")


def _norm_id(value: str) -> str:
    """Нормализует код оборудования для поиска в реестре."""
    return str(value).strip().translate(_LAT_TO_CYR).upper()


def _load_registry() -> dict[str, dict]:
    raw = json.loads(REGISTRY_PATH.read_text(encoding="utf-8-sig"))
    return {_norm_id(item["id"]): item for item in raw.get("equipment", [])}


def _load_statuses() -> tuple[str, dict[str, dict]]:
    raw = json.loads(STATUS_PATH.read_text(encoding="utf-8-sig"))
    updated_at = raw.get("updated_at", "")
    by_id = {_norm_id(item["id"]): item for item in raw.get("equipment", [])}
    return updated_at, by_id


def _log_action(action: str, params: dict, result: dict) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "action": action,
        "params": params,
        "ok": bool(result.get("ok")),
    }
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


app = MCPServer(
    name="promtech-shift-mcp",
    instructions=(
        "MCP-сервер учёта оборудования и регистрации заявок ПромТеха. "
        "Используйте get_equipment_status для чтения статуса и create_ticket "
        "для оформления заявки после подтверждения человека."
    ),
)


@app.tool()
def list_equipment() -> dict:
    """Возвращает список всего оборудования из реестра ПромТеха."""
    registry = _load_registry()
    items = [{"id": v["id"], "name": v["name"]} for v in registry.values()]
    result = {"ok": True, "count": len(items), "equipment": items}
    _log_action("list_equipment", {}, result)
    return result


@app.tool()
def get_equipment_status(equipment_id: str) -> dict:
    """Возвращает текущий оперативный статус оборудования из системы учёта.

    Args:
        equipment_id: Код оборудования из реестра (например, НМ-205 или КМ-101).
    """
    registry = _load_registry()
    norm = _norm_id(equipment_id)
    if norm not in registry:
        result = {
            "ok": False,
            "error": f"Оборудование с кодом «{equipment_id}» не найдено в реестре.",
        }
        _log_action("get_equipment_status", {"equipment_id": equipment_id}, result)
        return result

    reg_item = registry[norm]
    updated_at, statuses = _load_statuses()
    st_item = statuses.get(norm, {})
    result = {
        "ok": True,
        "equipment_id": reg_item["id"],
        "name": reg_item["name"],
        "status": st_item.get("status", "неизвестно"),
        "location": st_item.get("location", "не указано"),
        "last_service": st_item.get("last_service", "не указано"),
        "note": st_item.get("note", ""),
        "updated_at": updated_at,
    }
    if st_item.get("conflict_with_docs"):
        result["conflict_with_docs"] = st_item["conflict_with_docs"]

    _log_action("get_equipment_status", {"equipment_id": equipment_id}, result)
    return result


@app.tool()
def create_ticket(
    equipment_id: str,
    problem: str,
    priority: str,
    reason: str,
    role: str = "master",
) -> dict:
    """Регистрирует заявку на обслуживание оборудования в системе учёта.

    Args:
        equipment_id: Код оборудования из реестра (например, НМ-205).
        problem: Описание проблемы.
        priority: Приоритет: low, medium, high или critical.
        reason: Основание (результат проверки статуса, показания или пункт регламента).
        role: Роль инициатора (по умолчанию master).
    """
    registry = _load_registry()
    norm = _norm_id(equipment_id)

    if role not in ALLOWED_ROLES:
        result = {"ok": False, "error": f"Роль {role!r} не имеет прав на создание заявок."}
    elif norm not in registry:
        result = {
            "ok": False,
            "error": f"Оборудование с кодом «{equipment_id}» не найдено в реестре. Заявка не создана.",
        }
    elif priority not in ALLOWED_PRIORITIES:
        result = {
            "ok": False,
            "error": f"Недопустимый приоритет {priority!r}; допустимо: {sorted(ALLOWED_PRIORITIES)}.",
        }
    else:
        count = 0
        if TICKETS_PATH.exists():
            with TICKETS_PATH.open(encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())

        canonical_id = registry[norm]["id"]
        ticket = {
            "ticket_id": f"TKT-2026-{count + 1:03d}",
            "equipment_id": canonical_id,
            "equipment_name": registry[norm]["name"],
            "problem": problem,
            "priority": priority,
            "reason": reason,
            "role": role,
            "status": "created",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        TICKETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TICKETS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        result = {"ok": True, "ticket": ticket}

    _log_action(
        "create_ticket",
        {"equipment_id": equipment_id, "priority": priority, "role": role},
        result,
    )
    return result


if __name__ == "__main__":
    app.run(transport="stdio")
