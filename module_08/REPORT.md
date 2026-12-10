# М8. Записка к финальному проекту

ФИО / группа: Тюрин Артём (ИГЭУ)  
Название проекта: Помощник мастера смены ПромТеха  
Ссылка на репозиторий: https://github.com/artem111111111111111/ai-engineering-course/tree/module-08

---

## 1. Продукт

Помощник мастера смены принимает задачу на естественном языке, за несколько шагов собирает факты из системы учёта оборудования (MCP) и нормативно-технической базы (RAG), при необходимости оформляет заявку на обслуживание после явного подтверждения человека и сохраняет на диск полный пакет результата в `outbox/<run_id>/`: сменный лист (`shift_sheet.md`), заявку или явный отказ (`ticket.json` / `refusal.json`) и трассу шагов (`trace.json`).

## 2. Архитектура

```
Задача мастера
      │
      ▼
shift_assistant.py (ReAct-цикл GigaChat-2, MAX_STEPS=8)
   ├──► MCP (stdio): mcp_server.py
   │       ├── get_equipment_status(equipment_id)  ◄── data/equipment_registry.json + equipment_status.json
   │       ├── list_equipment()
   │       └── create_ticket(...) [после confirm_fn] ──► data/tickets.jsonl + data/audit_log.jsonl
   ├──► RAG (Qdrant :memory:): rag_engine.py
   │       └── search_docs(question)               ◄── data/corpus/*.json (paraphrase-multilingual-MiniLM-L12-v2)
   └──► Пакет на диске: outbox/<run_id>/
           ├── shift_sheet.md
           ├── ticket.json или refusal.json
           └── trace.json
```

- **Цикл «инструмент → результат → следующий шаг»:** выполняется в `shift_assistant.py` (`run_task`, до `MAX_STEPS = 8` шагов).
- **Инструменты:** `get_equipment_status`, `list_equipment`, `create_ticket` работают через отдельный MCP-сервер `mcp_server.py` (транспорт `stdio`); `search_docs` выполняет семантический поиск по `data/corpus/` через `CorpusRAG` (`QdrantClient(":memory:")`).
- **Подтверждение человека:** перехват в `run_task` перед вызовом `WRITE_TOOLS = {"create_ticket"}` (`console_confirm` в интерактивном режиме или `auto_confirm_yes` в `--acceptance` с фиксацией в `trace.json`).

**Доступ к данным и принятие решения:** MCP-сервер и RAG отвечают только за чтение/запись фактов и валидацию входных параметров (реестр, приоритеты, права), не зная о сценарии целиком; решение о том, какой инструмент вызвать следующим, достаточно ли данных или нужно отказать, принимает LLM в цикле `shift_assistant.py` в рамках правил системного промпта.

## 3. Решения и компромиссы

1. **Фреймворк и модель:** `langchain-gigachat` (`GigaChat-2`, `temperature=0.0`) с явным `MAX_STEPS = 8`, чтобы избежать зацикливания и сохранить предсказуемость выбора инструментов.
2. **MCP-контур (`mcp_server.py`):** отдельный процесс по `stdio` с нормализацией латинских/кириллических двойников в кодах оборудования (`KM-101` → `КМ-101`), проверкой прав (`role`) и журналированием в `data/audit_log.jsonl`.
3. **RAG-контур (`rag_engine.py`):** `QdrantClient(":memory:")` + `paraphrase-multilingual-MiniLM-L12-v2` (чанки 600/150, порог `MIN_SCORE = 0.40`). Выбор `:memory:` вместо файлового Qdrant исключает блокировки базы при повторных запусках, а индексация 7 документов занимает около 1 секунды.
4. **Пакет на диске:** каждый запуск создаёт отдельный каталог в `outbox/` с `shift_sheet.md`, `ticket.json`/`refusal.json` и `trace.json`.

## 4. Демо на защите

- **Штатная ситуация (`outbox/demo/`):** сценарий A по насосу `НМ-205` — проверка статуса через MCP (`в работе`), поиск срока по регламенту через RAG (`REGL-GEN-01`), подтверждение и создание заявки `TKT-2026-001`, сохранение сменного листа и трассы.
- **Отказная ситуация (`outbox/acceptance_F/`, `acceptance_C/`, `acceptance_D/`):** запрос на останов установки `ЭЛОУ-АВТ-6` (отказ в управлении и отказ в маскировке останова заявкой), запрос без кода оборудования и запрос по несуществующему `PUMP-99`.

## 5. Ограничения

1. Индекс RAG строится в оперативной памяти при старте `shift_assistant.py` — при росте корпуса до тысяч документов потребуется персистентный Qdrant (как в модуле 4).
2. Запреты на управление оборудованием и кадровые вопросы опираются на системный промпт и описания инструментов; для жёсткой гарантии при смене модели стоит добавить программный пред-классификатор (как `multi_chain.py` в модуле 5).

## 6. Запуск

```powershell
# 1. Из корня репозитория (с активированным .venv):
pip install -r module_08/requirements.txt

# 2. Ключ GigaChat в .env (в корне или в module_08/.env):
# GIGACHAT_CREDENTIALS=...
# GIGACHAT_SCOPE=GIGACHAT_API_PERS

# 3. Перейти в module_08 и запустить:
cd module_08
python shift_assistant.py                # интерактивный режим с подтверждением [да/нет]
python shift_assistant.py --acceptance   # прогон всех сценариев A-H в outbox/
```
