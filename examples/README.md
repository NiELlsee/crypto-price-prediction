# Пример запроса

`forward.json` содержит реальные признаки на 02.11.2026. Его можно передать в `POST /forward`:

```bash
curl -s -X POST http://localhost:8000/forward \
  -H 'Content-Type: application/json' --data-binary @examples/forward.json
```

Пример нужен для проверки работы сервиса.
